"""Load the raw benchmark and turn it into the modelling table.

The benchmark writes one row per *request*.  Requests that were fired together
(one "batch") share the same configuration and finish at almost the same time,
so they are not independent observations.  The modelling table therefore has
one row per batch.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_DIR / "data"
RAW_REQUESTS = DATA_DIR / "raw" / "requests.csv"
RAW_SERVER_RUNS = DATA_DIR / "raw" / "server_runs.csv"
MODEL_MANIFEST = REPO_DIR / "benchmark" / "models.json"

# Columns that describe the batch (identical for all of its requests).
BATCH_KEYS = [
    "batch_id", "run_id", "pass_id", "timestamp",
    "model_file", "base_model", "family", "quant", "architecture",
    "n_params_m", "file_size_mib", "bits_per_weight",
    "n_layer", "n_embd", "n_head", "n_head_kv", "n_ff", "n_vocab",
    "shape_id", "shape_set", "prompt_tokens", "output_tokens", "concurrency",
    "slot_layout", "slot_runs",
    "other_pcore_pct_before", "other_pcore_pct_during", "other_cpu_pct_during", "server_cpu_ms",
    "loadavg_1m", "gate_timed_out", "attempts", "background_load",
]

# What the models predict (both in milliseconds, one value per batch).
TARGETS = ["latency_ms", "ttft_ms"]

# A batch is dropped when other programs used more than this share of the
# performance cores while it was measured.  It is the same limit the benchmark
# uses before it starts a batch.  The limit rests on the noisy-neighbour
# experiment (notebook, section 2.3): one busy core is not measurable, two are
# visible in the tail, eight slow requests down substantially, and 10 % of the
# twelve performance cores is a little more than one busy core.  In the
# published sweep the rule is a safety net that removes nothing, because the
# harness measures a disturbed batch again right away.
MAX_OTHER_PCORE_PCT = 10.0


def load_requests(path: str | Path = RAW_REQUESTS) -> pd.DataFrame:
    """Raw per-request measurements, exactly as collected."""
    return pd.read_csv(path)


def load_server_runs(path: str | Path = RAW_SERVER_RUNS) -> pd.DataFrame:
    """One row per llama-server run: load time, memory footprint, CPU seconds."""
    return pd.read_csv(path)


def to_batches(requests: pd.DataFrame) -> pd.DataFrame:
    """Aggregate request rows into one row per batch and compute the targets.

    * ``latency_ms``      mean end-to-end latency of the requests in the batch
    * ``ttft_ms``         mean time to first token
    * ``throughput_tps``  output tokens per second produced by the whole batch
    * ``decode_tps``      output tokens per second seen by one request after its first token
    * ``pre_prompt_ms``   time that passed before the server started to read the prompts: the
      client's time to first token minus the server's own prompt time, for the request that
      was started first.  A diagnostic (notebook, section 2.6), not a target.

    The columns of :func:`add_run_history` are added as well.
    """
    df = requests.copy()
    df["pre_prompt_ms"] = df["ttft_ms"] - df["server_prompt_ms"]
    df["tokens_exact"] = (df["prompt_tokens"] == df["prompt_tokens_seen"]) & (
        df["output_tokens"] == df["output_tokens_seen"]
    )
    grouped = df.groupby(BATCH_KEYS, sort=False, dropna=False)
    batches = grouped.agg(
        n_requests=("request_idx", "size"),
        latency_ms=("latency_ms", "mean"),
        latency_ms_max=("latency_ms", "max"),
        ttft_ms=("ttft_ms", "mean"),
        ttft_ms_max=("ttft_ms", "max"),
        server_prompt_ms=("server_prompt_ms", "mean"),
        server_predicted_ms=("server_predicted_ms", "mean"),
        pre_prompt_ms=("pre_prompt_ms", "min"),
        tokens_exact=("tokens_exact", "all"),
    ).reset_index()
    batches["throughput_tps"] = (
        batches["concurrency"] * batches["output_tokens"] / (batches["latency_ms_max"] / 1000.0)
    )
    batches["decode_tps"] = (batches["output_tokens"] - 1) / (
        (batches["latency_ms"] - batches["ttft_ms"]) / 1000.0
    )
    return add_run_history(batches)


def add_run_history(batches: pd.DataFrame) -> pd.DataFrame:
    """Where a batch sits in its server run: diagnostics for the notebook, never model inputs.

    * ``position_in_run``    1 for the first recorded batch after the server was started (the
      harness sends one small warm-up request before it, which is not recorded)
    * ``seconds_into_run``   seconds between the start of that first batch and of this one
    * ``prev_batch_tokens``  tokens (prompt + output, all requests) of the batch that the server
      handled right before this one; they are what the slots still hold when this batch
      arrives.  Missing for the first batch of a run.
    """
    out = batches.copy()
    order = out.sort_values(["run_id", "timestamp"], kind="stable")
    run = order.groupby("run_id", sort=False)
    tokens = (order["prompt_tokens"] + order["output_tokens"]) * order["concurrency"]
    previous = tokens.groupby(order["run_id"], sort=False).shift(1)
    # A batch that was measured again was preceded by its own discarded attempt.
    previous = previous.where(order["attempts"] <= 1, tokens)
    out["position_in_run"] = run.cumcount() + 1
    out["seconds_into_run"] = order["timestamp"] - run["timestamp"].transform("min")
    out["prev_batch_tokens"] = previous
    return out


def clean_batches(batches: pd.DataFrame, max_other_pcore_pct: float = MAX_OTHER_PCORE_PCT) -> pd.DataFrame:
    """Keep only trustworthy measurements.

    A batch is dropped when
    * the server did not produce exactly the requested token counts,
    * a request of the batch is missing,
    * it belongs to the noisy-neighbour experiment (``background_load`` > 0),
    * its requests were not served by adjacent server slots in one decode pass
      (``slot_runs`` != 1, see the slot-layout experiment),
    * the benchmark gave up waiting for a quiet machine, or
    * other programs used a lot of CPU while it was measured.
    """
    ok = (
        batches["tokens_exact"]
        & (batches["n_requests"] == batches["concurrency"])
        & (batches["background_load"] == 0)
        & (batches["slot_runs"] == 1)
        & (batches["gate_timed_out"] == 0)
        & (batches["other_pcore_pct_during"] <= max_other_pcore_pct)
    )
    return batches.loc[ok].reset_index(drop=True)


def split_repeats(batches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate first measurements from repeated ones.

    A few "anchor" request shapes are measured again in every benchmark pass.
    The first measurement of each (model file, shape) goes into the modelling
    table; the later ones are kept aside and only used to estimate how noisy
    the benchmark itself is.
    """
    ordered = batches.sort_values(["pass_id", "timestamp"])
    is_repeat = ordered.duplicated(subset=["model_file", "shape_id"], keep="first")
    return (
        ordered.loc[~is_repeat].sort_index().reset_index(drop=True),
        ordered.loc[is_repeat].sort_index().reset_index(drop=True),
    )


def load_batches(path: str | Path = RAW_REQUESTS, clean: bool = True) -> pd.DataFrame:
    """Convenience wrapper: raw CSV -> (cleaned) table with one row per batch."""
    batches = to_batches(load_requests(path))
    return clean_batches(batches) if clean else batches


def validation_only_files(manifest: str | Path = MODEL_MANIFEST) -> set[str]:
    """Model files that duplicate another file and exist only as a sanity check.

    One file was re-quantized locally from a model that also has an official
    file with the same quantization; comparing the two shows that local
    re-quantization does not change speed.  It must not be used for modelling,
    because it would be an exact duplicate of another configuration.
    """
    entries = json.loads(Path(manifest).read_text())
    return {m["file"] for m in entries if m.get("validation_only")}


def load_modeling_table(path: str | Path = RAW_REQUESTS) -> pd.DataFrame:
    """Cleaned batches, one row per (model file, request shape).

    Repeated measurements and the validation-only duplicate file are left out.
    """
    batches = load_batches(path)
    batches = batches[~batches["model_file"].isin(validation_only_files())]
    main, _ = split_repeats(batches)
    return main
