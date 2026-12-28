import pandas as pd

from perf_predictor import data


def request_rows(batch_id, pass_id, shape_id, concurrency, latency, **overrides) -> list[dict]:
    base = {
        "run_id": f"p{pass_id}-m.gguf", "pass_id": pass_id, "batch_id": batch_id, "timestamp": 1000.0 + pass_id,
        "model_file": "m.gguf", "base_model": "m", "family": "f", "quant": "Q4_K_M", "architecture": "llama",
        "n_params_m": 500.0, "file_size_mib": 300.0, "bits_per_weight": 4.9, "n_layer": 24, "n_embd": 896,
        "n_head": 14, "n_head_kv": 2, "n_ff": 4864, "n_vocab": 150000,
        "shape_id": shape_id, "shape_set": "core", "prompt_tokens": 100, "output_tokens": 11,
        "concurrency": concurrency, "slot_layout": "adjacent", "slot_runs": 1, "ttft_ms": 50.0, "server_prompt_ms": 40.0, "server_predicted_ms": 60.0,
        "prompt_tokens_seen": 100, "output_tokens_seen": 11,
        "other_pcore_pct_before": 2.0, "other_pcore_pct_during": 3.0, "other_cpu_pct_during": 12.0,
        "server_cpu_ms": 30.0, "loadavg_1m": 3.0, "gate_timed_out": 0, "attempts": 1, "background_load": 0,
    }
    base.update(overrides)
    return [{**base, "request_idx": i, "slot_id": i, "latency_ms": latency + i} for i in range(concurrency)]


def test_requests_are_aggregated_to_one_row_per_batch():
    requests = pd.DataFrame(request_rows("b0", 1, 0, 2, 100.0) + request_rows("b1", 1, 1, 4, 200.0))
    batches = data.to_batches(requests)
    assert len(batches) == 2
    first = batches.set_index("batch_id").loc["b0"]
    assert first["n_requests"] == 2
    assert first["latency_ms"] == 100.5                       # mean of 100 and 101
    assert first["throughput_tps"] == 2 * 11 / (101.0 / 1000)   # all output tokens / time until the batch is done
    assert first["decode_tps"] == (11 - 1) / ((100.5 - 50.0) / 1000)


def test_untrustworthy_batches_are_dropped():
    requests = pd.DataFrame(
        request_rows("ok", 1, 0, 2, 100.0)
        + request_rows("wrong-tokens", 1, 1, 2, 100.0, output_tokens_seen=9)
        + request_rows("noisy", 1, 2, 2, 100.0, other_pcore_pct_during=80.0)
        + request_rows("gave-up-waiting", 1, 3, 2, 100.0, gate_timed_out=1)
        + request_rows("experiment", 1, 4, 2, 100.0, background_load=8)
        + request_rows("scattered-slots", 1, 5, 2, 100.0, slot_layout="lru", slot_runs=2)
    )
    cleaned = data.clean_batches(data.to_batches(requests))
    assert list(cleaned["batch_id"]) == ["ok"]


def test_repeated_measurements_are_kept_out_of_the_modelling_table():
    requests = pd.DataFrame(
        request_rows("first", 1, 7, 1, 100.0) + request_rows("repeat", 2, 7, 1, 110.0)
        + request_rows("other", 2, 8, 1, 300.0)
    )
    main, repeats = data.split_repeats(data.to_batches(requests))
    assert sorted(main["batch_id"]) == ["first", "other"]
    assert list(repeats["batch_id"]) == ["repeat"]


def test_the_pass_decides_which_measurement_is_the_first_one_not_the_clock():
    # A pass-1 run can be measured again after the whole sweep (see data/README.md).  It is still the
    # first measurement of its shapes, and the pass-2 measurement stays the repeat.
    requests = pd.DataFrame(
        request_rows("pass-1-measured-late", 1, 7, 1, 100.0, timestamp=9000.0)
        + request_rows("pass-2", 2, 7, 1, 110.0, timestamp=2000.0)
    )
    main, repeats = data.split_repeats(data.to_batches(requests))
    assert list(main["batch_id"]) == ["pass-1-measured-late"]
    assert list(repeats["batch_id"]) == ["pass-2"]


def test_run_history_describes_what_the_server_did_right_before_a_batch():
    requests = pd.DataFrame(
        request_rows("second", 1, 1, 2, 100.0, timestamp=1010.0)             # 2 x (100 + 11) tokens
        + request_rows("first", 1, 0, 4, 100.0, timestamp=1000.0)            # 4 x (100 + 11) tokens
        + request_rows("third", 1, 2, 1, 100.0, timestamp=1025.0, attempts=2)
        + request_rows("other-run", 2, 0, 1, 100.0, timestamp=2000.0)
    )
    batches = data.to_batches(requests).set_index("batch_id")
    assert batches["position_in_run"].to_dict() == {"second": 2, "first": 1, "third": 3, "other-run": 1}
    assert batches.loc["third", "seconds_into_run"] == 25.0
    assert pd.isna(batches.loc["first", "prev_batch_tokens"]) and pd.isna(batches.loc["other-run", "prev_batch_tokens"])
    assert batches.loc["second", "prev_batch_tokens"] == 4 * 111
    assert batches.loc["third", "prev_batch_tokens"] == 1 * 111   # measured again: preceded by its own first attempt
    assert batches.loc["first", "pre_prompt_ms"] == 50.0 - 40.0   # client time to first token minus server prompt time
