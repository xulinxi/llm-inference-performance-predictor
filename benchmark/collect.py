"""Benchmark harness: measure LLM inference latency with llama.cpp's server.

For every model file in the manifest the harness starts ``llama-server``,
then replays a fixed list of request shapes (prompt tokens, output tokens,
concurrency).  Each request is streamed, so we can time the first token
(TTFT) and the full response on the client side, the way a real caller sees
them.  One CSV row is written per request.

Design choices that matter for data quality:

* Prompts are arrays of random token ids, so the prompt length is exact and
  the server's prompt cache can never help.
* ``n_predict`` + ``ignore_eos`` force an exact output length.
* All requests of a batch are released together through a barrier.
* Every request is pinned to a server slot (``id_slot``), by default to the
  adjacent slots 0..c-1.  llama-server keeps one KV cache per slot and can only
  batch slots with consecutive ids into one forward pass.  Left alone it picks
  the least recently used slots, which scatters the active slots after a few
  batches; decoding then needs several passes per token and the same request
  shape can take up to three times as long from one batch to the next (see
  ``slot_plan``).
* The whole model list is replayed in several passes, in a new random order
  each time, so slow drifts in machine load do not line up with a particular
  model.  Every pass uses its own set of request shapes (more coverage of the
  request space) plus a few "anchor" shapes that are repeated in every pass
  (they measure how noisy the benchmark is).
* The harness keeps track of how much CPU *other* processes use (everything
  except llama-server and this script), separately for the performance cores.
  Before each batch it waits for a quiet moment when it can, a batch that was
  disturbed while it ran is measured again, and the load before and during
  every batch is recorded, so measurements taken next to a noisy neighbour can
  be found later.

Only the standard library and ``psutil`` are needed.

Example (into a folder of its own: data/raw holds the published measurements, and
the harness refuses to add measurements of another setup to them):
    uv run python benchmark/collect.py --models-dir ../local-models --passes 3 \
        --server-args="-t 2" --out-dir data/my-run
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import platform
import random
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import psutil
from gguf_meta import architecture_summary

HERE = Path(__file__).resolve().parent
PORT = 18431
BASE = f"http://127.0.0.1:{PORT}"
SLOTS = 8                 # parallel server slots (max concurrency we test)
CTX_PER_SLOT = 4096       # context window available to each request
SLOT_LAYOUTS = ("adjacent", "spread", "lru")  # how requests are mapped to slots, see slot_plan()
BUSY_THRESHOLD = 10.0     # % of the performance cores used by other processes
GATE_TIMEOUT_S = 120      # stop waiting for a quiet machine after this long ...
GATE_BUSY_STREAK_S = 15   # ... and while it stays busy, wait only this long per batch
MAX_RETRIES = 2           # measure a batch again (at most this often) if it was disturbed while it ran
PASS_SHAPE_SETS = {1: "core", 2: "extra", 3: "extra2", 4: "extra3"}  # one shape set per pass
EXTRA_SERVER_ARGS: list[str] = []  # set from --server-args
# hardware.json entries that must be the same for all measurements in one folder
SAME_SETUP_KEYS = ("machine", "chip", "cpu_cores", "performance_cores", "memory_gb", "os", "llama_cpp", "backend",
                   "server_slots", "ctx_per_slot", "extra_server_args", "slot_layout")

REQUEST_FIELDS = [
    "run_id", "pass_id", "batch_id", "request_idx", "timestamp",
    "model_file", "base_model", "family", "quant",
    "architecture", "n_params_m", "file_size_mib", "bits_per_weight",
    "n_layer", "n_embd", "n_head", "n_head_kv", "n_ff", "n_vocab",
    "backend", "server_slots", "ctx_per_slot",
    "shape_id", "shape_set", "prompt_tokens", "output_tokens", "concurrency",
    "slot_layout", "slot_id", "slot_runs",
    "ttft_ms", "latency_ms", "server_prompt_ms", "server_predicted_ms",
    "prompt_tokens_seen", "output_tokens_seen",
    "other_pcore_pct_before", "other_pcore_pct_during", "other_cpu_pct_during", "server_cpu_ms",
    "loadavg_1m", "gate_timed_out", "attempts", "background_load",
]
RUN_FIELDS = [
    "run_id", "pass_id", "timestamp", "model_file", "load_time_s",
    "footprint_mb_after", "rss_mb_after", "n_batches", "duration_s",
    "server_cpu_s", "server_args",
]


def http_json(path: str, payload: dict | None = None, timeout: float = 600) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def slot_plan(concurrency: int, layout: str) -> list[int | None]:
    """Which server slot each request of a batch is sent to.

    ``adjacent``  slots 0..c-1: one forward pass per generated token (main benchmark).
    ``spread``    every other slot (0, 2, 4 ...): one pass per request, the worst case.
                  Only possible for up to SLOTS/2 requests; larger batches fall back
                  to ``adjacent``.
    ``lru``       no pinning: the server picks its least recently used slots.
    """
    if layout == "lru":
        return [None] * concurrency
    if layout == "spread" and 2 * concurrency <= SLOTS:
        return [2 * i for i in range(concurrency)]
    return list(range(concurrency))


def consecutive_runs(slot_ids: list[int]) -> int:
    """Number of groups of consecutive slot ids = forward passes per decode step."""
    ids = sorted(slot_ids)
    return 1 + sum(1 for a, b in zip(ids, ids[1:], strict=False) if b != a + 1)


def stream_completion(prompt: list[int], n_predict: int, seed: int, slot: int | None = None) -> dict:
    """Send one streamed completion and time it from the client side."""
    payload = {"prompt": prompt, "n_predict": n_predict, "ignore_eos": True, "cache_prompt": False,
               "stream": True, "temperature": 0.8, "seed": seed}
    if slot is not None:
        payload["id_slot"] = slot
    req = urllib.request.Request(BASE + "/completion", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t_send = time.perf_counter()
    t_first = None
    final: dict = {}
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            if not raw.startswith(b"data: "):
                continue
            if t_first is None:
                t_first = time.perf_counter()
            event = json.loads(raw[6:])
            if event.get("stop"):
                final = event
    t_done = time.perf_counter()
    timings = final.get("timings", {})
    return {
        "ttft_ms": (t_first - t_send) * 1000 if t_first else None,
        "latency_ms": (t_done - t_send) * 1000,
        "server_prompt_ms": timings.get("prompt_ms"),
        "server_predicted_ms": timings.get("predicted_ms"),
        "prompt_tokens_seen": timings.get("prompt_n"),
        "output_tokens_seen": timings.get("predicted_n"),
        "slot_id": final.get("id_slot"),  # the slot that actually served the request
    }


def run_batch(prompt_tokens: int, output_tokens: int, concurrency: int, rng: random.Random,
              layout: str = "adjacent") -> list[dict]:
    """Fire `concurrency` identical-shape requests at the same instant."""
    barrier = threading.Barrier(concurrency)
    slots = slot_plan(concurrency, layout)
    results: list[dict | None] = [None] * concurrency
    prompts = [[rng.randrange(1000, 20000) for _ in range(prompt_tokens)] for _ in range(concurrency)]
    seeds = [rng.randrange(1 << 30) for _ in range(concurrency)]

    def worker(i: int) -> None:
        barrier.wait()
        results[i] = stream_completion(prompts[i], output_tokens, seeds[i], slots[i])

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results  # type: ignore[return-value]


def performance_cores() -> list[int]:
    """Indices of the performance cores.

    Apple Silicon has performance and efficiency cores; the efficiency cores come
    first in the CPU list and macOS confines background-priority work (Spotlight
    indexing, photo analysis, malware scans ...) to them.  That work does not slow
    the inference server down, so it must not count as a "noisy neighbour".
    On machines without this split, every core counts.
    """
    n_all = psutil.cpu_count(logical=True) or 1
    try:
        out = subprocess.run(["sysctl", "-n", "hw.perflevel0.logicalcpu"], capture_output=True, text=True, timeout=5)
        n_perf = int(out.stdout.strip())
        if 0 < n_perf < n_all:
            return list(range(n_all - n_perf, n_all))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return list(range(n_all))


class CpuMeter:
    """Who used the CPU: llama-server, this script, or everything else on the machine.

    macOS updates its system-wide CPU counters in bursts (they can stand still for
    most of a second and then catch up), so readings over very short intervals are
    meaningless.  The meter keeps a history of counter snapshots and always reports
    over a window of at least ``WINDOW_S`` seconds.
    """

    WINDOW_S = 3.0

    def __init__(self, server_pid: int) -> None:
        self.server = psutil.Process(server_pid)
        self.me = psutil.Process()
        self.n_cpu = psutil.cpu_count(logical=True) or 1
        self.perf_cores = performance_cores()
        self.history: collections.deque = collections.deque()
        self.snapshot()

    def snapshot(self) -> tuple[float, float, float, float, float]:
        """Record (time, busy seconds on all cores, on performance cores, of the server, of this script)."""
        busy = [t.user + t.nice + t.system for t in psutil.cpu_times(percpu=True)]
        snap = (time.perf_counter(), sum(busy), sum(busy[i] for i in self.perf_cores),
                sum(self.server.cpu_times()[:2]), sum(self.me.cpu_times()[:2]))
        self.history.append(snap)
        while len(self.history) > 2 and snap[0] - self.history[1][0] > 300:
            self.history.popleft()
        return snap

    def other_pct(self, since: float | None = None) -> tuple[float, float]:
        """CPU used by *other* processes over a trailing window.

        Returns (% of the performance cores, % of all cores).  The window starts at
        ``since`` (a ``time.perf_counter()`` value, e.g. the start of a batch) or
        ``WINDOW_S`` seconds ago, whichever is earlier.  The server and this script
        run on performance cores, so their CPU time is subtracted from both numbers.
        """
        now = self.snapshot()
        window_start = now[0] - self.WINDOW_S if since is None else min(since, now[0] - self.WINDOW_S)
        ref = self.history[0]
        for snap in self.history:
            if snap[0] > window_start:
                break
            ref = snap
        elapsed = max(now[0] - ref[0], 1e-6)
        ours = (now[3] - ref[3]) + (now[4] - ref[4])
        other_all = max((now[1] - ref[1]) - ours, 0.0) / (elapsed * self.n_cpu)
        other_perf = max((now[2] - ref[2]) - ours, 0.0) / (elapsed * len(self.perf_cores))
        return round(100.0 * other_perf, 1), round(100.0 * other_all, 1)

    def server_cpu_s(self) -> float:
        return self.history[-1][3]

    def wait_for_history(self) -> None:
        """Block until a full window of history exists (called once, before the first batch)."""
        while time.perf_counter() - self.history[0][0] < self.WINDOW_S:
            time.sleep(0.1)


def wait_for_quiet_machine(meter: CpuMeter, patience_s: float) -> tuple[float, bool]:
    """Wait until other processes leave the performance cores mostly alone.

    Returns (their share of the performance cores over the last few seconds,
    whether we gave up waiting).
    """
    deadline = time.time() + patience_s
    while True:
        busy = meter.other_pct()[0]
        if busy <= BUSY_THRESHOLD:
            return busy, False
        if time.time() > deadline:
            return busy, True
        time.sleep(0.5)


def model_descriptors(model_path: Path) -> dict:
    """Numeric descriptors of the loaded model: from the GGUF header and the server's /v1/models."""
    arch = architecture_summary(model_path)
    meta = http_json("/v1/models")["data"][0].get("meta", {})
    n_params, size_bytes = meta.get("n_params"), meta.get("size")
    return {
        "architecture": arch["architecture"],
        "n_params_m": round(n_params / 1e6, 2) if n_params else None,
        "file_size_mib": round(model_path.stat().st_size / 2**20, 1),
        "bits_per_weight": round(size_bytes * 8 / n_params, 3) if n_params and size_bytes else None,
        "n_layer": arch["n_layer"], "n_embd": arch["n_embd"], "n_head": arch["n_head"],
        "n_head_kv": arch["n_head_kv"], "n_ff": arch["n_ff"], "n_vocab": meta.get("n_vocab"),
    }


def start_server(model_path: Path, log_path: Path) -> tuple[subprocess.Popen, float]:
    cmd = ["llama-server", "-m", str(model_path), "--port", str(PORT), "-np", str(SLOTS),
           "-c", str(SLOTS * CTX_PER_SLOT), "-ngl", "99", "--no-webui", *EXTRA_SERVER_ARGS]
    log = open(log_path, "w")  # noqa: SIM115  (stays open for as long as the server runs)
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    t0 = time.time()
    while time.time() - t0 < 180:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early, see {log_path}")
        try:
            if http_json("/health", timeout=2).get("status") == "ok":
                return proc, time.time() - t0
        except Exception:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("llama-server did not become healthy in time")


def footprint_mb(pid: int) -> float | None:
    """Physical footprint of the server (includes Metal buffers) on macOS.

    Two things to know when reading the recorded values (see data/README.md): the memory-mapped
    weights are not part of this number (they are part of the resident set size), and the tool
    prints values of 10 GB and more in whole GB, so those are only exact to 1 GiB.
    """
    try:
        out = subprocess.run(["footprint", "-p", str(pid)], capture_output=True, text=True, timeout=30).stdout
        m = re.search(r"phys_footprint:\s*([\d.]+)\s*(KB|MB|GB)", out)
        if m:
            return float(m.group(1)) * {"KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}[m.group(2)]
    except Exception:
        pass
    return None


def append_rows(path: Path, fields: list[str], rows: list[dict]) -> None:
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerows(rows)


def hardware_info() -> dict:
    def sh(cmd: list[str]) -> str:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            return (r.stdout + r.stderr).strip()
        except Exception:
            return ""
    return {
        "machine": sh(["sysctl", "-n", "hw.model"]),
        "chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"]),
        "cpu_cores": psutil.cpu_count(logical=True),
        "performance_cores": len(performance_cores()),
        "memory_gb": round(psutil.virtual_memory().total / 2**30),
        "os": f"macOS {platform.mac_ver()[0]}" if platform.mac_ver()[0] else f"{platform.system()} {platform.release()}",
        "llama_cpp": [ln for ln in sh(["llama-server", "--version"]).splitlines() if ln.startswith(("version", "built"))],
        "backend": "Metal (all layers offloaded, -ngl 99)",
        "server_slots": SLOTS,
        "ctx_per_slot": CTX_PER_SLOT,
        "extra_server_args": " ".join(EXTRA_SERVER_ARGS),
        "quiet_gate": f"wait (up to {GATE_TIMEOUT_S} s) while other processes use more than "
                      f"{BUSY_THRESHOLD:.0f}% of the performance cores",
        "power": sh(["pmset", "-g", "batt"]).splitlines()[:1],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", required=True, type=Path)
    ap.add_argument("--manifest", type=Path, default=HERE / "models.json")
    ap.add_argument("--shapes", type=Path, default=HERE / "request_shapes.csv")
    ap.add_argument("--out-dir", type=Path, default=HERE.parent / "data" / "raw")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--first-pass", type=int, default=1, help="pass id to start from (for resuming)")
    ap.add_argument("--only", default=None, help="substring filter on model file names")
    ap.add_argument("--max-shapes", type=int, default=None, help="use only the first N shapes (smoke test)")
    ap.add_argument("--background-load", type=int, default=0,
                    help="start N busy-loop processes while measuring (noisy-neighbour experiment); "
                         "this also disables the quiet-machine gate")
    ap.add_argument("--shape-set", choices=sorted(set(PASS_SHAPE_SETS.values())), default=None,
                    help="force a shape set (default: one set per pass, see PASS_SHAPE_SETS)")
    ap.add_argument("--server-args", default="",
                    help="extra llama-server arguments, e.g. --server-args='--poll 0'")
    ap.add_argument("--slot-layout", choices=SLOT_LAYOUTS, default="adjacent",
                    help="which server slots the requests of a batch are pinned to (slot-layout experiment)")
    args = ap.parse_args()
    EXTRA_SERVER_ARGS[:] = args.server_args.split()

    manifest = json.loads(args.manifest.read_text())
    with open(args.shapes) as f:
        all_shapes = [{k: (v if k == "shape_set" else int(v)) for k, v in row.items()}
                      for row in csv.DictReader(f)]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.out_dir / "server_logs"
    log_dir.mkdir(exist_ok=True)
    # One folder holds the measurements of one setup.  hardware.json is written once, by the first
    # invocation; later invocations (resuming a sweep) must describe the same machine and server.
    hardware_file = args.out_dir / "hardware.json"
    hardware = {**hardware_info(), "slot_layout": args.slot_layout}
    if hardware_file.exists():
        recorded = json.loads(hardware_file.read_text())
        differing = [key for key in SAME_SETUP_KEYS if recorded.get(key) != hardware.get(key)]
        if differing:
            sys.exit(f"{hardware_file} describes another setup (different: {', '.join(differing)}).\n"
                     "Measurements of two setups must not be mixed: collect into a new folder with --out-dir.")
    else:
        hardware_file.write_text(json.dumps(hardware, indent=2))
    req_csv, run_csv = args.out_dir / "requests.csv", args.out_dir / "server_runs.csv"
    burners = [subprocess.Popen([sys.executable, "-c", "while True: pass"]) for _ in range(args.background_load)]
    try:
        measured, skipped = run_passes(args, manifest, all_shapes, req_csv, run_csv, log_dir)
    finally:
        for b in burners:
            b.kill()
    if not measured and skipped:
        print(f"Nothing was measured: all {skipped} server runs of the requested passes are already in {run_csv}.\n"
              "To collect a new data set, give another folder with --out-dir.")
    elif not measured:
        print(f"Nothing was measured: no model file of {args.manifest} was found in {args.models_dir} "
              "(see benchmark/prepare_models.py).")


def run_passes(args, manifest, all_shapes, req_csv, run_csv, log_dir) -> tuple[int, int]:
    """Measure every server run that is not in run_csv yet; returns (runs measured, runs skipped)."""
    measured = skipped = 0
    for pass_id in range(args.first_pass, args.first_pass + args.passes):
        # One generator per pass decides the order of the model files, the order of the shapes inside a
        # run and the prompts.  Known limitation: a run that is skipped does not advance it, so runs that
        # are measured after a restart or with --only replay the shape orders and prompts of the first
        # runs of the pass (in the published data the four re-measured runs share one shape order).
        rng = random.Random(1000 + pass_id)
        # A new set of shapes in every pass, plus the anchors (repeat measurements) after pass 1.
        wanted_set = args.shape_set or PASS_SHAPE_SETS[pass_id]
        shapes = [s for s in all_shapes if s["shape_set"] == wanted_set
                  or (s["is_anchor"] and wanted_set != "core")]
        if args.max_shapes:
            shapes = shapes[: args.max_shapes]
        entries = [m for m in manifest if (args.models_dir / m["file"]).exists()
                   and (not args.only or args.only in m["file"])
                   and (not m.get("validation_only") or pass_id == 1)]
        rng.shuffle(entries)
        done = set()
        if run_csv.exists():
            with open(run_csv) as f:
                done = {row["run_id"] for row in csv.DictReader(f)}
        print(f"=== pass {pass_id}: {len(entries)} model files, {len(shapes)} shapes", flush=True)
        for entry in entries:
            run_id = f"p{pass_id}-{entry['file']}" + (f"-bg{args.background_load}" if args.background_load else "")
            if run_id in done:  # finished in an earlier invocation
                skipped += 1
                continue
            log_path = log_dir / f"{run_id}.log"
            t_run = time.time()
            proc, load_s = start_server(args.models_dir / entry["file"], log_path)
            try:
                meter = CpuMeter(proc.pid)
                info = model_descriptors(args.models_dir / entry["file"])
                run_batch(32, 8, 1, rng)  # warm-up, discarded
                meter.wait_for_history()
                patience = GATE_TIMEOUT_S
                order = shapes[:]
                rng.shuffle(order)
                retry_rng = random.Random(f"{run_id}-retry")  # prompts of repeated attempts; leaves the main sequence alone
                run_rows: list[dict] = []
                for batch_no, shape in enumerate(order):
                    for attempt in range(1, MAX_RETRIES + 2):
                        if args.background_load:
                            busy, timed_out = meter.other_pct()[0], False
                        else:
                            busy, timed_out = wait_for_quiet_machine(meter, patience)
                        # After one long wait, do not stall the whole sweep: keep going, but flag the rows.
                        patience = GATE_BUSY_STREAK_S if timed_out else GATE_TIMEOUT_S
                        load1 = os.getloadavg()[0]
                        ts = time.time()
                        t_batch = meter.snapshot()[0]
                        server_cpu_before = meter.server_cpu_s()
                        results = run_batch(shape["prompt_tokens"], shape["output_tokens"], shape["concurrency"],
                                            rng if attempt == 1 else retry_rng, args.slot_layout)
                        other_perf, other_all = meter.other_pct(since=t_batch)
                        server_cpu_ms = round((meter.server_cpu_s() - server_cpu_before) * 1000, 1)
                        # Disturbed while it ran?  Then this measurement is discarded and taken again.
                        if args.background_load or timed_out or other_perf <= BUSY_THRESHOLD:
                            break
                    slot_ids = [r["slot_id"] for r in results]
                    slot_runs = consecutive_runs(slot_ids) if None not in slot_ids else None
                    rows = []
                    for i, r in enumerate(results):
                        rows.append({
                            "run_id": run_id, "pass_id": pass_id, "batch_id": f"{run_id}-b{batch_no}",
                            "request_idx": i, "timestamp": round(ts, 3),
                            "model_file": entry["file"], "base_model": entry["base_model"],
                            "family": entry["family"], "quant": entry["quant"], **info,
                            "backend": "metal", "server_slots": SLOTS, "ctx_per_slot": CTX_PER_SLOT,
                            "shape_id": shape["shape_id"], "shape_set": shape["shape_set"], "prompt_tokens": shape["prompt_tokens"],
                            "output_tokens": shape["output_tokens"], "concurrency": shape["concurrency"],
                            "slot_layout": args.slot_layout, "slot_runs": slot_runs,
                            **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()},
                            "other_pcore_pct_before": busy, "other_pcore_pct_during": other_perf,
                            "other_cpu_pct_during": other_all,
                            "server_cpu_ms": server_cpu_ms, "loadavg_1m": round(load1, 2),
                            "gate_timed_out": int(timed_out), "attempts": attempt,
                            "background_load": args.background_load,
                        })
                    run_rows.extend(rows)
                # Written only now: an interrupted run leaves nothing behind and is simply redone.
                append_rows(req_csv, REQUEST_FIELDS, run_rows)
                append_rows(run_csv, RUN_FIELDS, [{
                    "run_id": run_id, "pass_id": pass_id, "timestamp": round(t_run, 3),
                    "model_file": entry["file"], "load_time_s": round(load_s, 2),
                    "footprint_mb_after": footprint_mb(proc.pid),
                    "rss_mb_after": round(psutil.Process(proc.pid).memory_info().rss / 2**20, 1),
                    "n_batches": len(order), "duration_s": round(time.time() - t_run, 1),
                    "server_cpu_s": round(sum(psutil.Process(proc.pid).cpu_times()[:2]), 1),
                    "server_args": " ".join(EXTRA_SERVER_ARGS),
                }])
                loads = sorted(r["other_pcore_pct_during"] for r in run_rows if r["request_idx"] == 0)
                print(f"{time.strftime('%H:%M:%S')} {run_id}: {len(order)} batches in {time.time() - t_run:.0f}s, "
                      f"other load median {loads[len(loads) // 2]:.1f}% max {loads[-1]:.1f}%, "
                      f"{sum(r['gate_timed_out'] for r in run_rows if r['request_idx'] == 0)} gate timeouts, "
                      f"{sum(r['attempts'] > 1 for r in run_rows if r['request_idx'] == 0)} batches measured again, "
                      f"{sum(r['slot_runs'] != 1 for r in run_rows if r['request_idx'] == 0)} batches not in one slot run",
                      flush=True)
                measured += 1
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
    return measured, skipped


if __name__ == "__main__":
    sys.exit(main())
