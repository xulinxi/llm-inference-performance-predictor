"""Generate the request shapes used by the benchmark (deterministic).

A shape is (prompt tokens, output tokens, concurrency).  Prompt and output
lengths are drawn log-uniformly with Latin-hypercube stratification, so short
and long requests are both well covered; concurrency levels are balanced.

There is one set of 36 shapes per benchmark pass, so every pass explores new
points of the request space:

    pass 1 -> "core"     concurrency in {1, 2, 4, 8}
    pass 2 -> "extra"    concurrency in {1, 2, 4, 8}
    pass 3 -> "extra2"   concurrency in {1, 2, 3, 4, 6, 8}
    pass 4 -> "extra3"   concurrency in {1, 2, 3, 4, 6, 8}   (optional top-up)

Eight "anchor" shapes from the core set are replayed in every later pass.
They are the repeated measurements that tell us how noisy the benchmark is.
"""
import csv
import math
import random
from pathlib import Path

PROMPT_RANGE = (16, 3072)
OUTPUT_RANGE = (8, 384)
N_PER_SET = 36
SETS = {  # name -> concurrency levels
    "core": (1, 2, 4, 8),
    "extra": (1, 2, 4, 8),
    "extra2": (1, 2, 3, 4, 6, 8),
    "extra3": (1, 2, 3, 4, 6, 8),
}
N_ANCHORS_PER_LEVEL = 2  # anchors are picked from the core set, two per concurrency level


def latin_log_uniform(lo: int, hi: int, n: int, rng: random.Random) -> list[int]:
    edges = [math.log(lo) + (math.log(hi) - math.log(lo)) * i / n for i in range(n + 1)]
    values = [round(math.exp(rng.uniform(edges[i], edges[i + 1]))) for i in range(n)]
    rng.shuffle(values)
    return values


def main() -> None:
    rows = []
    for set_idx, (set_name, levels) in enumerate(SETS.items()):
        rng = random.Random(42 + set_idx)
        prompts = latin_log_uniform(*PROMPT_RANGE, N_PER_SET, rng)
        outputs = latin_log_uniform(*OUTPUT_RANGE, N_PER_SET, rng)
        conc = list(levels) * (N_PER_SET // len(levels))
        rng.shuffle(conc)
        for i in range(N_PER_SET):
            rows.append({"shape_id": set_idx * N_PER_SET + i, "shape_set": set_name, "is_anchor": 0,
                         "prompt_tokens": prompts[i], "output_tokens": outputs[i], "concurrency": conc[i]})

    # Anchors: for each concurrency level of the core set, the shortest-running and the
    # longest-running shape (by total tokens), so the repeats cover fast and slow requests.
    core = [r for r in rows if r["shape_set"] == "core"]
    for level in SETS["core"]:
        at_level = sorted((r for r in core if r["concurrency"] == level),
                          key=lambda r: r["prompt_tokens"] + 8 * r["output_tokens"])
        picks = [at_level[len(at_level) // 4], at_level[-2]][:N_ANCHORS_PER_LEVEL]
        for r in picks:
            r["is_anchor"] = 1

    out = Path(__file__).resolve().parent / "request_shapes.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} shapes ({sum(r['is_anchor'] for r in rows)} anchors) to {out}")


if __name__ == "__main__":
    main()
