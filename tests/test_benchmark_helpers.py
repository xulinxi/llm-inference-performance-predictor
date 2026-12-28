"""The slot helpers of the benchmark harness (pure functions, no server needed)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "benchmark"))
collect = pytest.importorskip("collect")  # the harness needs psutil, a development dependency


@pytest.mark.parametrize("concurrency", [1, 2, 3, 4, 6, 8])
def test_adjacent_layout_puts_request_i_into_slot_i(concurrency):
    slots = collect.slot_plan(concurrency, "adjacent")
    assert slots == list(range(concurrency))
    assert collect.consecutive_runs(slots) == 1          # one forward pass per generated token


def test_spread_layout_is_the_worst_case_while_it_fits():
    assert collect.slot_plan(4, "spread") == [0, 2, 4, 6]
    assert collect.consecutive_runs(collect.slot_plan(4, "spread")) == 4
    assert collect.slot_plan(6, "spread") == list(range(6))  # more than half of the slots: cannot be spread


def test_lru_layout_leaves_the_choice_to_the_server():
    assert collect.slot_plan(3, "lru") == [None, None, None]


@pytest.mark.parametrize(("slot_ids", "runs"), [([0], 1), ([0, 1, 2, 3], 1), ([6, 7, 0, 1], 2), ([0, 2, 5], 3), ([3, 1, 2], 1)])
def test_consecutive_runs_counts_groups_of_adjacent_slots(slot_ids, runs):
    assert collect.consecutive_runs(slot_ids) == runs
