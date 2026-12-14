"""Native SDL3/Metal Slice-8 acceptance for private GPUCompactV1Runner.

Under the repository dummy-driver policy every case is explicitly UNVERIFIED.
A skip is acceptance-harness coverage and is never headless/native GREEN.
"""
from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("SDL_VIDEODRIVER") == "dummy",
    reason="UNVERIFIED: GPUCompactV1Runner needs a real SDL3 Metal windowing connection, not dummy",
)


@pytest.fixture
def make_runner():
    from relativity_kernel_dsl.gpu_compact_v1 import GPUCompactV1Runner

    created = []

    def make(capacity: int):
        runner = GPUCompactV1Runner(capacity)
        created.append(runner)
        return runner

    yield make
    for runner in created:
        runner.close()


@pytest.mark.parametrize(
    "capacity,candidates,selectors,expected",
    (
        (1, [], [], ()),
        (4, [11, 12, 13, 14], [0, 0, 0, 0], ()),
        (4, [11, 12, 13, 14], [1, 2, 0xFFFFFFFF, 7], (11, 12, 13, 14)),
        (8, [9, 3, 9, 0xFFFFFFFF, 4, 3, 0, 17], [0, 5, 1, 0, 8, 0xFFFFFFFF, 1, 0], (3, 9, 4, 3, 0)),
        (65, list(range(65)), [1 if i in (0, 63, 64) else 0 for i in range(65)], (0, 63, 64)),
    ),
    ids=("n0", "none", "all", "mixed-duplicates-u32-boundaries", "63-64-boundary"),
)
def test_native_isolated_stable_compact_exact_count_and_output_prefix(
    capacity, candidates, selectors, expected, make_runner,
) -> None:
    """A real dispatch writes count; the runner reads count before exact prefix."""
    runner = make_runner(capacity)
    assert runner.compact(candidates, selectors) == expected


def test_native_repeated_dispatches_replace_count_and_read_exact_prefix(make_runner) -> None:
    runner = make_runner(6)
    assert runner.compact([7, 7, 2, 1, 9, 0], [1, 0, 4, 1, 0, 2]) == (7, 2, 1, 0)
    assert runner.compact([0xFFFFFFFF, 5], [0, 3]) == (5,)
    assert runner.compact([4, 8, 15], [0, 0, 0]) == ()
    assert runner.compact([], []) == ()


def test_native_real_fmm_tree_leaf_compact_and_gather(make_runner) -> None:
    from relativity_lpb import NBodyState
    from relativity_lpb.fmm import build_fmm_tree

    positions = np.asarray(
        [
            [-1.0, -1.0, -1.0], [1.0, 1.0, 1.0],
            [-0.25, -0.25, -0.25], [0.25, 0.25, 0.25],
            [0.27, 0.26, 0.28],
        ],
        dtype=np.float64,
    )
    tree = build_fmm_tree(
        NBodyState(positions, np.zeros_like(positions), np.ones(len(positions))),
        bucket_capacity=1, max_depth=3,
    )[0]
    capacity = 8 ** tree.depth
    occupancy = [0] * capacity
    for leaf in tree.leaves:
        occupancy[leaf.morton] = len(leaf.particles)

    observed = make_runner(capacity).compact(list(range(capacity)), occupancy)
    expected = tuple(leaf.morton for leaf in tree.leaves)
    assert observed == expected
    gathered_occupancy = tuple(occupancy[morton] for morton in observed)
    assert gathered_occupancy == tuple(len(leaf.particles) for leaf in tree.leaves)
    assert sum(gathered_occupancy) == len(tree.positions)
