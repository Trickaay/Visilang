"""Slice 4 strict-TDD contract for private Compact-v1 completion/readback."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import struct

import pytest

from relativity_kernel_dsl.compact_runtime import (
    CompactBuffer,
    CompactV1Execution,
    CompactV1Plan,
    execute_compact_v1,
)
from relativity_kernel_dsl.compact_v1 import compile_compact_v1, seal_compact_v1_artifact


SOURCE = """\
field candidate_cell_ids: u32[]
field occupancy: u32[]
field active_cell_ids: u32[]
field active_count: u32[]

kernel fmm_leaf_active_cells_compact_v1(count: u32):
    compact input=candidate_cell_ids selector=occupancy output=active_cell_ids result_count=active_count count=count type=u32 predicate=nonzero_u32 scope=dispatch order=source
"""


class CPUBuffer:
    def __init__(self, words: list[int], suffix: bytes = b"") -> None:
        self.data = bytearray(struct.pack(f"<{len(words)}I", *words) + suffix)
        self.u32_stores = 0

    def store_u32(self, offset: int, value: int) -> None:
        self.u32_stores += 1
        struct.pack_into("<I", self.data, offset, value)


class CompactCompletionAdapter:
    """Independent stable nonzero Compact oracle with completion and readback."""

    def __init__(self) -> None:
        self.dispatch_calls: list[tuple[tuple[CPUBuffer, ...], bytes, tuple[int, int, int]]] = []
        self.read_calls: list[CPUBuffer] = []
        self.events: list[str] = []

    def dispatch(self, storage_buffers, uniform_bytes: bytes, groups) -> None:
        ordered = tuple(storage_buffers)
        packed_count = bytes(uniform_bytes)
        group_tuple = tuple(groups)
        self.dispatch_calls.append((ordered, packed_count, group_tuple))
        self.events.append("dispatch-start")
        count = struct.unpack("<I", packed_count)[0]
        selector, output, candidates, result_count = ordered
        emitted = 0
        for index in range(count):
            selected = struct.unpack_from("<I", selector.data, index * 4)[0]
            if selected != 0:
                candidate = struct.unpack_from("<I", candidates.data, index * 4)[0]
                struct.pack_into("<I", output.data, emitted * 4, candidate)
                emitted += 1
        result_count.store_u32(0, emitted)
        self.events.append("dispatch-complete")
        # Return is the completion boundary; no barrier method exists.

    def read_u32(self, buffer: CPUBuffer) -> int:
        self.events.append("read-u32")
        self.read_calls.append(buffer)
        return struct.unpack_from("<I", buffer.data, 0)[0]


@pytest.fixture(scope="session")
def artifact(tmp_path_factory):
    return compile_compact_v1(
        SOURCE,
        source_id="compact/runtime-canonical.rfrk",
        workdir=tmp_path_factory.mktemp("compact-runtime") / "compile",
    )


def _words(buffer: CPUBuffer, count: int) -> list[int]:
    return list(struct.unpack_from(f"<{count}I", buffer.data)) if count else []


def _execute(artifact, candidates: list[int], selectors: list[int], *, suffix=b"suffix"):
    assert len(candidates) == len(selectors)
    count = len(candidates)
    candidate_handle = CPUBuffer(candidates, b"candidate-" + suffix)
    selector_handle = CPUBuffer(selectors, b"selector-" + suffix)
    output_handle = CPUBuffer([0xA5A5A5A5] * count, b"output-" + suffix)
    count_handle = CPUBuffer([0xDEADBEEF])
    buffers = (
        CompactBuffer(candidate_handle, len(candidate_handle.data), "candidate-allocation"),
        CompactBuffer(selector_handle, len(selector_handle.data), "selector-allocation"),
        CompactBuffer(output_handle, len(output_handle.data), "output-allocation"),
        CompactBuffer(count_handle, 4, "count-allocation"),
    )
    adapter = CompactCompletionAdapter()
    execution = execute_compact_v1(
        artifact, count, *buffers, adapter, integrity=seal_compact_v1_artifact(artifact),
    )
    return execution, adapter, candidate_handle, selector_handle, output_handle, count_handle


def test_compact_buffer_plan_and_execution_are_exact_frozen_slotted_records(artifact) -> None:
    handle = CPUBuffer([1])
    record = CompactBuffer(handle, 4, "allocation-1")
    assert tuple(record.__dataclass_fields__) == ("handle", "byte_length", "allocation_id")
    assert not hasattr(record, "__dict__")
    with pytest.raises(FrozenInstanceError):
        record.byte_length = 8

    execution, _, _, _, _, _ = _execute(artifact, [9, 8, 7], [0, 2, 1])
    assert type(execution) is CompactV1Execution
    assert type(execution.plan) is CompactV1Plan
    assert not hasattr(execution, "__dict__") and not hasattr(execution.plan, "__dict__")
    with pytest.raises(FrozenInstanceError):
        execution.result_count = 99
    with pytest.raises(FrozenInstanceError):
        execution.plan.count = 99


def test_mixed_compact_uses_observed_slot_order_exact_u32_and_immutable_telemetry(artifact) -> None:
    execution, adapter, candidates, selector, output, count_buffer = _execute(
        artifact, [9, 9, 7, 4], [0, 2, 0xFFFFFFFF, 0]
    )
    assert _words(output, 2) == [9, 7]
    assert execution == CompactV1Execution(
        plan=CompactV1Plan(
            storage_slots=(("occupancy", 1), ("active_cell_ids", 2),
                           ("candidate_cell_ids", 3), ("active_count", 4)),
            uniform_slot=0,
            uniform_bytes=struct.pack("<I", 4),
            count=4,
            required_bytes=16,
            count_bytes=4,
            scratch_bytes=0,
            predicate="nonzero_u32",
            order="source",
            implementation="serial-single-invocation",
            groups=(1, 1, 1),
        ),
        result_count=2,
        dispatched=True,
        readback_count=1,
    )
    assert adapter.dispatch_calls == [
        ((selector, output, candidates, count_buffer), struct.pack("<I", 4), (1, 1, 1))
    ]
    assert adapter.read_calls == [count_buffer]
    assert adapter.events == ["dispatch-start", "dispatch-complete", "read-u32"]
    assert not hasattr(adapter, "barrier")


@pytest.mark.parametrize(("candidates", "selectors", "expected"), (
    ([4, 5, 6], [0, 0, 0], []),
    ([4, 5, 6], [1, 2, 0xFFFFFFFF], [4, 5, 6]),
    ([11, 12, 13, 14, 15], [7, 0, 99, 0, 3], [11, 13, 15]),
    ([8, 8, 3, 8], [1, 2, 0, 4], [8, 8, 8]),
    ([0xFFFFFFFF], [0x80000000], [0xFFFFFFFF]),
))
def test_none_all_mixed_arbitrary_nonzero_duplicates_and_n1_are_stable(
    artifact, candidates, selectors, expected,
) -> None:
    execution, adapter, candidate, selector, output, count_buffer = _execute(
        artifact, candidates, selectors
    )
    assert _words(output, len(expected)) == expected
    assert execution.result_count == len(expected)
    assert count_buffer.u32_stores == 1
    assert len(adapter.dispatch_calls) == len(adapter.read_calls) == 1
    assert execution.plan.groups == (1, 1, 1) and execution.dispatched is True


def test_n0_still_dispatches_writes_zero_count_once_and_reads_once(artifact) -> None:
    execution, adapter, candidates, selector, output, count_buffer = _execute(artifact, [], [])
    assert execution.result_count == 0
    assert execution.plan.uniform_bytes == struct.pack("<I", 0)
    assert execution.plan.required_bytes == 0
    assert execution.plan.groups == (1, 1, 1) and execution.dispatched is True
    assert len(adapter.dispatch_calls) == 1 and len(adapter.read_calls) == 1
    assert count_buffer.u32_stores == 1 and bytes(count_buffer.data) == struct.pack("<I", 0)
    assert adapter.events == ["dispatch-start", "dispatch-complete", "read-u32"]
    assert bytes(candidates.data) == b"candidate-suffix"
    assert bytes(selector.data) == b"selector-suffix"
    assert bytes(output.data) == b"output-suffix"


@pytest.mark.parametrize("count", (1, 63, 64, 65, 255, 256, 257))
def test_boundaries_preserve_both_inputs_and_output_suffix(artifact, count: int) -> None:
    candidates = [((index * 0x9E3779B1) + 17) & 0xFFFFFFFF for index in range(count)]
    selectors = [0 if index % 3 == 1 else (0x80000000 | index) for index in range(count)]
    expected = [candidate for index, candidate in enumerate(candidates) if selectors[index] != 0]
    execution, adapter, candidate, selector, output, count_buffer = _execute(
        artifact, candidates, selectors, suffix=b"boundary-tail"
    )
    candidate_before = struct.pack(f"<{count}I", *candidates) + b"candidate-boundary-tail"
    selector_before = struct.pack(f"<{count}I", *selectors) + b"selector-boundary-tail"
    assert _words(output, len(expected)) == expected
    assert bytes(candidate.data) == candidate_before
    assert bytes(selector.data) == selector_before
    assert bytes(output.data[len(expected) * 4:]) == (
        struct.pack(f"<{count - len(expected)}I", *([0xA5A5A5A5] * (count - len(expected))))
        + b"output-boundary-tail"
    )
    assert execution.result_count == len(expected)
    assert execution.plan.required_bytes == count * 4
    assert count_buffer.u32_stores == 1
    assert len(adapter.dispatch_calls) == len(adapter.read_calls) == 1


def test_count_view_is_exactly_four_bytes_and_count_store_readback_are_unconditional(artifact) -> None:
    for candidates, selectors in (([], []), ([1, 2], [0, 0]), ([1, 2], [1, 1])):
        execution, adapter, _, _, _, count_buffer = _execute(artifact, candidates, selectors)
        assert len(count_buffer.data) == execution.plan.count_bytes == 4
        assert count_buffer.u32_stores == 1
        assert adapter.read_calls == [count_buffer]
        assert adapter.events[-2:] == ["dispatch-complete", "read-u32"]
