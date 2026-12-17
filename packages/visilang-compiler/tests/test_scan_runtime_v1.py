"""Slice 4 strict-TDD contract for private exclusive Scan-v1 execution."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
import struct

import pytest

from relativity_kernel_dsl.scan_runtime import (
    ScanBuffer,
    ScanV1Execution,
    ScanV1Plan,
    execute_scan_v1,
)
from relativity_kernel_dsl.scan_v1 import compile_scan_v1, seal_scan_v1_artifact


SOURCE = """\
field hist: u32[]
field prefix: u32[]

kernel radix_bucket_offsets_scan_v1(count: u32):
    scan exclusive input=hist output=prefix count=count operator=add type=u32 identity=0u scope=dispatch order=forward initialization=identity
"""


class CPUBuffer:
    def __init__(self, words: list[int], suffix: bytes = b"") -> None:
        self.data = bytearray(struct.pack(f"<{len(words)}I", *words) + suffix)


class CompletionRecordingAdapter:
    """Completion-based adapter whose dispatch is an independent CPU Scan oracle."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[CPUBuffer, ...], bytes, tuple[int, int, int]]] = []

    def dispatch(self, storage_buffers, uniform_bytes: bytes, groups) -> None:
        ordered = tuple(storage_buffers)
        packed_count = bytes(uniform_bytes)
        group_tuple = tuple(groups)
        self.calls.append((ordered, packed_count, group_tuple))
        count = struct.unpack("<I", packed_count)[0]
        source, destination = ordered
        accumulator = 0
        for index in range(count):
            value = struct.unpack_from("<I", source.data, index * 4)[0]
            struct.pack_into("<I", destination.data, index * 4, accumulator)
            accumulator = (accumulator + value) & 0xFFFFFFFF
        # Returning means the writes above are complete; there is no barrier method.


@pytest.fixture(scope="session")
def artifact(tmp_path_factory):
    return compile_scan_v1(
        SOURCE,
        source_id="scan/runtime-canonical.rfrk",
        workdir=tmp_path_factory.mktemp("scan-runtime") / "compile",
    )


def _oracle(values: list[int]) -> list[int]:
    result = []
    accumulator = 0
    for value in values:
        result.append(accumulator)
        accumulator = (accumulator + value) & 0xFFFFFFFF
    return result


def _words(buffer: CPUBuffer, count: int) -> list[int]:
    return list(struct.unpack_from(f"<{count}I", buffer.data)) if count else []


def _execute(artifact, values: list[int], *, output_words=None, suffix=b"suffix"):
    output_words = list(output_words if output_words is not None else [0xA5A5A5A5] * len(values))
    input_handle = CPUBuffer(values, suffix)
    output_handle = CPUBuffer(output_words, suffix)
    input_buffer = ScanBuffer(input_handle, len(input_handle.data), "hist-allocation")
    output_buffer = ScanBuffer(output_handle, len(output_handle.data), "prefix-allocation")
    adapter = CompletionRecordingAdapter()
    execution = execute_scan_v1(
        artifact,
        len(values),
        input_buffer,
        output_buffer,
        adapter,
        integrity=seal_scan_v1_artifact(artifact),
    )
    return execution, adapter, input_handle, output_handle


def test_scan_buffer_plan_and_execution_are_exact_frozen_slotted_records(artifact) -> None:
    handle = CPUBuffer([1])
    record = ScanBuffer(handle, 4, "allocation-1")
    assert tuple(record.__dataclass_fields__) == ("handle", "byte_length", "allocation_id")
    assert not hasattr(record, "__dict__")
    with pytest.raises(FrozenInstanceError):
        record.byte_length = 8

    execution, _, _, _ = _execute(artifact, [3, 1, 0, 2])
    assert type(execution) is ScanV1Execution
    assert type(execution.plan) is ScanV1Plan
    assert not hasattr(execution, "__dict__") and not hasattr(execution.plan, "__dict__")
    with pytest.raises(FrozenInstanceError):
        execution.dispatched = False
    with pytest.raises(FrozenInstanceError):
        execution.plan.count = 99


def test_exclusive_scan_dispatches_once_with_exact_slots_ubo_and_telemetry(artifact) -> None:
    execution, adapter, source, destination = _execute(artifact, [3, 1, 0, 2])
    assert _words(destination, 4) == [0, 3, 4, 4]
    assert execution == ScanV1Execution(
        plan=ScanV1Plan(
            storage_slots=(("hist", 1), ("prefix", 2)),
            uniform_slot=0,
            uniform_bytes=struct.pack("<I", 4),
            count=4,
            required_bytes=16,
            scratch_bytes=0,
            mode="exclusive",
            implementation="serial-single-invocation",
            groups=(1, 1, 1),
        ),
        dispatched=True,
    )
    assert adapter.calls == [((source, destination), struct.pack("<I", 4), (1, 1, 1))]
    assert not hasattr(adapter, "barrier")


def test_zero_count_has_no_adapter_call_or_buffer_mutation(artifact) -> None:
    input_handle = CPUBuffer([7, 8], b"input-tail")
    output_handle = CPUBuffer([9, 10], b"output-tail")
    input_before, output_before = bytes(input_handle.data), bytes(output_handle.data)
    adapter = CompletionRecordingAdapter()
    execution = execute_scan_v1(
        artifact,
        0,
        ScanBuffer(input_handle, len(input_handle.data), "input-zero"),
        ScanBuffer(output_handle, len(output_handle.data), "output-zero"),
        adapter,
        integrity=seal_scan_v1_artifact(artifact),
    )
    assert execution.plan.groups == (0, 1, 1)
    assert execution.plan.uniform_bytes == struct.pack("<I", 0)
    assert execution.plan.required_bytes == 0
    assert execution.dispatched is False
    assert adapter.calls == []
    assert bytes(input_handle.data) == input_before
    assert bytes(output_handle.data) == output_before


@pytest.mark.parametrize("count", (1, 63, 64, 65, 255, 256, 257))
def test_independent_adapter_oracle_wrap_and_boundary_lengths_preserve_suffix(artifact, count) -> None:
    values = [((index * 0x9E3779B1) + 0xFFFFFFFF) & 0xFFFFFFFF for index in range(count)]
    source_suffix = b"input-suffix-unchanged"
    output_suffix = b"output-suffix-unchanged"
    source = CPUBuffer(values, source_suffix)
    destination = CPUBuffer([0xDEADBEEF] * count, output_suffix)
    source_before = bytes(source.data)
    adapter = CompletionRecordingAdapter()
    execution = execute_scan_v1(
        artifact,
        count,
        ScanBuffer(source, len(source.data), f"source-{count}"),
        ScanBuffer(destination, len(destination.data), f"destination-{count}"),
        adapter,
        integrity=seal_scan_v1_artifact(artifact),
    )
    assert _words(destination, count) == _oracle(values)
    assert bytes(source.data) == source_before
    assert bytes(destination.data[count * 4:]) == output_suffix
    assert execution.plan.required_bytes == count * 4
    assert execution.plan.groups == (1, 1, 1) and execution.dispatched is True
    assert len(adapter.calls) == 1


def test_u32_exclusive_recurrence_wraps_and_writes_only_count_prefix(artifact) -> None:
    source = CPUBuffer([0xFFFFFFFF, 2, 99], b"source-tail")
    destination = CPUBuffer([11, 22, 0xCAFEBABE], b"destination-tail")
    source_before = bytes(source.data)
    destination_suffix_before = bytes(destination.data[8:])
    adapter = CompletionRecordingAdapter()
    execution = execute_scan_v1(
        artifact,
        2,
        ScanBuffer(source, len(source.data), "wrap-source"),
        ScanBuffer(destination, len(destination.data), "wrap-destination"),
        adapter,
        integrity=seal_scan_v1_artifact(artifact),
    )
    assert _words(destination, 2) == [0, 0xFFFFFFFF]
    assert bytes(source.data) == source_before
    assert bytes(destination.data[8:]) == destination_suffix_before
    assert execution.plan.count == 2 and execution.dispatched is True
