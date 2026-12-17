"""Slice 6 strict-TDD contract for inclusive Scan-v1 without exclusive drift."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess

import pytest

from relativity_kernel_dsl._ir_codegen_glsl import compile_scan_ir_kernel_direct
from relativity_kernel_dsl._ir_dump import dump_module
from relativity_kernel_dsl._ir_model import ScanMode
from relativity_kernel_dsl._ir_validation import validate_module
from relativity_kernel_dsl.scan_frontend import parse_scan_v1
from relativity_kernel_dsl.scan_lowering import lower_scan_module
from relativity_kernel_dsl.scan_runtime import ScanBuffer, execute_scan_v1
from relativity_kernel_dsl.scan_v1 import (
    compile_scan_v1,
    seal_scan_v1_artifact,
    validate_scan_v1_artifact,
)


EXCLUSIVE_SOURCE = """\
field hist: u32[]
field prefix: u32[]

kernel radix_bucket_offsets_scan_v1(count: u32):
    scan exclusive input=hist output=prefix count=count operator=add type=u32 identity=0u scope=dispatch order=forward initialization=identity
"""
INCLUSIVE_SOURCE = EXCLUSIVE_SOURCE.replace("scan exclusive", "scan inclusive")
EXCLUSIVE_TYPED_IR_SHA256 = "00174c1c8d16fe65d882e68a2adb4592410d9474ef5fb0a34fbd2be6c2d7ac8d"
EXCLUSIVE_GLSL_SHA256 = "9b4ab057aa379a93e116f57498649d28be265094011b1561a7f23d9dfa86597e"
EXCLUSIVE_METADATA_SHA256 = "765ed94a8bb7680bd5a5d7d8213ab6c0d2935cef74f2dfec7317ec95d21f3aa9"


class CPUBuffer:
    def __init__(self, words: list[int], suffix: bytes = b"") -> None:
        self.data = bytearray(struct.pack(f"<{len(words)}I", *words) + suffix)


class InclusiveCompletionAdapter:
    """Independent completed CPU inclusive recurrence; dispatch ABI is unchanged."""

    def __init__(self) -> None:
        self.calls = []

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
            accumulator = (accumulator + value) & 0xFFFFFFFF
            struct.pack_into("<I", destination.data, index * 4, accumulator)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _words(buffer: CPUBuffer, count: int) -> list[int]:
    return list(struct.unpack_from(f"<{count}I", buffer.data)) if count else []


def _execute(artifact, values: list[int], *, count: int | None = None):
    active_count = len(values) if count is None else count
    source = CPUBuffer(values, b"input-suffix")
    destination = CPUBuffer([0xA5A5A5A5] * len(values), b"output-suffix")
    source_before = bytes(source.data)
    output_suffix_before = bytes(destination.data[active_count * 4:])
    adapter = InclusiveCompletionAdapter()
    execution = execute_scan_v1(
        artifact,
        active_count,
        ScanBuffer(source, len(source.data), "inclusive-input"),
        ScanBuffer(destination, len(destination.data), "inclusive-output"),
        adapter,
        integrity=seal_scan_v1_artifact(artifact),
    )
    return execution, adapter, source, destination, source_before, output_suffix_before


def test_inclusive_source_to_ir_direct_artifact_and_runtime(tmp_path: Path) -> None:
    syntax = parse_scan_v1(INCLUSIVE_SOURCE, source_id="scan/inclusive-canonical.rfrk")
    module = lower_scan_module(syntax)
    assert syntax.entries[0].statement.mode == "inclusive"
    assert module.entries[0].body[0].mode is ScanMode.INCLUSIVE
    assert validate_module(module) == ()
    raw_mode_region = replace(module.entries[0].body[0], mode="inclusive")
    raw_mode_entry = replace(module.entries[0], body=(raw_mode_region,))
    assert validate_module(replace(module, entries=(raw_mode_entry,)))

    shader = compile_scan_ir_kernel_direct(module, module.entries[0])
    glsl = shader.glsl_source
    assert glsl.count("void main()") == 1
    assert glsl.count("gl_GlobalInvocationID.x") == 1
    assert "if (gl_GlobalInvocationID.x != 0u) return;" in glsl
    assert glsl.count("for (uint i = 0u; i < ubo.count; ++i)") == 1
    assert glsl.count("hist[i]") == 1
    assert glsl.count("prefix[i]") == 1
    assert glsl.index("accumulator = accumulator + value;") < glsl.index("prefix[i] = accumulator;")
    assert all(word not in glsl.lower() for word in ("atomic", "shared", "barrier", "subgroup", "scratch"))

    artifact = compile_scan_v1(
        INCLUSIVE_SOURCE,
        source_id="scan/inclusive-canonical.rfrk",
        workdir=tmp_path / "inclusive",
    )
    metadata = json.loads(artifact.metadata_json)
    assert metadata["mode"] == "inclusive"
    integrity = seal_scan_v1_artifact(artifact)
    assert validate_scan_v1_artifact(artifact, integrity) is None
    assert integrity.source_sha256 == _sha256(INCLUSIVE_SOURCE)
    assert integrity.typed_ir_sha256 == _sha256(artifact.typed_ir_dump)
    assert integrity.metadata_sha256 == _sha256(artifact.metadata_json)
    assert integrity.glsl_sha256 == _sha256(artifact.glsl_source)

    execution, adapter, source, destination, source_before, suffix_before = _execute(
        artifact, [3, 1, 0, 2]
    )
    assert _words(destination, 4) == [3, 4, 4, 6]
    assert execution.plan.mode == "inclusive"
    assert execution.plan.groups == (1, 1, 1) and execution.dispatched is True
    assert len(adapter.calls) == 1
    assert bytes(source.data) == source_before
    assert bytes(destination.data[16:]) == suffix_before

    spirv_dis = shutil.which("spirv-dis")
    assert spirv_dis is not None
    disassembly = subprocess.run(
        [spirv_dis, str(tmp_path / "inclusive" / "radix_bucket_offsets_scan_v1.spv")],
        check=True, capture_output=True, text=True,
    ).stdout
    assert "OpIAdd" in disassembly
    assert not re.search(r"OpAtomic|OpControlBarrier|OpMemoryBarrier", disassembly)
    assert not re.search(r"OpVariable\s+%\w+\s+Workgroup", disassembly)


@pytest.fixture(scope="module")
def inclusive_artifact(tmp_path_factory):
    return compile_scan_v1(
        INCLUSIVE_SOURCE,
        source_id="scan/inclusive-runtime.rfrk",
        workdir=tmp_path_factory.mktemp("scan-inclusive") / "compile",
    )


@pytest.mark.parametrize("count", (0, 1, 63, 64, 65, 255, 256, 257))
def test_inclusive_runtime_zero_one_and_boundaries_preserve_input_and_suffix(
    inclusive_artifact, count: int,
) -> None:
    values = [((index * 0x9E3779B1) + 0xFFFFFFFF) & 0xFFFFFFFF for index in range(count)]
    execution, adapter, source, destination, source_before, suffix_before = _execute(
        inclusive_artifact, values
    )
    accumulator = 0
    expected = []
    for value in values:
        accumulator = (accumulator + value) & 0xFFFFFFFF
        expected.append(accumulator)
    assert _words(destination, count) == expected
    assert bytes(source.data) == source_before
    assert bytes(destination.data[count * 4:]) == suffix_before
    assert execution.plan.mode == "inclusive"
    assert execution.plan.groups == ((1 if count else 0), 1, 1)
    assert len(adapter.calls) == (1 if count else 0)


def test_inclusive_wrap_and_count_prefix_only(inclusive_artifact) -> None:
    execution, _, source, destination, source_before, suffix_before = _execute(
        inclusive_artifact, [0xFFFFFFFF, 2, 99], count=2
    )
    assert _words(destination, 2) == [0xFFFFFFFF, 1]
    assert bytes(source.data) == source_before
    assert bytes(destination.data[8:]) == suffix_before
    assert execution.plan.required_bytes == 8


def test_exclusive_compiler_bytes_and_runtime_plan_semantics_do_not_drift(tmp_path: Path) -> None:
    module = lower_scan_module(parse_scan_v1(
        EXCLUSIVE_SOURCE, source_id="scan/canonical.rfrk"
    ))
    artifact = compile_scan_v1(
        EXCLUSIVE_SOURCE, source_id="scan/canonical.rfrk", workdir=tmp_path / "exclusive"
    )
    assert _sha256(dump_module(module)) == EXCLUSIVE_TYPED_IR_SHA256
    assert _sha256(artifact.glsl_source) == EXCLUSIVE_GLSL_SHA256
    assert _sha256(artifact.metadata_json) == EXCLUSIVE_METADATA_SHA256

    source = CPUBuffer([3, 1, 0, 2])
    destination = CPUBuffer([9, 9, 9, 9])

    class ExclusiveAdapter:
        def dispatch(self, storage_buffers, uniform_bytes, groups) -> None:
            input_handle, output_handle = tuple(storage_buffers)
            count = struct.unpack("<I", bytes(uniform_bytes))[0]
            accumulator = 0
            for index in range(count):
                value = struct.unpack_from("<I", input_handle.data, index * 4)[0]
                struct.pack_into("<I", output_handle.data, index * 4, accumulator)
                accumulator = (accumulator + value) & 0xFFFFFFFF

    execution = execute_scan_v1(
        artifact, 4,
        ScanBuffer(source, 16, "exclusive-input"),
        ScanBuffer(destination, 16, "exclusive-output"),
        ExclusiveAdapter(), integrity=seal_scan_v1_artifact(artifact),
    )
    assert _words(destination, 4) == [0, 3, 4, 4]
    assert execution.plan.mode == "exclusive"
    assert execution.plan.storage_slots == (("hist", 1), ("prefix", 2))
    assert execution.plan.uniform_slot == 0
    assert execution.plan.uniform_bytes == struct.pack("<I", 4)
    assert execution.plan.required_bytes == 16
    assert execution.plan.scratch_bytes == 0
    assert execution.plan.implementation == "serial-single-invocation"
    assert execution.plan.groups == (1, 1, 1)
