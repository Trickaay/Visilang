"""C2.1 strict-TDD contract for the private generic Reduce-v1 runtime."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
import math
from pathlib import Path
import struct

import pytest

from relativity_kernel_dsl.reduce_v1 import compile_reduce_v1
from relativity_kernel_dsl.reduce_runtime import (
    ReduceArtifactIntegrity,
    ReduceRuntimeError,
    ReduceV1Execution,
    execute_reduce_v1,
    seal_reduce_v1_artifact,
)

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests/golden/reduce-v1/canonical/scene_bounds.rfrk"


def _flip(value: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return bits ^ (0xFFFFFFFF if bits >> 31 else 0x80000000)


class Buffer:
    def __init__(self, data: bytes = b""):
        self.data = bytes(data)


class RecordingCPUAdapter:
    """Concrete tiny adapter seam: exact upload, ordered dispatch, exact download."""

    def __init__(self, positions: Buffer, *, fail_upload_at=None, fail_dispatch=False,
                 fail_download=False, short_download=False):
        self.positions = positions
        self.fail_upload_at = fail_upload_at
        self.fail_dispatch = fail_dispatch
        self.fail_download = fail_download
        self.short_download = short_download
        self.events = []
        self.uploads = 0

    def upload(self, buffer, data: bytes):
        self.uploads += 1
        self.events.append(("upload", buffer, bytes(data)))
        if self.fail_upload_at == self.uploads:
            raise OSError("upload boom")
        buffer.data = bytes(data)

    def dispatch(self, storage_buffers, uniform_bytes: bytes, groups):
        ordered = tuple(storage_buffers)
        self.events.append(("dispatch", ordered, bytes(uniform_bytes), tuple(groups)))
        if self.fail_dispatch:
            raise OSError("dispatch boom")
        count = struct.unpack("<i", uniform_bytes)[0]
        assert ordered[0] is self.positions
        rows = struct.iter_unpack("<4f", self.positions.data[:count * 16])
        mins = [math.inf, math.inf, math.inf]
        maxs = [-math.inf, -math.inf, -math.inf]
        for x, y, z, r in rows:
            for lane, value in enumerate((x, y, z)):
                low, high = value - r, value + r
                if not math.isnan(low):
                    mins[lane] = min(mins[lane], low)
                if not math.isnan(high):
                    maxs[lane] = max(maxs[lane], high)
        ordered[1].data = struct.pack("<3I", *(_flip(v) for v in mins))
        ordered[2].data = struct.pack("<3I", *(_flip(v) for v in maxs))

    def download(self, buffer, size: int) -> bytes:
        self.events.append(("download", buffer, size))
        if self.fail_download:
            raise OSError("download boom")
        data = bytes(buffer.data[:size])
        return data[:-1] if self.short_download and data else data


@pytest.fixture(scope="session")
def artifact(tmp_path_factory):
    return compile_reduce_v1(
        SOURCE.read_text(encoding="utf-8"),
        source_id="canonical/scene-bounds.rfrk",
        workdir=tmp_path_factory.mktemp("reduce-runtime") / "compile",
    )


def _run(artifact, rows, **adapter_options):
    positions = Buffer(b"".join(struct.pack("<4f", *row) for row in rows))
    lo, hi = Buffer(b"dirty-low"), Buffer(b"dirty-high")
    adapter = RecordingCPUAdapter(positions, **adapter_options)
    result = execute_reduce_v1(
        artifact, len(rows),
        (("bounds_max", hi), ("positions", positions), ("bounds_min", lo)),
        adapter,
        integrity=seal_reduce_v1_artifact(artifact),
    )
    return result, adapter, positions, lo, hi


def test_scene_bounds_runtime_initializes_orders_dispatches_and_decodes(artifact):
    result, adapter, positions, lo, hi = _run(
        artifact, ((2.0, -4.0, 8.0, 0.5), (-3.0, 7.0, 1.0, 2.0)),
    )
    metadata = json.loads(artifact.metadata_json)
    expected_initial = {
        item["name"]: bytes.fromhex(item["reduction"]["initial_bytes"])
        for item in metadata["bindings"] if item["reduction"] is not None
    }
    assert adapter.events[:2] == [
        ("upload", lo, expected_initial["bounds_min"]),
        ("upload", hi, expected_initial["bounds_max"]),
    ]
    dispatch = adapter.events[2]
    assert dispatch == ("dispatch", (positions, lo, hi), struct.pack("<i", 2), (1, 1, 1))
    assert result == ReduceV1Execution(
        values=(
            result.values[0].__class__("bounds_min", (-5.0, -4.5, -1.0), 2),
            result.values[1].__class__("bounds_max", (2.5, 9.0, 8.5), 3),
        ),
        storage_slots=(("positions", 1), ("bounds_min", 2), ("bounds_max", 3)),
        uniform_slot=0,
        groups=(1, 1, 1),
        dispatched=True,
    )
    assert not hasattr(result, "__dict__") and not hasattr(result.values[0], "__dict__")
    with pytest.raises(FrozenInstanceError):
        result.dispatched = False
    with pytest.raises(TypeError):
        result.storage_slots[0] = ("attack", 99)


def test_count_zero_initializes_and_decodes_natural_identities_without_dispatch(artifact):
    result, adapter, _, _, _ = _run(artifact, ())
    assert [event[0] for event in adapter.events] == ["upload", "upload", "download", "download"]
    assert result.named_values == (("bounds_min", (math.inf,) * 3), ("bounds_max", (-math.inf,) * 3))
    assert result.groups == (0, 1, 1) and result.dispatched is False


def test_repeated_execution_reinitializes_every_result_before_each_dispatch(artifact):
    positions = Buffer(struct.pack("<4f", 1.0, 2.0, 3.0, 0.25))
    lo, hi = Buffer(), Buffer()
    adapter = RecordingCPUAdapter(positions)
    buffers = {"positions": positions, "bounds_min": lo, "bounds_max": hi}
    integrity = seal_reduce_v1_artifact(artifact)
    first = execute_reduce_v1(artifact, 1, buffers, adapter, integrity=integrity)
    lo.data = hi.data = b"corrupt"
    second = execute_reduce_v1(artifact, 1, buffers, adapter, integrity=integrity)
    assert first == second
    assert [event[0] for event in adapter.events] == [
        "upload", "upload", "dispatch", "download", "download",
        "upload", "upload", "dispatch", "download", "download",
    ]


@pytest.mark.parametrize("count", (True, False, -1, 2**31, 2**32, 1.0, "1"))
def test_invalid_i32_counts_fail_before_adapter_use(artifact, count):
    positions, lo, hi = Buffer(), Buffer(), Buffer()
    adapter = RecordingCPUAdapter(positions)
    with pytest.raises((TypeError, ValueError, OverflowError)):
        execute_reduce_v1(
            artifact, count, {"positions": positions, "bounds_min": lo, "bounds_max": hi}, adapter,
            integrity=seal_reduce_v1_artifact(artifact),
        )
    assert adapter.events == []


@pytest.mark.parametrize("buffers", (
    (("positions", Buffer()), ("bounds_min", Buffer())),
    (("positions", Buffer()), ("bounds_min", Buffer()), ("bounds_max", Buffer()), ("extra", Buffer())),
    (("positions", Buffer()), ("positions", Buffer()), ("bounds_min", Buffer()), ("bounds_max", Buffer())),
))
def test_missing_extra_and_duplicate_logical_buffers_fail_closed(artifact, buffers):
    adapter = RecordingCPUAdapter(Buffer())
    with pytest.raises(ReduceRuntimeError):
        execute_reduce_v1(artifact, 0, buffers, adapter, integrity=seal_reduce_v1_artifact(artifact))
    assert adapter.events == []


def test_aliased_result_buffers_fail_closed(artifact):
    positions, result = Buffer(), Buffer()
    adapter = RecordingCPUAdapter(positions)
    with pytest.raises(ReduceRuntimeError, match="alias"):
        execute_reduce_v1(
            artifact, 0, {"positions": positions, "bounds_min": result, "bounds_max": result}, adapter,
            integrity=seal_reduce_v1_artifact(artifact),
        )
    assert adapter.events == []


def test_result_buffer_aliasing_input_fails_before_initialization(artifact):
    shared, hi = Buffer(), Buffer()
    adapter = RecordingCPUAdapter(shared)
    with pytest.raises(ReduceRuntimeError, match="alias"):
        execute_reduce_v1(
            artifact, 0,
            {"positions": shared, "bounds_min": shared, "bounds_max": hi},
            adapter,
            integrity=seal_reduce_v1_artifact(artifact),
        )
    assert adapter.events == []


@pytest.mark.parametrize("attack", ("schema", "duplicate-json", "nonfinite-json", "name", "stage", "local-size",
                                    "uniform", "bindings", "initial-bytes", "decode", "glsl", "mutable-artifact"))
def test_malformed_artifact_metadata_schema_and_cross_fields_fail_before_adapter(artifact, attack):
    candidate = replace(artifact)
    if attack in {"schema", "name", "stage", "local-size", "uniform", "bindings", "initial-bytes", "decode"}:
        document = json.loads(candidate.metadata_json)
        if attack == "schema": document["schema"] = "relativity.reduce-v1.metadata/v2"
        elif attack == "name": document["name"] += "_attack"
        elif attack == "stage": document["stage"] = "fragment"
        elif attack == "local-size": document["local_size"] += 1
        elif attack == "uniform": document["uniform_parameters"][0]["type"] = "u32"
        elif attack == "bindings": document["bindings"].reverse()
        elif attack == "initial-bytes": document["bindings"][1]["reduction"]["initial_bytes"] = "00" * 12
        else: document["bindings"][1]["reduction"]["decode"]["encoding"] = "raw_f32_u32_lanes"
        candidate = replace(candidate, metadata_json=json.dumps(document, separators=(",", ":"), sort_keys=True) + "\n")
    elif attack == "duplicate-json":
        candidate = replace(candidate, metadata_json='{"schema":"a","schema":"b"}\n')
    elif attack == "nonfinite-json":
        candidate = replace(candidate, metadata_json='{"schema":NaN}\n')
    elif attack == "glsl":
        object.__setattr__(candidate, "glsl_source", candidate.glsl_source + "\n")
    else:
        object.__setattr__(candidate, "source", [candidate.source])
    adapter = RecordingCPUAdapter(Buffer())
    with pytest.raises((ReduceRuntimeError, TypeError, ValueError)):
        execute_reduce_v1(candidate, 0, {"positions": Buffer(), "bounds_min": Buffer(), "bounds_max": Buffer()}, adapter,
                          integrity=seal_reduce_v1_artifact(artifact))
    assert adapter.events == []


def test_externally_observed_slots_drive_order_even_when_translation_reorders(artifact):
    msl = artifact.msl_source
    msl = msl.replace("Positions& _61 [[buffer(1)]]", "Positions& _61 [[buffer(3)]]")
    msl = msl.replace("BoundsMinBits& _83 [[buffer(2)]]", "BoundsMinBits& _83 [[buffer(1)]]")
    msl = msl.replace("BoundsMaxBits& _138 [[buffer(3)]]", "BoundsMaxBits& _138 [[buffer(2)]]")
    candidate = replace(artifact, msl_source=msl)
    positions, lo, hi = Buffer(), Buffer(), Buffer()
    adapter = RecordingCPUAdapter(positions)
    adapter.dispatch = lambda storage_buffers, uniform_bytes, groups: adapter.events.append(
        ("dispatch", tuple(storage_buffers), bytes(uniform_bytes), tuple(groups)))
    result = execute_reduce_v1(
        candidate, 1,
        {"positions": positions, "bounds_min": lo, "bounds_max": hi}, adapter,
        integrity=seal_reduce_v1_artifact(candidate),
    )
    assert adapter.events[2][1] == (lo, hi, positions)
    assert result.storage_slots == (("bounds_min", 1), ("bounds_max", 2), ("positions", 3))


@pytest.mark.parametrize("msl", (
    "kernel void x(device int& a [[buffer(1)]], device int& b [[buffer(1)]], device int& c [[buffer(2)]]){}",
    "kernel void x(constant int& u [[buffer(0)]], device int& a [[buffer(2)]], device int& b [[buffer(3)]], device int& c [[buffer(4)]]){}",
    "kernel void x(constant int& u [[buffer(0)]], device int& a [[buffer(1)]], device int& b [[buffer(3)]], device int& c [[buffer(4)]]){}",
    "kernel void x(constant int& u [[buffer(0)]], device int& a [[buffer(1)]], device int& b [[buffer(2)]]){}",
))
def test_missing_duplicate_or_noncontiguous_externally_observed_msl_slots_fail(artifact, msl):
    candidate = replace(artifact, msl_source=msl)
    adapter = RecordingCPUAdapter(Buffer())
    with pytest.raises(ReduceRuntimeError, match="integrity"):
        execute_reduce_v1(candidate, 0, {"positions": Buffer(), "bounds_min": Buffer(), "bounds_max": Buffer()}, adapter,
                          integrity=seal_reduce_v1_artifact(artifact))
    assert adapter.events == []


def test_all_initializations_complete_before_dispatch_and_failure_never_dispatches(artifact):
    with pytest.raises(ReduceRuntimeError, match="upload"):
        _run(artifact, ((0.0, 0.0, 0.0, 1.0),), fail_upload_at=2)
    positions, lo, hi = Buffer(), Buffer(), Buffer()
    adapter = RecordingCPUAdapter(positions, fail_upload_at=2)
    with pytest.raises(ReduceRuntimeError):
        execute_reduce_v1(
            artifact, 1, {"positions": positions, "bounds_min": lo, "bounds_max": hi}, adapter,
            integrity=seal_reduce_v1_artifact(artifact),
        )
    assert [event[0] for event in adapter.events] == ["upload", "upload"]
    assert not any(event[0] == "dispatch" for event in adapter.events)


@pytest.mark.parametrize("failure, message", (("dispatch", "dispatch"), ("download", "download"), ("short", "short")))
def test_dispatch_download_and_short_readback_fail_closed(artifact, failure, message):
    options = {"fail_dispatch": failure == "dispatch", "fail_download": failure == "download",
               "short_download": failure == "short"}
    with pytest.raises(ReduceRuntimeError, match=message):
        _run(artifact, ((0.0, 0.0, 0.0, 1.0),), **options)


def test_decode_float_flip_and_raw_binary32_special_values(artifact):
    from relativity_kernel_dsl.reduce_runtime import _decode_lanes
    flip_decode = artifact.shader.bindings[1].reduction.decode
    raw_decode = replace(flip_decode, encoding="raw_f32_u32_lanes")
    values = (math.inf, -math.inf, 0.0, -0.0)
    flipped = struct.pack("<4I", *(_flip(value) for value in values))
    flip4 = replace(flip_decode, logical_type="vec4", lane_count=4, byte_size=16)
    decoded = _decode_lanes(flipped, flip4)
    assert decoded[:3] == values[:3]
    assert math.copysign(1.0, decoded[3]) == -1.0
    raw = struct.pack("<4I", 0x7F800000, 0xFF800000, 0x80000000, 0x7FA12345)
    raw4 = replace(raw_decode, logical_type="vec4", lane_count=4, byte_size=16)
    decoded_raw = _decode_lanes(raw, raw4)
    assert decoded_raw[:2] == (math.inf, -math.inf)
    assert decoded_raw[2] == 0.0 and math.copysign(1.0, decoded_raw[2]) == -1.0
    assert math.isnan(decoded_raw[3])
    assert struct.unpack("<I", struct.pack("<f", decoded_raw[3]))[0] == 0x7FC00000


def test_u32_count_ubo_and_group_ceiling(artifact):
    shader = replace(artifact.shader, uniform_params=(replace(artifact.shader.uniform_params[0], type="u32"),))
    document = json.loads(artifact.metadata_json)
    document["uniform_parameters"][0]["type"] = "u32"
    candidate = replace(artifact, shader=shader, metadata_json=json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n")
    positions, lo, hi = Buffer(), Buffer(), Buffer()
    adapter = RecordingCPUAdapter(positions)
    adapter.dispatch = lambda storage_buffers, uniform_bytes, groups: adapter.events.append(
        ("dispatch", tuple(storage_buffers), bytes(uniform_bytes), tuple(groups)))
    execute_reduce_v1(
        candidate, 65, {"positions": positions, "bounds_min": lo, "bounds_max": hi}, adapter,
        integrity=seal_reduce_v1_artifact(candidate),
    )
    assert adapter.events[2][2:] == (struct.pack("<I", 65), (2, 1, 1))


@pytest.mark.parametrize("attack", (
    "source", "typed-ir", "metadata", "shader-glsl", "facade-glsl", "spirv", "msl-body", "msl-slots",
))
def test_forged_artifact_fields_are_rejected_against_original_seal_before_adapter(artifact, attack):
    candidate = replace(artifact)
    if attack == "source":
        candidate = replace(candidate, source=candidate.source + "\n// forged")
    elif attack == "typed-ir":
        candidate = replace(candidate, typed_ir_dump=candidate.typed_ir_dump + "\n; forged")
    elif attack == "metadata":
        candidate = replace(candidate, metadata_json=candidate.metadata_json + " ")
    elif attack == "shader-glsl":
        shader = replace(candidate.shader, glsl_source=candidate.shader.glsl_source + "\n// forged")
        candidate = replace(candidate, shader=shader, glsl_source=shader.glsl_source)
    elif attack == "facade-glsl":
        object.__setattr__(candidate, "glsl_source", candidate.glsl_source + "\n// forged")
    elif attack == "spirv":
        candidate = replace(candidate, spirv=candidate.spirv + b"\x00\x00\x00\x00")
    elif attack == "msl-body":
        candidate = replace(candidate, msl_source=candidate.msl_source.replace("kernel void main0", "kernel void forged0", 1))
    else:
        candidate = replace(candidate, msl_source=candidate.msl_source.replace("[[buffer(1)]]", "[[buffer(9)]]", 1))
    adapter = RecordingCPUAdapter(Buffer())
    with pytest.raises(ReduceRuntimeError, match="integrity"):
        execute_reduce_v1(
            candidate, 0, {"positions": Buffer(), "bounds_min": Buffer(), "bounds_max": Buffer()},
            adapter, integrity=seal_reduce_v1_artifact(artifact),
        )
    assert adapter.events == []


def test_integrity_record_is_exact_frozen_slotted_and_unkeyed(artifact):
    integrity = seal_reduce_v1_artifact(artifact)
    assert type(integrity) is ReduceArtifactIntegrity and not hasattr(integrity, "__dict__")
    assert integrity.compiler_route == "reduce-v1-direct"
    assert integrity.provenance_authenticated is False
    assert integrity.portable_artifacts_authenticated is False
    for name in (
        "source_sha256", "typed_ir_sha256", "metadata_sha256", "shader_glsl_sha256",
        "glsl_sha256", "spirv_sha256", "msl_sha256",
    ):
        value = getattr(integrity, name)
        assert len(value) == 64 and value == value.lower() and set(value) <= set("0123456789abcdef")
    with pytest.raises(FrozenInstanceError):
        integrity.source_sha256 = "0" * 64


@pytest.mark.parametrize("attack", (
    "record-type", "hash-type", "hash-length", "hash-uppercase", "hash-mismatch",
    "route-type", "route-mismatch", "provenance-type", "provenance-true",
    "portable-auth-type", "portable-auth-true",
))
def test_integrity_record_type_hash_route_and_false_trust_attacks_fail_before_adapter(artifact, attack):
    integrity = seal_reduce_v1_artifact(artifact)
    if attack == "record-type":
        candidate = object()
    else:
        candidate = replace(integrity)
        field, value = {
            "hash-type": ("source_sha256", b"0" * 64),
            "hash-length": ("source_sha256", "0" * 63),
            "hash-uppercase": ("source_sha256", "A" * 64),
            "hash-mismatch": ("source_sha256", "0" * 64),
            "route-type": ("compiler_route", b"reduce-v1-direct"),
            "route-mismatch": ("compiler_route", "legacy-fold"),
            "provenance-type": ("provenance_authenticated", 0),
            "provenance-true": ("provenance_authenticated", True),
            "portable-auth-type": ("portable_artifacts_authenticated", 0),
            "portable-auth-true": ("portable_artifacts_authenticated", True),
        }[attack]
        object.__setattr__(candidate, field, value)
    adapter = RecordingCPUAdapter(Buffer())
    with pytest.raises((ReduceRuntimeError, TypeError, ValueError), match="integrity"):
        execute_reduce_v1(
            artifact, 0, {"positions": Buffer(), "bounds_min": Buffer(), "bounds_max": Buffer()},
            adapter, integrity=candidate,
        )
    assert adapter.events == []


def test_execute_requires_separately_supplied_keyword_only_integrity(artifact):
    adapter = RecordingCPUAdapter(Buffer())
    buffers = {"positions": Buffer(), "bounds_min": Buffer(), "bounds_max": Buffer()}
    with pytest.raises(TypeError):
        execute_reduce_v1(artifact, 0, buffers, adapter)
    with pytest.raises(TypeError):
        execute_reduce_v1(artifact, 0, buffers, adapter, seal_reduce_v1_artifact(artifact))
    assert adapter.events == []
