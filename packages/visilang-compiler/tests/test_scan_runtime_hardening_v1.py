"""Slice 5 strict-TDD attacks for Scan runtime failure closure."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import json
import struct

import pytest

from relativity_kernel_dsl import scan_runtime
from relativity_kernel_dsl.scan_runtime import (
    ScanBuffer,
    ScanV1Execution,
    ScanV1Plan,
    execute_scan_v1,
)
from relativity_kernel_dsl.scan_v1 import (
    ScanV1ArtifactError,
    compile_scan_v1,
    seal_scan_v1_artifact,
)


SOURCE = """\
field hist: u32[]
field prefix: u32[]

kernel radix_bucket_offsets_scan_v1(count: u32):
    scan exclusive input=hist output=prefix count=count operator=add type=u32 identity=0u scope=dispatch order=forward initialization=identity
"""


class ObservationForbidden:
    def __getattribute__(self, name):
        # Test collection may inspect parameter types; runtime field observation
        # remains forbidden.
        if name == "__class__":
            return ObservationForbidden
        raise AssertionError(f"unexpected observation: {name}")


class RecordingAdapter:
    def __init__(self, *, fail: bool = False) -> None:
        self.calls = []
        self.fail = fail

    @property
    def barrier(self):
        raise AssertionError("Scan-v1 must not require a barrier")

    @property
    def upload(self):
        raise AssertionError("Scan-v1 must not prefill")

    @property
    def download(self):
        raise AssertionError("Scan-v1 must not read back")

    def dispatch(self, storage_buffers, uniform_bytes, groups) -> None:
        self.calls.append((tuple(storage_buffers), bytes(uniform_bytes), tuple(groups)))
        if self.fail:
            raise LookupError("adapter exploded")


class EqualAllocationHandle:
    def __init__(self, canonical: str) -> None:
        self.canonical = canonical

    def __eq__(self, other):
        return type(other) is EqualAllocationHandle and self.canonical == other.canonical


class ThrowingEqualityHandle:
    def __eq__(self, other):
        raise RuntimeError("equality exploded")


class MalformedEqualityHandle:
    def __eq__(self, other):
        return 1


@pytest.fixture(scope="session")
def artifact(tmp_path_factory):
    return compile_scan_v1(
        SOURCE,
        source_id="scan/runtime-hardening.rfrk",
        workdir=tmp_path_factory.mktemp("scan-runtime-hardening") / "compile",
    )


def _buffer(handle=None, byte_length=4, allocation_id="allocation") -> ScanBuffer:
    return ScanBuffer(object() if handle is None else handle, byte_length, allocation_id)


def _execute(artifact, *, count=1, input_buffer=None, output_buffer=None, adapter=None):
    return execute_scan_v1(
        artifact,
        count,
        _buffer(allocation_id="input") if input_buffer is None else input_buffer,
        _buffer(allocation_id="output") if output_buffer is None else output_buffer,
        RecordingAdapter() if adapter is None else adapter,
        integrity=seal_scan_v1_artifact(artifact),
    )


def test_same_handle_with_different_ids_is_rejected_before_adapter(artifact) -> None:
    shared = object()
    adapter = RecordingAdapter()
    with pytest.raises(RuntimeError, match="alias"):
        _execute(
            artifact,
            input_buffer=_buffer(shared, allocation_id="declared-input"),
            output_buffer=_buffer(shared, allocation_id="declared-output"),
            adapter=adapter,
        )
    assert adapter.calls == []


@pytest.mark.parametrize(
    "bad_artifact", (object(), ObservationForbidden()), ids=("wrong-type", "throwing")
)
def test_wrong_or_throwing_artifact_rejects_before_buffers_and_adapter(artifact, bad_artifact) -> None:
    with pytest.raises((ScanV1ArtifactError, scan_runtime.ScanRuntimeError)):
        execute_scan_v1(
            bad_artifact, 1, ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            integrity=seal_scan_v1_artifact(artifact),
        )


@pytest.mark.parametrize(
    "bad_integrity", (object(), ObservationForbidden()), ids=("wrong-type", "throwing")
)
def test_wrong_or_throwing_integrity_rejects_before_buffers_and_adapter(artifact, bad_integrity) -> None:
    with pytest.raises((ScanV1ArtifactError, scan_runtime.ScanRuntimeError)):
        execute_scan_v1(
            artifact, 1, ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            integrity=bad_integrity,
        )


def test_substituted_integrity_record_rejects_before_buffers_and_adapter(artifact) -> None:
    forged = replace(seal_scan_v1_artifact(artifact))
    object.__setattr__(forged, "source_sha256", "0" * 64)
    with pytest.raises(ScanV1ArtifactError, match="integrity"):
        execute_scan_v1(
            artifact, 1, ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            integrity=forged,
        )


@pytest.mark.parametrize(
    "attack",
    ("source", "typed-ir", "metadata", "shader-glsl", "facade-glsl", "spirv", "msl"),
)
def test_artifact_substitution_rejects_against_original_integrity_before_buffers(artifact, attack) -> None:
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
        candidate = replace(candidate, spirv=candidate.spirv + b"\0\0\0\0")
    else:
        candidate = replace(candidate, msl_source=candidate.msl_source + "\n// forged")
    with pytest.raises(ScanV1ArtifactError):
        execute_scan_v1(
            candidate, 1, ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            integrity=seal_scan_v1_artifact(artifact),
        )


@pytest.mark.parametrize("attack", ("missing", "duplicate", "noncontiguous", "reordered"))
def test_forged_msl_slot_attacks_reject_against_original_integrity_pre_buffer(artifact, attack) -> None:
    msl = artifact.msl_source
    if attack == "missing":
        msl = msl.replace("[[buffer(2)]]", "[[thread_position_in_grid]]", 1)
    elif attack == "duplicate":
        msl = msl.replace("[[buffer(2)]]", "[[buffer(1)]]", 1)
    elif attack == "noncontiguous":
        msl = msl.replace("[[buffer(2)]]", "[[buffer(3)]]", 1)
    else:
        msl = msl.replace("[[buffer(0)]]", "[[buffer(X)]]", 1)
        msl = msl.replace("[[buffer(1)]]", "[[buffer(0)]]", 1)
        msl = msl.replace("[[buffer(X)]]", "[[buffer(1)]]", 1)
    candidate = replace(artifact, msl_source=msl)
    with pytest.raises(ScanV1ArtifactError):
        execute_scan_v1(
            candidate, 1, ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            integrity=seal_scan_v1_artifact(artifact),
        )


@pytest.mark.parametrize("attack", ("duplicate-json", "wrong-root", "slots-missing", "slots-duplicate", "slots-reordered"))
def test_malformed_metadata_and_slot_mapping_reject_pre_buffer(artifact, attack) -> None:
    if attack == "duplicate-json":
        metadata = '{"schema":"a","schema":"b"}\n'
    elif attack == "wrong-root":
        metadata = "[]\n"
    else:
        document = json.loads(artifact.metadata_json)
        bindings = document["externally_observed_msl_slots"]["bindings"]
        if attack == "slots-missing":
            bindings.pop()
        elif attack == "slots-duplicate":
            bindings[1]["slot"] = bindings[0]["slot"]
        else:
            bindings.reverse()
        metadata = json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n"
    candidate = replace(artifact, metadata_json=metadata)
    with pytest.raises(ScanV1ArtifactError):
        execute_scan_v1(
            candidate, 1, ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            integrity=seal_scan_v1_artifact(artifact),
        )


@pytest.mark.parametrize("count", (True, False, 1.0, "1", -1, 2**32))
def test_exact_u32_count_attacks_reject_before_buffer_or_adapter_observation(artifact, count) -> None:
    with pytest.raises((TypeError, ValueError, OverflowError)):
        execute_scan_v1(
            artifact, count, ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            integrity=seal_scan_v1_artifact(artifact),
        )


def test_scan_buffer_subclasses_and_mutable_laundering_are_rejected() -> None:
    class MutableScanBuffer(ScanBuffer):
        pass

    with pytest.raises(TypeError, match="subclass"):
        MutableScanBuffer(object(), 4, "allocation")

    record = ScanBuffer(object(), 4, "allocation")
    with pytest.raises(FrozenInstanceError):
        record.byte_length = 8
    assert not hasattr(record, "__dict__")
    with pytest.raises((AttributeError, TypeError)):
        record.extra = "laundered"


@pytest.mark.parametrize(
    "bad_record", (object(), (), [], ObservationForbidden()),
    ids=("wrong-type", "tuple", "list", "throwing"),
)
def test_wrong_or_throwing_buffer_record_rejects_before_adapter(artifact, bad_record) -> None:
    adapter = RecordingAdapter()
    with pytest.raises(TypeError, match="exact ScanBuffer"):
        _execute(artifact, input_buffer=bad_record, adapter=adapter)
    assert adapter.calls == []


@pytest.mark.parametrize("byte_length", (True, 4.0, "4", -1, 3))
def test_byte_length_attacks_reject_before_adapter(artifact, byte_length) -> None:
    candidate = _buffer(byte_length=byte_length, allocation_id="input")
    adapter = RecordingAdapter()
    with pytest.raises((TypeError, ValueError), match="byte_length|capacity"):
        _execute(artifact, input_buffer=candidate, adapter=adapter)
    assert adapter.calls == []


def test_checked_u32_count_times_four_capacity_boundary(artifact) -> None:
    adapter = RecordingAdapter()
    count = 0xFFFFFFFF
    with pytest.raises(ValueError, match="capacity"):
        _execute(
            artifact,
            count=count,
            input_buffer=_buffer(byte_length=count * 4 - 1, allocation_id="input"),
            output_buffer=_buffer(byte_length=count * 4, allocation_id="output"),
            adapter=adapter,
        )
    assert adapter.calls == []


@pytest.mark.parametrize("allocation_id", (True, b"input", "", "bad\0id"))
def test_allocation_id_attacks_reject_before_adapter(artifact, allocation_id) -> None:
    adapter = RecordingAdapter()
    with pytest.raises((TypeError, ValueError), match="allocation_id"):
        _execute(
            artifact,
            input_buffer=_buffer(allocation_id=allocation_id),
            adapter=adapter,
        )
    assert adapter.calls == []


def test_same_allocation_id_rejects_before_handle_equality_and_adapter(artifact) -> None:
    adapter = RecordingAdapter()
    with pytest.raises(scan_runtime.ScanRuntimeError, match="allocation ID|alias"):
        _execute(
            artifact,
            input_buffer=_buffer(ObservationForbidden(), allocation_id="same"),
            output_buffer=_buffer(ObservationForbidden(), allocation_id="same"),
            adapter=adapter,
        )
    assert adapter.calls == []


def test_distinct_wrappers_declaring_same_canonical_allocation_reject(artifact) -> None:
    adapter = RecordingAdapter()
    with pytest.raises(scan_runtime.ScanRuntimeError, match="alias"):
        _execute(
            artifact,
            input_buffer=_buffer(EqualAllocationHandle("same"), allocation_id="input"),
            output_buffer=_buffer(EqualAllocationHandle("same"), allocation_id="output"),
            adapter=adapter,
        )
    assert adapter.calls == []


@pytest.mark.parametrize("handle_type", (ThrowingEqualityHandle, MalformedEqualityHandle))
def test_throwing_or_malformed_handle_equality_fails_closed_without_adapter(artifact, handle_type) -> None:
    adapter = RecordingAdapter()
    with pytest.raises(scan_runtime.ScanRuntimeError, match="equality|alias"):
        _execute(
            artifact,
            input_buffer=_buffer(handle_type(), allocation_id="input"),
            output_buffer=_buffer(handle_type(), allocation_id="output"),
            adapter=adapter,
        )
    assert adapter.calls == []


@pytest.mark.parametrize("adapter", (object(), type("Bad", (), {"dispatch": 1})()))
def test_missing_or_noncallable_dispatch_rejects(adapter, artifact) -> None:
    with pytest.raises(scan_runtime.ScanRuntimeError, match="callable dispatch"):
        _execute(artifact, adapter=adapter)


def test_throwing_dispatch_lookup_fails_closed(artifact) -> None:
    class ThrowingDispatch:
        @property
        def dispatch(self):
            raise RuntimeError("lookup exploded")

    with pytest.raises(scan_runtime.ScanRuntimeError, match="dispatch"):
        _execute(artifact, adapter=ThrowingDispatch())


def test_dispatch_exception_is_wrapped_and_no_success_record_is_returned(artifact) -> None:
    adapter = RecordingAdapter(fail=True)
    result = None
    with pytest.raises(scan_runtime.ScanRuntimeError, match=r"^Scan-v1 dispatch failed$") as caught:
        result = _execute(artifact, adapter=adapter)
    assert type(caught.value.__cause__) is LookupError
    assert result is None
    assert len(adapter.calls) == 1


def test_zero_count_validates_artifact_buffers_aliasing_and_adapter_before_zero_calls(artifact) -> None:
    valid_adapter = RecordingAdapter()
    result = _execute(
        artifact,
        count=0,
        input_buffer=_buffer(byte_length=0, allocation_id="input-zero"),
        output_buffer=_buffer(byte_length=0, allocation_id="output-zero"),
        adapter=valid_adapter,
    )
    assert result.dispatched is False and valid_adapter.calls == []

    forged = replace(artifact, source=artifact.source + "\n// zero-count-forgery")
    with pytest.raises(ScanV1ArtifactError):
        execute_scan_v1(
            forged, 0, ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            integrity=seal_scan_v1_artifact(artifact),
        )

    with pytest.raises(ValueError, match="byte_length|capacity"):
        _execute(
            artifact,
            count=0,
            input_buffer=_buffer(byte_length=-1, allocation_id="input-zero"),
            output_buffer=_buffer(byte_length=0, allocation_id="output-zero"),
            adapter=ObservationForbidden(),
        )

    with pytest.raises(scan_runtime.ScanRuntimeError, match="alias"):
        _execute(
            artifact,
            count=0,
            input_buffer=_buffer(byte_length=0, allocation_id="same"),
            output_buffer=_buffer(byte_length=0, allocation_id="same"),
            adapter=ObservationForbidden(),
        )

    with pytest.raises(scan_runtime.ScanRuntimeError, match="callable dispatch"):
        _execute(
            artifact,
            count=0,
            input_buffer=_buffer(byte_length=0, allocation_id="input-zero"),
            output_buffer=_buffer(byte_length=0, allocation_id="output-zero"),
            adapter=object(),
        )


def test_plan_and_execution_records_reject_subclasses_and_malformed_fields() -> None:
    plan = ScanV1Plan((("hist", 1), ("prefix", 2)), 0, struct.pack("<I", 1), 1, 4, 0,
                      "exclusive", "serial-single-invocation", (1, 1, 1))
    execution = ScanV1Execution(plan, True)
    assert type(plan) is ScanV1Plan and type(execution) is ScanV1Execution

    class PlanSubclass(ScanV1Plan):
        pass

    class ExecutionSubclass(ScanV1Execution):
        pass

    with pytest.raises(TypeError, match="subclass"):
        PlanSubclass((("hist", 1), ("prefix", 2)), 0, b"\1\0\0\0", 1, 4, 0,
                     "exclusive", "serial-single-invocation", (1, 1, 1))
    with pytest.raises(TypeError, match="subclass"):
        ExecutionSubclass(plan, True)
    with pytest.raises(TypeError):
        ScanV1Execution(plan, 1)


def test_repeated_and_concurrent_serial_calls_are_deterministic_with_separate_buffers(artifact) -> None:
    def run(index: int):
        input_handle = object()
        output_handle = object()
        adapter = RecordingAdapter()
        result = _execute(
            artifact,
            count=4,
            input_buffer=_buffer(input_handle, 16, f"input-{index}"),
            output_buffer=_buffer(output_handle, 16, f"output-{index}"),
            adapter=adapter,
        )
        return result, adapter.calls

    serial = [run(index) for index in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent = list(pool.map(run, range(4, 12)))
    expected_plan = serial[0][0].plan
    assert all(result.plan == expected_plan and result.dispatched is True for result, _ in serial + concurrent)
    assert all(len(calls) == 1 and calls[0][1:] == (struct.pack("<I", 4), (1, 1, 1))
               for _, calls in serial + concurrent)
    handles = [calls[0][0] for _, calls in serial + concurrent]
    assert len({id(handle) for pair in handles for handle in pair}) == len(handles) * 2
