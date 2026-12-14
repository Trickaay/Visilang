"""Slice 5 strict-TDD attacks for Compact runtime failure closure."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import struct

import pytest

from relativity_kernel_dsl import compact_runtime
from relativity_kernel_dsl.compact_runtime import (
    CompactBuffer,
    CompactV1Execution,
    CompactV1Plan,
    execute_compact_v1,
)
from relativity_kernel_dsl.compact_v1 import (
    CompactV1ArtifactError,
    compile_compact_v1,
    seal_compact_v1_artifact,
)


SOURCE = """\
field candidate_cell_ids: u32[]
field occupancy: u32[]
field active_cell_ids: u32[]
field active_count: u32[]

kernel fmm_leaf_active_cells_compact_v1(count: u32):
    compact input=candidate_cell_ids selector=occupancy output=active_cell_ids result_count=active_count count=count type=u32 predicate=nonzero_u32 scope=dispatch order=source
"""

NAMES = ("candidate", "selector", "output", "result-count")
PAIRS = tuple((left, right) for left in range(4) for right in range(left + 1, 4))


class ObservationForbidden:
    def __getattribute__(self, name):
        if name == "__class__":
            return ObservationForbidden
        raise AssertionError(f"unexpected observation: {name}")


class CountHandle:
    def __init__(self) -> None:
        self.value = 0xDEADBEEF
        self.stores = 0

    def store(self, value: int) -> None:
        self.value = value
        self.stores += 1


class RecordingAdapter:
    def __init__(self, *, read_value: object = 0, dispatch_error: Exception | None = None,
                 read_error: Exception | None = None) -> None:
        self.dispatch_calls = []
        self.read_calls = []
        self.events = []
        self.read_value = read_value
        self.dispatch_error = dispatch_error
        self.read_error = read_error

    @property
    def barrier(self):
        raise AssertionError("Compact-v1 must not require a barrier")

    @property
    def upload(self):
        raise AssertionError("Compact-v1 must not prefill")

    @property
    def residency(self):
        raise AssertionError("Compact-v1 must not assume residency")

    def dispatch(self, storage_buffers, uniform_bytes, groups) -> None:
        self.dispatch_calls.append((tuple(storage_buffers), bytes(uniform_bytes), tuple(groups)))
        self.events.append("dispatch-start")
        if self.dispatch_error is not None:
            raise self.dispatch_error
        self.events.append("dispatch-complete")

    def read_u32(self, buffer) -> object:
        self.events.append("read-u32")
        self.read_calls.append(buffer)
        if self.read_error is not None:
            raise self.read_error
        return self.read_value


class DirectionalHandle:
    def __init__(self, token: str, equals_token: str | None = None) -> None:
        self.token = token
        self.equals_token = equals_token

    def __eq__(self, other):
        return type(other) is DirectionalHandle and self.equals_token == other.token


class ThrowingEqualityHandle:
    def __eq__(self, other):
        raise RuntimeError("equality exploded")


class NonBoolEqualityHandle:
    def __eq__(self, other):
        return 1


@pytest.fixture(scope="session")
def artifact(tmp_path_factory):
    return compile_compact_v1(
        SOURCE,
        source_id="compact/runtime-hardening.rfrk",
        workdir=tmp_path_factory.mktemp("compact-runtime-hardening") / "compile",
    )


def _buffer(handle=None, byte_length=4, allocation_id="allocation") -> CompactBuffer:
    return CompactBuffer(object() if handle is None else handle, byte_length, allocation_id)


def _buffers(*, count=1, handles=None, lengths=None, ids=None):
    handles = [object() for _ in range(4)] if handles is None else list(handles)
    lengths = [count * 4, count * 4, count * 4, 4] if lengths is None else list(lengths)
    ids = list(NAMES) if ids is None else list(ids)
    return tuple(_buffer(handles[index], lengths[index], ids[index]) for index in range(4))


def _execute(artifact, *, count=1, buffers=None, adapter=None, integrity=None):
    return execute_compact_v1(
        artifact,
        count,
        *(_buffers(count=count) if buffers is None else buffers),
        RecordingAdapter(read_value=0) if adapter is None else adapter,
        integrity=seal_compact_v1_artifact(artifact) if integrity is None else integrity,
    )


def test_same_handle_with_different_ids_is_rejected_before_adapter(artifact) -> None:
    shared = object()
    handles = [shared, shared, object(), object()]
    adapter = RecordingAdapter()
    with pytest.raises(compact_runtime.CompactRuntimeError, match="alias"):
        _execute(artifact, buffers=_buffers(handles=handles), adapter=adapter)
    assert adapter.dispatch_calls == [] and adapter.read_calls == []


@pytest.mark.parametrize("read_value", (True, 1.0, "1", -1, 2**32, 2))
def test_malformed_readback_is_rejected_after_completion_without_success_record(
    artifact, read_value,
) -> None:
    adapter = RecordingAdapter(read_value=read_value)
    result = None
    with pytest.raises(compact_runtime.CompactRuntimeError, match="read_u32|result count"):
        result = _execute(artifact, count=1, adapter=adapter)
    assert result is None
    assert adapter.events == ["dispatch-start", "dispatch-complete", "read-u32"]


@pytest.mark.parametrize("bad_artifact", (object(), ObservationForbidden()), ids=("wrong-type", "throwing"))
def test_artifact_rejects_before_count_buffers_or_adapter(artifact, bad_artifact) -> None:
    with pytest.raises((CompactV1ArtifactError, compact_runtime.CompactRuntimeError)):
        execute_compact_v1(
            bad_artifact, ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            integrity=seal_compact_v1_artifact(artifact),
        )


@pytest.mark.parametrize("bad_integrity", (object(), ObservationForbidden()), ids=("wrong-type", "throwing"))
def test_integrity_rejects_before_count_buffers_or_adapter(artifact, bad_integrity) -> None:
    with pytest.raises((CompactV1ArtifactError, compact_runtime.CompactRuntimeError)):
        execute_compact_v1(
            artifact, ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            integrity=bad_integrity,
        )


def test_substituted_integrity_rejects_before_count_buffers_or_adapter(artifact) -> None:
    forged = replace(seal_compact_v1_artifact(artifact))
    object.__setattr__(forged, "source_sha256", "0" * 64)
    with pytest.raises(CompactV1ArtifactError, match="integrity"):
        execute_compact_v1(
            artifact, ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            ObservationForbidden(), ObservationForbidden(), ObservationForbidden(), integrity=forged,
        )


@pytest.mark.parametrize("count", (True, False, 1.0, "1", -1, 2**32))
def test_exact_u32_count_rejects_before_buffer_or_adapter_observation(artifact, count) -> None:
    with pytest.raises((TypeError, ValueError, OverflowError)):
        execute_compact_v1(
            artifact, count, ObservationForbidden(), ObservationForbidden(), ObservationForbidden(),
            ObservationForbidden(), ObservationForbidden(), integrity=seal_compact_v1_artifact(artifact),
        )


def test_compact_buffer_subclasses_and_mutable_laundering_are_rejected() -> None:
    class MutableCompactBuffer(CompactBuffer):
        pass

    with pytest.raises(TypeError, match="subclass"):
        MutableCompactBuffer(object(), 4, "allocation")
    record = CompactBuffer(object(), 4, "allocation")
    with pytest.raises(FrozenInstanceError):
        record.byte_length = 8
    assert not hasattr(record, "__dict__")
    with pytest.raises((AttributeError, TypeError)):
        record.extra = "laundered"


@pytest.mark.parametrize("position", range(4), ids=NAMES)
@pytest.mark.parametrize("bad_record", (object(), (), [], ObservationForbidden()),
                         ids=("wrong-type", "tuple", "list", "throwing"))
def test_exact_buffer_records_reject_before_field_or_adapter_observation(
    artifact, position, bad_record,
) -> None:
    buffers = list(_buffers())
    buffers[position] = bad_record
    with pytest.raises(TypeError, match="exact CompactBuffer"):
        _execute(artifact, buffers=tuple(buffers), adapter=ObservationForbidden())


@pytest.mark.parametrize("position", range(3), ids=NAMES[:3])
@pytest.mark.parametrize("byte_length", (True, 4.0, "4", -1, 3))
def test_data_buffer_byte_length_attacks_reject_before_adapter(
    artifact, position, byte_length,
) -> None:
    lengths = [4, 4, 4, 4]
    lengths[position] = byte_length
    adapter = RecordingAdapter()
    with pytest.raises((TypeError, ValueError), match="byte_length|capacity"):
        _execute(artifact, buffers=_buffers(lengths=lengths), adapter=adapter)
    assert adapter.dispatch_calls == [] and adapter.read_calls == []


@pytest.mark.parametrize("byte_length", (True, 4.0, "4", -1, 0, 3, 5))
def test_result_count_length_must_be_exact_four_before_adapter(artifact, byte_length) -> None:
    adapter = RecordingAdapter()
    with pytest.raises((TypeError, ValueError), match="count buffer|four bytes|byte_length"):
        _execute(artifact, buffers=_buffers(lengths=(4, 4, 4, byte_length)), adapter=adapter)
    assert adapter.dispatch_calls == [] and adapter.read_calls == []


def test_checked_u32_count_times_four_capacity_boundary(artifact) -> None:
    count = 0xFFFFFFFF
    adapter = RecordingAdapter()
    lengths = [count * 4, count * 4, count * 4, 4]
    lengths[2] -= 1
    with pytest.raises(ValueError, match="capacity"):
        _execute(artifact, count=count, buffers=_buffers(count=count, lengths=lengths), adapter=adapter)
    assert adapter.dispatch_calls == [] and adapter.read_calls == []


@pytest.mark.parametrize("position", range(4), ids=NAMES)
@pytest.mark.parametrize("allocation_id", (True, b"allocation", "", "bad\0id"))
def test_allocation_id_attacks_reject_before_handle_or_adapter_observation(
    artifact, position, allocation_id,
) -> None:
    ids = list(NAMES)
    ids[position] = allocation_id
    handles = [ObservationForbidden() for _ in range(4)]
    with pytest.raises((TypeError, ValueError), match="allocation_id"):
        _execute(artifact, buffers=_buffers(handles=handles, ids=ids), adapter=ObservationForbidden())


@pytest.mark.parametrize(("left", "right"), PAIRS)
def test_all_six_same_allocation_id_pairs_reject_before_handle_equality(
    artifact, left, right,
) -> None:
    ids = list(NAMES)
    ids[right] = ids[left]
    handles = [ObservationForbidden() for _ in range(4)]
    with pytest.raises(compact_runtime.CompactRuntimeError, match="allocation ID|alias"):
        _execute(artifact, buffers=_buffers(handles=handles, ids=ids), adapter=ObservationForbidden())


@pytest.mark.parametrize(("left", "right"), PAIRS)
def test_all_six_same_handle_pairs_with_different_ids_reject_before_adapter(
    artifact, left, right,
) -> None:
    shared = object()
    handles = [object() for _ in range(4)]
    handles[left] = handles[right] = shared
    adapter = RecordingAdapter()
    with pytest.raises(compact_runtime.CompactRuntimeError, match="alias"):
        _execute(artifact, buffers=_buffers(handles=handles), adapter=adapter)
    assert adapter.dispatch_calls == [] and adapter.read_calls == []


@pytest.mark.parametrize(("left", "right"), PAIRS)
@pytest.mark.parametrize("direction", ("forward", "reverse"))
def test_all_pairwise_equality_directions_reject_aliases(
    artifact, left, right, direction,
) -> None:
    handles = [DirectionalHandle(f"h{index}") for index in range(4)]
    if direction == "forward":
        handles[left].equals_token = handles[right].token
    else:
        handles[right].equals_token = handles[left].token
    adapter = RecordingAdapter()
    with pytest.raises(compact_runtime.CompactRuntimeError, match="alias"):
        _execute(artifact, buffers=_buffers(handles=handles), adapter=adapter)
    assert adapter.dispatch_calls == [] and adapter.read_calls == []


@pytest.mark.parametrize("position", range(4), ids=NAMES)
@pytest.mark.parametrize("handle_type", (ThrowingEqualityHandle, NonBoolEqualityHandle),
                         ids=("throwing", "nonbool"))
def test_throwing_or_nonbool_equality_from_each_handle_fails_closed(
    artifact, position, handle_type,
) -> None:
    handles = [object() for _ in range(4)]
    handles[position] = handle_type()
    adapter = RecordingAdapter()
    with pytest.raises(compact_runtime.CompactRuntimeError, match="equality|alias"):
        _execute(artifact, buffers=_buffers(handles=handles), adapter=adapter)
    assert adapter.dispatch_calls == [] and adapter.read_calls == []


@pytest.mark.parametrize("attribute", ("dispatch", "read_u32"))
@pytest.mark.parametrize("mode", ("missing", "noncallable"))
def test_missing_or_noncallable_adapter_methods_reject_before_dispatch(
    artifact, attribute, mode,
) -> None:
    namespace = {"dispatch": lambda *args: None, "read_u32": lambda *args: 0}
    if mode == "missing":
        namespace.pop(attribute)
    else:
        namespace[attribute] = 1
    adapter = type("BadAdapter", (), namespace)()
    with pytest.raises(compact_runtime.CompactRuntimeError, match="callable dispatch and read_u32"):
        _execute(artifact, adapter=adapter)


@pytest.mark.parametrize("attribute", ("dispatch", "read_u32"))
def test_throwing_adapter_method_lookup_fails_closed(artifact, attribute) -> None:
    class ThrowingLookup:
        def __getattribute__(self, name):
            if name == attribute:
                raise RuntimeError("lookup exploded")
            if name in ("dispatch", "read_u32"):
                return lambda *args: 0
            return object.__getattribute__(self, name)

    with pytest.raises(compact_runtime.CompactRuntimeError, match="adapter lookup"):
        _execute(artifact, adapter=ThrowingLookup())


def test_dispatch_exception_is_wrapped_and_readback_never_runs(artifact) -> None:
    adapter = RecordingAdapter(dispatch_error=LookupError("adapter exploded"))
    result = None
    with pytest.raises(compact_runtime.CompactRuntimeError,
                       match=r"^Compact-v1 dispatch failed$") as caught:
        result = _execute(artifact, adapter=adapter)
    assert type(caught.value.__cause__) is LookupError
    assert result is None
    assert adapter.events == ["dispatch-start"] and adapter.read_calls == []


def test_readback_exception_is_wrapped_only_after_completed_dispatch(artifact) -> None:
    adapter = RecordingAdapter(read_error=LookupError("read exploded"))
    result = None
    with pytest.raises(compact_runtime.CompactRuntimeError,
                       match=r"^Compact-v1 count readback failed$") as caught:
        result = _execute(artifact, adapter=adapter)
    assert type(caught.value.__cause__) is LookupError
    assert result is None
    assert adapter.events == ["dispatch-start", "dispatch-complete", "read-u32"]


def test_zero_count_still_validates_all_preconditions_then_dispatches_stores_and_reads_once(
    artifact,
) -> None:
    count_handle = CountHandle()

    class ZeroAdapter(RecordingAdapter):
        def dispatch(self, storage_buffers, uniform_bytes, groups) -> None:
            super().dispatch(storage_buffers, uniform_bytes, groups)
            storage_buffers[-1].store(0)

        def read_u32(self, buffer) -> int:
            super().read_u32(buffer)
            return buffer.value

    buffers = _buffers(count=0, handles=(object(), object(), object(), count_handle),
                       lengths=(0, 0, 0, 4))
    adapter = ZeroAdapter()
    execution = _execute(artifact, count=0, buffers=buffers, adapter=adapter)
    assert execution.result_count == 0 and execution.dispatched is True
    assert count_handle.stores == 1 and adapter.read_calls == [count_handle]
    assert adapter.events == ["dispatch-start", "dispatch-complete", "read-u32"]

    with pytest.raises(ValueError, match="byte_length"):
        _execute(artifact, count=0, buffers=_buffers(count=0, lengths=(-1, 0, 0, 4)),
                 adapter=ObservationForbidden())
    ids = list(NAMES)
    ids[1] = ids[0]
    with pytest.raises(compact_runtime.CompactRuntimeError, match="alias"):
        _execute(artifact, count=0, buffers=_buffers(count=0, lengths=(0, 0, 0, 4), ids=ids),
                 adapter=ObservationForbidden())
    with pytest.raises(compact_runtime.CompactRuntimeError, match="callable"):
        _execute(artifact, count=0, buffers=_buffers(count=0, lengths=(0, 0, 0, 4)),
                 adapter=object())


def test_plan_and_execution_subclasses_and_malformed_fields_are_rejected() -> None:
    plan = CompactV1Plan(
        (("occupancy", 1), ("active_cell_ids", 2), ("candidate_cell_ids", 3),
         ("active_count", 4)),
        0, struct.pack("<I", 1), 1, 4, 4, 0, "nonzero_u32", "source",
        "serial-single-invocation", (1, 1, 1),
    )
    execution = CompactV1Execution(plan, 0, True, 1)

    class PlanSubclass(CompactV1Plan):
        pass

    class ExecutionSubclass(CompactV1Execution):
        pass

    with pytest.raises(TypeError, match="subclass"):
        PlanSubclass(
            plan.storage_slots, plan.uniform_slot, plan.uniform_bytes, plan.count,
            plan.required_bytes, plan.count_bytes, plan.scratch_bytes, plan.predicate,
            plan.order, plan.implementation, plan.groups,
        )
    with pytest.raises(TypeError, match="subclass"):
        ExecutionSubclass(plan, 0, True, 1)
    with pytest.raises(TypeError):
        CompactV1Execution(plan, True, True, 1)


def test_repeated_and_concurrent_separate_calls_are_deterministic(artifact) -> None:
    def run(index: int):
        handles = [object(), object(), object(), object()]
        adapter = RecordingAdapter(read_value=2)
        result = _execute(
            artifact,
            count=4,
            buffers=_buffers(count=4, handles=handles, ids=[f"{name}-{index}" for name in NAMES]),
            adapter=adapter,
        )
        return result, adapter.dispatch_calls, adapter.events

    serial = [run(index) for index in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent = list(pool.map(run, range(4, 12)))
    rows = serial + concurrent
    expected = serial[0][0]
    assert all(result == expected and result.result_count == 2 for result, _, _ in rows)
    assert all(len(calls) == 1 and calls[0][1:] == (struct.pack("<I", 4), (1, 1, 1))
               for _, calls, _ in rows)
    assert all(events == ["dispatch-start", "dispatch-complete", "read-u32"]
               for _, _, events in rows)
    all_handles = [handle for _, calls, _ in rows for handle in calls[0][0]]
    assert len({id(handle) for handle in all_handles}) == len(all_handles)
