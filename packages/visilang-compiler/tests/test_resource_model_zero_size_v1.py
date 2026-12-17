"""ResourceModel-v1 recording contract Slice 9: zero-size planning only."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace

import pytest

from relativity_kernel_dsl.execution_graph_hazards_v1 import DependencyEdgeV1, DependencyReasonV1
from relativity_kernel_dsl.execution_graph_v1 import (
    EffectV1, ExecutionGraphV1, NodeV1, Origin, ResourceDeclV1,
)
from relativity_kernel_dsl.resource_model_binding_v1 import (
    BindingV1, PhysicalBindingSnapshotV1,
)
from relativity_kernel_dsl.resource_model_execution_graph_v1 import (
    resolve_resource_model_execution_graph_v1,
)
from relativity_kernel_dsl.resource_model_recording_arena_v1 import (
    AccessIntentV1, ByteRangeV1, GpuAccessModeV1, MapModeV1,
    RecordingResourceArenaV1, ZeroResourceBindingV1,
    ZeroResourceOperationKindV1, ZeroResourceTransitionFactV1,
    plan_zero_resource_v1,
)
from relativity_kernel_dsl.resource_model_v1 import (
    AccessCapabilityV1, DeclarationOriginV1, DTypeV1, LayoutV1, LifetimeV1,
    LogicalResourceDescriptorV1, MemoryDomainV1, ProvenanceReferenceV1,
    ResourceModelValidationErrorV1,
)


class ThrowingObservation:
    def __call__(self, *_args, **_kwargs):
        raise AssertionError("runtime seam was observed")

    def __eq__(self, _other):
        raise AssertionError("hostile handle equality was observed")

    def __hash__(self):
        raise AssertionError("hostile handle hash was observed")

    def __repr__(self):
        raise AssertionError("hostile handle repr was observed")


class CounterSentinel:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        raise AssertionError("operation counter advanced")


def _logical(resource_id="zero", *, shape=(0,), dtype=DTypeV1.U8):
    return LogicalResourceDescriptorV1(
        resource_id, resource_id, dtype, shape,
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1,
        AccessCapabilityV1.READ_WRITE,
        (MemoryDomainV1.HOST, MemoryDomainV1.GPU, MemoryDomainV1.COPY),
        LifetimeV1.GRAPH,
        DeclarationOriginV1("test", "zero-size-v1", 1, 1),
        ProvenanceReferenceV1("test", resource_id),
    )


def _empty(resource_id="zero"):
    return PhysicalBindingSnapshotV1(
        None, None, None, None, 0, None, None, None, 1, 1, None, (),
        (BindingV1(resource_id, 0, 0, None, None, None),),
    )


def _arena(descriptor=None, binding=None, *, counter=None, observer=None):
    descriptor = _logical() if descriptor is None else descriptor
    binding = _empty(descriptor.resource_id) if binding is None else binding
    return RecordingResourceArenaV1(
        "zero-arena", (descriptor,), (binding,), (),
        CounterSentinel() if counter is None else counter,
        failure_injector=ThrowingObservation() if observer is None else observer,
    )


def _assert_rm017(call):
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        call()
    assert caught.value.diagnostic.code == "RM017"
    return caught.value


def test_wished_zero_planning_fact_and_binding_seam_are_exact_frozen_slotted_and_runtime_identity_free():
    assert tuple(field.name for field in fields(ZeroResourceBindingV1)) == (
        "descriptor", "binding_snapshot",
    )
    assert tuple(field.name for field in fields(ZeroResourceTransitionFactV1)) == (
        "kind", "resource_id", "byte_count", "operation_kind",
    )
    assert tuple(ZeroResourceOperationKindV1) == (
        ZeroResourceOperationKindV1.MAP,
        ZeroResourceOperationKindV1.UNMAP,
        ZeroResourceOperationKindV1.SUBMIT,
        ZeroResourceOperationKindV1.COPY,
        ZeroResourceOperationKindV1.UPLOAD,
        ZeroResourceOperationKindV1.DOWNLOAD,
    )
    descriptor, binding = _logical(), _empty()
    fact = plan_zero_resource_v1(descriptor, binding, ZeroResourceOperationKindV1.MAP)
    assert fact == ZeroResourceTransitionFactV1("ZERO_NOOP", "zero", 0, ZeroResourceOperationKindV1.MAP)
    assert not hasattr(fact, "__dict__")
    forbidden = {
        "allocation_id", "generation", "handle", "handle_reference", "capacity",
        "token", "wait", "handoff", "writer", "version", "map", "copy", "dispatch",
        "operation_id", "lease_id", "fact_id", "duration_ns",
    }
    assert forbidden.isdisjoint(field.name for field in fields(fact))
    with pytest.raises(FrozenInstanceError):
        fact.resource_id = "drift"  # type: ignore[misc]


@pytest.mark.parametrize("shape,dtype", [((0,), DTypeV1.U8), ((2, 0, 3), DTypeV1.F64)])
def test_zero_extent_shapes_plan_exact_empty_without_sync_counter_adapter_or_runtime_state(shape, dtype):
    descriptor = _logical(shape=shape, dtype=dtype)
    counter = CounterSentinel()
    arena = _arena(descriptor, _empty(), counter=counter)
    zero = arena.zero_resource_for(descriptor.resource_id)
    assert zero == ZeroResourceBindingV1(descriptor, _empty())
    assert arena.runtime_operation_count_for_testing() == 0
    assert arena.staging_ids_for_testing() == ()
    assert counter.calls == 0


def test_scalar_is_nonzero_and_empty_binding_is_rejected():
    scalar = _logical(shape=(), dtype=DTypeV1.F64)
    assert scalar.logical_byte_length == 8
    _assert_rm017(lambda: plan_zero_resource_v1(
        scalar, _empty(), ZeroResourceOperationKindV1.MAP,
    ))


def test_hostile_empty_drift_fails_rm017_before_handle_observation():
    descriptor = _logical()
    hostile = replace(_empty(), handle_reference=ThrowingObservation())
    error = _assert_rm017(lambda: plan_zero_resource_v1(
        descriptor, hostile, ZeroResourceOperationKindV1.DOWNLOAD,
    ))
    assert error.diagnostic.path == "binding.handle_reference"


def test_every_zero_arena_operation_routes_to_zero_noop_without_adapter_counter_token_lease_or_telemetry():
    counter = CounterSentinel()
    arena = _arena(counter=counter)
    zero = arena.zero_resource_for("zero")
    byte_range = ByteRangeV1(0, 0)
    observed = (
        arena.map(zero, byte_range, MapModeV1.WRITE),
        arena.unmap(zero),
        arena.submit_gpu_use("zero-node", (
            AccessIntentV1(zero, byte_range, GpuAccessModeV1.READ_WRITE),
        )),
        arena.copy(zero, byte_range, zero, byte_range),
        arena.upload(zero, byte_range, b""),
        arena.download(zero, byte_range),
    )
    assert tuple(fact.operation_kind for fact in observed) == tuple(ZeroResourceOperationKindV1)
    assert all(fact.kind == "ZERO_NOOP" and fact.resource_id == "zero" and fact.byte_count == 0
               for fact in observed)
    assert counter.calls == 0
    assert arena.runtime_operation_count_for_testing() == 0
    assert arena.staging_ids_for_testing() == ()
    assert arena._tokens == {} and arena._copy_tokens == {} and arena._allocations == {}


def test_zero_requested_subranges_on_nonzero_resources_remain_rejected_before_counter_advancement():
    from tests.test_resource_model_map_v1 import _arena as nonzero_arena

    counter = CounterSentinel()
    arena = nonzero_arena(counter=counter, failure_injector=ThrowingObservation())
    handle = arena.handle_for("root")
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        arena.map(handle, ByteRangeV1(0, 0), MapModeV1.WRITE)
    assert caught.value.diagnostic.code == "RM008"
    assert counter.calls == 0


def test_repeated_and_concurrent_zero_plans_are_equal_and_do_not_advance_counter():
    counter = CounterSentinel()
    arena = _arena(counter=counter)
    zero = arena.zero_resource_for("zero")

    def plan(_index):
        return arena.download(zero, ByteRangeV1(0, 0))

    sequential = tuple(plan(i) for i in range(64))
    with ThreadPoolExecutor(max_workers=8) as pool:
        concurrent = tuple(pool.map(plan, range(128)))
    assert len(set(sequential + concurrent)) == 1
    assert counter.calls == 0 and arena.runtime_operation_count_for_testing() == 0


def test_zero_resource_whole_resource_hazards_remain_but_physical_alias_join_adds_no_reason():
    descriptor = _logical()
    origin = Origin("source", "graphs/zero.rfrk", 1, 1)
    graph = ExecutionGraphV1(
        "relativity.execution-graph/v1",
        (ResourceDeclV1("zero", "Zero", origin),),
        (
            NodeV1("a", "A", "COMPUTE", "ops/a", (EffectV1("zero", "WRITE"),), (), None,
                   Origin("source", "graphs/zero.rfrk", 2, 1)),
            NodeV1("b", "B", "COMPUTE", "ops/b", (EffectV1("zero", "READ"),), (), None,
                   Origin("source", "graphs/zero.rfrk", 3, 1)),
        ),
    )
    resolved = resolve_resource_model_execution_graph_v1(graph, (descriptor,), (_empty(),))
    assert resolved.edges == (
        DependencyEdgeV1("a", "b", (DependencyReasonV1("RAW", "zero"),)),
    )
    assert all(not reason.kind.startswith("ALIAS_") for edge in resolved.edges for reason in edge.reasons)
