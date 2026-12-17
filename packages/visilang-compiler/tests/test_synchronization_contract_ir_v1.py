"""Synchronization Contract Slice 2: private immutable phase/atomic/barrier IR."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
from enum import Enum
import json

import pytest

from relativity_kernel_dsl.synchronization_contract_frontend_v1 import (
    CANONICAL_SYNCHRONIZATION_SOURCE_V1,
    parse_synchronization_contract_v1,
)
from relativity_kernel_dsl.synchronization_contract_ir_v1 import (
    AccessModeV1,
    AtomicMemoryOrderV1,
    DispatchForV1,
    MemoryScopeV1,
    ScratchAccessModeV1,
    SerialForV1,
    SynchronizationIRLoweringErrorV1,
    SynchronizationModuleV1,
    WorkgroupAtomicAddU32V1,
    WorkgroupBarrierV1,
    WorkgroupScratchDeclV1,
    dump_synchronization_module_v1,
    lower_synchronization_module_v1,
    validate_synchronization_module_v1,
)

SOURCE_ID = "synchronization/radix-histogram-cooperative-v1.rfrk"
PROFILE = ("poc0", "synchronization_workgroup_histogram_u32x256_ir_v1")
ERROR = "invalid Synchronization-v1 candidate IR"


def _canonical() -> SynchronizationModuleV1:
    syntax = parse_synchronization_contract_v1(
        CANONICAL_SYNCHRONIZATION_SOURCE_V1, source_id=SOURCE_ID
    )
    return lower_synchronization_module_v1(syntax)


def _walk(value: object):
    if type(value) is tuple:
        for item in value:
            yield from _walk(item)
    elif is_dataclass(value):
        yield value
        for field in fields(value):
            yield from _walk(getattr(value, field.name))


def _paths(value: object, path: tuple[object, ...] = ()):
    """Every record field and tuple container position in the exact graph."""
    if is_dataclass(value):
        for field in fields(value):
            child_path = path + (field.name,)
            child = getattr(value, field.name)
            yield child_path, child
            yield from _paths(child, child_path)
    elif type(value) is tuple:
        for index, child in enumerate(value):
            child_path = path + (index,)
            yield child_path, child
            yield from _paths(child, child_path)


def _wrong(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if type(value) is bool:
        return int(not value)
    if type(value) is int:
        return True
    if type(value) is str:
        return value.encode("ascii")
    if value is None:
        return 0
    if type(value) is tuple:
        return list(value)
    if is_dataclass(value):
        return object()
    raise AssertionError(f"unhandled mutation value: {type(value)!r}")


def _replace_path(value: object, path: tuple[object, ...], replacement: object) -> object:
    head, *tail = path
    if is_dataclass(value):
        assert type(head) is str
        child = getattr(value, head)
        return replace(value, **{head: _replace_path(child, tuple(tail), replacement) if tail else replacement})
    assert type(value) is tuple and type(head) is int
    items = list(value)
    items[head] = _replace_path(items[head], tuple(tail), replacement) if tail else replacement
    return tuple(items)


def test_lowering_has_exact_dense_domains_scratch_dispatch_serial_phases_and_operations():
    module = _canonical()
    entry = module.entries[0]
    dispatch = entry.body[0]

    assert type(module) is SynchronizationModuleV1
    assert module.profile == PROFILE
    assert tuple((scope.id, scope.parent, scope.kind) for scope in module.scopes) == (
        ("q0", None, "entry"),
        ("q1", "q0", "dispatch"),
        ("q2", "q1", "serial"),
        ("q3", "q1", "serial"),
        ("q4", "q1", "serial"),
    )
    assert tuple((resource.id, resource.name, resource.binding) for resource in module.resources) == (
        ("r0", "hist", 0), ("r1", "morton", 1)
    )
    scratch, = module.scratch
    assert type(scratch) is WorkgroupScratchDeclV1
    assert (
        scratch.id, scratch.name, scratch.element_type.value, scratch.rank,
        scratch.extent, scratch.byte_length, scratch.element_alignment,
        scratch.scope_id, scratch.address_space.value, scratch.lifetime.value,
        scratch.atomic_object, scratch.atomic_rmw_capable, scratch.binding,
        scratch.allocation_id,
    ) == (
        "t0", "bins", "u32", 1, 256, 1024, 4, "q0", "workgroup", "static",
        False, True, None, None,
    )
    assert tuple((symbol.id, symbol.name, symbol.type.value) for symbol in entry.parameters) == (
        ("s0", "lanes", "u32"), ("s1", "n", "u32"), ("s2", "shift", "u32")
    )
    assert type(dispatch) is DispatchForV1
    assert (dispatch.id, dispatch.index.id, dispatch.index.name, dispatch.count.symbol_id) == (
        "n0", "s3", "lane", "s0"
    )
    assert (
        dispatch.required_count, dispatch.local_size, dispatch.workgroups,
        dispatch.lane_mapping, dispatch.lane_local_bijection,
    ) == (64, (64, 1, 1), (1, 1, 1), "local_invocation_index", True)
    assert tuple(type(node) for node in dispatch.body) == (
        SerialForV1, WorkgroupBarrierV1, SerialForV1, WorkgroupBarrierV1, SerialForV1
    )
    init, b0, count, b1, publish = dispatch.body
    assert tuple((loop.id, loop.body_scope_id, loop.index.id, loop.index.name, loop.count.value)
                 for loop in (init, count, publish)) == (
        ("n1", "q2", "s4", "stripe", 4),
        ("n4", "q3", "s5", "stripe", 4),
        ("n9", "q4", "s6", "stripe", 4),
    )
    assert tuple(node.id for node in init.body) == ("n2",)
    assert tuple(node.id for node in count.body) == ("n5", "n6", "n7")
    assert tuple(node.id for node in publish.body) == ("n10", "n11")
    assert tuple(node.id for node in (dispatch, init, *init.body, b0, count, *count.body, b1, publish, *publish.body)) == tuple(
        f"n{index}" for index in range(12)
    )


def test_barriers_atomic_phase_edges_and_structural_summaries_are_exact():
    module = _canonical()
    entry = module.entries[0]
    dispatch = entry.body[0]
    init, b0, count, b1, publish = dispatch.body
    atomic = count.body[2]

    assert tuple((phase.id, phase.serial_node_id) for phase in entry.phases) == (
        ("p0_init", "n1"), ("p1_count", "n4"), ("p2_publish", "n9")
    )
    assert tuple((edge.before, edge.after) for edge in entry.phase_edges) == (
        ("p0_init", "B0"), ("B0", "p1_count"),
        ("p1_count", "B1"), ("B1", "p2_publish"),
    )
    for barrier, identity, node_id in ((b0, "B0", "n3"), (b1, "B1", "n8")):
        assert type(barrier) is WorkgroupBarrierV1
        assert (barrier.id, barrier.barrier_id, barrier.spelling, barrier.arguments,
                barrier.result_used, barrier.convergent) == (
            node_id, identity, "workgroup_barrier", (), False, True
        )
        assert barrier.participants == tuple(range(64))
        assert barrier.execution_scope is MemoryScopeV1.WORKGROUP
        assert barrier.memory_domain == ("t0",)
        assert (barrier.visibility, barrier.ordering) == ("workgroup", "acquire_release")

    assert type(atomic) is WorkgroupAtomicAddU32V1
    assert (
        atomic.scratch_id, atomic.key_symbol, atomic.delta, atomic.result_used,
        atomic.memory_order, atomic.arithmetic, atomic.pointer_scope,
    ) == ("t0", "key", 1, False, AtomicMemoryOrderV1.RELAXED, "modulo_u32", MemoryScopeV1.WORKGROUP)
    assert count.body[0].resource_id == "r1" and count.body[0].guard == "item<n"
    assert count.body[1].resource_id == "r1" and count.body[1].key_expression == "(morton[item]>>shift)&0xFFu"
    assert init.body[0].scratch_id == "t0" and init.body[0].access == "ordinary"
    assert publish.body[0].scratch_id == "t0" and publish.body[0].access == "ordinary"
    assert publish.body[1].resource_id == "r0" and publish.body[1].unique_writer is True

    expected_external = (("r1", AccessModeV1.READ), ("r0", AccessModeV1.WRITE))
    expected_scratch = (
        ("t0", ScratchAccessModeV1.ORDINARY_WRITE),
        ("t0", ScratchAccessModeV1.ATOMIC_RMW),
        ("t0", ScratchAccessModeV1.ORDINARY_READ),
    )
    assert tuple((effect.resource_id, effect.mode) for effect in entry.external_effects) == expected_external
    assert tuple((effect.scratch_id, effect.mode) for effect in entry.scratch_effects) == expected_scratch
    assert dispatch.external_effects == entry.external_effects
    assert dispatch.scratch_effects == entry.scratch_effects
    assert entry.external_order == ("r1", "r0") and entry.scratch_order == ("t0", "t0", "t0")
    assert entry.convergence.barriers == ("B0", "B1")
    assert entry.convergence.participants == tuple(range(64))
    assert tuple((writer.resource_id, writer.index_expression, writer.lane_symbol,
                  writer.stripe_symbol, writer.extent) for writer in entry.unique_writers) == (
        ("r0", "lane+stripe*64", "s3", "s6", 256),
    )


def test_graph_is_recursively_frozen_slotted_tuple_only_with_honest_origins():
    module = _canonical()
    records = tuple(_walk(module))
    assert records and all(not hasattr(record, "__dict__") for record in records)
    assert all(type(getattr(record, field.name)) not in {list, dict, set}
               for record in records for field in fields(record))
    assert all(record.column is None for record in records if type(record).__name__ == "OriginV1")
    assert module.origin.as_tuple() == ("source", SOURCE_ID, 1, None)
    assert module.scratch[0].origin.as_tuple() == ("synthetic", SOURCE_ID, 7, None)
    assert module.scratch[0].source_origin.as_tuple() == ("source", SOURCE_ID, 7, None)
    with pytest.raises(FrozenInstanceError):
        module.source_id = "changed.rfrk"


def test_initial_exhaustive_exact_type_structure_mutation_matrix_and_dump_fail_closed():
    module = _canonical()
    validate_synchronization_module_v1(module)
    mutations = tuple(_paths(module))
    assert len(mutations) >= 250
    for path, value in mutations:
        candidate = _replace_path(module, path, _wrong(value))
        with pytest.raises(SynchronizationIRLoweringErrorV1, match=ERROR):
            validate_synchronization_module_v1(candidate)
        with pytest.raises(SynchronizationIRLoweringErrorV1, match=ERROR):
            dump_synchronization_module_v1(candidate)


def test_constructor_laundering_is_rejected_for_every_syntax_field_and_container():
    syntax = parse_synchronization_contract_v1(
        CANONICAL_SYNCHRONIZATION_SOURCE_V1, source_id=SOURCE_ID
    )
    mutations = tuple(_paths(syntax))
    assert len(mutations) >= 100
    for path, value in mutations:
        candidate = _replace_path(syntax, path, _wrong(value))
        with pytest.raises(
            SynchronizationIRLoweringErrorV1,
            match="unsupported Synchronization-v1 syntax contract",
        ):
            lower_synchronization_module_v1(candidate)


def test_dump_is_canonical_dense_deterministic_concurrent_json_and_validates_first():
    module = _canonical()
    expected = dump_synchronization_module_v1(module)
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(lambda _: dump_synchronization_module_v1(module), range(64)))
    assert observed == (expected,) * 64
    assert expected.endswith("\n") and "NaN" not in expected and "Infinity" not in expected
    assert expected == json.dumps(
        json.loads(expected), ensure_ascii=True, allow_nan=False,
        separators=(",", ":"), sort_keys=True,
    ) + "\n"
    document = json.loads(expected)
    assert document["schema"] == "relativity.synchronization-candidate-ir/v1"
    assert document["profile"] == list(PROFILE)
    assert [scope["id"] for scope in document["scopes"]] == [f"q{i}" for i in range(5)]
    assert [resource["id"] for resource in document["resources"]] == ["r0", "r1"]
    assert [scratch["id"] for scratch in document["scratch"]] == ["t0"]
    assert [parameter["id"] for parameter in document["entries"][0]["parameters"]] == ["s0", "s1", "s2"]
    assert document["entries"][0]["phase_edges"] == [
        {"after": "B0", "before": "p0_init"},
        {"after": "p1_count", "before": "B0"},
        {"after": "B1", "before": "p1_count"},
        {"after": "p2_publish", "before": "B1"},
    ]
