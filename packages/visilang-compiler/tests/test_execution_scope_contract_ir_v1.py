"""ExecutionScope Contract Slice 2: private immutable DispatchFor/SerialFor IR."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
import json

import pytest

from relativity_kernel_dsl.execution_scope_contract_frontend_v1 import (
    CANONICAL_MORTON_SHADOW_SOURCE_V1,
    CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1,
    parse_execution_scope_contract_v1,
)
from relativity_kernel_dsl.execution_scope_contract_ir_v1 import (
    AccessModeV1,
    CountLiteralV1,
    CountSymbolRefV1,
    DispatchForV1,
    ExecutionScopeIRLoweringErrorV1,
    ExecutionScopeModuleV1,
    SerialForV1,
    SynchronizationV1,
    dump_execution_scope_module_v1,
    lower_execution_scope_module_v1,
    validate_execution_scope_module_v1,
)


SOURCE_ID = "execution-scope/canonical-v1.rfrk"
PROFILE = ("poc0", "execution_scope_ir_v1")


def _lower(source: str) -> ExecutionScopeModuleV1:
    syntax = parse_execution_scope_contract_v1(source, source_id=SOURCE_ID)
    return lower_execution_scope_module_v1(syntax)


def _walk_records(value: object):
    if type(value) is tuple:
        for item in value:
            yield from _walk_records(item)
    elif is_dataclass(value):
        yield value
        for field in fields(value):
            yield from _walk_records(getattr(value, field.name))


def test_morton_lowering_has_exact_domains_dispatch_context_operations_effects_and_origins():
    module = _lower(CANONICAL_MORTON_SHADOW_SOURCE_V1)
    entry = module.entries[0]
    dispatch = entry.body[0]

    assert type(module) is ExecutionScopeModuleV1
    assert module.profile == PROFILE
    assert tuple(scope.id for scope in module.scopes) == ("q0", "q1")
    assert tuple((scope.id, scope.parent, scope.kind) for scope in module.scopes) == (
        ("q0", None, "entry"), ("q1", "q0", "dispatch"),
    )
    assert tuple((resource.id, resource.name, resource.element_type.value, resource.binding) for resource in module.resources) == (
        ("r0", "positions", "vec4", 0), ("r1", "morton", "u32", 1),
        ("r2", "prim_index", "u32", 2),
    )
    assert (entry.id, entry.name, entry.scope_id, entry.synchronization) == (
        "e0", "morton_encode", "q0", SynchronizationV1.NONE,
    )
    assert tuple((symbol.id, symbol.name, symbol.type.value, symbol.scope_id) for symbol in entry.parameters) == (
        ("s0", "n", "u32", "q0"),
        ("s1", "scene_min", "vec3", "q0"),
        ("s2", "scene_scale", "f32", "q0"),
    )
    assert type(dispatch) is DispatchForV1
    assert (dispatch.id, dispatch.scope_id, dispatch.body_scope_id) == ("n0", "q0", "q1")
    assert (dispatch.index.id, dispatch.index.name, dispatch.index.type.value, dispatch.index.scope_id) == (
        "s3", "i", "u32", "q1",
    )
    assert type(dispatch.count) is CountSymbolRefV1
    assert (dispatch.count.symbol_id, dispatch.count.type.value) == ("s0", "u32")
    assert tuple(operation.id for operation in dispatch.body) == ("n1",)
    operation = dispatch.body[0]
    assert (operation.kind, operation.scope_id, operation.resource_references) == (
        "morton_encode_item", "q1", (("r0", AccessModeV1.READ), ("r1", AccessModeV1.WRITE), ("r2", AccessModeV1.WRITE)),
    )
    expected_effects = (("r0", AccessModeV1.READ), ("r1", AccessModeV1.WRITE), ("r2", AccessModeV1.WRITE))
    assert tuple((effect.resource_id, effect.mode) for effect in dispatch.effects) == expected_effects
    assert tuple((effect.resource_id, effect.mode) for effect in entry.effects) == expected_effects
    assert dispatch.resource_order == entry.resource_order == ("r0", "r1", "r2")
    assert dispatch.origin.as_tuple() == ("source", SOURCE_ID, 13, None)
    assert dispatch.loop_origin.as_tuple() == ("source", SOURCE_ID, 14, None)
    assert operation.origin.as_tuple() == ("source", SOURCE_ID, 15, None)


def test_radix_lowering_has_lexical_scopes_preorder_ids_direct_counts_and_authoritative_effects():
    module = _lower(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1)
    entry = module.entries[0]
    dispatch = entry.body[0]
    serials = dispatch.body

    assert tuple(scope.id for scope in module.scopes) == ("q0", "q1", "q2", "q3", "q4", "q5")
    assert tuple((scope.parent, scope.kind) for scope in module.scopes) == (
        (None, "entry"), ("q0", "dispatch"), ("q1", "serial"),
        ("q1", "serial"), ("q1", "serial"), ("q1", "serial"),
    )
    assert tuple((resource.id, resource.name, resource.binding) for resource in module.resources) == (
        ("r0", "hist", 0), ("r1", "morton", 1), ("r2", "prefix", 2),
        ("r3", "morton_tmp", 3), ("r4", "prim_index_tmp", 4), ("r5", "prim_index", 5),
    )
    assert tuple((parameter.id, parameter.name) for parameter in entry.parameters) == (
        ("s0", "one"), ("s1", "n"), ("s2", "shift"),
    )
    assert type(dispatch) is DispatchForV1
    assert (dispatch.id, dispatch.index.id, dispatch.index.name) == ("n0", "s3", "pass")
    assert type(dispatch.count) is CountSymbolRefV1 and dispatch.count.symbol_id == "s0"
    assert all(type(loop) is SerialForV1 for loop in serials)
    assert tuple((loop.id, loop.body[0].id, loop.body_scope_id, loop.index.id, loop.index.name) for loop in serials) == (
        ("n1", "n2", "q2", "s4", "clear_bin"),
        ("n3", "n4", "q3", "s5", "item"),
        ("n5", "n6", "q4", "s6", "prefix_bin"),
        ("n7", "n8", "q5", "s7", "scatter_item"),
    )
    assert type(serials[0].count) is CountLiteralV1 and serials[0].count.value == 256
    assert type(serials[1].count) is CountSymbolRefV1 and serials[1].count.symbol_id == "s1"
    assert type(serials[2].count) is CountLiteralV1 and serials[2].count.value == 256
    assert type(serials[3].count) is CountSymbolRefV1 and serials[3].count.symbol_id == "s1"
    assert tuple(loop.body[0].kind for loop in serials) == (
        "radix_clear_bin", "radix_histogram_item", "radix_prefix_bin", "radix_scatter_item",
    )
    assert tuple(loop.origin.line for loop in serials) == (11, 14, 19, 24)
    assert tuple(loop.body[0].origin.line for loop in serials) == (13, 16, 21, 26)

    expected = (
        ("r0", AccessModeV1.READWRITE), ("r1", AccessModeV1.READ),
        ("r2", AccessModeV1.READWRITE), ("r3", AccessModeV1.WRITE),
        ("r5", AccessModeV1.READ), ("r4", AccessModeV1.WRITE),
    )
    assert dispatch.resource_order == entry.resource_order == tuple(resource for resource, _ in expected)
    assert tuple((effect.resource_id, effect.mode) for effect in dispatch.effects) == expected
    assert tuple((effect.resource_id, effect.mode) for effect in entry.effects) == expected
    for loop in serials:
        assert loop.resource_order == tuple(resource for resource, _ in loop.body[0].resource_references)


def test_graph_is_recursively_frozen_slotted_tuple_only_and_has_no_duplicated_execution_facts():
    for module in (_lower(CANONICAL_MORTON_SHADOW_SOURCE_V1), _lower(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1)):
        records = tuple(_walk_records(module))
        assert records and all(not hasattr(record, "__dict__") for record in records)
        for record in records:
            for field in fields(record):
                value = getattr(record, field.name)
                assert type(value) not in {list, dict, set}
        dispatch = module.entries[0].body[0]
        forbidden = {"ownership", "cardinality", "ordering", "invocation_count", "workgroup", "barrier", "atomic", "subgroup"}
        assert forbidden.isdisjoint(field.name for field in fields(dispatch))
        assert forbidden.isdisjoint(field.name for field in fields(dispatch.index))
        assert module.entries[0].synchronization is SynchronizationV1.NONE
        with pytest.raises(FrozenInstanceError):
            module.source_id = "changed.rfrk"


def test_initial_exact_validator_rejects_constructor_laundering_stale_summaries_and_dump_validates_first():
    morton = _lower(CANONICAL_MORTON_SHADOW_SOURCE_V1)
    radix = _lower(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1)
    validate_execution_scope_module_v1(morton)
    validate_execution_scope_module_v1(radix)

    dispatch = morton.entries[0].body[0]
    forged = (
        replace(morton, profile=("poc0", "other")),
        replace(morton, scopes=tuple(reversed(morton.scopes))),
        replace(morton, resources=tuple(reversed(morton.resources))),
        replace(morton, entries=(replace(morton.entries[0], resource_order=()),)),
        replace(morton, entries=(replace(morton.entries[0], body=(replace(dispatch, effects=()),)),)),
        replace(radix, entries=(replace(radix.entries[0], body=(replace(radix.entries[0].body[0], body=tuple(reversed(radix.entries[0].body[0].body))),)),)),
    )
    for candidate in forged:
        with pytest.raises(ExecutionScopeIRLoweringErrorV1, match="invalid ExecutionScope-v1 candidate IR"):
            validate_execution_scope_module_v1(candidate)
        with pytest.raises(ExecutionScopeIRLoweringErrorV1, match="invalid ExecutionScope-v1 candidate IR"):
            dump_execution_scope_module_v1(candidate)

    syntax = parse_execution_scope_contract_v1(CANONICAL_MORTON_SHADOW_SOURCE_V1, source_id=SOURCE_ID)
    for laundered in (
        replace(syntax, profile=("poc0", "other")),
        replace(syntax, entries=(replace(syntax.entries[0], origin=replace(syntax.entries[0].origin, line=99)),)),
        replace(syntax, entries=(replace(syntax.entries[0], dispatch=replace(syntax.entries[0].dispatch, count="scene_scale")),)),
    ):
        with pytest.raises(ExecutionScopeIRLoweringErrorV1, match="unsupported ExecutionScope-v1 syntax contract"):
            lower_execution_scope_module_v1(laundered)
    object.__setattr__(syntax, "entries", list(syntax.entries))
    with pytest.raises(ExecutionScopeIRLoweringErrorV1, match="unsupported ExecutionScope-v1 syntax contract"):
        lower_execution_scope_module_v1(syntax)


def test_dump_is_canonical_deterministic_concurrent_json_and_synchronization_is_exact_none():
    modules = (_lower(CANONICAL_MORTON_SHADOW_SOURCE_V1), _lower(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1))
    expected = tuple(dump_execution_scope_module_v1(module) for module in modules)
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(lambda index: dump_execution_scope_module_v1(modules[index % 2]), range(64)))
    assert observed == tuple(expected[index % 2] for index in range(64))

    for text in expected:
        assert text.endswith("\n") and "NaN" not in text and "Infinity" not in text
        assert text == json.dumps(json.loads(text), ensure_ascii=True, allow_nan=False, separators=(",", ":"), sort_keys=True) + "\n"
        document = json.loads(text)
        assert document["schema"] == "relativity.execution-scope-candidate-ir/v1"
        assert document["profile"] == ["poc0", "execution_scope_ir_v1"]
        assert document["entries"][0]["synchronization"] == "none"
        lowered = text.lower()
        assert all(word not in lowered for word in ("workgroup", "barrier", "atomic", "subgroup"))
