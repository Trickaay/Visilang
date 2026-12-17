"""Scratch Contract Slice 2: private immutable IR and identity domains only."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json

import pytest

from relativity_kernel_dsl.scratch_contract_frontend_v1 import (
    CANONICAL_SCRATCH_SOURCE_V1,
    ScratchFieldV1,
    parse_scratch_contract_v1,
)
from relativity_kernel_dsl.scratch_contract_ir_v1 import (
    AccessMode,
    ScratchAccessMode,
    ScratchInitialization,
    ScratchLoweringErrorV1,
    ScratchModuleV1,
    dump_scratch_module_v1,
    lower_scratch_module_v1,
    validate_scratch_module_v1,
)


PROFILE = ("poc0", "scratch_workgroup_u32x256_serial_v1")
SOURCE_ID = "scratch/canonical-v1.rfrk"


def _canonical() -> ScratchModuleV1:
    syntax = parse_scratch_contract_v1(CANONICAL_SCRATCH_SOURCE_V1, source_id=SOURCE_ID)
    return lower_scratch_module_v1(syntax)


def test_lowering_has_exact_disjoint_external_scratch_and_symbol_identity_domains():
    module = _canonical()
    entry = module.entries[0]
    region = entry.body[0]

    assert type(module) is ScratchModuleV1
    assert module.profile == PROFILE
    assert tuple(scope.id for scope in module.scopes) == ("q0",)
    assert tuple((resource.id, resource.name, resource.binding, resource.element_type.value,
                  resource.rank) for resource in module.resources) == (
        ("r0", "hist", 0, "u32", 1),
        ("r1", "morton", 1, "u32", 1),
    )
    assert tuple((scratch.id, scratch.name, scratch.element_type.value, scratch.rank,
                  scratch.extent, scratch.byte_length, scratch.element_alignment,
                  scratch.scope_id, scratch.access.value, scratch.initialization.value,
                  scratch.binding, scratch.allocation_id) for scratch in module.scratch) == (
        ("t0", "bins", "u32", 1, 256, 1024, 4, "q0", "readwrite",
         "undefined_then_explicit", None, None),
    )
    assert tuple((parameter.id, parameter.name, parameter.type.value, parameter.scope_id)
                 for parameter in entry.parameters) == (
        ("s0", "one", "u32", "q0"),
        ("s1", "n", "u32", "q0"),
        ("s2", "shift", "u32", "q0"),
    )
    assert (entry.id, entry.name, entry.scope_id, entry.stage.value) == (
        "e0", "radix_histogram_scratch_v1", "q0", "compute"
    )
    assert tuple(node.id for node in entry.body) == ("n0",)
    assert (region.hist_resource, region.morton_resource, region.scratch_id,
            region.one_symbol, region.n_symbol, region.shift_symbol) == (
        "r0", "r1", "t0", "s0", "s1", "s2"
    )


def test_effects_orders_and_protocol_are_exact_without_external_contamination():
    module = _canonical()
    entry = module.entries[0]
    region = entry.body[0]

    expected_external = (("r0", AccessMode.WRITE), ("r1", AccessMode.READ))
    expected_scratch = (("t0", ScratchAccessMode.WRITE), ("t0", ScratchAccessMode.READ))
    assert tuple((effect.resource_id, effect.mode) for effect in region.external_effects) == expected_external
    assert tuple((effect.resource_id, effect.mode) for effect in entry.external_effects) == expected_external
    assert region.external_order == entry.binding_order == ("r0", "r1")
    assert tuple((effect.scratch_id, effect.mode) for effect in region.scratch_effects) == expected_scratch
    assert tuple((effect.scratch_id, effect.mode) for effect in entry.scratch_effects) == expected_scratch
    assert region.scratch_order == entry.scratch_order == ("t0", "t0")
    assert all(effect.resource_id != "t0" for effect in (*region.external_effects, *entry.external_effects))
    assert all(resource.id != "t0" for resource in module.resources)
    assert "t0" not in entry.binding_order

    protocol = entry.protocol
    assert (protocol.local_size, protocol.workgroups, protocol.active_invocation) == (
        (64, 1, 1), (1, 1, 1), (0, 0, 0)
    )
    assert protocol.uses_barrier is False
    assert protocol.uses_atomic is False


def test_ir_is_recursively_frozen_slotted_tuple_only_and_origins_are_honest():
    module = _canonical()
    entry = module.entries[0]
    region = entry.body[0]
    scratch = module.scratch[0]
    records = (
        module, module.origin, *module.scopes, *(scope.origin for scope in module.scopes),
        *module.resources, *(resource.origin for resource in module.resources), scratch,
        scratch.origin, scratch.source_origin, entry, entry.origin, *entry.parameters,
        *(parameter.origin for parameter in entry.parameters), entry.protocol, region, region.origin,
        *region.external_effects, *region.scratch_effects,
    )
    assert all(not hasattr(record, "__dict__") for record in records)
    assert all(type(value) is tuple for value in (
        module.profile, module.scopes, module.resources, module.scratch, module.entries,
        entry.parameters, entry.body, entry.external_effects, entry.binding_order,
        entry.scratch_effects, entry.scratch_order, region.external_effects,
        region.external_order, region.scratch_effects, region.scratch_order,
        entry.protocol.local_size, entry.protocol.workgroups, entry.protocol.active_invocation,
    ))
    origins = tuple(record for record in records if type(record).__name__ == "OriginV1")
    assert origins and all(origin.column is None for origin in origins)
    assert scratch.origin.as_tuple() == ("synthetic", SOURCE_ID, 5, None)
    assert scratch.source_origin.as_tuple() == ("source", SOURCE_ID, 5, None)
    assert all(origin.kind == "source" for origin in origins if origin is not scratch.origin)
    with pytest.raises(FrozenInstanceError):
        scratch.extent = 64


def test_initial_validator_rejects_noncanonical_structure_and_constructor_laundering():
    module = _canonical()
    validate_scratch_module_v1(module)
    forged_modules = (
        replace(module, profile=("poc0", "other")),
        replace(module, resources=tuple(reversed(module.resources))),
        replace(module, scratch=(replace(module.scratch[0], binding=2),)),
        replace(module, entries=(replace(module.entries[0], binding_order=("r1", "r0")),)),
    )
    for forged in forged_modules:
        with pytest.raises(ScratchLoweringErrorV1, match="invalid Scratch-v1 candidate IR"):
            validate_scratch_module_v1(forged)
        with pytest.raises(ScratchLoweringErrorV1, match="invalid Scratch-v1 candidate IR"):
            dump_scratch_module_v1(forged)

    syntax = parse_scratch_contract_v1(CANONICAL_SCRATCH_SOURCE_V1, source_id=SOURCE_ID)
    laundered = (
        replace(syntax, profile=("poc0", "other")),
        replace(syntax, fields=tuple(reversed(syntax.fields))),
        replace(syntax, fields=(ScratchFieldV1("hist", "u32[]", 1, syntax.fields[0].origin), syntax.fields[1])),
        replace(syntax, entries=(replace(syntax.entries[0], origin=replace(syntax.entries[0].origin, line=99)),)),
    )
    for forged in laundered:
        with pytest.raises(ScratchLoweringErrorV1):
            lower_scratch_module_v1(forged)
    object.__setattr__(syntax, "fields", list(syntax.fields))
    with pytest.raises(ScratchLoweringErrorV1):
        lower_scratch_module_v1(syntax)


def test_dump_is_deterministic_canonical_json_and_excludes_scratch_from_bindings_resources_effects():
    module = _canonical()
    first = dump_scratch_module_v1(module)
    assert first == dump_scratch_module_v1(_canonical())
    assert first.endswith("\n") and "NaN" not in first and "Infinity" not in first
    document = json.loads(first)

    assert document["schema"] == "relativity.scratch-candidate-ir/v1"
    assert document["profile"] == ["poc0", "scratch_workgroup_u32x256_serial_v1"]
    assert [resource["id"] for resource in document["resources"]] == ["r0", "r1"]
    assert [resource["binding"] for resource in document["resources"]] == [0, 1]
    assert document["scratch"] == [{
        "id": "t0", "name": "bins", "element_type": "u32", "rank": 1,
        "extent": 256, "byte_length": 1024, "element_alignment": 4,
        "scope_id": "q0", "address_space": "workgroup",
        "lifetime": "workgroup_execution", "access": "readwrite",
        "initialization": "undefined_then_explicit", "binding": None,
        "allocation_id": None,
        "origin": {"kind": "synthetic", "source_id": SOURCE_ID, "line": 5, "column": None},
        "source_origin": {"kind": "source", "source_id": SOURCE_ID, "line": 5, "column": None},
    }]
    entry = document["entries"][0]
    assert entry["binding_order"] == ["r0", "r1"]
    assert entry["external_effects"] == [
        {"resource_id": "r0", "mode": "write"},
        {"resource_id": "r1", "mode": "read"},
    ]
    assert entry["scratch_effects"] == [
        {"scratch_id": "t0", "mode": "write"},
        {"scratch_id": "t0", "mode": "read"},
    ]
    assert "t0" not in {resource["id"] for resource in document["resources"]}
    assert "t0" not in entry["binding_order"]
    assert all(effect["resource_id"] != "t0" for effect in entry["external_effects"])
