"""Contract Slice 1: exact private SegmentedReduce frontend and candidate IR only."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path

import pytest

from relativity_kernel_dsl.segmented_reduce_contract_ir import (
    AccessMode,
    DispatchPolicy,
    EmptyPolicy,
    Layout,
    Order,
    Operator,
    ScalarType,
    SegmentedReduceModuleV1,
    Stage,
    dump_segmented_reduce_module_v1,
    lower_segmented_reduce_module_v1,
)
from relativity_kernel_dsl.segmented_reduce_frontend import parse_segmented_reduce_v1


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ("poc0", "segmented_reduce_csr_f64_add_source_v1")
SOURCE_ID = "segmented-reduce/canonical-v1.rfrk"
SOURCE = """\
field contributions: f64[]
field segment_offsets: u32[]
field segment_sums: f64[]

kernel fmm_segmented_sum_v1(value_count: u32, segment_count: u32):
    segmented_reduce input=contributions offsets=segment_offsets output=segment_sums value_count=value_count segment_count=segment_count type=f64 operator=add identity=0.0 layout=csr_offsets scope=dispatch order=source empty=identity
"""

SHARED_AND_GATE_HASHES = {
    "src/relativity_kernel_dsl/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "src/relativity_kernel_dsl/_ir_model.py": "4c297f923f89f49e77e5cc72d59408a1cd96c973355aab685867178ffa0eab85",
    "src/relativity_kernel_dsl/_ir_validation.py": "63575f0d290da800cef5c71c0684becbe63a366aedbb87eb3f67075fcd17d0b0",
    "src/relativity_kernel_dsl/_ir_dump.py": "49c8816c8601f61ac7d07eb1a883d755e95f5921e23950b7fabc9c5b1b8268b8",
    "src/relativity_kernel_dsl/_ir_codegen_glsl.py": "229d0d1ba2b8705e6ba0b946181173df419ab4ef906157e64b33101d32b9f31d",
    "src/relativity_kernel_dsl/_ir_poc0_adapter.py": "70848d378333083cbab5055af0355b5547c6ce28651e6ef9b5459d5113931cce",
    "tests/test_reduce_core_gate_v1.py": "e14520aa9585c2b471b44732daeb827620839e65cac987e32fbbb25c52df2a42",
    "tests/test_scan_core_gate_v1.py": "5c719fb827add56645387c5558083d264f738b7110c5293fabef592a197b6aa5",
    "tests/test_compact_core_gate_v1.py": "d3327d2a3efdc5c1597939a995f7c5e4102e88ddc1ab20fa758b2b7d8586310f",
}


def _canonical_module() -> SegmentedReduceModuleV1:
    return lower_segmented_reduce_module_v1(
        parse_segmented_reduce_v1(SOURCE, source_id=SOURCE_ID)
    )


def test_canonical_adr_source_parses_exact_three_fields_kernel_parameters_and_statement():
    syntax = parse_segmented_reduce_v1(SOURCE, source_id=SOURCE_ID)

    assert syntax.source_id == SOURCE_ID
    assert syntax.profile == PROFILE
    assert tuple((field.name, field.type, field.line) for field in syntax.fields) == (
        ("contributions", "f64[]", 1),
        ("segment_offsets", "u32[]", 2),
        ("segment_sums", "f64[]", 3),
    )
    assert len(syntax.entries) == 1
    entry = syntax.entries[0]
    assert (entry.name, entry.line) == ("fmm_segmented_sum_v1", 5)
    assert tuple((parameter.name, parameter.type) for parameter in entry.parameters) == (
        ("value_count", "u32"),
        ("segment_count", "u32"),
    )
    assert entry.statement.line == 6
    assert entry.statement.words == (
        ("input", "contributions"),
        ("offsets", "segment_offsets"),
        ("output", "segment_sums"),
        ("value_count", "value_count"),
        ("segment_count", "segment_count"),
        ("type", "f64"),
        ("operator", "add"),
        ("identity", "0.0"),
        ("layout", "csr_offsets"),
        ("scope", "dispatch"),
        ("order", "source"),
        ("empty", "identity"),
    )


@pytest.mark.parametrize(
    "mutated",
    (
        SOURCE.replace("field contributions: f64[]", "field contributions: f32[]"),
        SOURCE.replace("field contributions: f64[]\nfield segment_offsets: u32[]", "field segment_offsets: u32[]\nfield contributions: f64[]"),
        SOURCE.replace("segment_count: u32", "lane_count: u32, segment_count: u32"),
        SOURCE.replace("operator=add identity=0.0", "identity=0.0 operator=add"),
        SOURCE + "kernel extra():\n",
    ),
)
def test_private_frontend_rejects_noncanonical_contract_shapes(mutated: str):
    with pytest.raises(ValueError):
        parse_segmented_reduce_v1(mutated, source_id=SOURCE_ID)


@pytest.mark.parametrize("source_id", ("", "/absolute.rfrk", "C:/absolute.rfrk", "../escape.rfrk", "bad\x00id"))
def test_private_frontend_rejects_unstable_source_ids(source_id: str):
    with pytest.raises(ValueError):
        parse_segmented_reduce_v1(SOURCE, source_id=source_id)


def test_candidate_ir_has_exact_ids_types_effects_semantic_order_origins_and_protocol():
    module = _canonical_module()

    assert type(module) is SegmentedReduceModuleV1
    assert module.profile == PROFILE
    assert module.source_id == SOURCE_ID
    assert module.origin.as_tuple() == ("source", SOURCE_ID, 1, None)
    assert tuple(scope.id for scope in module.scopes) == ("q0",)
    assert module.scopes[0].parent is None
    assert tuple((resource.id, resource.name, resource.element_type, resource.rank) for resource in module.resources) == (
        ("r0", "contributions", ScalarType.F64, 1),
        ("r1", "segment_offsets", ScalarType.U32, 1),
        ("r2", "segment_sums", ScalarType.F64, 1),
    )
    assert tuple(resource.origin.as_tuple() for resource in module.resources) == (
        ("source", SOURCE_ID, 1, None),
        ("source", SOURCE_ID, 2, None),
        ("source", SOURCE_ID, 3, None),
    )

    assert len(module.entries) == 1
    entry = module.entries[0]
    assert (entry.id, entry.name, entry.stage, entry.scope_id) == (
        "e0", "fmm_segmented_sum_v1", Stage.COMPUTE, "q0"
    )
    assert tuple((parameter.id, parameter.name, parameter.type) for parameter in entry.parameters) == (
        ("s0", "value_count", ScalarType.U32),
        ("s1", "segment_count", ScalarType.U32),
    )
    assert all(parameter.origin.as_tuple() == ("source", SOURCE_ID, 5, None) for parameter in entry.parameters)
    assert entry.origin.as_tuple() == ("source", SOURCE_ID, 5, None)
    assert len(entry.body) == 1

    region = entry.body[0]
    assert type(region).__name__ == "SegmentedReduceRegion"
    assert (region.id, region.scope_id) == ("n0", "q0")
    assert (region.input_resource, region.offsets_resource, region.output_resource) == ("r0", "r1", "r2")
    assert (region.value_count.id, region.value_count.symbol_id, region.value_count.type) == (
        "n1", "s0", ScalarType.U32
    )
    assert (region.segment_count.id, region.segment_count.symbol_id, region.segment_count.type) == (
        "n2", "s1", ScalarType.U32
    )
    assert region.origin.as_tuple() == ("source", SOURCE_ID, 6, None)
    assert region.value_count.origin.as_tuple() == ("source", SOURCE_ID, 6, None)
    assert region.segment_count.origin.as_tuple() == ("source", SOURCE_ID, 6, None)
    assert (region.value_type, region.operator, region.identity) == (ScalarType.F64, Operator.ADD, "0.0")
    assert (region.layout, region.scope, region.order, region.empty) == (
        Layout.CSR_OFFSETS, "dispatch", Order.SOURCE, EmptyPolicy.IDENTITY
    )
    expected_effects = (("r0", AccessMode.READ), ("r1", AccessMode.READ), ("r2", AccessMode.WRITE))
    assert tuple((effect.resource_id, effect.mode) for effect in region.effects) == expected_effects
    assert tuple((effect.resource_id, effect.mode) for effect in entry.effects) == expected_effects
    assert region.resource_order == entry.resource_order == ("r0", "r1", "r2")
    assert entry.protocol.dispatch_symbol is None
    assert entry.protocol.policy is DispatchPolicy.FIXED_ONE_WORKGROUP
    assert entry.protocol.workgroups == (1, 1, 1)
    assert entry.protocol.local_size == (64, 1, 1)
    assert entry.protocol.active_invocation == (0, 0, 0)
    assert not hasattr(module, "functions")


@pytest.mark.parametrize(
    "value_count,segment_count,offsets,spans",
    (
        (0, 0, (0,), ()),
        (0, 3, (0, 0, 0, 0), ((0, 0), (0, 0), (0, 0))),
        (4, 3, (0, 2, 2, 4), ((0, 2), (2, 2), (2, 4))),
        (3, 1, (0, 3), ((0, 3),)),
    ),
)
def test_canonical_csr_examples_are_described_structurally_only(
    value_count: int,
    segment_count: int,
    offsets: tuple[int, ...],
    spans: tuple[tuple[int, int], ...],
):
    region = _canonical_module().entries[0].body[0]

    assert region.layout is Layout.CSR_OFFSETS
    assert region.order is Order.SOURCE
    assert region.empty is EmptyPolicy.IDENTITY
    assert len(offsets) == segment_count + 1
    assert offsets[0] == 0 and offsets[-1] == value_count
    assert tuple(zip(offsets, offsets[1:])) == spans


def test_candidate_records_are_frozen_slotted_exact_tuples_and_dump_is_canonical_json():
    module = _canonical_module()
    entry = module.entries[0]
    region = entry.body[0]
    records = (
        module,
        *module.scopes,
        *module.resources,
        entry,
        *entry.parameters,
        region,
        region.value_count,
        region.segment_count,
        *region.effects,
        entry.protocol,
        module.origin,
    )
    assert all(not hasattr(record, "__dict__") for record in records)
    assert all(type(value) is tuple for value in (
        module.profile, module.scopes, module.resources, module.entries,
        entry.parameters, entry.body, entry.effects, entry.resource_order,
        region.effects, region.resource_order,
    ))
    with pytest.raises(FrozenInstanceError):
        module.source_id = "forged.rfrk"
    with pytest.raises(FrozenInstanceError):
        region.identity = "-0.0"

    first = dump_segmented_reduce_module_v1(module)
    second = dump_segmented_reduce_module_v1(_canonical_module())
    assert first == second
    assert first.endswith("\n") and "NaN" not in first and "Infinity" not in first
    decoded = json.loads(first)
    assert tuple(decoded) == ("schema", "profile", "source_id", "origin", "scopes", "resources", "entries")
    assert decoded["schema"] == "relativity.segmented-reduce-candidate-ir/v1"
    assert [resource["id"] for resource in decoded["resources"]] == ["r0", "r1", "r2"]
    dumped_region = decoded["entries"][0]["body"][0]
    assert dumped_region["kind"] == "segmented_reduce"
    assert [dumped_region["id"], dumped_region["value_count"]["id"], dumped_region["segment_count"]["id"]] == ["n0", "n1", "n2"]
    assert json.dumps(decoded, ensure_ascii=True, allow_nan=False, indent=2, separators=(",", ": ")) + "\n" == first


def test_shared_typed_ir_backend_adapter_package_and_historical_gates_are_unchanged():
    observed = {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        for path in SHARED_AND_GATE_HASHES
    }
    assert observed == SHARED_AND_GATE_HASHES
