"""LayoutIR HEADLESS Slice 8: derived physical ExecutionGraph contract."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace
import hashlib

import pytest

from relativity_kernel_dsl import _ir_model as M
from relativity_kernel_dsl.execution_graph_hazards_v1 import DependencyReasonV1
from relativity_kernel_dsl.execution_graph_v1 import (
    EffectV1, ExecutionGraphV1, NodeV1, Origin, ResourceDeclV1,
    dump_execution_graph_v1,
)
from relativity_kernel_dsl.layout_execution_graph_v1 import (
    HEADLESS_CONTRACT_ONLY,
    DerivedLayoutGraphV1,
    LayoutExecutionGraphErrorV1,
    LayoutGraphNodeEvidenceV1,
    derive_layout_execution_graph_v1,
    dump_derived_layout_graph_v1,
    validate_derived_layout_graph_v1,
)
from relativity_kernel_dsl.layout_ir_v1 import (
    FieldBundleV1, IndexDomainV1, LayoutIRModuleV1, StandaloneFieldV1,
    StaticExtentV1, resolve_layout_domains_v1,
)
from relativity_kernel_dsl.layout_physical_plan_v1 import (
    BundleLayoutRequestV1, StandaloneLayoutRequestV1, plan_physical_layout_v1,
)
from relativity_kernel_dsl.layout_resource_projection_v1 import project_layout_resources_v1
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.resource_model_binding_v1 import BindingV1
from relativity_kernel_dsl.typed_ir import dump_module, lower_module, validate_module


SOURCE = """\
field src: vec3[]
field dst: vec4[]
field count_field: i32[]
kernel vector(n: i32, offset: vec3):
    for i in range(n):
        dst[i] = vec4(src[i] + offset, 1.0)
"""
LAYOUTS = ("DENSE", "SOA", "AOS", "MORTON_SOA", "MORTON_AOS")
EXTENTS = (0, 1, 3, 65)


def _fixture(extent: int, layout_name: str):
    module = lower_module(parse(SOURCE), source_id="layout_slice8.rfrk")
    assert validate_module(module) == ()
    typed_before = dump_module(module)
    domain = (IndexDomainV1("particles", StaticExtentV1(extent), extent),)
    if layout_name == "DENSE":
        layout_ir = LayoutIRModuleV1(
            "relativity.layout-ir/v1", hashlib.sha256(typed_before.encode()).hexdigest(),
            domain, (), tuple(StandaloneFieldV1(M.ResourceId(f"r{i}"), "particles") for i in range(3)), (),
        )
        requests = tuple(StandaloneLayoutRequestV1(M.ResourceId(f"r{i}"), "DENSE") for i in range(3))
        keys = None
    else:
        layout_ir = LayoutIRModuleV1(
            "relativity.layout-ir/v1", hashlib.sha256(typed_before.encode()).hexdigest(),
            domain,
            (FieldBundleV1("particle_io", "particles", (
                ("position", M.ResourceId("r0")), ("output", M.ResourceId("r1")))),),
            (StandaloneFieldV1(M.ResourceId("r2"), "particles"),), (),
        )
        requests = (
            BundleLayoutRequestV1("particle_io", layout_name),
            StandaloneLayoutRequestV1(M.ResourceId("r2"), "DENSE"),
        )
        keys = tuple((index * 17) % 5 for index in range(extent)) if layout_name.startswith("MORTON") else None
    resolved = resolve_layout_domains_v1(layout_ir, module, M.EntryId("e0"), ())
    plan = plan_physical_layout_v1(module, layout_ir, resolved, requests, keys)
    projection = project_layout_resources_v1(module, M.EntryId("e0"), (), layout_ir, resolved, plan)
    result = derive_layout_execution_graph_v1(
        module, M.EntryId("e0"), (), layout_ir, resolved, plan, projection)
    assert dump_module(module) == typed_before
    return module, layout_ir, resolved, plan, projection, result, typed_before


def _derive(case, *, plan=None, projection=None):
    module, layout_ir, resolved, original_plan, original_projection, _, _ = case
    return derive_layout_execution_graph_v1(
        module, M.EntryId("e0"), (), layout_ir, resolved,
        original_plan if plan is None else plan,
        original_projection if projection is None else projection,
    )


def _assert_lay(code: str, call):
    with pytest.raises(LayoutExecutionGraphErrorV1) as caught:
        call()
    assert caught.value.diagnostics[0].code == code
    return caught.value


def _logical_input(resource_id: str) -> str:
    return f"logical-host:{resource_id}:v0"


def _logical_output(resource_id: str) -> str:
    return f"logical-host:{resource_id}:v1"


def test_slice8_records_are_exact_frozen_slotted_and_base_schema_is_unchanged():
    assert tuple(field.name for field in fields(LayoutGraphNodeEvidenceV1)) == (
        "node_id", "role", "capability_status", "zero_runtime_operation")
    assert tuple(field.name for field in fields(DerivedLayoutGraphV1)) == (
        "schema", "entry_id", "typed_ir_sha256", "physical_plan_identity",
        "graph", "resolution", "node_evidence")
    result = _fixture(1, "SOA")[5]
    assert not hasattr(result, "__dict__")
    assert result.graph.schema == "relativity.execution-graph/v1"
    assert not hasattr(result.graph, "capability_statuses")
    with pytest.raises(FrozenInstanceError):
        result.schema = "drift"  # type: ignore[misc]


@pytest.mark.parametrize("extent", EXTENTS)
@pytest.mark.parametrize("layout_name", LAYOUTS)
def test_slice8_five_layouts_exact_resources_nodes_effects_dependencies_and_stages(extent, layout_name):
    module, _, _, plan, projection, result, typed_before = _fixture(extent, layout_name)
    graph = result.graph
    input_ids = tuple(_logical_input(access.resource_id.value) for access in plan.accesses)
    output_ids = (_logical_output("r1"),)
    physical_ids = tuple(buffer.id for buffer in plan.buffers)
    assert tuple(resource.id for resource in graph.resources) == input_ids + output_ids + physical_ids
    assert tuple(node.id for node in graph.nodes) == ("layout_pack", "layout_compute", "layout_unpack")
    pack, compute, unpack = graph.nodes
    assert (pack.kind, compute.kind, unpack.kind) == ("HOST", "COMPUTE", "HOST")
    assert (pack.operation_ref, compute.operation_ref, unpack.operation_ref) == (
        "layout/v1/pack", "layout/v1/compute/e0", "layout/v1/unpack")
    assert pack.depends_on == ()
    assert compute.depends_on == ("layout_pack",)
    assert unpack.depends_on == ("layout_compute",)
    assert pack.effects == (
        tuple(EffectV1(resource_id, "READ") for resource_id in input_ids)
        + tuple(EffectV1(resource_id, "WRITE") for resource_id in physical_ids)
    )
    assert compute.effects == tuple(EffectV1(
        effect.buffer_id,
        {M.AccessMode.READ: "READ", M.AccessMode.WRITE: "WRITE", M.AccessMode.READWRITE: "READ_WRITE"}[effect.mode],
    ) for effect in projection.physical_effects)
    output_access = next(access for access in plan.accesses if access.resource_id == M.ResourceId("r1"))
    expected_unpack = [EffectV1(output_access.buffer_id, "READ")]
    if output_access.permutation is not None:
        expected_unpack.append(EffectV1(output_access.permutation.physical_to_logical_buffer_id, "READ"))
    expected_unpack.append(EffectV1(_logical_output("r1"), "WRITE"))
    assert unpack.effects == tuple(expected_unpack)
    assert tuple(stage.node_ids for stage in result.resolution.stages) == (
        ("layout_pack",), ("layout_compute",), ("layout_unpack",))
    assert result.node_evidence == tuple(LayoutGraphNodeEvidenceV1(
        node_id, role, HEADLESS_CONTRACT_ONLY, extent == 0)
        for node_id, role in (("layout_pack", "PACK"), ("layout_compute", "COMPUTE"),
                              ("layout_unpack", "UNPACK")))
    assert dump_module(module) == typed_before


def test_slice8_aos_compute_is_read_write_and_morton_metadata_ownership_is_exact():
    _, _, _, plan, _, result, _ = _fixture(3, "MORTON_AOS")
    pack, compute, unpack = result.graph.nodes
    permutation = plan.accesses[0].permutation
    payload = next(buffer.id for buffer in plan.buffers if buffer.layout == "MORTON_AOS")
    assert EffectV1(payload, "READ_WRITE") in compute.effects
    assert EffectV1(permutation.logical_to_physical_buffer_id, "READ") in compute.effects
    assert EffectV1(permutation.physical_to_logical_buffer_id, "READ") not in compute.effects
    assert EffectV1(permutation.logical_to_physical_buffer_id, "WRITE") in pack.effects
    assert EffectV1(permutation.physical_to_logical_buffer_id, "WRITE") in pack.effects
    assert EffectV1(permutation.physical_to_logical_buffer_id, "READ") in unpack.effects
    assert EffectV1(permutation.logical_to_physical_buffer_id, "READ") not in unpack.effects


def test_slice8_no_permutation_has_no_metadata_effects_and_exact_hazard_provenance():
    _, _, _, plan, _, result, _ = _fixture(3, "SOA")
    assert all(buffer.layout != "PERMUTATION_U32" for buffer in plan.buffers)
    assert all("permutation" not in effect.resource_id for node in result.graph.nodes for effect in node.effects)
    edges = {(edge.source_id, edge.destination_id): edge for edge in result.resolution.edges}
    assert tuple(reason.kind for reason in edges[("layout_pack", "layout_compute")].reasons)[0] == "EXPLICIT"
    assert DependencyReasonV1("EXPLICIT", None) in edges[("layout_compute", "layout_unpack")].reasons
    output_buffer = next(access.buffer_id for access in plan.accesses if access.resource_id == M.ResourceId("r1"))
    assert DependencyReasonV1("RAW", output_buffer) in edges[("layout_compute", "layout_unpack")].reasons
    assert DependencyReasonV1("RAW", output_buffer) in edges[("layout_pack", "layout_unpack")].reasons


def test_slice8_zero_extent_keeps_structure_but_only_companion_marks_static_no_ops():
    result = _fixture(0, "MORTON_SOA")[5]
    assert len(result.graph.nodes) == 3
    assert all(row.zero_runtime_operation is True for row in result.node_evidence)
    assert all(row.capability_status == HEADLESS_CONTRACT_ONLY for row in result.node_evidence)
    graph_json = dump_execution_graph_v1(result.graph)
    assert "zero_runtime_operation" not in graph_json
    assert "dispatch" not in dump_derived_layout_graph_v1(result).lower()


@pytest.mark.parametrize("attack", (
    "omit_pack", "omit_unpack", "omit_metadata", "dependency", "hide_write",
    "kind", "capability", "role", "forged_graph", "forged_stages",
))
def test_slice8_validator_reconstructs_and_rejects_transform_graph_forgery_lay017(attack):
    case = _fixture(3, "MORTON_SOA")
    result = case[5]
    graph = result.graph
    evidence = result.node_evidence
    resolution = result.resolution
    if attack == "omit_pack":
        bad = replace(result, graph=replace(graph, nodes=graph.nodes[1:]))
    elif attack == "omit_unpack":
        bad = replace(result, graph=replace(graph, nodes=graph.nodes[:-1]))
    elif attack == "omit_metadata":
        pack = graph.nodes[0]
        effects = tuple(e for e in pack.effects if "logical_to_physical" not in e.resource_id)
        bad = replace(result, graph=replace(graph, nodes=(replace(pack, effects=effects),) + graph.nodes[1:]))
    elif attack == "dependency":
        bad_compute = replace(graph.nodes[1], depends_on=())
        bad = replace(result, graph=replace(graph, nodes=(graph.nodes[0], bad_compute, graph.nodes[2])))
    elif attack == "hide_write":
        pack = graph.nodes[0]
        bad_effect = replace(pack.effects[-1], mode="READ")
        bad = replace(result, graph=replace(graph, nodes=(replace(pack, effects=pack.effects[:-1] + (bad_effect,)),) + graph.nodes[1:]))
    elif attack == "kind":
        bad = replace(result, graph=replace(graph, nodes=(replace(graph.nodes[0], kind="COMPUTE"),) + graph.nodes[1:]))
    elif attack == "capability":
        bad = replace(result, node_evidence=(replace(evidence[0], capability_status="HEADLESS_EXECUTABLE"),) + evidence[1:])
    elif attack == "role":
        bad = replace(result, node_evidence=(replace(evidence[0], role="COMPUTE"),) + evidence[1:])
    elif attack == "forged_graph":
        bad = replace(result, graph=replace(graph, resources=tuple(reversed(graph.resources))))
    else:
        bad = replace(result, resolution=replace(resolution, stages=tuple(reversed(resolution.stages))))
    _assert_lay("LAY017", lambda: validate_derived_layout_graph_v1(
        bad, case[0], M.EntryId("e0"), (), case[1], case[2], case[3], case[4]))


@pytest.mark.parametrize("attack", ("projection", "descriptor", "binding", "plan"))
def test_slice8_rejects_stale_projection_descriptors_bindings_or_plan(attack):
    case = _fixture(3, "SOA")
    plan, projection = case[3], case[4]
    if attack == "projection":
        bad_projection = replace(projection, physical_effects=projection.physical_effects[:-1])
        _assert_lay("LAY011", lambda: _derive(case, projection=bad_projection))
    elif attack == "descriptor":
        bad_projection = replace(projection, logical_descriptors=projection.logical_descriptors[:-1])
        _assert_lay("LAY016", lambda: _derive(case, projection=bad_projection))
    elif attack == "binding":
        bad_projection = replace(projection, physical_bindings=projection.physical_bindings[:-1])
        _assert_lay("LAY016", lambda: _derive(case, projection=bad_projection))
    else:
        bad_plan = replace(plan, resolution_sha256="0" * 64)
        _assert_lay("LAY011", lambda: _derive(case, plan=bad_plan))


def test_slice8_rejects_nested_alias_source_target_and_does_not_mutate_logical_graph_or_typedir():
    case = _fixture(3, "AOS")
    module, projection = case[0], case[4]
    logical_graph = ExecutionGraphV1(
        "relativity.execution-graph/v1",
        (ResourceDeclV1("logical", "Logical", Origin("test", "logical.rfrk", 1, 1)),),
        (NodeV1("logical_compute", "Logical", "COMPUTE", "logical/vector",
                (EffectV1("logical", "READ_WRITE"),), (), None,
                Origin("test", "logical.rfrk", 2, 1)),),
    )
    logical_before = dump_execution_graph_v1(logical_graph)
    typed_before = dump_module(module)
    snapshot = projection.physical_bindings[0]
    aliased_binding = BindingV1(
        snapshot.bindings[0].resource_id, snapshot.bindings[0].offset_bytes,
        snapshot.bindings[0].length_bytes, None, None, None)
    object.__setattr__(snapshot, "bindings", (aliased_binding, aliased_binding))
    _assert_lay("LAY016", lambda: _derive(case, projection=projection))
    assert dump_execution_graph_v1(logical_graph) == logical_before
    assert dump_module(module) == typed_before


def test_slice8_dump_and_independent_reconstruction_are_deterministic_under_concurrency():
    case = _fixture(65, "MORTON_AOS")
    expected = case[5]
    expected_dump = dump_derived_layout_graph_v1(expected)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(lambda _: _derive(case), range(64)))
    assert set(results) == {expected}
    assert {dump_derived_layout_graph_v1(item) for item in results} == {expected_dump}
    rebuilt = derive_layout_execution_graph_v1(
        case[0], M.EntryId("e0"), (), case[1], case[2], case[3], case[4])
    assert rebuilt == expected
    assert validate_derived_layout_graph_v1(
        rebuilt, case[0], M.EntryId("e0"), (), case[1], case[2], case[3], case[4]) is rebuilt
