"""TensorIR-v1 Slice 13 static ExecutionGraph and ResourceModel alias join."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    HEADLESS_CONTRACT_ONLY, HEADLESS_EXECUTABLE, UNSUPPORTED,
)
from relativity_kernel_dsl.execution_graph_hazards_v1 import DependencyReasonV1
from relativity_kernel_dsl.execution_graph_v1 import EffectV1, dump_execution_graph_v1
from relativity_kernel_dsl.resource_model_binding_v1 import (
    BindingV1, OpaqueHandleReferenceV1, PhysicalBindingSnapshotV1,
)
from relativity_kernel_dsl.resource_model_execution_graph_v1 import (
    AliasDependencyReasonV1, ResourceModelDependencyEdgeV1,
)
from relativity_kernel_dsl.tensor_execution_graph_v1 import (
    HEADLESS_NOT_EXECUTED, HEADLESS_RECORDING_ONLY,
    TensorExecutionGraphErrorV1, TensorExecutionGraphProjectionV1,
    TensorGraphCapabilityRowV1, TensorGraphValueMapV1,
    derive_tensor_execution_graph_v1, dump_tensor_execution_graph_projection_v1,
    resolve_tensor_execution_graph_aliases_v1,
    validate_tensor_execution_graph_projection_v1,
)
from relativity_kernel_dsl.tensor_ir_v1 import TensorOpcodeV1
from relativity_kernel_dsl.tensor_mlx_source_v1 import (
    dump_tensor_mlx_source_artifact_v1, generate_tensor_mlx_source_v1,
)
from relativity_kernel_dsl.tensor_oracle_v1 import execute_tensor_oracle_v1
from relativity_kernel_dsl.tensor_resource_projection_v1 import (
    TensorResourceRoleV1, dump_tensor_resource_projection_v1,
    project_tensor_resources_v1, validate_tensor_resource_projection_v1,
)
from relativity_kernel_dsl.tensor_router_v1 import (
    SupportedTensorRouteV1, TensorAdapterObservationFactsV1,
    TensorCapabilityCatalogV1, TensorExecutionModeV1, TensorPlatformV1,
    TensorProfileV1, TensorRoutePhaseV1, dump_tensor_route_result_v1,
    TensorRouteClaimsV1, dump_tensor_capability_catalog_v1,
    route_tensor_program_v1,
)
from relativity_kernel_dsl.tensor_shapes_v1 import dump_bound_tensor_program_v1
from relativity_kernel_dsl.tensor_transformer_v1 import build_transformer_fixture_v1
from tests.test_tensor_ir_oracle_v1 import mixed_fixture

ROOT = Path(__file__).resolve().parents[1]
PROFILE = TensorProfileV1.F32_DENSE_RANK_0_4


def _catalog(program, platform=TensorPlatformV1.WINDOWS, available=False):
    module = program.bound_module
    return TensorCapabilityCatalogV1(
        "relativity.tensor-capability-catalog/v1", platform, available,
        program.module_sha256, hashlib.sha256(dump_bound_tensor_program_v1(program)).hexdigest(),
        tuple((opcode, PROFILE) for opcode in TensorOpcodeV1),
        tuple(TensorRoutePhaseV1.PRE_IMPORT for _ in TensorOpcodeV1),
    )


def _case(*, executed=True):
    fixture = build_transformer_fixture_v1()
    oracle = execute_tensor_oracle_v1(fixture.bound_program, fixture.inputs)
    resources = project_tensor_resources_v1(fixture.bound_program, oracle)
    catalog = _catalog(fixture.bound_program)
    route = route_tensor_program_v1(
        fixture.module, fixture.bound_program, catalog,
        TensorExecutionModeV1.STDLIB_REFERENCE_ONLY,
        execute_selected=executed, adapter_inputs=fixture.inputs,
        stdlib_adapter=(lambda *_: oracle) if executed else None,
    )
    result = derive_tensor_execution_graph_v1(
        fixture.bound_program, oracle, resources, catalog, route, None)
    return fixture, oracle, resources, catalog, route, result


def _tir015(call):
    with pytest.raises(TensorExecutionGraphErrorV1) as caught:
        call()
    assert caught.value.diagnostics[0].code == "TIR015"
    assert len(caught.value.diagnostics) == 1
    return caught.value


def test_slice13_records_are_exact_frozen_slotted_and_bind_all_identities():
    fixture, _, resources, _, route, result = _case()
    assert tuple(field.name for field in fields(TensorGraphValueMapV1)) == (
        "value_id", "tensor_resource_id", "producer_node_id",
        "host_input_resource_id", "host_export_resource_ids",
    )
    assert tuple(field.name for field in fields(TensorGraphCapabilityRowV1)) == (
        "node_id", "role", "capability_status", "route_status",
    )
    assert tuple(field.name for field in fields(TensorExecutionGraphProjectionV1)) == (
        "schema", "module_sha256", "program_sha256", "resource_projection_sha256",
        "source_artifact_sha256", "route_decision_sha256", "graph", "resolution",
        "node_value_map", "capability_rows", "resource_model_descriptors",
        "physical_bindings", "planned_unmaterialized_resource_ids",
        "resource_model_alias_resolution", "nonclaims",
    )
    assert result.module_sha256 == fixture.module_sha256
    assert result.program_sha256 == hashlib.sha256(
        dump_bound_tensor_program_v1(fixture.bound_program)).hexdigest()
    assert result.resource_projection_sha256 == hashlib.sha256(
        dump_tensor_resource_projection_v1(resources)).hexdigest()
    assert result.source_artifact_sha256 is None
    assert result.route_decision_sha256 == hashlib.sha256(
        dump_tensor_route_result_v1(route)).hexdigest()
    assert not hasattr(result, "__dict__")
    with pytest.raises(FrozenInstanceError):
        result.schema = "drift"  # type: ignore[misc]


def test_slice13_transformer_exact_resources_nodes_effects_dependencies_counts_and_stages():
    fixture, _, resources, _, _, result = _case()
    module = fixture.module
    tensor_ids = tuple(row.resource_id for row in resources.rows)
    input_names = tuple(x.id.value for x in module.parameters + module.constants)
    input_ids = tuple(f"tensor-host-input:{fixture.module_sha256}:{name}" for name in input_names)
    output_names = tuple(x.value_id.value for x in module.results)
    export_ids = tuple(
        f"tensor-host-export:{fixture.module_sha256}:{ordinal}:{name}"
        for ordinal, name in enumerate(output_names))
    assert tuple(x.id for x in result.graph.resources) == tensor_ids + input_ids + export_ids
    prep_ids = tuple(f"tensor-prep:{name}" for name in input_names)
    op_ids = tuple(f"tensor-op:{x.id.value}" for x in module.operations)
    export_nodes = tuple(f"tensor-export:{i}:{name}" for i, name in enumerate(output_names))
    assert tuple(x.id for x in result.graph.nodes) == prep_ids + op_ids + export_nodes
    assert len(result.graph.resources) == 60
    assert len(result.graph.nodes) == 48

    resource_by_value = {row.value_id.value: row.resource_id for row in resources.rows}
    producer = {name: f"tensor-prep:{name}" for name in input_names}
    for declaration, node in zip(module.parameters + module.constants, result.graph.nodes[:12]):
        name = declaration.id.value
        assert node.kind == "HOST" and node.operation_ref == "tensor/v1/HOST_PREPARE"
        assert node.effects == (EffectV1(input_ids[input_names.index(name)], "READ"),
                                EffectV1(resource_by_value[name], "WRITE"))
        assert node.depends_on == ()
    for operation, node in zip(module.operations, result.graph.nodes[12:34]):
        name = operation.id.value
        operand_names = tuple(dict.fromkeys(x.value for x in operation.operands))
        assert node.kind == "COMPUTE"
        assert node.operation_ref == f"tensor/v1/{operation.opcode.value}"
        assert node.effects == tuple(EffectV1(resource_by_value[x], "READ") for x in operand_names) + (
            EffectV1(resource_by_value[name], "WRITE"),)
        assert node.depends_on == tuple(dict.fromkeys(producer[x] for x in operand_names))
        producer[name] = node.id
    for ordinal, (name, node) in enumerate(zip(output_names, result.graph.nodes[34:])):
        assert node.kind == "HOST" and node.operation_ref == "tensor/v1/HOST_EXPORT"
        assert node.effects == (EffectV1(resource_by_value[name], "READ"),
                                EffectV1(export_ids[ordinal], "WRITE"))
        assert node.depends_on == (producer[name],)
    assert len(result.resolution.stages) == 15
    assert tuple(len(stage.node_ids) for stage in result.resolution.stages) == (
        12, 8, 4, 4, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1)
    assert result.resource_model_alias_resolution.edges == result.resolution.edges
    assert result.resource_model_alias_resolution.stages == result.resolution.stages
    assert not any(isinstance(reason, AliasDependencyReasonV1)
                   for edge in result.resource_model_alias_resolution.edges
                   for reason in edge.reasons)


def test_slice13_capability_rows_are_separate_and_never_change_static_compute_kind():
    fixture, oracle, resources, catalog, direct, result = _case()
    prep_count = len(fixture.module.parameters + fixture.module.constants)
    compute = result.capability_rows[prep_count:prep_count + len(fixture.module.operations)]
    assert all(row.capability_status == HEADLESS_EXECUTABLE for row in compute)
    assert all(row.role == "COMPUTE" for row in compute)
    assert all(node.kind == "COMPUTE" for node in result.graph.nodes[prep_count:prep_count + 22])
    assert all(row.capability_status == HEADLESS_RECORDING_ONLY
               for row in result.capability_rows[:prep_count] + result.capability_rows[prep_count + 22:])

    fallback = route_tensor_program_v1(
        fixture.module, fixture.bound_program, _catalog(fixture.bound_program),
        TensorExecutionModeV1.MLX_THEN_STDLIB_REFERENCE)
    fallback_graph = derive_tensor_execution_graph_v1(fixture.bound_program, oracle, resources, catalog, fallback, None)
    assert all(row.capability_status == HEADLESS_EXECUTABLE
               for row in fallback_graph.capability_rows[prep_count:prep_count + 22])

    unsupported = route_tensor_program_v1(
        fixture.module, fixture.bound_program, _catalog(fixture.bound_program),
        TensorExecutionModeV1.MLX_ONLY)
    unsupported_graph = derive_tensor_execution_graph_v1(
        fixture.bound_program, oracle, resources, catalog, unsupported, None)
    assert all(row.capability_status == UNSUPPORTED
               for row in unsupported_graph.capability_rows[prep_count:prep_count + 22])
    assert direct.selected_route == "STDLIB_REFERENCE"


def test_slice13_mlx_source_only_binds_source_hash_and_is_contract_only_not_execution():
    fixture, oracle, resources, _, _, _ = _case()
    cap = _catalog(fixture.bound_program, TensorPlatformV1.MACOS, True)
    decision = route_tensor_program_v1(
        fixture.module, fixture.bound_program, cap, TensorExecutionModeV1.MLX_ONLY)
    source = generate_tensor_mlx_source_v1(
        fixture.module, fixture.bound_program, cap, decision)
    result = derive_tensor_execution_graph_v1(
        fixture.bound_program, oracle, resources, cap, decision, source)
    prep_count = len(fixture.module.parameters + fixture.module.constants)
    compute = result.capability_rows[prep_count:prep_count + len(fixture.module.operations)]
    assert result.source_artifact_sha256 == hashlib.sha256(
        dump_tensor_mlx_source_artifact_v1(source)).hexdigest()
    assert all(row.capability_status == HEADLESS_CONTRACT_ONLY for row in compute)
    assert all(node.kind == "COMPUTE" for node in result.graph.nodes[prep_count:prep_count + 22])
    assert not source.metadata.mlx_imported and not source.metadata.mlx_executed
    assert validate_tensor_execution_graph_projection_v1(
        fixture.bound_program, oracle, resources, cap, decision, source, result) == ()


def test_correction_l1_graph_join_rejects_dangerous_rehashed_source():
    fixture, oracle, resources, _, _, _ = _case()
    catalog = _catalog(fixture.bound_program, TensorPlatformV1.MACOS, True)
    decision = route_tensor_program_v1(
        fixture.module, fixture.bound_program, catalog, TensorExecutionModeV1.MLX_ONLY)
    source = generate_tensor_mlx_source_v1(
        fixture.module, fixture.bound_program, catalog, decision)
    dangerous = b'import os\nopen("owned", "w")\n'
    forged = replace(source, lowered_python_bytes=dangerous,
                     lowered_python_sha256=hashlib.sha256(dangerous).hexdigest())
    _tir015(lambda: derive_tensor_execution_graph_v1(
        fixture.bound_program, oracle, resources, catalog, decision, forged))


def test_correction_l2_graph_join_rejects_role_forged_projection():
    fixture, oracle, resources, catalog, route, _ = _case()
    forged_row = replace(resources.rows[0], role=TensorResourceRoleV1.RESULT)
    forged = replace(resources, rows=(forged_row, *resources.rows[1:]))
    assert validate_tensor_resource_projection_v1(fixture.bound_program, oracle, forged)
    _tir015(lambda: derive_tensor_execution_graph_v1(
        fixture.bound_program, oracle, forged, catalog, route, None))


def test_slice13_multi_output_and_dead_compute_remain_static_with_not_executed_companion():
    _, program, inputs = mixed_fixture(symbolic=True)
    oracle = execute_tensor_oracle_v1(program, inputs)
    resources = project_tensor_resources_v1(program, oracle)
    cap = _catalog(program)
    route = SupportedTensorRouteV1(
        TensorExecutionModeV1.STDLIB_REFERENCE_ONLY, "STDLIB_REFERENCE",
        "TENSOR_ROUTE_SUPPORTED", "STDLIB_REFERENCE_EXPLICIT",
        program.module_sha256, hashlib.sha256(dump_bound_tensor_program_v1(program)).hexdigest(),
        hashlib.sha256(dump_tensor_capability_catalog_v1(cap)).hexdigest(), False,
        TensorAdapterObservationFactsV1(False, False, False, False, 0),
        (TensorRoutePhaseV1.PRE_IMPORT,),
        TensorRouteClaimsV1(False, False, False, False, False, False, False, False, False),
        None)
    result = derive_tensor_execution_graph_v1(program, oracle, resources, cap, route, None)
    dead_node = next(node for node in result.graph.nodes if node.id == "tensor-op:dead")
    dead_capability = next(row for row in result.capability_rows if row.node_id == dead_node.id)
    assert dead_node.kind == "COMPUTE"
    assert dead_capability.capability_status == HEADLESS_NOT_EXECUTED
    dead_row = next(row for row in resources.rows if row.value_id.value == "dead")
    assert dead_row.binding is None and dead_row.recording_bytes is None
    assert result.planned_unmaterialized_resource_ids == (dead_row.resource_id,)
    assert all(dead_row.resource_id not in {binding.resource_id for binding in snapshot.bindings}
               for snapshot in result.physical_bindings)
    assert tuple(x.id for x in result.graph.nodes if x.id.startswith("tensor-export:")) == tuple(
        f"tensor-export:{i}:{x.value_id.value}" for i, x in enumerate(program.bound_module.results))


@pytest.mark.parametrize("attack", (
    "omit-prep", "reorder-op", "duplicate-export", "operand-effect", "result-write",
    "dependency", "host-resource", "kind", "ref", "capability", "graph-stage",
    "graph-edge", "resource-hash", "route-hash", "alias-hidden", "mutable",
))
def test_slice13_independent_validator_reconstructs_all_attacks_atomically_tir015(attack):
    fixture, oracle, resources, catalog, route, good = _case()
    graph = good.graph; nodes = graph.nodes; caps = good.capability_rows
    if attack == "omit-prep": bad = replace(good, graph=replace(graph, nodes=nodes[1:]))
    elif attack == "reorder-op": bad = replace(good, graph=replace(graph, nodes=nodes[:12] + (nodes[13], nodes[12]) + nodes[14:]))
    elif attack == "duplicate-export":
        clone = replace(
            nodes[-1],
            effects=tuple(EffectV1(effect.resource_id, effect.mode) for effect in nodes[-1].effects),
            origin=type(nodes[-1].origin)(nodes[-1].origin.kind, nodes[-1].origin.source_id,
                                          nodes[-1].origin.line, nodes[-1].origin.column))
        bad_graph = replace(graph)
        object.__setattr__(bad_graph, "nodes", nodes + (clone,))
        bad = replace(good, graph=bad_graph)
    elif attack == "operand-effect": bad = replace(good, graph=replace(graph, nodes=nodes[:12] + (replace(nodes[12], effects=nodes[12].effects[1:]),) + nodes[13:]))
    elif attack == "result-write": bad = replace(good, graph=replace(graph, nodes=nodes[:12] + (replace(nodes[12], effects=nodes[12].effects[:-1]),) + nodes[13:]))
    elif attack == "dependency": bad = replace(good, graph=replace(graph, nodes=nodes[:12] + (replace(nodes[12], depends_on=()),) + nodes[13:]))
    elif attack == "host-resource": bad = replace(good, graph=replace(graph, resources=graph.resources[:-1]))
    elif attack == "kind": bad = replace(good, graph=replace(graph, nodes=(replace(nodes[0], kind="COMPUTE"),) + nodes[1:]))
    elif attack == "ref": bad = replace(good, graph=replace(graph, nodes=nodes[:12] + (replace(nodes[12], operation_ref="tensor/v1/NEG"),) + nodes[13:]))
    elif attack == "capability": bad = replace(good, capability_rows=(replace(caps[0], capability_status=HEADLESS_EXECUTABLE),) + caps[1:])
    elif attack == "graph-stage": bad = replace(good, resolution=replace(good.resolution, stages=tuple(reversed(good.resolution.stages))))
    elif attack == "graph-edge": bad = replace(good, resolution=replace(good.resolution, edges=good.resolution.edges[:-1]))
    elif attack == "resource-hash": bad = replace(good, resource_projection_sha256="0" * 64)
    elif attack == "route-hash": bad = replace(good, route_decision_sha256="0" * 64)
    elif attack == "alias-hidden": bad = replace(good, resource_model_alias_resolution=replace(good.resource_model_alias_resolution, edges=()))
    else: bad = replace(good, capability_rows=list(caps))
    diagnostics = validate_tensor_execution_graph_projection_v1(
        fixture.bound_program, oracle, resources, catalog, route, None, bad)
    assert diagnostics and diagnostics[0].code == "TIR015" and len(diagnostics) == 1


def test_slice13_mutant_overlap_adds_alias_reasons_retains_base_and_zero_empty_adds_none():
    _, _, _, _, _, good = _case()
    descriptors = good.resource_model_descriptors
    snapshots = good.physical_bindings
    # Make the input tensor and first operation result share one authoritative
    # allocation. This adds ALIAS_WAW while preserving EXPLICIT/RAW provenance.
    tensor = snapshots[0]; produced = snapshots[12]
    length = min(tensor.bindings[0].length_bytes, produced.bindings[0].length_bytes)
    root_id = tensor.bindings[0].resource_id; view_id = produced.bindings[0].resource_id
    combined = replace(
        tensor,
        requested_capacity_bytes=max(tensor.requested_capacity_bytes, length),
        bindings=(BindingV1(root_id, 0, length, "slice13-alias", root_id, None),
                  BindingV1(view_id, 0, length, "slice13-alias", root_id, root_id)),
        handle_reference=OpaqueHandleReferenceV1(
            tensor.adapter_id, "recording-tensor-alias", "slice13-overlap"),
    )
    mutated = (combined,) + tuple(s for i, s in enumerate(snapshots) if i not in {0, 12})
    joined = resolve_tensor_execution_graph_aliases_v1(good, descriptors, mutated)
    edge = next(edge for edge in joined.edges
                if edge.source_id == good.graph.nodes[0].id and edge.destination_id == good.graph.nodes[12].id)
    assert type(edge) is ResourceModelDependencyEdgeV1
    assert any(type(r) is DependencyReasonV1 for r in edge.reasons)
    assert any(type(r) is AliasDependencyReasonV1 for r in edge.reasons)
    assert all(reason.overlap_length_bytes > 0 for edge in joined.edges
               for reason in edge.reasons if type(reason) is AliasDependencyReasonV1)


def test_slice13_nonclaims_no_dispatch_and_deterministic_concurrent_fresh_process():
    fixture, oracle, resources, catalog, route, expected = _case()
    payload = dump_tensor_execution_graph_projection_v1(expected)
    lowered = payload.lower()
    assert expected.nonclaims == (
        "NO_MLX_EXECUTION", "NO_MODEL_RUNTIME", "NO_NATIVE_EXECUTION",
        "NO_PERFORMANCE", "NO_UMA", "NO_ZERO_COPY",
    )
    assert b'"dispatch"' not in lowered and b'"mlx_executed":true' not in lowered
    assert validate_tensor_execution_graph_projection_v1(
        fixture.bound_program, oracle, resources, catalog, route, None, expected) == ()
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(lambda _: dump_tensor_execution_graph_projection_v1(
            derive_tensor_execution_graph_v1(fixture.bound_program, oracle, resources, catalog, route, None)), range(24)))
    assert observed == (payload,) * 24
    script = (
        "from tests.test_tensor_execution_graph_v1 import _case;"
        "from relativity_kernel_dsl.tensor_execution_graph_v1 import dump_tensor_execution_graph_projection_v1 as d;"
        "import hashlib;print(hashlib.sha256(d(_case()[5])).hexdigest())")
    env = dict(os.environ); env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
    actual = subprocess.check_output([sys.executable, "-c", script], cwd=ROOT, env=env, text=True).strip()
    assert actual == hashlib.sha256(payload).hexdigest()
    assert dump_execution_graph_v1(expected.graph) == dump_execution_graph_v1(expected.graph)
