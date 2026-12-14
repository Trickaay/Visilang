"""ExecutionGraph resolver Slice 10: real Scan-v1 BVH n=3 shadow graph."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
import hashlib
import json
from pathlib import Path

import pytest

from relativity_kernel_dsl.execution_graph_bvh_scan_shadow_v1 import (
    BVHScanShadowEvidenceV1,
    BVHScanShadowV1,
    SourceIdentityV1,
    build_bvh_scan_shadow_v1,
    validate_bvh_scan_shadow_v1,
)
from relativity_kernel_dsl.execution_graph_capabilities_v1 import (
    HEADLESS_CONTRACT_ONLY,
    HEADLESS_EXECUTABLE,
    S4_CAPABILITY_CATALOG_V1,
    classify_and_measure_execution_graph_v1,
    dump_resolution_telemetry_v1,
)
from relativity_kernel_dsl.execution_graph_hazards_v1 import derive_dependency_edges_v1
from relativity_kernel_dsl.execution_graph_resolver_v1 import resolve_execution_graph_v1
from relativity_kernel_dsl.execution_graph_v1 import (
    EffectV1,
    ExecutionGraphV1,
    NodeV1,
    Origin,
    dump_execution_graph_v1,
)

ROOT = Path(__file__).resolve().parents[1]
HASHES = {
    "scene-source": (
        "src/relativity_kernel_dsl/kernels/bvh_pipeline_reduce_v1.rfrk",
        "5c4f1285488583b70c07b3e1bc5d6e99b87b55a3a2cc5acc4ddc7137a7049882",
    ),
    "scan-source": (
        "src/relativity_kernel_dsl/kernels/bvh_pipeline_scan_v1.rfrk",
        "e72773a3a03c5e37ca2ef574acc201d0682cea90a906c653d7537d89ef7d22e9",
    ),
    "downstream-source": (
        "src/relativity_kernel_dsl/kernels/bvh_pipeline_scan_v1_downstream.rfrk",
        "62a92c803a045ffb0ad79d53b617a4aff492aab5e159cb16c1edd62cd69f184e",
    ),
    "compiler": (
        "src/relativity_kernel_dsl/bvh_scan_v1.py",
        "6033baa196276b283b72e7c9bd0a369464ca14413cf79bfdbdc2cdc5adbc4d12",
    ),
    "host": (
        "src/relativity_kernel_dsl/gpu_bvh_pipeline_scan_v1.py",
        "24edfc6a9578d9107483dc8df16d16b3a9101201c257150a4db6184972f15395",
    ),
    "inherited-host": (
        "src/relativity_kernel_dsl/gpu_bvh_pipeline_reduce_v1.py",
        "447bdcc2d782ce1bb79f13271a50eb5a2ef85485663466e8b3df33fa1f74a133",
    ),
}
RESOURCE_IDS = (
    "positions", "bounds_min", "bounds_max", "morton", "morton_tmp",
    "prim_index", "prim_index_tmp", "hist", "prefix", "bvh_bmin",
    "bvh_bmax", "bvh_left", "bvh_right", "bvh_escape",
)
NODE_IDS = (
    "upload_positions", "scene_bounds", "read_scene_bounds", "morton_encode",
    *tuple(f"digit{d}_{suffix}" for d in range(4)
           for suffix in ("histogram", "scan", "prefix_validation", "scatter")),
    "karras_build", "init_leaves",
    *tuple(f"bounds_build_iter{i}" for i in range(5)),
    "seed_escape",
    *tuple(f"escape_index_iter{i}" for i in range(5)),
)


def _effects(*pairs: tuple[str, str]) -> tuple[EffectV1, ...]:
    return tuple(EffectV1(resource, mode) for resource, mode in pairs)


def _expected_effects() -> dict[str, tuple[EffectV1, ...]]:
    result = {
        "upload_positions": _effects(("positions", "WRITE")),
        "scene_bounds": _effects(
            ("positions", "READ"), ("bounds_min", "READ_WRITE"),
            ("bounds_max", "READ_WRITE")
        ),
        "read_scene_bounds": _effects(("bounds_min", "READ"), ("bounds_max", "READ")),
        "morton_encode": _effects(
            ("positions", "READ"), ("morton", "READ_WRITE"),
            ("prim_index", "READ_WRITE")
        ),
        "karras_build": _effects(
            ("morton", "READ"), ("bvh_left", "READ_WRITE"),
            ("bvh_right", "READ_WRITE")
        ),
        "init_leaves": _effects(
            ("bvh_left", "READ_WRITE"), ("bvh_right", "READ_WRITE")
        ),
        "seed_escape": _effects(("bvh_escape", "WRITE")),
    }
    for digit in range(4):
        current = digit % 2
        code_in = ("morton", "morton_tmp")[current]
        code_out = ("morton_tmp", "morton")[current]
        index_in = ("prim_index", "prim_index_tmp")[current]
        index_out = ("prim_index_tmp", "prim_index")[current]
        result[f"digit{digit}_histogram"] = _effects(
            ("hist", "READ_WRITE"), (code_in, "READ")
        )
        result[f"digit{digit}_scan"] = _effects(
            ("hist", "READ"), ("prefix", "READ_WRITE")
        )
        result[f"digit{digit}_prefix_validation"] = _effects(
            ("hist", "READ"), ("prefix", "READ")
        )
        result[f"digit{digit}_scatter"] = _effects(
            (code_in, "READ"), ("prefix", "READ_WRITE"),
            (code_out, "READ_WRITE"), (index_out, "READ_WRITE"),
            (index_in, "READ"),
        )
    bounds = _effects(
        ("bvh_left", "READ"), ("prim_index", "READ"), ("positions", "READ"),
        ("bvh_bmin", "READ_WRITE"), ("bvh_bmax", "READ_WRITE"),
        ("bvh_right", "READ"),
    )
    escape = _effects(
        ("bvh_left", "READ"), ("bvh_right", "READ"),
        ("bvh_escape", "READ_WRITE"),
    )
    for iteration in range(5):
        result[f"bounds_build_iter{iteration}"] = bounds
        result[f"escape_index_iter{iteration}"] = escape
    return result


def _expected_operation_refs() -> dict[str, str]:
    refs = {node_id: "s4/execution-scope-v1" for node_id in NODE_IDS}
    refs["scene_bounds"] = refs["read_scene_bounds"] = "s4/reduce-v1"
    for digit in range(4):
        refs[f"digit{digit}_scan"] = "s4/scan-v1"
        refs[f"digit{digit}_prefix_validation"] = "s4/scan-v1"
    return refs


def _independent_edges(graph: ExecutionGraphV1):
    resource_order = {resource.id: index for index, resource in enumerate(graph.resources)}
    modes = {node.id: {effect.resource_id: effect.mode for effect in node.effects}
             for node in graph.nodes}
    reasons_by_pair: dict[tuple[str, str], set[tuple[str, str | None]]] = {}
    for destination in graph.nodes:
        for source_id in destination.depends_on:
            reasons_by_pair.setdefault((source_id, destination.id), set()).add(("EXPLICIT", None))
    for later_index, later in enumerate(graph.nodes):
        for earlier in graph.nodes[:later_index]:
            for resource in graph.resources:
                left = modes[earlier.id].get(resource.id)
                right = modes[later.id].get(resource.id)
                if left in {"WRITE", "READ_WRITE"} and right in {"READ", "READ_WRITE"}:
                    reasons_by_pair.setdefault((earlier.id, later.id), set()).add(("RAW", resource.id))
                if left in {"READ", "READ_WRITE"} and right in {"WRITE", "READ_WRITE"}:
                    reasons_by_pair.setdefault((earlier.id, later.id), set()).add(("WAR", resource.id))
                if left in {"WRITE", "READ_WRITE"} and right in {"WRITE", "READ_WRITE"}:
                    reasons_by_pair.setdefault((earlier.id, later.id), set()).add(("WAW", resource.id))
    node_order = {node.id: index for index, node in enumerate(graph.nodes)}
    reason_rank = {"EXPLICIT": 0, "RAW": 1, "WAR": 2, "WAW": 3}
    pairs = sorted(reasons_by_pair, key=lambda pair: (node_order[pair[1]], node_order[pair[0]]))
    return tuple(
        (source, destination, tuple(sorted(
            reasons_by_pair[(source, destination)],
            key=lambda item: (reason_rank[item[0]], -1 if item[1] is None else resource_order[item[1]]),
        )))
        for source, destination in pairs
    )


def test_builder_validates_exact_current_inputs_before_constructing(monkeypatch):
    observed = []
    original = Path.read_bytes

    def recording_read(path):
        observed.append(Path(path).resolve())
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", recording_read)
    shadow = build_bvh_scan_shadow_v1()
    assert type(shadow) is BVHScanShadowV1
    assert tuple(observed[:6]) == tuple((ROOT / HASHES[role][0]).resolve() for role in HASHES)
    assert tuple((row.role, row.path, row.sha256) for row in shadow.evidence.source_identities) == tuple(
        (role, *HASHES[role]) for role in HASHES
    )
    for role, (path, digest) in HASHES.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, role

    original_digest = HASHES["host"][1]
    monkeypatch.setattr(
        "relativity_kernel_dsl.execution_graph_bvh_scan_shadow_v1._EXPECTED_SOURCE_IDENTITIES",
        (*shadow.evidence.source_identities[:-1], SourceIdentityV1("host", HASHES["host"][0], "0" * 64)),
    )
    with pytest.raises(ValueError, match="host source identity mismatch"):
        build_bvh_scan_shadow_v1()
    assert original_digest != "0" * 64


def test_exact_33_nodes_14_physical_resources_and_real_recording_order():
    shadow = build_bvh_scan_shadow_v1()
    graph = shadow.graph
    assert tuple(resource.id for resource in graph.resources) == RESOURCE_IDS
    assert tuple(node.id for node in graph.nodes) == NODE_IDS
    assert len(graph.nodes) == 33 and shadow.evidence.n == 3 and shadow.evidence.n2 == 5
    assert all(node.kind == ("HOST" if node.id in {
        "upload_positions", "read_scene_bounds", "seed_escape",
        *(f"digit{d}_prefix_validation" for d in range(4)),
    } else "COMPUTE") for node in graph.nodes)
    assert not any(
        token in (node.id + node.display_name + node.operation_ref).lower()
        for node in graph.nodes for token in ("render", "debug", "download_nodes", "raytrace")
    )
    dispatch_order = (
        "scene_bounds", "morton_encode",
        *tuple(name for _ in range(4) for name in (
            "radix_histogram_pass", "radix_bucket_offsets_scan_v1", "radix_scatter_pass"
        )),
        "karras_build", "init_leaves", *("bounds_build_iter",) * 5,
        *("escape_index_iter",) * 5,
    )
    comparable = tuple(node.display_name for node in graph.nodes if node.kind == "COMPUTE")
    assert comparable == dispatch_order


def test_every_effect_ping_pong_role_iteration_and_explicit_host_phase_edge_is_exact():
    graph = build_bvh_scan_shadow_v1().graph
    expected_effects = _expected_effects()
    assert {node.id: node.effects for node in graph.nodes} == expected_effects
    assert {node.id: node.operation_ref for node in graph.nodes} == _expected_operation_refs()
    assert {node.id: node.depends_on for node in graph.nodes if node.depends_on} == {
        "read_scene_bounds": ("scene_bounds",),
        "morton_encode": ("read_scene_bounds",),
        "seed_escape": ("bounds_build_iter4",),
    }
    assert tuple(node.id for node in graph.nodes if node.id.startswith("bounds_build_iter")) == tuple(
        f"bounds_build_iter{i}" for i in range(5)
    )
    assert tuple(node.id for node in graph.nodes if node.id.startswith("escape_index_iter")) == tuple(
        f"escape_index_iter{i}" for i in range(5)
    )


def test_edges_are_independently_legal_and_resolution_is_exactly_33_singletons():
    shadow = build_bvh_scan_shadow_v1()
    graph = shadow.graph
    expected = _independent_edges(graph)
    actual = tuple(
        (edge.source_id, edge.destination_id,
         tuple((reason.kind, reason.resource_id) for reason in edge.reasons))
        for edge in shadow.capability_resolution.resolution.edges
    )
    assert actual == expected
    assert shadow.capability_resolution.resolution.edges == derive_dependency_edges_v1(graph)
    assert shadow.capability_resolution.resolution == resolve_execution_graph_v1(graph)
    assert tuple(stage.node_ids for stage in shadow.capability_resolution.resolution.stages) == tuple(
        (node_id,) for node_id in NODE_IDS
    )
    stage_of = {node_id: index for index, (node_id,) in enumerate(
        stage.node_ids for stage in shadow.capability_resolution.resolution.stages
    )}
    assert all(stage_of[edge.source_id] < stage_of[edge.destination_id]
               for edge in shadow.capability_resolution.resolution.edges)


def test_exact_static_telemetry_and_catalog_statuses_cannot_change_edges_or_stages():
    shadow = build_bvh_scan_shadow_v1()
    result = shadow.capability_resolution
    assert tuple((row.node_id, row.status) for row in result.classifications) == tuple(
        (node_id, HEADLESS_EXECUTABLE if _expected_operation_refs()[node_id] in {
            "s4/reduce-v1", "s4/scan-v1"
        } else HEADLESS_CONTRACT_ONLY)
        for node_id in NODE_IDS
    )
    assert not result.diagnostics
    telemetry = result.telemetry
    assert (telemetry.node_count, telemetry.resource_count, telemetry.edge_count,
            telemetry.stage_count, telemetry.nodes_per_stage) == (
        33, 14, 186, 33, (1,) * 33,
    )
    assert len(_independent_edges(shadow.graph)) == 186
    assert tuple((row.name, row.count) for row in telemetry.reason_counts) == (
        ("RAW", 200), ("WAR", 114), ("WAW", 79), ("EXPLICIT", 3),
    )
    assert tuple((row.name, row.count) for row in telemetry.node_kind_counts) == (
        ("COMPUTE", 26), ("RENDER", 0), ("HOST", 7),
    )
    assert tuple((row.name, row.count) for row in telemetry.status_counts) == (
        (HEADLESS_EXECUTABLE, 10), (HEADLESS_CONTRACT_ONLY, 23), ("UNSUPPORTED", 0),
    )
    assert telemetry.legacy_candidate_ids == ()
    expected_effects = _expected_effects()
    host_ids = {
        "upload_positions", "read_scene_bounds", "seed_escape",
        *(f"digit{digit}_prefix_validation" for digit in range(4)),
    }
    expected_participants = tuple(
        (
            resource_id,
            tuple(node_id for node_id in NODE_IDS for effect in expected_effects[node_id]
                  if effect.resource_id == resource_id and effect.mode in {"READ", "READ_WRITE"}),
            tuple(node_id for node_id in NODE_IDS for effect in expected_effects[node_id]
                  if effect.resource_id == resource_id and effect.mode in {"WRITE", "READ_WRITE"}),
        )
        for resource_id in RESOURCE_IDS
    )
    assert tuple(
        (row.resource_id, row.reader_node_ids, row.writer_node_ids)
        for row in telemetry.resource_participants
    ) == expected_participants
    assert tuple(
        (row.has_host_reader, row.has_host_writer) for row in telemetry.resource_participants
    ) == tuple(
        (any(node_id in host_ids for node_id in readers),
         any(node_id in host_ids for node_id in writers))
        for _, readers, writers in expected_participants
    )
    assert shadow.evidence.telemetry_sha256 == hashlib.sha256(
        dump_resolution_telemetry_v1(telemetry).encode("ascii")
    ).hexdigest()
    assert shadow.evidence.telemetry_sha256 == "29258fc681d87732b38f82171624ac2bac4f5adc5c7074d21c5d7f54c3dea081"

    reversed_catalog = type(S4_CAPABILITY_CATALOG_V1)(tuple(reversed(S4_CAPABILITY_CATALOG_V1.entries)))
    varied = classify_and_measure_execution_graph_v1(shadow.graph, reversed_catalog)
    assert varied.resolution.edges == result.resolution.edges
    assert varied.resolution.stages == result.resolution.stages


def _mutate_graph(graph: ExecutionGraphV1, mutation: str) -> ExecutionGraphV1:
    nodes = list(graph.nodes)
    by_id = {node.id: index for index, node in enumerate(nodes)}
    if mutation == "missing-prefix-validation":
        del nodes[by_id["digit2_prefix_validation"]]
    elif mutation == "missing-seed-escape":
        del nodes[by_id["seed_escape"]]
    elif mutation == "collapsed-ping-pong":
        index = by_id["digit1_scatter"]
        node = nodes[index]
        nodes[index] = replace(node, effects=tuple(
            EffectV1("morton", effect.mode) if effect.resource_id == "morton_tmp" else
            EffectV1("prim_index", effect.mode) if effect.resource_id == "prim_index_tmp" else
            EffectV1(effect.resource_id, effect.mode)
            for effect in node.effects
        ))
    elif mutation == "wrong-access-mode":
        index = by_id["bounds_build_iter3"]
        node = nodes[index]
        nodes[index] = replace(node, effects=tuple(
            EffectV1(effect.resource_id, "WRITE") if effect.resource_id == "bvh_bmin"
            else EffectV1(effect.resource_id, effect.mode) for effect in node.effects
        ))
    elif mutation == "missing-bounds-seed-edge":
        index = by_id["seed_escape"]
        nodes[index] = replace(nodes[index], depends_on=())
    elif mutation == "missing-bounds-iteration4":
        del nodes[by_id["bounds_build_iter4"]]
        seed_index = next(index for index, node in enumerate(nodes) if node.id == "seed_escape")
        nodes[seed_index] = replace(nodes[seed_index], depends_on=("bounds_build_iter3",))
    elif mutation == "missing-escape-iteration4":
        del nodes[by_id["escape_index_iter4"]]
    elif mutation == "reordered-stages":
        left, right = by_id["karras_build"], by_id["init_leaves"]
        nodes[left], nodes[right] = nodes[right], nodes[left]
    elif mutation in {"added-debug", "added-render"}:
        last_origin = nodes[-1].origin
        nodes.append(NodeV1(
            mutation, mutation, "RENDER" if mutation == "added-render" else "COMPUTE",
            "s4/execution-scope-v1",
            (EffectV1("bvh_bmin", "READ_WRITE" if mutation == "added-render" else "READ"),),
            (), "bvh_bmin" if mutation == "added-render" else None,
            Origin(last_origin.kind, last_origin.source_id, last_origin.line, last_origin.column),
        ))
    else:
        raise AssertionError(mutation)
    return ExecutionGraphV1(graph.schema, graph.resources, tuple(nodes))


@pytest.mark.parametrize("mutation", (
    "missing-prefix-validation", "missing-seed-escape", "collapsed-ping-pong",
    "wrong-access-mode", "missing-bounds-seed-edge", "missing-bounds-iteration4",
    "missing-escape-iteration4", "reordered-stages", "added-debug", "added-render",
))
def test_required_mutations_fail_frozen_evidence(mutation):
    shadow = build_bvh_scan_shadow_v1()
    mutated = replace(shadow, graph=_mutate_graph(shadow.graph, mutation))
    with pytest.raises(ValueError, match="shadow evidence mismatch"):
        validate_bvh_scan_shadow_v1(mutated)


def test_records_are_frozen_slotted_exact_and_evidence_is_canonical():
    shadow = build_bvh_scan_shadow_v1()
    assert tuple(field.name for field in fields(BVHScanShadowV1)) == (
        "graph", "capability_resolution", "evidence",
    )
    assert tuple(field.name for field in fields(BVHScanShadowEvidenceV1)) == (
        "n", "n2", "source_identities", "graph_sha256", "telemetry_sha256",
    )
    for value in (shadow, shadow.evidence, *shadow.evidence.source_identities):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, fields(value)[0].name, None)
    validate_bvh_scan_shadow_v1(shadow)
    assert shadow.evidence.graph_sha256 == hashlib.sha256(
        dump_execution_graph_v1(shadow.graph).encode("ascii")
    ).hexdigest()
    assert shadow.evidence.graph_sha256 == "4bb8fc855825f599d4d45489dd5f45265bad858e46794894d31558d44832268f"
    evidence_json = json.dumps({
        "graph_sha256": shadow.evidence.graph_sha256,
        "n": shadow.evidence.n,
        "n2": shadow.evidence.n2,
        "source_identities": [
            {"path": row.path, "role": row.role, "sha256": row.sha256}
            for row in shadow.evidence.source_identities
        ],
        "telemetry_sha256": shadow.evidence.telemetry_sha256,
    }, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    assert evidence_json.isascii()


def test_builder_has_no_adapter_runtime_observation_or_execution_claim(monkeypatch):
    import relativity_kernel_dsl.execution_graph_legacy_adapter_v1 as adapter
    import relativity_kernel_dsl.gpu_bvh_pipeline_scan_v1 as host

    def forbidden(*_args, **_kwargs):
        raise AssertionError("runtime or adapter observation is forbidden")

    monkeypatch.setattr(adapter, "adapt_legacy_snapshot_v1", forbidden)
    monkeypatch.setattr(host.GPUBVHPipelineScanV1, "set_spheres", forbidden)
    monkeypatch.setattr(host.GPUBVHPipelineScanV1, "build", forbidden)
    shadow = build_bvh_scan_shadow_v1()
    lowered = (shadow.graph.nodes[0].origin.kind + " " + shadow.evidence.source_identities[0].role).lower()
    assert all(word not in lowered for word in ("executed", "performance", "necessary"))
