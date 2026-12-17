"""ExecutionGraph-v1 resolver Slice 7: bounded legacy FrameGraph adapter parity."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
import hashlib
import importlib.util
from pathlib import Path

import pytest

from relativity_kernel_dsl.execution_graph_legacy_adapter_v1 import (
    LegacyAdaptationV1,
    LegacyGraphSnapshotV1,
    LegacyPassSnapshotV1,
    adapt_legacy_snapshot_v1,
    capture_legacy_frame_graph_v1,
)
from relativity_kernel_dsl.execution_graph_resolver_v1 import ResolutionV1
from relativity_kernel_dsl.execution_graph_v1 import (
    ExecutionGraphValidationErrorV1,
    ExecutionGraphV1,
)


from _legacy_oracle import LEGACY_FRAME_GRAPH_LABEL, LEGACY_FRAME_GRAPH_SHA256, find_legacy_frame_graph, legacy_sha256, require_legacy_frame_graph
LEGACY_SOURCE_LABEL = LEGACY_FRAME_GRAPH_LABEL
LEGACY_SHA256 = LEGACY_FRAME_GRAPH_SHA256


def _load_legacy():
    """Load only the frozen, explicit trusted oracle path; production never imports it."""
    source = require_legacy_frame_graph()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == LEGACY_SHA256
    spec = importlib.util.spec_from_file_location("_trusted_frame_graph_slice7", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def legacy():
    return _load_legacy()


def _stages(resolution: ResolutionV1) -> tuple[tuple[str, ...], ...]:
    return tuple(stage.node_ids for stage in resolution.stages)


def _legacy_stages(graph) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(pass_.name for pass_ in stage) for stage in graph.resolve())


def _assert_parity(graph) -> LegacyAdaptationV1:
    expected_stages = _legacy_stages(graph)
    expected_resident = graph.resident_only()
    snapshot = capture_legacy_frame_graph_v1(graph)
    adapted = adapt_legacy_snapshot_v1(snapshot)
    assert type(adapted) is LegacyAdaptationV1
    assert type(adapted.graph) is ExecutionGraphV1
    assert type(adapted.resolution) is ResolutionV1
    assert _stages(adapted.resolution) == expected_stages
    assert set(adapted.resident_candidates) == expected_resident
    return adapted


def test_provenance_fixes_real_source_shape_and_supported_kinds(legacy):
    assert LEGACY_SOURCE_LABEL.endswith("desktop_app/frame_graph.py")
    assert tuple(legacy.FrameGraph.__slots__) == ("passes", "_order_cache", "_cache_key")
    assert tuple(legacy.Pass.__slots__) == (
        "name", "kind", "kernel", "reads", "writes", "target", "uniforms", "groups", "enabled",
    )
    assert not hasattr(legacy, "PassKind")
    graph = legacy.FrameGraph()
    graph.compute("c", "kc")
    graph.render("r", "kr")
    assert tuple(pass_.kind for pass_ in graph.passes) == ("compute", "render")


def test_snapshot_and_adaptation_records_are_exact_frozen_slotted_owned_records():
    pass_ = LegacyPassSnapshotV1("p", "compute", ("r",), ("w",), None, True)
    snapshot = LegacyGraphSnapshotV1((pass_,))
    adapted = adapt_legacy_snapshot_v1(snapshot)
    assert tuple(field.name for field in fields(LegacyPassSnapshotV1)) == (
        "name", "kind", "reads", "writes", "target", "enabled",
    )
    assert tuple(field.name for field in fields(LegacyGraphSnapshotV1)) == ("passes",)
    assert tuple(field.name for field in fields(LegacyAdaptationV1)) == (
        "graph", "resolution", "resident_candidates",
    )
    assert not hasattr(pass_, "__dict__") and not hasattr(snapshot, "__dict__")
    assert not hasattr(adapted, "__dict__")
    with pytest.raises(FrozenInstanceError):
        pass_.enabled = False  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        snapshot.passes = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        adapted.resident_candidates = ()  # type: ignore[misc]


def test_capture_is_one_immutable_active_ordered_snapshot_and_stale_mutation_is_ignored(legacy):
    graph = legacy.FrameGraph()
    first = graph.compute("first", "k", reads=("a", "a", "b"), writes=("b", "c", "c"))
    disabled = graph.compute("disabled", "k", reads=("hidden",), writes=("also-hidden",))
    disabled.enabled = False
    graph.render("last", "r", reads=("c",), writes=(), target="ignored-target")
    snapshot = capture_legacy_frame_graph_v1(graph)
    assert snapshot.passes == (
        LegacyPassSnapshotV1("first", "compute", ("a", "a", "b"), ("b", "c", "c"), None, True),
        LegacyPassSnapshotV1("disabled", "compute", ("hidden",), ("also-hidden",), None, False),
        LegacyPassSnapshotV1("last", "render", ("c",), (), "ignored-target", True),
    )
    first.name = "mutated"
    first.reads = ("different",)
    graph.passes.clear()
    adapted = adapt_legacy_snapshot_v1(snapshot)
    assert tuple(node.id for node in adapted.graph.nodes) == ("first", "last")
    assert tuple(resource.id for resource in adapted.graph.resources[:3]) == ("a", "b", "c")
    assert tuple(node.kind for node in adapted.graph.nodes) == ("COMPUTE", "RENDER")


def test_repeated_effects_normalize_by_set_semantics_in_global_first_observation_order():
    snapshot = LegacyGraphSnapshotV1((
        LegacyPassSnapshotV1("p", "compute", ("z", "a", "z", "both"),
                             ("both", "w", "a", "w"), None, True),
    ))
    adapted = adapt_legacy_snapshot_v1(snapshot)
    assert tuple(resource.id for resource in adapted.graph.resources) == ("z", "a", "both", "w")
    assert tuple((effect.resource_id, effect.mode) for effect in adapted.graph.nodes[0].effects) == (
        ("z", "READ"), ("a", "READ_WRITE"), ("both", "READ_WRITE"), ("w", "WRITE"),
    )
    assert adapted.resident_candidates == ("a", "both")


def test_target_is_ignored_compatibility_metadata_and_never_a_legacy_write(legacy):
    graph = legacy.FrameGraph()
    graph.render("draw", "r", reads=("input",), target="hdr")
    graph.render("present", "r", reads=("hdr",), target="backbuffer")
    adapted = _assert_parity(graph)
    assert tuple(resource.id for resource in adapted.graph.resources[:2]) == ("input", "hdr")
    assert adapted.resident_candidates == ()
    assert all("backbuffer" not in tuple(effect.resource_id for effect in node.effects)
               for node in adapted.graph.nodes)
    assert tuple(node.kind for node in adapted.graph.nodes) == ("RENDER", "RENDER")
    assert all(node.target_resource not in {"hdr", "backbuffer"} for node in adapted.graph.nodes)


@pytest.mark.parametrize("fixture", ("empty", "all-disabled", "chain-independent", "nbody", "colony"))
def test_basic_live_legacy_stage_and_resident_parity(legacy, fixture: str):
    graph = legacy.FrameGraph()
    if fixture == "all-disabled":
        graph.compute("off-a", "k", writes=("x",)).enabled = False
        graph.render("off-b", "r", reads=("x",), target="hdr").enabled = False
    elif fixture == "chain-independent":
        graph.compute("produce", "k", writes=("x",))
        graph.compute("free", "k", reads=("other",))
        graph.compute("consume", "k", reads=("x",), writes=("y",))
    elif fixture == "nbody":
        graph.compute("gravity", "compute_nbody_gravity", reads=("positions",),
                      writes=("velocities", "accelerations"))
        graph.compute("integrate", "compute_nbody_gravity", reads=("velocities",),
                      writes=("positions",))
        graph.render("bodies", "render_point_sprites", reads=("positions", "velocities"),
                     target="hdr")
        graph.render("present", "tonemap", reads=("hdr",), target="backbuffer")
    elif fixture == "colony":
        graph.render("tiles", "render_colony_tiles", reads=("cells",), target="hdr")
        graph.render("pawns", "render_pawn_sprites", reads=("pawns", "race_colors"),
                     writes=("hdr",), target="hdr")
        graph.render("present", "tonemap", reads=("hdr",), target="backbuffer")
    _assert_parity(graph)


def test_duplicate_active_names_are_rejected_after_characterizing_both_legacy_collapses(legacy):
    collapse = legacy.FrameGraph()
    collapse.compute("same", "a")
    collapse.compute("same", "b")
    assert _legacy_stages(collapse) == (("same",),)  # dict collapse keeps only the last object
    with pytest.raises(ExecutionGraphValidationErrorV1, match="EG013: legacy: malformed legacy snapshot"):
        capture_legacy_frame_graph_v1(collapse)

    self_cycle = legacy.FrameGraph()
    self_cycle.compute("same", "a", writes=("x",))
    self_cycle.compute("same", "b", reads=("x",))
    with pytest.raises(legacy.CycleError):
        self_cycle.resolve()
    with pytest.raises(ExecutionGraphValidationErrorV1, match="EG013: legacy: malformed legacy snapshot"):
        capture_legacy_frame_graph_v1(self_cycle)


def test_capture_rejects_malformed_truthy_unknown_types_nul_subclasses_and_throwing_objects(legacy):
    def one_pass():
        graph = legacy.FrameGraph()
        graph.compute("p", "k", reads=("r",), writes=("w",))
        return graph, graph.passes[0]

    for field, value in (
        ("name", "bad\x00name"), ("kind", "host"), ("kind", "COMPUTE"),
        ("reads", ["r"]), ("reads", ("",)), ("writes", (1,)),
        ("target", 1), ("enabled", 1), ("enabled", "yes"),
    ):
        graph, pass_ = one_pass()
        setattr(pass_, field, value)
        with pytest.raises((TypeError, ValueError)):
            capture_legacy_frame_graph_v1(graph)

    class PassSubclass(legacy.Pass):
        pass

    graph = legacy.FrameGraph()
    graph.passes.append(PassSubclass("p", "compute", "k"))
    with pytest.raises(ExecutionGraphValidationErrorV1, match="EG013"):
        capture_legacy_frame_graph_v1(graph)

    class Throwing:
        @property
        def passes(self):
            raise RuntimeError("must be contained")

    with pytest.raises(ExecutionGraphValidationErrorV1, match="EG013: legacy: malformed legacy snapshot"):
        capture_legacy_frame_graph_v1(Throwing())


def test_snapshot_constructors_reject_unknown_types_mutability_subclasses_aliases_and_nul():
    valid = LegacyPassSnapshotV1("p", "compute", ("r",), ("w",), None, True)
    for args in (
        ("", "compute", (), (), None, True),
        ("bad\x00", "compute", (), (), None, True),
        ("p", "unknown", (), (), None, True),
        ("p", "compute", [], (), None, True),
        ("p", "compute", ("r\x00",), (), None, True),
        ("p", "compute", (), (), "t\x00", True),
        ("p", "compute", (), (), None, 1),
    ):
        with pytest.raises((TypeError, ValueError)):
            LegacyPassSnapshotV1(*args)  # type: ignore[arg-type]

    class SnapshotSubclass(LegacyPassSnapshotV1):
        pass

    with pytest.raises(TypeError):
        LegacyGraphSnapshotV1([valid])  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        LegacyGraphSnapshotV1((SnapshotSubclass("q", "compute", (), (), None, True),))
    with pytest.raises((TypeError, ValueError)):
        LegacyGraphSnapshotV1((valid, valid))
    with pytest.raises(ExecutionGraphValidationErrorV1, match="EG013"):
        adapt_legacy_snapshot_v1(object())  # type: ignore[arg-type]
