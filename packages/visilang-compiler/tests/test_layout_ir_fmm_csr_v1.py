"""LayoutIR headless Slice 10: real immutable FMM fixed-depth CSR."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

from relativity_kernel_dsl.layout_fmm_csr_v1 import (
    DEFAULT_MAX_CELLS,
    DEFAULT_MAX_COEFFICIENTS,
    DEFAULT_MAX_DEPTH,
    DEFAULT_MAX_PARTICLES,
    DEFAULT_MAX_SCALAR_CONTRIBUTIONS,
    FMMCSRArtifactV1,
    FMMCSREvidenceV1,
    FMMCSRReconstructionV1,
    FMMHierarchySchemaV1,
    LayoutFMMCSRErrorV1,
    reconstruct_fmm_csr_v1,
    validate_fmm_csr_v1,
)
from relativity_lpb import NBodyState
from relativity_lpb.fmm import FMMCell, FMMTree, build_fmm_tree


def _hard(values: object, dtype: object) -> np.ndarray:
    contiguous = np.ascontiguousarray(values, dtype=dtype)
    return np.frombuffer(contiguous.tobytes(order="C"), dtype=contiguous.dtype).reshape(contiguous.shape)


def _tree(*, depth: int = 4) -> FMMTree:
    positions = np.array((
        (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0),
        (-0.25, -0.25, -0.25), (0.25, 0.25, 0.25),
    ), dtype=np.float64)
    masses = np.array((1.0, 2.0, 3.0, 4.0), dtype=np.float64)
    return build_fmm_tree(
        NBodyState(positions, np.zeros_like(positions), masses),
        bucket_capacity=1, max_depth=depth,
    )[0]


def _single_tree() -> FMMTree:
    positions = np.array(((0.0, 0.0, 0.0),), dtype=np.float64)
    return build_fmm_tree(
        NBodyState(positions, np.zeros_like(positions), np.array((2.0,))),
        bucket_capacity=1, max_depth=0,
    )[0]


def _assert_code(code: str, call) -> LayoutFMMCSRErrorV1:
    with pytest.raises(LayoutFMMCSRErrorV1) as caught:
        call()
    assert caught.value.diagnostics[0].code == code
    assert not hasattr(caught.value, "partial")
    return caught.value


def _replace_cell(tree: FMMTree, index: int, **changes: object) -> FMMTree:
    cells = list(tree.cells)
    cells[index] = replace(cells[index], **changes)
    leaves = tuple(cells[tree.cells.index(leaf)] for leaf in tree.leaves)
    return replace(tree, cells=tuple(cells), leaves=leaves)


def test_real_fixture_observations_are_verified_and_exact_little_endian() -> None:
    tree = _tree()
    before = (
        tree.positions.tobytes(), tree.masses.tobytes(), tree.fixed.tobytes(),
        tuple((cell.key, cell.parent, cell.children, cell.particles,
               cell.center.tobytes(), cell.half_width) for cell in tree.cells),
    )
    result = reconstruct_fmm_csr_v1(tree, coefficient_count=20)
    artifact = result.artifact

    assert tree.depth == 2
    assert tuple(sum(cell.level == level for cell in tree.cells)
                 for level in range(tree.depth + 1)) == (1, 2, 4)
    assert tree.permutation == (0, 2, 3, 1)
    assert tuple(cell.key for cell in tree.cells) == (
        (0, 0), (1, 0), (1, 7), (2, 0), (2, 7), (2, 56), (2, 63))
    assert result.schema.kind == "FMM_OCCUPIED_FIXED_DEPTH_OCTREE_CSR_V1"
    assert result.schema.endian == "little"
    # depth <= 10 gives at most 30 Morton bits, so the frozen checked ABI is u32.
    assert result.schema.cell_morton_scalar == "u32"
    assert result.schema.parent_scalar == "i32"
    assert result.schema.offset_scalar == "u32"
    assert result.schema.index_scalar == "u32"
    assert result.schema.hierarchy_oracle_scalar == "f64"
    assert result.schema.core_typed_ir_field_scalars == ()
    assert artifact.level_offsets_le == struct.pack("<4I", 0, 1, 3, 7)
    assert artifact.cell_morton_le == struct.pack("<7I", 0, 0, 7, 0, 7, 56, 63)
    assert artifact.parent_i32_le == struct.pack("<7i", -1, 0, 0, 1, 1, 2, 2)
    assert artifact.child_offsets_le == struct.pack("<8I", 0, 2, 4, 6, 6, 6, 6, 6)
    assert artifact.children_u32_le == struct.pack("<6I", 1, 2, 3, 4, 5, 6)
    assert artifact.cell_center_f64_le == struct.pack(
        "<21d", 0, 0, 0, -.5, -.5, -.5, .5, .5, .5,
        -.75, -.75, -.75, -.25, -.25, -.25, .25, .25, .25, .75, .75, .75)
    assert artifact.half_width_f64_le == struct.pack("<7d", 1, .5, .5, .25, .25, .25, .25)
    assert artifact.leaf_particle_offsets_le == struct.pack("<5I", 0, 1, 2, 3, 4)
    assert artifact.physical_to_logical_particle_le == struct.pack("<4I", 0, 2, 3, 1)
    assert artifact.leaf_particles_u32_le == artifact.physical_to_logical_particle_le
    assert artifact.logical_to_physical_particle_le == struct.pack("<4I", 0, 3, 1, 2)
    assert result.evidence.level_cell_counts == (1, 2, 4)
    assert result.evidence.internal_occupancies == (4, 2, 2)
    assert result.evidence.scalar_contribution_estimate <= DEFAULT_MAX_SCALAR_CONTRIBUTIONS
    assert validate_fmm_csr_v1(tree, result) == ()
    assert before == (
        tree.positions.tobytes(), tree.masses.tobytes(), tree.fixed.tobytes(),
        tuple((cell.key, cell.parent, cell.children, cell.particles,
               cell.center.tobytes(), cell.half_width) for cell in tree.cells),
    )


def test_records_have_exact_frozen_slotted_schema() -> None:
    expected = {
        FMMHierarchySchemaV1: (
            "kind", "version", "endian", "cell_order", "particle_order",
            "cell_morton_scalar", "parent_scalar", "offset_scalar", "index_scalar",
            "hierarchy_oracle_scalar", "core_typed_ir_field_scalars",
            "max_particles", "max_depth", "max_cells", "max_coefficients",
            "max_scalar_contributions",
        ),
        FMMCSRArtifactV1: (
            "particle_count", "depth", "cell_count", "leaf_count",
            "level_offsets_le", "cell_morton_le", "parent_i32_le",
            "child_offsets_le", "children_u32_le", "cell_center_f64_le",
            "half_width_f64_le", "leaf_particle_offsets_le",
            "leaf_particles_u32_le", "physical_to_logical_particle_le",
            "logical_to_physical_particle_le", "source_tree_sha256",
            "layout_schema_sha256", "artifact_sha256",
        ),
        FMMCSREvidenceV1: (
            "source_cell_keys", "level_cell_counts", "internal_occupancies",
            "coefficient_count", "scalar_contribution_estimate",
            "source_tree_sha256", "layout_schema_sha256", "artifact_sha256",
            "dynamic_sparse_allocation", "adaptive_mesh_refinement", "traversal",
            "native_execution", "performance_claim",
        ),
        FMMCSRReconstructionV1: ("schema", "artifact", "evidence"),
    }
    result = reconstruct_fmm_csr_v1(_tree(), coefficient_count=20)
    for record, names in expected.items():
        assert tuple(item.name for item in fields(record)) == names
    assert not hasattr(result, "__dict__")
    with pytest.raises(FrozenInstanceError):
        result.artifact.depth = 9  # type: ignore[misc]
    assert result.evidence.dynamic_sparse_allocation is False
    assert result.evidence.adaptive_mesh_refinement is False
    assert result.evidence.traversal is False
    assert result.evidence.native_execution is False
    assert result.evidence.performance_claim is None


def test_depth_zero_is_one_root_leaf_with_positive_occupancy() -> None:
    tree = _single_tree()
    result = reconstruct_fmm_csr_v1(tree, coefficient_count=1)
    a = result.artifact
    assert (a.particle_count, a.depth, a.cell_count, a.leaf_count) == (1, 0, 1, 1)
    assert a.level_offsets_le == struct.pack("<2I", 0, 1)
    assert a.parent_i32_le == struct.pack("<i", -1)
    assert a.child_offsets_le == struct.pack("<2I", 0, 0)
    assert a.children_u32_le == b""
    assert a.leaf_particle_offsets_le == struct.pack("<2I", 0, 1)
    assert validate_fmm_csr_v1(tree, result) == ()


@pytest.mark.parametrize("attack", (
    "two_roots", "ninth_child", "cross_level_parent", "duplicate_child", "missing_child",
    "nonincreasing_morton", "center", "half_width", "empty_occupancy",
    "duplicate_particle", "missing_particle",
))
def test_source_tree_topology_geometry_and_occupancy_attacks_are_lay013(attack: str) -> None:
    tree = _tree()
    if attack == "two_roots":
        bad = _replace_cell(tree, 1, parent=None)
    elif attack == "ninth_child":
        bad = _replace_cell(tree, 0, children=tree.cells[0].children * 5)
    elif attack == "cross_level_parent":
        bad = _replace_cell(tree, 3, parent=(0, 0))
    elif attack == "duplicate_child":
        bad = _replace_cell(tree, 0, children=((1, 0), (1, 0)))
    elif attack == "missing_child":
        bad = _replace_cell(tree, 0, children=((1, 0),))
    elif attack == "nonincreasing_morton":
        bad = _replace_cell(tree, 2, morton=0)
    elif attack == "center":
        changed = np.array(tree.cells[1].center, copy=True); changed[0] += .125
        bad = _replace_cell(tree, 1, center=_hard(changed, np.float64))
    elif attack == "half_width":
        bad = _replace_cell(tree, 1, half_width=.75)
    elif attack == "empty_occupancy":
        bad = _replace_cell(tree, 3, particles=())
    elif attack == "duplicate_particle":
        bad = _replace_cell(tree, 4, particles=(0,))
    else:
        bad = _replace_cell(tree, 4, particles=())
    _assert_code("LAY013", lambda: reconstruct_fmm_csr_v1(bad, coefficient_count=20))


def test_empty_tree_is_explicitly_rejected_lay013() -> None:
    tree = _tree()
    empty = replace(
        tree,
        positions=_hard(np.empty((0, 3)), np.float64),
        masses=_hard(np.empty((0,)), np.float64),
        fixed=_hard(np.empty((0,)), np.bool_),
        permutation=(), inverse_permutation=(), cells=(), leaves=(),
    )
    _assert_code("LAY013", lambda: reconstruct_fmm_csr_v1(empty, coefficient_count=1))


@pytest.mark.parametrize(("kwargs", "tree_factory"), (
    ({"max_particles": 3}, _tree),
    ({"max_depth": 1}, _tree),
    ({"max_cells": 6}, _tree),
    ({"max_coefficients": 19}, _tree),
    ({"max_scalar_contributions": 1}, _tree),
))
def test_bounds_fail_closed_lay014_before_artifact(kwargs: dict[str, int], tree_factory) -> None:
    _assert_code("LAY014", lambda: reconstruct_fmm_csr_v1(
        tree_factory(), coefficient_count=20, **kwargs))


@pytest.mark.parametrize("name", (
    "coefficient_count", "max_particles", "max_depth", "max_cells",
    "max_coefficients", "max_scalar_contributions",
))
@pytest.mark.parametrize("bad", (True, 0, -1, 1.5, None))
def test_bounds_are_exact_positive_ints_except_depth_allows_zero(name: str, bad: object) -> None:
    kwargs = {"coefficient_count": 1}
    kwargs[name] = bad
    if name == "max_depth" and bad == 0:
        assert reconstruct_fmm_csr_v1(_single_tree(), **kwargs).artifact.depth == 0
    else:
        _assert_code("LAY014", lambda kwargs=kwargs: reconstruct_fmm_csr_v1(_single_tree(), **kwargs))


def test_frozen_default_bounds_are_exact() -> None:
    assert (DEFAULT_MAX_PARTICLES, DEFAULT_MAX_DEPTH, DEFAULT_MAX_CELLS,
            DEFAULT_MAX_COEFFICIENTS, DEFAULT_MAX_SCALAR_CONTRIBUTIONS) == (
        256, 10, 4096, 20, 4_000_000)


@pytest.mark.parametrize("attack", (
    "invalid_offsets", "two_roots", "ninth_child", "cross_level_parent",
    "duplicate_child", "missing_child", "nonincreasing_morton", "center",
    "half_width", "empty_occupancy", "duplicate_particle", "missing_particle",
    "inverse", "source_hash", "schema_hash", "artifact_hash", "evidence_hash",
))
def test_independent_validator_reconstructs_from_tree_and_rejects_candidate_attacks_lay015(attack: str) -> None:
    tree = _tree()
    result = reconstruct_fmm_csr_v1(tree, coefficient_count=20)
    a = result.artifact
    if attack == "invalid_offsets":
        a = replace(a, child_offsets_le=struct.pack("<8I", 0, 2, 4, 7, 6, 6, 6, 6))
    elif attack == "two_roots":
        a = replace(a, parent_i32_le=struct.pack("<7i", -1, -1, 0, 1, 1, 2, 2))
    elif attack == "ninth_child":
        a = replace(a, child_offsets_le=struct.pack("<8I", 0, 9, 9, 9, 9, 9, 9, 9),
                    children_u32_le=struct.pack("<9I", *([1] * 9)))
    elif attack == "cross_level_parent":
        a = replace(a, parent_i32_le=struct.pack("<7i", -1, 0, 0, 0, 1, 2, 2))
    elif attack == "duplicate_child":
        a = replace(a, children_u32_le=struct.pack("<6I", 1, 1, 3, 4, 5, 6))
    elif attack == "missing_child":
        a = replace(a, children_u32_le=a.children_u32_le[:-4])
    elif attack == "nonincreasing_morton":
        a = replace(a, cell_morton_le=struct.pack("<7I", 0, 0, 0, 0, 7, 56, 63))
    elif attack == "center":
        values = list(struct.unpack("<21d", a.cell_center_f64_le)); values[3] += .125
        a = replace(a, cell_center_f64_le=struct.pack("<21d", *values))
    elif attack == "half_width":
        values = list(struct.unpack("<7d", a.half_width_f64_le)); values[1] = .75
        a = replace(a, half_width_f64_le=struct.pack("<7d", *values))
    elif attack == "empty_occupancy":
        a = replace(a, leaf_particle_offsets_le=struct.pack("<5I", 0, 1, 1, 3, 4))
    elif attack == "duplicate_particle":
        a = replace(a, leaf_particles_u32_le=struct.pack("<4I", 0, 0, 3, 1))
    elif attack == "missing_particle":
        a = replace(a, leaf_particles_u32_le=a.leaf_particles_u32_le[:-4])
    elif attack == "inverse":
        a = replace(a, logical_to_physical_particle_le=struct.pack("<4I", 0, 1, 2, 3))
    elif attack == "source_hash":
        a = replace(a, source_tree_sha256="0" * 64)
    elif attack == "schema_hash":
        a = replace(a, layout_schema_sha256="0" * 64)
    elif attack == "artifact_hash":
        a = replace(a, artifact_sha256="0" * 64)
    else:
        e = replace(result.evidence, artifact_sha256="0" * 64)
        bad = replace(result, evidence=e)
        diagnostics = validate_fmm_csr_v1(tree, bad)
        assert diagnostics[0].code == "LAY015"
        return
    bad = replace(result, artifact=a)
    diagnostics = validate_fmm_csr_v1(tree, bad)
    assert diagnostics[0].code == "LAY015"


def test_validator_rejects_bool_int_and_nonexact_candidate_records_lay015() -> None:
    tree = _single_tree()
    result = reconstruct_fmm_csr_v1(tree, coefficient_count=1)
    attacks = (
        replace(result, schema=replace(result.schema, max_particles=True)),
        replace(result, artifact=replace(result.artifact, particle_count=True)),
        replace(result, evidence=replace(result.evidence, dynamic_sparse_allocation=0)),
        replace(result, evidence=replace(result.evidence, coefficient_count=True)),
    )
    for bad in attacks:
        diagnostics = validate_fmm_csr_v1(tree, bad)
        assert diagnostics[0].code == "LAY015"


def test_validator_does_not_use_candidate_builder_or_candidate_arrays(monkeypatch) -> None:
    import relativity_kernel_dsl.layout_fmm_csr_v1 as module
    tree = _tree()
    result = reconstruct_fmm_csr_v1(tree, coefficient_count=20)

    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("candidate reconstruction helper reached independent validator")

    monkeypatch.setattr(module, "_build_candidate_artifact", forbidden)
    assert validate_fmm_csr_v1(tree, result) == ()


@pytest.mark.parametrize("phase", ("after_schema", "after_source", "after_arrays", "after_hash", "before_result"))
def test_injected_failure_is_lay999_and_returns_no_partial(phase: str) -> None:
    _assert_code("LAY999", lambda: reconstruct_fmm_csr_v1(
        _tree(), coefficient_count=20, inject_failure_at=phase))


def test_hashes_bind_schema_source_config_positions_masses_and_every_artifact_byte() -> None:
    tree = _tree()
    result = reconstruct_fmm_csr_v1(tree, coefficient_count=20)
    changed_masses = np.array(tree.masses, copy=True); changed_masses[0] += .5
    changed = replace(tree, masses=_hard(changed_masses, np.float64))
    changed_result = reconstruct_fmm_csr_v1(changed, coefficient_count=20)
    assert changed_result.artifact.source_tree_sha256 != result.artifact.source_tree_sha256
    assert changed_result.artifact.artifact_sha256 != result.artifact.artifact_sha256
    assert len({result.artifact.source_tree_sha256, result.artifact.layout_schema_sha256,
                result.artifact.artifact_sha256}) == 3
    assert all(len(value) == 64 for value in (
        result.artifact.source_tree_sha256, result.artifact.layout_schema_sha256,
        result.artifact.artifact_sha256))


def test_determinism_concurrency_and_fresh_hash_seed_process() -> None:
    tree = _tree()
    expected = reconstruct_fmm_csr_v1(tree, coefficient_count=20)
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(
            lambda _: reconstruct_fmm_csr_v1(tree, coefficient_count=20), range(64)))
    assert set(observed) == {expected}

    root = Path(__file__).resolve().parents[1]
    code = """
import json, numpy as np
from relativity_lpb import NBodyState
from relativity_lpb.fmm import build_fmm_tree
from relativity_kernel_dsl.layout_fmm_csr_v1 import reconstruct_fmm_csr_v1
p=np.array(((-1.,-1.,-1.),(1.,1.,1.),(-.25,-.25,-.25),(.25,.25,.25)))
m=np.array((1.,2.,3.,4.))
t=build_fmm_tree(NBodyState(p,np.zeros_like(p),m),bucket_capacity=1,max_depth=4)[0]
r=reconstruct_fmm_csr_v1(t,coefficient_count=20)
print(json.dumps([r.artifact.source_tree_sha256,r.artifact.layout_schema_sha256,r.artifact.artifact_sha256]))
"""
    env = dict(os.environ, PYTHONPATH=str(root / "src"), PYTHONHASHSEED="random",
               PYTHONDONTWRITEBYTECODE="1")
    completed = subprocess.run(
        [sys.executable, "-c", code], cwd=root, env=env, check=True,
        text=True, capture_output=True,
    )
    assert json.loads(completed.stdout) == [
        expected.artifact.source_tree_sha256,
        expected.artifact.layout_schema_sha256,
        expected.artifact.artifact_sha256,
    ]
