"""LayoutIR headless Slice 11: CSR-only binary64 FMM upward parity."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
import math
import struct

import numpy as np
import pytest

import relativity_kernel_dsl.layout_fmm_upward_v1 as upward_module
from relativity_kernel_dsl.fmm_segmented_reduce_contract_v1 import (
    FMMSegmentedReduceContractError,
)
from relativity_kernel_dsl.layout_fmm_csr_v1 import reconstruct_fmm_csr_v1
from relativity_kernel_dsl.layout_fmm_upward_v1 import (
    FMMUpwardEvidenceV1,
    FMMUpwardInputV1,
    FMMUpwardLevelV1,
    FMMUpwardResultV1,
    LayoutFMMUpwardErrorV1,
    compare_fmm_upward_v1,
    execute_fmm_upward_v1,
    validate_fmm_upward_v1,
)
from relativity_lpb import NBodyState
import relativity_lpb.fmm as fmm
from relativity_lpb.fmm import FMMTree, build_fmm_tree, multi_indices


def _hard(values: object, dtype: object = np.float64) -> np.ndarray:
    a = np.ascontiguousarray(values, dtype=dtype)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _fixture() -> FMMTree:
    positions = np.array((
        (-1.0, -0.8, -0.6),
        (0.9, 1.0, 0.7),
        (-0.31, -0.17, -0.43),
        (0.28, 0.39, 0.11),
    ), dtype=np.float64)
    masses = np.array((1.25, 2.5, 3.75, 5.5), dtype=np.float64)
    return build_fmm_tree(
        NBodyState(positions, np.zeros_like(positions), masses),
        bucket_capacity=1, max_depth=4,
    )[0]


def _run(order: int = 3, **kwargs: object) -> FMMUpwardResultV1:
    tree = _fixture()
    hierarchy = reconstruct_fmm_csr_v1(tree, coefficient_count=len(multi_indices(order)))
    return execute_fmm_upward_v1(
        tree, hierarchy, masses=tree.masses, order=order,
        coefficient_abi=multi_indices(order), **kwargs,
    )


def _assert_code(code: str, call) -> LayoutFMMUpwardErrorV1:
    with pytest.raises(LayoutFMMUpwardErrorV1) as caught:
        call()
    assert caught.value.diagnostics[0].code == code
    assert not hasattr(caught.value, "partial")
    return caught.value


def test_orders_1_through_3_have_exact_csr_p2m_and_each_m2m_level_parity() -> None:
    tree = _fixture()
    before = (tree.positions.tobytes(), tree.masses.tobytes(), tuple(
        (c.center.tobytes(), c.half_width, c.children, c.particles) for c in tree.cells))
    for order in (1, 2, 3):
        hierarchy = reconstruct_fmm_csr_v1(tree, coefficient_count=len(multi_indices(order)))
        result = execute_fmm_upward_v1(
            tree, hierarchy, masses=tree.masses, order=order,
            coefficient_abi=multi_indices(order),
        )
        assert result.inputs.order == order
        assert result.inputs.coefficient_abi == multi_indices(order)
        assert result.inputs.coefficient_count == math.comb(order + 3, 3)
        assert result.inputs.scalar_contribution_count <= 4_000_000
        assert result.p2m.stage == "P2M" and result.p2m.level == tree.depth
        assert tuple(level.level for level in result.m2m_levels) == tuple(range(tree.depth - 1, -1, -1))
        assert result.p2m.output_le == result.p2m.oracle_output_le
        for level in result.m2m_levels:
            assert level.output_le == level.oracle_output_le
            assert level.max_abs_error == level.max_rel_error == 0.0
            assert level.monopole_conserved is True
        assert result.root_output_le == result.m2m_levels[-1].output_le
        assert result.evidence.root_monopole_f64_le == struct.pack("<d", float(np.sum(tree.masses)))
        assert validate_fmm_upward_v1(tree, hierarchy, tree.masses, result) == ()
        assert compare_fmm_upward_v1(tree, hierarchy, tree.masses, result) == ()
    assert before == (tree.positions.tobytes(), tree.masses.tobytes(), tuple(
        (c.center.tobytes(), c.half_width, c.children, c.particles) for c in tree.cells))


def test_frozen_exact_records_bind_all_inputs_outputs_oracles_errors_and_nonclaims() -> None:
    result = _run(2)
    assert tuple(f.name for f in fields(FMMUpwardInputV1)) == (
        "hierarchy_artifact_sha256", "source_tree_sha256", "positions_sha256",
        "masses_sha256", "order", "coefficient_abi", "coefficient_count",
        "scalar_contribution_count")
    assert tuple(f.name for f in fields(FMMUpwardLevelV1)) == (
        "stage", "level", "segment_offsets_le", "source_indices_le",
        "contributions_le", "output_shape", "output_le", "oracle_output_le",
        "input_sha256", "output_sha256", "oracle_sha256", "max_abs_error",
        "max_rel_error", "monopole_input_f64_le", "monopole_output_f64_le",
        "monopole_conserved")
    assert tuple(f.name for f in fields(FMMUpwardResultV1)) == (
        "inputs", "p2m", "m2m_levels", "root_output_le", "evidence")
    assert type(result.evidence) is FMMUpwardEvidenceV1
    assert not hasattr(result, "__dict__") and not hasattr(result.p2m, "__dict__")
    with pytest.raises(FrozenInstanceError):
        result.inputs.order = 1  # type: ignore[misc]
    for value in (
        result.evidence.hierarchy_artifact_sha256, result.evidence.source_tree_sha256,
        result.evidence.config_sha256, result.evidence.result_sha256,
        *(level.input_sha256 for level in (result.p2m, *result.m2m_levels)),
    ):
        assert len(value) == 64
    assert result.evidence.oracle_compared is True
    assert result.evidence.segmented_reduce_contract_compared is True
    assert result.evidence.current_fmm_compared is True
    assert result.evidence.full_fmm_solve is False
    assert result.evidence.evaluation is False
    assert result.evidence.native_execution is False
    assert result.evidence.performance_claim is None


@pytest.mark.parametrize("attack", (
    "particle_permutation", "center", "halfwidth", "reverse_child", "drop_child",
    "duplicate_child", "level_range", "coefficient_order", "translation_sign",
    "f32", "mass", "nan", "inf",
))
def test_scientific_attacks_are_detected_atomically(attack: str, monkeypatch) -> None:
    tree = _fixture()
    hierarchy = reconstruct_fmm_csr_v1(tree, coefficient_count=20)
    masses: object = tree.masses
    abi: object = multi_indices(3)
    if attack == "particle_permutation":
        values = list(struct.unpack("<4I", hierarchy.artifact.physical_to_logical_particle_le))
        values[0], values[1] = values[1], values[0]
        hierarchy = replace(hierarchy, artifact=replace(
            hierarchy.artifact, physical_to_logical_particle_le=struct.pack("<4I", *values)))
    elif attack in {"center", "halfwidth"}:
        field = "cell_center_f64_le" if attack == "center" else "half_width_f64_le"
        values = list(struct.iter_unpack("<d", getattr(hierarchy.artifact, field)))
        scalars = [item[0] for item in values]; scalars[0] += 0.125
        hierarchy = replace(hierarchy, artifact=replace(
            hierarchy.artifact, **{field: struct.pack(f"<{len(scalars)}d", *scalars)}))
    elif attack in {"reverse_child", "drop_child", "duplicate_child"}:
        children = list(struct.iter_unpack("<I", hierarchy.artifact.children_u32_le))
        values = [item[0] for item in children]
        if attack == "reverse_child": values[:2] = reversed(values[:2])
        elif attack == "drop_child": values.pop()
        else: values[-1] = values[-2]
        hierarchy = replace(hierarchy, artifact=replace(
            hierarchy.artifact, children_u32_le=struct.pack(f"<{len(values)}I", *values)))
    elif attack == "level_range":
        values = list(struct.iter_unpack("<I", hierarchy.artifact.level_offsets_le))
        offsets = [item[0] for item in values]; offsets[1] += 1
        hierarchy = replace(hierarchy, artifact=replace(
            hierarchy.artifact, level_offsets_le=struct.pack(f"<{len(offsets)}I", *offsets)))
    elif attack == "coefficient_order":
        abi = tuple(reversed(multi_indices(3)))
    elif attack == "translation_sign":
        real = upward_module._translated
        monkeypatch.setattr(upward_module, "_translated",
                            lambda child, delta, alpha, indices, location: -real(
                                child, delta, alpha, indices, location))
    elif attack == "f32":
        masses = _hard(tree.masses, np.float32)
    else:
        changed = np.array(tree.masses, copy=True)
        changed[0] = {"mass": changed[0] + 0.5, "nan": np.nan, "inf": np.inf}[attack]
        masses = _hard(changed)
    code = "LAY013" if attack in {
        "particle_permutation", "center", "halfwidth", "reverse_child", "drop_child",
        "duplicate_child", "level_range", "f32", "mass"} else "LAY015"
    _assert_code(code, lambda: execute_fmm_upward_v1(
        tree, hierarchy, masses=masses, order=3, coefficient_abi=abi))


@pytest.mark.parametrize("order", (True, 0, 4, 1.5, None))
def test_order_domain_and_exact_coefficient_count_fail_before_reduction(order: object, monkeypatch) -> None:
    tree = _fixture()
    hierarchy = reconstruct_fmm_csr_v1(tree, coefficient_count=4)
    monkeypatch.setattr(upward_module, "segmented_reduce_binary64_oracle",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("reducer reached")))
    _assert_code("LAY014", lambda: execute_fmm_upward_v1(
        tree, hierarchy, masses=tree.masses, order=order,
        coefficient_abi=multi_indices(1)))


def test_contribution_cap_is_checked_before_allocation_or_reducer(monkeypatch) -> None:
    tree = _fixture()
    hierarchy = reconstruct_fmm_csr_v1(tree, coefficient_count=20)
    monkeypatch.setattr(upward_module, "segmented_reduce_binary64_oracle",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("reducer reached")))
    _assert_code("LAY014", lambda: execute_fmm_upward_v1(
        tree, hierarchy, masses=tree.masses, order=3,
        coefficient_abi=multi_indices(3), max_scalar_contributions=1))


def test_candidate_never_delegates_to_independent_oracle_or_tree_traversal_helpers(monkeypatch) -> None:
    tree = _fixture()
    hierarchy = reconstruct_fmm_csr_v1(tree, coefficient_count=10)
    monkeypatch.setattr(upward_module, "_independent_upward_oracle",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("oracle reached")))
    monkeypatch.setattr(fmm, "p2m_coefficients",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("P2M helper reached")))
    monkeypatch.setattr(fmm, "translate_m2m",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("M2M helper reached")))
    monkeypatch.setattr(fmm, "fmm_accelerations",
                        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("solve reached")))
    result = execute_fmm_upward_v1(
        tree, hierarchy, masses=tree.masses, order=2,
        coefficient_abi=multi_indices(2), compare_independently=False)
    assert result.evidence.oracle_compared is False


def test_poisoned_segmented_reducer_oracle_and_current_fmm_are_each_detected(monkeypatch) -> None:
    baseline = _run(2)
    tree = _fixture()
    hierarchy = reconstruct_fmm_csr_v1(tree, coefficient_count=10)

    real_reduce = upward_module.segmented_reduce_binary64_oracle
    def bad_reduce(inputs):
        evidence = real_reduce(inputs)
        return replace(evidence, segment_sums=tuple(v + 1.0 for v in evidence.segment_sums),
                       segment_sums_le=b"".join(struct.pack("<d", v + 1.0) for v in evidence.segment_sums))
    monkeypatch.setattr(upward_module, "segmented_reduce_binary64_oracle", bad_reduce)
    _assert_code("LAY015", lambda: execute_fmm_upward_v1(
        tree, hierarchy, masses=tree.masses, order=2, coefficient_abi=multi_indices(2)))
    monkeypatch.setattr(upward_module, "segmented_reduce_binary64_oracle", real_reduce)

    monkeypatch.setattr(upward_module, "_independent_upward_oracle",
                        lambda *_a, **_k: (b"poison", ()))
    _assert_code("LAY015", lambda: execute_fmm_upward_v1(
        tree, hierarchy, masses=tree.masses, order=2, coefficient_abi=multi_indices(2)))
    monkeypatch.undo()

    monkeypatch.setattr(fmm, "p2m_coefficients",
                        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("poison current FMM")))
    assert compare_fmm_upward_v1(tree, hierarchy, tree.masses, baseline)[0].code == "LAY015"


def test_validator_rejects_candidate_byte_hash_conservation_and_claim_attacks() -> None:
    tree = _fixture()
    hierarchy = reconstruct_fmm_csr_v1(tree, coefficient_count=10)
    result = execute_fmm_upward_v1(
        tree, hierarchy, masses=tree.masses, order=2, coefficient_abi=multi_indices(2))
    attacks = (
        replace(result, root_output_le=result.root_output_le[:-8]),
        replace(result, p2m=replace(result.p2m, output_sha256="0" * 64)),
        replace(result, m2m_levels=tuple(reversed(result.m2m_levels))),
        replace(result, evidence=replace(result.evidence, full_fmm_solve=True)),
        replace(result, evidence=replace(result.evidence, result_sha256="0" * 64)),
    )
    for bad in attacks:
        assert validate_fmm_upward_v1(tree, hierarchy, tree.masses, bad)[0].code == "LAY015"


@pytest.mark.parametrize("phase", (
    "after_inputs", "after_p2m", "after_m2m", "after_comparison", "before_result"))
def test_lay999_injection_is_atomic_without_partial_result(phase: str) -> None:
    _assert_code("LAY999", lambda: _run(3, inject_failure_at=phase))
