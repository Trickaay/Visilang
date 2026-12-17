"""TensorIR-v1 Slice 10 explicit capability, route, and fallback contract."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.tensor_ir_v1 import (
    MatmulAttributesV1, TensorOpcodeV1, dump_tensor_module_v1,
)
from relativity_kernel_dsl.tensor_shapes_v1 import (
    bind_tensor_module_v1, dump_bound_tensor_program_v1,
)
from relativity_kernel_dsl.tensor_oracle_v1 import execute_tensor_oracle_v1
from relativity_kernel_dsl.tensor_router_v1 import (
    SupportedTensorRouteV1,
    TensorAdapterObservationFactsV1,
    TensorCapabilityCatalogV1,
    TensorExecutionModeV1,
    TensorPlatformV1,
    TensorProfileV1,
    TensorRouteClaimsV1,
    TensorRouteInvalidErrorV1,
    TensorRoutePhaseErrorV1,
    TensorRoutePhaseV1,
    UnsupportedTensorRouteV1,
    dump_tensor_capability_catalog_v1,
    dump_tensor_route_result_v1,
    route_tensor_program_v1,
)
from relativity_kernel_dsl.tensor_transformer_v1 import build_transformer_fixture_v1


ROOT = Path(__file__).resolve().parents[1]
PROFILE = TensorProfileV1.F32_DENSE_RANK_0_4
ALL_CAPABILITIES = tuple((opcode, PROFILE) for opcode in TensorOpcodeV1)
ALL_PHASES = tuple(TensorRoutePhaseV1.PRE_IMPORT for _ in ALL_CAPABILITIES)


def catalog(fixture, *, platform=TensorPlatformV1.WINDOWS, available=False,
            capabilities=ALL_CAPABILITIES, phases=ALL_PHASES):
    return TensorCapabilityCatalogV1(
        "relativity.tensor-capability-catalog/v1", platform, available,
        fixture.module_sha256,
        hashlib.sha256(dump_bound_tensor_program_v1(fixture.bound_program)).hexdigest(),
        capabilities, phases,
    )


def route(fixture, mode, cap, **kwargs):
    return route_tensor_program_v1(fixture.module, fixture.bound_program, cap, mode, **kwargs)


def test_slice10_stdlib_direct_decision_is_separate_from_optional_single_execution():
    fixture = build_transformer_fixture_v1(); cap = catalog(fixture)
    calls = []
    decision = route(fixture, TensorExecutionModeV1.STDLIB_REFERENCE_ONLY, cap,
                     stdlib_adapter=lambda *_: calls.append(1))
    assert type(decision) is SupportedTensorRouteV1
    assert decision.selected_route == "STDLIB_REFERENCE"
    assert decision.decision_code == "TENSOR_ROUTE_SUPPORTED"
    assert decision.reason_code == "STDLIB_REFERENCE_EXPLICIT"
    assert not decision.fallback_used and decision.artifact is None and calls == []
    assert decision.phase_transcript == (TensorRoutePhaseV1.PRE_IMPORT,)
    assert decision.observations == TensorAdapterObservationFactsV1(False, False, False, False, 0)

    expected = execute_tensor_oracle_v1(fixture.bound_program, fixture.inputs)
    executed = route(fixture, TensorExecutionModeV1.STDLIB_REFERENCE_ONLY, cap,
                     execute_selected=True, adapter_inputs=fixture.inputs,
                     stdlib_adapter=lambda p, inputs: calls.append((p, inputs)) or expected)
    assert len(calls) == 1 and executed.artifact == expected
    assert executed.observations.stdlib_adapter_invoked
    assert executed.claims.stdlib_reference_executed
    assert not executed.claims.mlx_gate_satisfied and not executed.claims.mlx_executed


def test_slice10_windows_mlx_only_is_exact_tmlx101_without_any_observation(monkeypatch):
    fixture = build_transformer_fixture_v1(); calls = []
    monkeypatch.setitem(sys.modules, "mlx", None)
    result = route(fixture, TensorExecutionModeV1.MLX_ONLY, catalog(fixture),
                   execute_selected=True,
                   mlx_adapter=lambda *_: calls.append("mlx"),
                   stdlib_adapter=lambda *_: calls.append("stdlib"),
                   source_emitter=lambda *_: calls.append("source"))
    assert type(result) is UnsupportedTensorRouteV1
    assert result.selected_route == "NONE" and result.reason_code == "TMLX101"
    assert not result.fallback_used and calls == []
    assert result.phase_transcript == (TensorRoutePhaseV1.PRE_IMPORT,)
    assert result.observations == TensorAdapterObservationFactsV1(False, False, False, False, 0)
    assert sys.modules["mlx"] is None


def test_slice10_unsupported_operation_profile_preflight_and_explicit_fallback_only():
    fixture = build_transformer_fixture_v1()
    used = {op.opcode for op in fixture.module.operations}
    missing = next(op for op in TensorOpcodeV1 if op in used)
    capabilities = tuple(item for item in ALL_CAPABILITIES if item[0] is not missing)
    phases = tuple(TensorRoutePhaseV1.PRE_IMPORT for _ in capabilities)
    cap = catalog(fixture, platform=TensorPlatformV1.MACOS, available=True,
                  capabilities=capabilities, phases=phases)
    calls = []
    unsupported = route(fixture, TensorExecutionModeV1.MLX_ONLY, cap,
                        stdlib_adapter=lambda *_: calls.append(1))
    assert type(unsupported) is UnsupportedTensorRouteV1
    assert unsupported.reason_code == "TMLX100" and calls == []

    expected = execute_tensor_oracle_v1(fixture.bound_program, fixture.inputs)
    fallback = route(fixture, TensorExecutionModeV1.MLX_THEN_STDLIB_REFERENCE, cap,
                     execute_selected=True, adapter_inputs=fixture.inputs,
                     stdlib_adapter=lambda *_: calls.append(1) or expected)
    assert type(fallback) is SupportedTensorRouteV1
    assert fallback.selected_route == "STDLIB_REFERENCE_FALLBACK"
    assert fallback.reason_code == "TMLX100" and fallback.fallback_used
    assert fallback.artifact == expected and len(calls) == 1
    assert fallback.claims == TensorRouteClaimsV1(True, False, False, False, False, False, False, False, False)
    assert tuple(x.data_sha256 for x in fallback.artifact.checkpoints) == tuple(
        x.data_sha256 for x in expected.checkpoints)


def test_slice10_mlx_then_stdlib_falls_back_for_windows_tmlx101_only_when_explicit():
    fixture = build_transformer_fixture_v1(); calls = []
    result = route(fixture, TensorExecutionModeV1.MLX_THEN_STDLIB_REFERENCE, catalog(fixture),
                   stdlib_adapter=lambda *_: calls.append(1))
    assert type(result) is SupportedTensorRouteV1
    assert result.selected_route == "STDLIB_REFERENCE_FALLBACK"
    assert result.reason_code == "TMLX101" and result.fallback_used and calls == []
    assert not result.claims.mlx_gate_satisfied


@pytest.mark.parametrize("phase,code", tuple(zip(
    tuple(p for p in TensorRoutePhaseV1 if p is not TensorRoutePhaseV1.PRE_IMPORT),
    ("TMLX102", "TMLX103", "TMLX104", "TMLX105", "TMLX106", "TMLX107", "TMLX108", "TMLX109", "TMLX110"),
)))
def test_slice10_each_post_observation_phase_failure_is_atomic_and_never_falls_back(phase, code):
    fixture = build_transformer_fixture_v1(); calls = []
    cap = catalog(fixture, platform=TensorPlatformV1.MACOS, available=True)
    def adapter(*_):
        calls.append(1)
        raise TensorRoutePhaseErrorV1(phase)
    result = route(fixture, TensorExecutionModeV1.MLX_THEN_STDLIB_REFERENCE, cap,
                   execute_selected=True, mlx_adapter=adapter,
                   stdlib_adapter=lambda *_: calls.append("fallback"))
    assert type(result) is UnsupportedTensorRouteV1
    assert result.reason_code == code and not result.fallback_used
    assert result.selected_route == "NONE" and result.artifact is None
    assert calls == [1] and result.observations.mlx_adapter_invoked
    assert result.phase_transcript == (TensorRoutePhaseV1.PRE_IMPORT, phase)


def test_slice10_disguised_tmlx100_phase_subclass_and_unexpected_exception_after_observation_are_tmlx110():
    fixture = build_transformer_fixture_v1(); cap = catalog(
        fixture, platform=TensorPlatformV1.MACOS, available=True)
    class PhaseSubclass(TensorRoutePhaseErrorV1):
        pass
    for error in (RuntimeError("TMLX100: disguised"), ValueError("TMLX101"),
                  PhaseSubclass(TensorRoutePhaseV1.IMPORT)):
        fallback = []
        result = route(fixture, TensorExecutionModeV1.MLX_THEN_STDLIB_REFERENCE, cap,
                       execute_selected=True,
                       mlx_adapter=lambda *_, e=error: (_ for _ in ()).throw(e),
                       stdlib_adapter=lambda *_: fallback.append(1))
        assert type(result) is UnsupportedTensorRouteV1
        assert result.reason_code == "TMLX110" and not result.fallback_used
        assert result.observations.mlx_adapter_invoked and fallback == []


def test_slice10_route_records_reject_mode_transcript_observation_and_claim_forgery():
    fixture = build_transformer_fixture_v1(); cap = catalog(fixture)
    direct = route(fixture, TensorExecutionModeV1.STDLIB_REFERENCE_ONLY, cap)
    attacks = (
        {"requested_mode": TensorExecutionModeV1.MLX_ONLY},
        {"phase_transcript": (TensorRoutePhaseV1.PRE_IMPORT, TensorRoutePhaseV1.IMPORT)},
        {"observations": TensorAdapterObservationFactsV1(False, True, False, False, 1)},
        {"claims": TensorRouteClaimsV1(True, False, False, False, False, False, False, False, False)},
    )
    for changes in attacks:
        with pytest.raises((TypeError, ValueError)):
            replace(direct, **changes)


def test_slice10_adapter_throw_malformed_subclass_mutable_and_alias_fail_closed():
    fixture = build_transformer_fixture_v1(); cap = catalog(fixture)
    expected = execute_tensor_oracle_v1(fixture.bound_program, fixture.inputs)
    class ResultSubclass(type(expected)):
        pass
    forged = object.__new__(ResultSubclass)
    for name in expected.__dataclass_fields__:
        object.__setattr__(forged, name, getattr(expected, name))
    attacks = (
        lambda *_: (_ for _ in ()).throw(RuntimeError("boom")),
        lambda *_: object(), lambda *_: {"mutable": True}, lambda *_: forged,
        lambda *_: replace(expected, outputs=expected.outputs + (expected.outputs[0],)),
    )
    for adapter in attacks:
        result = route(fixture, TensorExecutionModeV1.STDLIB_REFERENCE_ONLY, cap,
                       execute_selected=True, adapter_inputs=fixture.inputs,
                       stdlib_adapter=adapter)
        assert type(result) is UnsupportedTensorRouteV1
        assert result.reason_code == "TMLX110" and result.artifact is None
        assert result.observations.adapter_invocation_count == 1


def test_slice10_catalog_stale_hash_duplicate_order_phase_and_claim_attacks_are_invalid():
    fixture = build_transformer_fixture_v1(); good = catalog(fixture)
    variants = (
        replace(good, module_sha256="0" * 64),
        replace(good, program_sha256="0" * 64),
        replace(good, supported_opcode_profiles=good.supported_opcode_profiles + (good.supported_opcode_profiles[0],),
                phases=good.phases + (TensorRoutePhaseV1.PRE_IMPORT,)),
        replace(good, supported_opcode_profiles=(good.supported_opcode_profiles[1], good.supported_opcode_profiles[0]) + good.supported_opcode_profiles[2:]),
        replace(good, phases=(TensorRoutePhaseV1.IMPORT,) + good.phases[1:]),
    )
    for attacked in variants:
        with pytest.raises(TensorRouteInvalidErrorV1) as caught:
            route(fixture, TensorExecutionModeV1.MLX_ONLY, attacked)
        assert caught.value.diagnostics[0].code.startswith("TIR")
    result = route(fixture, TensorExecutionModeV1.STDLIB_REFERENCE_ONLY, good)
    with pytest.raises((FrozenInstanceError, AttributeError)):
        result.claims.mlx_executed = True
    assert dump_tensor_capability_catalog_v1(good) == dump_tensor_capability_catalog_v1(catalog(fixture))


def test_slice10_invalid_tensorir_is_never_unsupported_or_fallback():
    fixture = build_transformer_fixture_v1()
    bad_module = replace(fixture.module, results=())
    with pytest.raises(TensorRouteInvalidErrorV1) as caught:
        route_tensor_program_v1(bad_module, fixture.bound_program, catalog(fixture),
                                TensorExecutionModeV1.MLX_THEN_STDLIB_REFERENCE)
    assert caught.value.diagnostics[0].code in {f"TIR{i:03d}" for i in range(1, 15)}


def test_slice10_semantically_invalid_bound_operation_is_tir_not_capability_fallback():
    fixture = build_transformer_fixture_v1()
    operations = fixture.module.operations
    bad_operation = replace(operations[-1], attributes=MatmulAttributesV1(False, False))
    bad_module = replace(fixture.module, operations=operations[:-1] + (bad_operation,))
    bad_program = bind_tensor_module_v1(bad_module, ())
    cap = TensorCapabilityCatalogV1(
        "relativity.tensor-capability-catalog/v1", TensorPlatformV1.MACOS, True,
        hashlib.sha256(dump_tensor_module_v1(bad_module)).hexdigest(),
        hashlib.sha256(dump_bound_tensor_program_v1(bad_program)).hexdigest(),
        ALL_CAPABILITIES, ALL_PHASES,
    )
    adapter_calls = []
    with pytest.raises(TensorRouteInvalidErrorV1) as caught:
        route_tensor_program_v1(
            bad_module, bad_program, cap,
            TensorExecutionModeV1.MLX_THEN_STDLIB_REFERENCE,
            stdlib_adapter=lambda *_: adapter_calls.append(1),
        )
    assert caught.value.diagnostics[0].code in {f"TIR{i:03d}" for i in range(1, 15)}
    assert adapter_calls == []


def test_slice10_hashes_frozen_complete_and_deterministic_concurrent_fresh_process():
    fixture = build_transformer_fixture_v1(); cap = catalog(fixture)
    expected = route(fixture, TensorExecutionModeV1.MLX_THEN_STDLIB_REFERENCE, cap)
    assert expected.module_sha256 == fixture.module_sha256
    assert expected.program_sha256 == hashlib.sha256(
        dump_bound_tensor_program_v1(fixture.bound_program)).hexdigest()
    assert expected.catalog_sha256 == hashlib.sha256(dump_tensor_capability_catalog_v1(cap)).hexdigest()
    payload = dump_tensor_route_result_v1(expected)
    assert dump_tensor_route_result_v1(route(fixture, TensorExecutionModeV1.MLX_THEN_STDLIB_REFERENCE, catalog(fixture))) == payload
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = tuple(pool.map(lambda _: dump_tensor_route_result_v1(route(
            build_transformer_fixture_v1(), TensorExecutionModeV1.MLX_THEN_STDLIB_REFERENCE,
            catalog(build_transformer_fixture_v1()))), range(24)))
    assert all(row == payload for row in rows)
    script = (
        "from relativity_kernel_dsl.tensor_transformer_v1 import build_transformer_fixture_v1 as b;"
        "from relativity_kernel_dsl.tensor_router_v1 import *;"
        "from relativity_kernel_dsl.tensor_ir_v1 import TensorOpcodeV1;import hashlib;f=b();p=TensorProfileV1.F32_DENSE_RANK_0_4;"
        "from relativity_kernel_dsl.tensor_shapes_v1 import dump_bound_tensor_program_v1 as d;"
        "c=TensorCapabilityCatalogV1('relativity.tensor-capability-catalog/v1',TensorPlatformV1.WINDOWS,False,f.module_sha256,hashlib.sha256(d(f.bound_program)).hexdigest(),tuple((o,p) for o in TensorOpcodeV1),tuple(TensorRoutePhaseV1.PRE_IMPORT for o in TensorOpcodeV1));"
        "print(hashlib.sha256(dump_tensor_route_result_v1(route_tensor_program_v1(f.module,f.bound_program,c,TensorExecutionModeV1.MLX_THEN_STDLIB_REFERENCE))).hexdigest())"
    )
    env = dict(os.environ); env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + str(ROOT)
    observed = subprocess.check_output([sys.executable, "-c", script], cwd=ROOT, env=env, text=True).strip()
    assert observed == hashlib.sha256(payload).hexdigest()


def test_slice10_source_has_no_mlx_import_or_source_emission():
    source = (ROOT / "src/relativity_kernel_dsl/tensor_router_v1.py").read_text("utf-8")
    lowered = source.lower()
    assert "import mlx" not in lowered and "from mlx" not in lowered
    assert "source_emitter(" not in lowered and "exec(" not in lowered and "subprocess" not in lowered
