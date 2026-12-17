from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path

import pytest

from relativity_kernel_dsl import _ir_model as M
from relativity_kernel_dsl.native_msl_v1 import (
    NativeMSLArtifactV1,
    NativeMSLCompileErrorV1,
    check_native_msl_eligibility_v1,
    compile_native_msl_v1,
)
from relativity_kernel_dsl.native_msl_inspection_v1 import inspect_native_msl_v1
from relativity_kernel_dsl.native_msl_integrity_v1 import (
    NativeMSLArtifactValidationErrorV1,
    NativeMSLIntegrityV1,
    dump_native_msl_inspection_json_v1,
    dump_native_msl_metadata_json_v1,
    native_msl_source_identities_v1,
    validate_native_msl_artifact_v1,
)
from relativity_kernel_dsl.native_msl_router_v1 import (
    NativeMSLFallbackDecisionV1,
    NativeMSLRouteErrorV1,
    NativeMSLRoutePolicyV1,
    NativeMSLRouteResultV1,
    NativeMSLTranslatedArtifactV1,
    route_native_msl_v1,
)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.reduce_frontend import parse_reduce_v1
from relativity_kernel_dsl.reduce_lowering import lower_reduce_module
from relativity_kernel_dsl.typed_ir import lower_module


ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    "field src: i32[]\nfield dst: i32[]\n"
    "kernel copy(n: i32):\n    for i in range(n):\n        dst[i] = src[i]\n"
)


def sample(source_id: str = "native-msl/slice8.rfrk"):
    module = lower_module(parse(SOURCE), source_id=source_id)
    artifact = compile_native_msl_v1(module, M.EntryId("e0"))
    eligibility = check_native_msl_eligibility_v1(module, M.EntryId("e0"))
    inspection = inspect_native_msl_v1(artifact, eligibility)
    emitter_id, emitter_sha, inspector_id, inspector_sha = native_msl_source_identities_v1()
    integrity = NativeMSLIntegrityV1(
        "relativity.native-msl-integrity/v1", "trusted-baseline-8",
        hashlib.sha256(artifact.typed_ir_dump.encode()).hexdigest(),
        hashlib.sha256(artifact.msl_utf8).hexdigest(),
        hashlib.sha256(dump_native_msl_metadata_json_v1(artifact).encode()).hexdigest(),
        hashlib.sha256(dump_native_msl_inspection_json_v1(inspection).encode()).hexdigest(),
        emitter_id, emitter_sha, inspector_id, inspector_sha, False, False,
    )
    return module, artifact, inspection, integrity


def translated(identity: str = "translated/sha256:abc") -> NativeMSLTranslatedArtifactV1:
    metadata = json.dumps({"identity": identity, "route": "translated"}, sort_keys=True, separators=(",", ":")) + "\n"
    return NativeMSLTranslatedArtifactV1(
        "relativity.native-msl-translated-artifact/v1", identity, b"translated-bytes", metadata
    )


def unsupported_sample():
    source = (
        "field values: f32[]\n"
        "kernel scalar_sum(n: i32):\n"
        "    reduce i in range(n) ordering=unordered:\n"
        "        result: f32 = add(identity=0.0) of values[i]\n"
    )
    return lower_reduce_module(parse_reduce_v1(source, source_id="native-msl/translated.rfrk"))


def forge(record, **changes):
    result = object.__new__(type(record))
    for name in record.__dataclass_fields__:
        object.__setattr__(result, name, changes.get(name, getattr(record, name)))
    return result


def assert_code(exc: BaseException, code: str) -> None:
    assert str(exc).startswith(code + ":")
    assert tuple(d.code for d in exc.diagnostics) == (code,)
    assert not hasattr(exc, "artifact") and not hasattr(exc, "inspection")


def test_slice8_trusted_integrity_reconstructs_exact_artifact_inspection_abi_and_trace():
    module, artifact, inspection, integrity = sample()
    assert validate_native_msl_artifact_v1(module, artifact, inspection, integrity) is None
    assert integrity.baseline_id == "trusted-baseline-8"
    assert integrity.provenance_authenticated is False
    assert integrity.sha256_is_authentication is False
    assert not hasattr(artifact, "integrity") and not hasattr(artifact, "seal")
    with pytest.raises(FrozenInstanceError):
        integrity.baseline_id = "forged"


@pytest.mark.parametrize("field,mutate", (
    ("module", lambda m, a, i: sample("substituted.rfrk")[0]),
    ("artifact", lambda m, a, i: replace(a, source_id="forged.rfrk")),
    ("source", lambda m, a, i: replace(a, msl_source=a.msl_source + "//x\n", msl_utf8=(a.msl_source + "//x\n").encode())),
    ("metadata", lambda m, a, i: replace(a, logical_resource_order=tuple(reversed(a.logical_resource_order)))),
    ("inspection", lambda m, a, i: replace(i, operation_order=tuple(reversed(i.operation_order)))),
))
def test_slice8_rejects_module_artifact_source_metadata_and_inspection_substitution(field, mutate):
    module, artifact, inspection, integrity = sample()
    attacked = mutate(module, artifact, inspection)
    args = [module, artifact, inspection, integrity]
    args[{"module": 0, "artifact": 1, "source": 1, "metadata": 1, "inspection": 2}[field]] = attacked
    with pytest.raises(NativeMSLArtifactValidationErrorV1) as caught:
        validate_native_msl_artifact_v1(*args)
    assert_code(caught.value, "NMSL201")


def test_slice8_exact_types_reject_subclasses_mutable_alias_and_self_seal_attempts():
    module, artifact, inspection, integrity = sample()
    class ArtifactSubclass(NativeMSLArtifactV1):
        pass
    forged = object.__new__(ArtifactSubclass)
    for name in artifact.__dataclass_fields__:
        object.__setattr__(forged, name, getattr(artifact, name))
    for args in (
        (object(), artifact, inspection, integrity),
        (module, forged, inspection, integrity),
        (module, artifact, inspection, forge(integrity, provenance_authenticated=True)),
    ):
        with pytest.raises(NativeMSLArtifactValidationErrorV1) as caught:
            validate_native_msl_artifact_v1(*args)
        assert_code(caught.value, "NMSL201")


def test_slice8_integrity_rejects_forged_hash_baseline_bools_and_noncanonical_json():
    module, artifact, inspection, integrity = sample()
    for changes in (
        {"baseline_id": ""},
        {"typed_ir_sha256": "A" * 64},
        {"sha256_is_authentication": True},
    ):
        with pytest.raises((TypeError, ValueError)):
            NativeMSLIntegrityV1(*tuple(changes.get(f, getattr(integrity, f)) for f in integrity.__dataclass_fields__))
    assert dump_native_msl_metadata_json_v1(artifact).endswith("\n")
    assert dump_native_msl_inspection_json_v1(inspection).endswith("\n")
    assert "NaN" not in dump_native_msl_inspection_json_v1(inspection)


def test_slice8_rejects_live_emitter_and_inspector_callable_identity_drift(monkeypatch):
    module, artifact, inspection, integrity = sample()
    import relativity_kernel_dsl.native_msl_integrity_v1 as boundary

    emitter = boundary._emitter.compile_native_msl_v1
    inspector = boundary._inspector.inspect_native_msl_v1
    monkeypatch.setattr(boundary._emitter, "compile_native_msl_v1", lambda *args: emitter(*args))
    with pytest.raises(NativeMSLArtifactValidationErrorV1) as caught:
        validate_native_msl_artifact_v1(module, artifact, inspection, integrity)
    assert_code(caught.value, "NMSL201")

    monkeypatch.setattr(boundary._emitter, "compile_native_msl_v1", emitter)
    monkeypatch.setattr(boundary._inspector, "inspect_native_msl_v1", lambda *args: inspector(*args))
    with pytest.raises(NativeMSLArtifactValidationErrorV1) as caught:
        validate_native_msl_artifact_v1(module, artifact, inspection, integrity)
    assert_code(caught.value, "NMSL201")


def test_slice8_direct_required_success_and_unsupported_never_call_adapter():
    module, artifact, inspection, integrity = sample()
    calls = []
    result = route_native_msl_v1(module, M.EntryId("e0"), NativeMSLRoutePolicyV1.DIRECT_REQUIRED,
                                 lambda *_: calls.append(1), integrity)
    assert type(result) is NativeMSLRouteResultV1 and result.status == "ROUTED"
    assert result.selected_route == "DIRECT" and result.direct_artifact == artifact
    assert result.inspection == inspection and result.fallback is None and calls == []

    unsupported = unsupported_sample()
    result = route_native_msl_v1(unsupported, M.EntryId("e0"), NativeMSLRoutePolicyV1.DIRECT_REQUIRED,
                                 lambda *_: calls.append(1), None)
    assert result.status == "UNSUPPORTED" and result.selected_route == "NONE"
    assert tuple(d.code for d in result.diagnostics) == ("NMSL100",) and calls == []


def test_slice8_translated_required_calls_only_adapter_once_without_direct_observation(monkeypatch):
    module, _, _, _ = sample()
    calls = []
    monkeypatch.setattr("relativity_kernel_dsl.native_msl_router_v1.compile_native_msl_v1",
                        lambda *_: pytest.fail("direct emitter observed"), raising=False)
    result = route_native_msl_v1(module, M.EntryId("e0"), NativeMSLRoutePolicyV1.TRANSLATED_REQUIRED,
                                 lambda m, e: calls.append((m, e)) or translated(), None)
    assert result.selected_route == "TRANSLATED" and result.translated_artifact == translated()
    assert len(calls) == 1 and result.fallback is None


def test_slice8_direct_then_translated_falls_back_only_for_canonical_nmsl100_and_records_identity():
    module, _, _, _ = sample()
    unsupported = unsupported_sample()
    calls = []
    result = route_native_msl_v1(unsupported, M.EntryId("e0"), NativeMSLRoutePolicyV1.DIRECT_THEN_TRANSLATED,
                                 lambda *_: calls.append(1) or translated("adapter/artifact/1"), None)
    assert len(calls) == 1 and result.selected_route == "TRANSLATED"
    assert type(result.fallback) is NativeMSLFallbackDecisionV1
    assert result.fallback.decision == "FALLBACK" and result.fallback.reason_code == "NMSL100"
    assert result.fallback.adapter_artifact_identity == "adapter/artifact/1"


@pytest.mark.parametrize("attack", ("invalid", "emitter", "inspection", "integrity"))
def test_slice8_direct_then_translated_never_launders_noncanonical_failures(monkeypatch, attack):
    module, _, _, integrity = sample()
    calls = []
    if attack == "invalid":
        module = replace(module, entries=())
    elif attack == "emitter":
        monkeypatch.setattr("relativity_kernel_dsl.native_msl_router_v1._compile_direct", lambda *_: (_ for _ in ()).throw(RuntimeError("NMSL100 disguised")))
    elif attack == "inspection":
        monkeypatch.setattr("relativity_kernel_dsl.native_msl_router_v1._inspect_direct", lambda *_: (_ for _ in ()).throw(RuntimeError("NMSL100 disguised")))
    else:
        integrity = replace(integrity, msl_sha256="0" * 64)
    with pytest.raises((NativeMSLCompileErrorV1, NativeMSLRouteErrorV1, NativeMSLArtifactValidationErrorV1)) as caught:
        route_native_msl_v1(module, M.EntryId("e0"), NativeMSLRoutePolicyV1.DIRECT_THEN_TRANSLATED,
                            lambda *_: calls.append(1) or translated(), integrity)
    assert calls == []
    assert str(caught.value).startswith(("NMSL001:", "NMSL002:", "NMSL201:", "NMSL900:"))


@pytest.mark.parametrize("adapter", (
    lambda *_: (_ for _ in ()).throw(RuntimeError("NMSL100: laundering")),
    lambda *_: object(),
    lambda *_: None,
))
def test_slice8_adapter_exception_or_malformed_result_is_exact_nmsl202_no_partial(adapter):
    module, _, _, _ = sample()
    with pytest.raises(NativeMSLRouteErrorV1) as caught:
        route_native_msl_v1(module, M.EntryId("e0"), NativeMSLRoutePolicyV1.TRANSLATED_REQUIRED,
                            adapter, None)
    assert_code(caught.value, "NMSL202")


def test_slice8_determinism_concurrency_and_no_translated_or_subprocess_imports():
    module, _, _, integrity = sample()
    def run(_):
        return route_native_msl_v1(module, M.EntryId("e0"), NativeMSLRoutePolicyV1.DIRECT_REQUIRED,
                                   lambda *_: pytest.fail("adapter called"), integrity)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(run, range(32)))
    assert len(set(results)) == 1
    direct_source = (ROOT / "src/relativity_kernel_dsl/native_msl_v1.py").read_text(encoding="utf-8")
    lowered = direct_source.lower()
    assert "spirv" not in lowered and "subprocess" not in lowered and "translated" not in lowered
    router_source = (ROOT / "src/relativity_kernel_dsl/native_msl_router_v1.py").read_text(encoding="utf-8")
    assert "subprocess" not in router_source and "spirv" not in router_source.lower()
