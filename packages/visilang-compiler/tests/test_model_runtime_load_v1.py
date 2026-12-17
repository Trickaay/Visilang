from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.model_runtime_load_v1 import (
    STDLIB_MODEL_REFERENCE_V1,
    U64_MAX_V1,
    LoadAttemptFactV1,
    LoadedModelCapabilityV1,
    LoadedModelStatusV1,
    ModelLoadErrorV1,
    ModelLoadRequestV1,
    ModelPublishedFactV1,
    ModelReleaseFactV1,
    ModelRuntimeV1,
    ProviderCatalogEntryV1,
    ProviderCatalogV1,
    ProviderLoadedModelCapabilityV1,
    build_stdlib_provider_catalog_v1,
)
from relativity_kernel_dsl.model_runtime_package_v1 import (
    build_tiny_model_package_trust_v1,
    generate_tiny_model_package_v1,
    parse_model_package_v1,
)
from relativity_kernel_dsl.model_runtime_provider_recording_v1 import (
    RecordingModelProviderV1,
)
from relativity_kernel_dsl.model_runtime_registry_v1 import (
    ModelCapabilityV1,
    build_model_registry_v1,
    model_registry_sha256_v1,
)


def fixture(*, epoch: int = 17, provider: RecordingModelProviderV1 | None = None):
    registry = build_model_registry_v1()
    trust = build_tiny_model_package_trust_v1(registry)
    package = parse_model_package_v1(generate_tiny_model_package_v1(registry), trust, registry)
    provider = provider or RecordingModelProviderV1()
    catalog = build_stdlib_provider_catalog_v1()
    runtime = ModelRuntimeV1(registry, catalog, provider, runtime_epoch=epoch)
    tiny = registry.entries[0]
    request = ModelLoadRequestV1(
        tiny.family_id, tiny.profile_id, tiny.revision,
        model_registry_sha256_v1(registry), package, trust, epoch,
        catalog.entries[0].provider_id, catalog.entries[0].build_sha256,
        tiny.capabilities,
    )
    return runtime, provider, request


def code(call) -> str:
    with pytest.raises(ModelLoadErrorV1) as caught:
        call()
    assert caught.value.diagnostics and caught.value.capability is None
    return caught.value.diagnostics[0].code


def test_slice4_catalog_is_exact_preimported_and_claims_nothing_physical():
    catalog = build_stdlib_provider_catalog_v1()
    assert type(catalog) is ProviderCatalogV1 and len(catalog.entries) == 1
    entry = catalog.entries[0]
    assert type(entry) is ProviderCatalogEntryV1
    assert entry.provider_id == STDLIB_MODEL_REFERENCE_V1
    assert len(entry.build_sha256) == len(entry.source_sha256) == 64
    assert entry.profile_id == "gpt2_tiny_fixture_v1"
    assert entry.capabilities == tuple(ModelCapabilityV1)
    assert entry.physical_single_copy is entry.uma is entry.zero_copy is False
    for record in (ProviderCatalogEntryV1, ProviderCatalogV1, ModelLoadRequestV1,
                   ProviderLoadedModelCapabilityV1, LoadedModelCapabilityV1,
                   LoadAttemptFactV1, ModelPublishedFactV1, ModelReleaseFactV1):
        assert record.__dataclass_params__.frozen and "__dict__" not in record.__slots__
    with pytest.raises(FrozenInstanceError):
        entry.provider_id = "changed"


def test_slice4_success_is_one_atomic_publication_with_exact_identity_and_derived_telemetry():
    runtime, provider, request = fixture()
    capability = runtime.load_model(request)
    assert type(capability) is LoadedModelCapabilityV1
    assert (capability.runtime_epoch, capability.model_id, capability.load_instance,
            capability.generation) == (17, 1, 1, 1)
    assert capability.status is LoadedModelStatusV1.OPEN
    assert capability.registry_sha256 == request.registry_sha256
    assert capability.package_sha256 == request.validated_package.package_sha256
    assert capability.profile_config_sha256 == request.validated_package.profile_config_sha256
    assert capability.tokenizer_descriptor_sha256 == request.validated_package.tokenizer_descriptor_sha256
    assert capability.generator_recipe_sha256 == request.validated_package.generator_recipe_sha256
    assert capability.provider_id == STDLIB_MODEL_REFERENCE_V1
    assert capability.capabilities == tuple(ModelCapabilityV1)
    assert capability.logical_base_weight_object_identity.startswith("model-runtime:17:model:1:")
    assert capability.physical_single_copy is capability.uma is capability.zero_copy is False
    assert runtime.inspect_model(capability) is capability
    assert provider.observations == ("load",)
    assert provider.visible_plans[0].package_sha256 == capability.package_sha256
    assert not hasattr(capability, "provider_handle") and not hasattr(capability, "provider_token")
    ledger = runtime.ledger
    assert tuple(type(f) for f in ledger) == (LoadAttemptFactV1, ModelPublishedFactV1)
    assert ledger[0].outcome == "PUBLISHED" and ledger[1].model_id == 1
    telemetry = runtime.telemetry()
    assert (telemetry.load_attempts, telemetry.published_models, telemetry.released_models) == (1, 1, 0)
    assert telemetry.physical_single_copy is telemetry.uma is telemetry.zero_copy is False


def test_slice4_full_profile_is_mr004_before_provider_observation():
    runtime, provider, request = fixture()
    full = build_model_registry_v1().entries[1]
    bad = replace(request, profile_id=full.profile_id, revision=full.revision,
                  required_capabilities=())
    assert code(lambda: runtime.load_model(bad)) == "MR004"
    assert provider.observations == ()
    assert runtime.ledger == () and runtime.next_model_id == 1


@pytest.mark.parametrize(("attack", "expected"), (
    ("request_type", "MR006"), ("epoch_zero", "MR010"), ("epoch_wrong", "MR010"),
    ("registry_hash", "MR006"), ("package_type", "MR006"), ("trust", "MR005"),
    ("provider", "MR011"), ("build", "MR011"), ("caps_duplicate", "MR001"),
    ("caps_order", "MR004"),
))
def test_slice4_malformed_forged_request_closes_before_provider(attack, expected):
    runtime, provider, request = fixture()
    value: object = request
    if attack == "request_type": value = object()
    elif attack == "epoch_zero": value = replace(request, expected_runtime_epoch=0)
    elif attack == "epoch_wrong": value = replace(request, expected_runtime_epoch=18)
    elif attack == "registry_hash": value = replace(request, registry_sha256="0" * 64)
    elif attack == "package_type": value = replace(request, validated_package=object())
    elif attack == "trust": value = replace(request, caller_trust=replace(request.caller_trust, package_sha256="0" * 64))
    elif attack == "provider": value = replace(request, provider_id="unknown")
    elif attack == "build": value = replace(request, provider_build_sha256="0" * 64)
    elif attack == "caps_duplicate": value = replace(request, required_capabilities=(ModelCapabilityV1.PREFILL,) * 2)
    else: value = replace(request, required_capabilities=tuple(reversed(request.required_capabilities)))
    assert code(lambda: runtime.load_model(value)) == expected
    assert provider.observations == () and runtime.ledger == () and runtime.next_model_id == 1


def test_slice4_forged_validated_package_is_revalidated_before_provider():
    runtime, provider, request = fixture()
    forged = replace(request.validated_package, package_sha256="0" * 64)
    assert code(lambda: runtime.load_model(replace(request, validated_package=forged))) == "MR006"
    assert provider.observations == () and runtime.ledger == ()


@pytest.mark.parametrize("attack", (
    "identity", "build", "package", "base", "tensors", "caps", "claim",
    "claim_type", "token_type", "subclass",
))
def test_slice4_provider_result_must_be_exact_and_temporary_result_is_released(attack):
    provider = RecordingModelProviderV1(result_attack=attack)
    runtime, provider, request = fixture(provider=provider)
    assert code(lambda: runtime.load_model(request)) in ("MR011", "MR012")
    assert provider.observations == ("load", "release")
    assert provider.release_count == 1
    assert runtime.ledger == () and runtime.next_model_id == 1


@pytest.mark.parametrize("mode", ("raise_before", "raise_after_mutation", "disguised_success"))
def test_slice4_provider_exception_or_disguised_success_never_publishes(mode):
    provider = RecordingModelProviderV1(load_mode=mode)
    runtime, provider, request = fixture(provider=provider)
    assert code(lambda: runtime.load_model(request)) == "MR011"
    assert runtime.ledger == () and runtime.next_model_id == 1
    if mode == "raise_before":
        assert provider.release_count == 0
    elif mode == "raise_after_mutation":
        assert provider.release_count == 0  # unknown provider mutation exposed no capability
    else:
        assert provider.release_count == 0


@pytest.mark.parametrize("step", (
    "before_registry", "after_registry", "before_package", "after_package",
    "before_trust", "after_trust", "before_capabilities", "after_capabilities",
    "before_budgets", "after_budgets", "before_provider", "after_provider",
    "before_staging", "after_staging", "before_fact", "after_fact",
    "before_publication", "after_publication",
))
def test_slice4_failure_injection_has_no_partial_publication_or_sequence_gap(step):
    runtime, provider, request = fixture()
    def inject(actual):
        if actual == step:
            raise RuntimeError("injected")
    assert code(lambda: runtime.load_model(request, failure_injector=inject)) == "MR011"
    assert runtime.ledger == () and runtime.next_model_id == 1 and runtime.loaded_models == ()
    if "provider" in step or step in {"before_staging", "after_staging", "before_fact", "after_fact", "before_publication", "after_publication"}:
        assert provider.release_count == (0 if step == "before_provider" else 1)
    assert runtime.load_model(request).model_id == 1


def test_slice4_reentrant_load_is_busy_mr010_and_outer_load_remains_atomic():
    runtime, provider, request = fixture()
    provider.reentrant_call = lambda: runtime.load_model(request)
    capability = runtime.load_model(request)
    assert capability.model_id == 1
    assert provider.reentrant_error_code == "MR010"
    assert provider.observations == ("load",)


def test_slice4_release_exact_identity_stale_copy_foreign_double_and_reload_aba():
    runtime, provider, request = fixture()
    first = runtime.load_model(request)
    copied = replace(first)
    assert copied == first and copied is not first
    assert code(lambda: runtime.inspect_model(copied)) == "MR010"
    other, _, other_request = fixture(epoch=99)
    foreign = other.load_model(other_request)
    assert code(lambda: runtime.release_model(foreign)) == "MR010"
    released = runtime.release_model(first)
    assert released.status is LoadedModelStatusV1.RELEASED
    assert released.model_id == first.model_id and released.generation == first.generation
    assert runtime.inspect_model(released) is released
    assert provider.release_count == 1
    assert code(lambda: runtime.release_model(first)) == "MR010"
    assert code(lambda: runtime.release_model(released)) == "MR010"
    second = runtime.load_model(request)
    assert (second.model_id, second.generation) == (2, 2)
    assert second.base_weight_semantic_identity == first.base_weight_semantic_identity
    assert second.logical_base_weight_object_identity != first.logical_base_weight_object_identity
    assert provider.release_count == 1
    assert tuple(type(f) for f in runtime.ledger) == (
        LoadAttemptFactV1, ModelPublishedFactV1, ModelReleaseFactV1,
        LoadAttemptFactV1, ModelPublishedFactV1,
    )


def test_slice4_u64_overflow_and_runtime_epoch_exactness_fail_closed_without_provider():
    provider = RecordingModelProviderV1()
    with pytest.raises(ModelLoadErrorV1, match="MR010"):
        fixture(epoch=0, provider=provider)
    with pytest.raises(ModelLoadErrorV1, match="MR010"):
        fixture(epoch=U64_MAX_V1 + 1, provider=provider)
    runtime, provider, request = fixture(provider=provider)
    runtime._next_model_id = U64_MAX_V1 + 1
    assert code(lambda: runtime.load_model(request)) == "MR010"
    assert provider.observations == () and runtime.ledger == ()


def test_slice4_catalog_forgery_and_physical_claims_fail_at_construction():
    base = build_stdlib_provider_catalog_v1(); entry = base.entries[0]
    provider = RecordingModelProviderV1(); registry = build_model_registry_v1()
    attacks = (
        replace(base, entries=()),
        replace(base, entries=(replace(entry, provider_id="other"),)),
        replace(base, entries=(replace(entry, capabilities=()),)),
        replace(base, entries=(replace(entry, physical_single_copy=True),)),
        replace(base, entries=(replace(entry, uma=0),)),
    )
    for catalog in attacks:
        expected = "MR012" if catalog.entries and (
            catalog.entries[0].physical_single_copy or type(catalog.entries[0].uma) is not bool
        ) else "MR011"
        with pytest.raises(ModelLoadErrorV1, match=expected):
            ModelRuntimeV1(registry, catalog, provider, runtime_epoch=1)
    assert provider.observations == ()


def test_slice4_fresh_process_identity_is_deterministic_and_modules_remain_private():
    repo = Path(__file__).resolve().parents[1]
    script = """
from relativity_kernel_dsl.model_runtime_registry_v1 import build_model_registry_v1, model_registry_sha256_v1
from relativity_kernel_dsl.model_runtime_package_v1 import build_tiny_model_package_trust_v1, generate_tiny_model_package_v1, parse_model_package_v1
from relativity_kernel_dsl.model_runtime_load_v1 import ModelLoadRequestV1, ModelRuntimeV1, build_stdlib_provider_catalog_v1
from relativity_kernel_dsl.model_runtime_provider_recording_v1 import RecordingModelProviderV1
r = build_model_registry_v1(); t = build_tiny_model_package_trust_v1(r)
p = parse_model_package_v1(generate_tiny_model_package_v1(r), t, r)
c = build_stdlib_provider_catalog_v1(); e = r.entries[0]
q = ModelLoadRequestV1(e.family_id,e.profile_id,e.revision,model_registry_sha256_v1(r),p,t,7,c.entries[0].provider_id,c.entries[0].build_sha256,e.capabilities)
x = ModelRuntimeV1(r,c,RecordingModelProviderV1(),runtime_epoch=7).load_model(q)
print(x.model_id, x.generation, x.base_weight_semantic_identity, x.logical_base_weight_object_identity)
"""
    outputs = []
    for seed in ("1", "777"):
        env = os.environ.copy(); env["PYTHONHASHSEED"] = seed
        env["PYTHONDONTWRITEBYTECODE"] = "1"; env["PYTHONPATH"] = str(repo / "src")
        outputs.append(subprocess.run(
            [sys.executable, "-c", script], cwd=repo, env=env, check=True,
            capture_output=True, text=True,
        ).stdout)
    assert outputs[0] == outputs[1]
    package_root = (repo / "src" / "relativity_kernel_dsl" / "__init__.py").read_text("utf-8")
    assert "model_runtime_load_v1" not in package_root
    source = (repo / "src" / "relativity_kernel_dsl" / "model_runtime_load_v1.py").read_text("utf-8").lower()
    for forbidden in ("importlib", "os.environ", "platform", "numpy", "torch", "transformers", "mlx"):
        assert forbidden not in source
