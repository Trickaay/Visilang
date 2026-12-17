from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.model_runtime_registry_v1 import (
    ModelActivationV1,
    ModelArchitectureV1,
    ModelAttentionV1,
    ModelCapabilityV1,
    ModelDTypeV1,
    ModelFamilyIdV1,
    ModelNormalizationV1,
    ModelOriginKindV1,
    ModelOriginV1,
    ModelPositionEmbeddingV1,
    ModelProfileConfigV1,
    ModelProfileIdV1,
    ModelProfileStatusV1,
    ModelProvenancePolicyV1,
    ModelQKVLayoutV1,
    ModelRegistryDiagnosticV1,
    ModelRegistryDumpErrorV1,
    ModelRegistryEntryV1,
    ModelRegistryResolutionV1,
    ModelRegistryV1,
    ModelRevisionV1,
    TokenizerIdV1,
    build_model_registry_v1,
    dump_model_registry_v1,
    model_registry_sha256_v1,
    resolve_model_registry_v1,
    validate_model_registry_v1,
)


def registry() -> ModelRegistryV1:
    return build_model_registry_v1()


def codes(value: object) -> tuple[str, ...]:
    return tuple(item.code for item in validate_model_registry_v1(value))


def request(entry: ModelRegistryEntryV1, capabilities: tuple[ModelCapabilityV1, ...] = ()) -> ModelRegistryResolutionV1:
    return resolve_model_registry_v1(
        registry(), entry.family_id, entry.profile_id, entry.revision, capabilities
    )


def test_slice1_record_inventory_is_exact_frozen_slotted_and_tuple_owned():
    inventory = {
        ModelFamilyIdV1: ("value",), ModelProfileIdV1: ("value",),
        ModelRevisionV1: ("value",), TokenizerIdV1: ("value",),
        ModelArchitectureV1: (
            "position_embedding", "normalization", "qkv_layout", "attention",
            "activation", "tied_embedding_head", "weight_dtype", "logits_dtype", "kv_dtype",
        ),
        ModelProfileConfigV1: (
            "vocab_size", "context_length", "hidden_size", "layers", "attention_heads",
            "kv_heads", "head_dim", "ffn_size", "batch_size", "dropout_enabled",
            "expected_physical_tensors", "expected_logical_tensors", "expected_weight_elements",
            "expected_weight_bytes", "max_package_bytes", "max_manifest_bytes",
            "max_physical_tensors", "max_total_weight_bytes", "max_live_sessions",
            "max_scalar_reference_steps",
        ),
        ModelOriginV1: ("kind", "source_id", "revision"),
        ModelProvenancePolicyV1: (
            "redistribution_policy", "publisher_authenticated", "provenance_proven",
            "license_cleared",
        ),
        ModelRegistryEntryV1: (
            "family_id", "profile_id", "revision", "tokenizer_id", "architecture", "config",
            "capabilities", "status", "loadable", "package_selector", "tokenizer_selector",
            "provider_selector", "origin", "provenance_policy",
        ),
        ModelRegistryV1: ("schema", "entries"),
        ModelRegistryDiagnosticV1: ("code", "message"),
        ModelRegistryResolutionV1: (
            "family_id", "profile_id", "revision", "required_capabilities", "entry", "diagnostics",
        ),
    }
    for record, names in inventory.items():
        assert tuple(field.name for field in fields(record)) == names
        assert record.__dataclass_params__.frozen
        assert "__dict__" not in record.__slots__
    root = registry()
    with pytest.raises(FrozenInstanceError):
        root.schema = "changed"
    with pytest.raises((AttributeError, TypeError)):
        root.extra = "impossible"
    assert type(root.entries) is tuple
    assert all(type(item.capabilities) is tuple for item in root.entries)


def test_slice1_enum_inventories_are_closed():
    assert tuple(x.value for x in ModelCapabilityV1) == (
        "TOKENIZE_UTF8_BYTES_258_V1", "NEXT_LOGITS_F32", "GREEDY", "PREFILL",
        "DECODE_ONE", "KV_CACHE_DENSE_F32_FIXED_V1",
    )
    assert tuple(x.value for x in ModelProfileStatusV1) == (
        "IMPLEMENTED_FIXTURE_ONLY", "UNSUPPORTED_METADATA_ONLY",
    )
    assert tuple(x.value for x in ModelPositionEmbeddingV1) == ("LEARNED_ABSOLUTE",)
    assert tuple(x.value for x in ModelNormalizationV1) == ("PRE_LN",)
    assert tuple(x.value for x in ModelQKVLayoutV1) == ("FUSED_Q_K_V",)
    assert tuple(x.value for x in ModelAttentionV1) == ("CAUSAL_DENSE_MHA",)
    assert tuple(x.value for x in ModelActivationV1) == ("GELU_TANH",)
    assert tuple(x.value for x in ModelDTypeV1) == ("F32",)
    assert tuple(x.value for x in ModelOriginKindV1) == ("LOCAL_FROZEN_FIXTURE", "METADATA_ONLY")


def test_slice1_registry_has_exact_canonical_tiny_and_full_rows():
    root = registry()
    assert root.schema == "relativity.model-registry/v1"
    assert validate_model_registry_v1(root) == ()
    assert tuple((x.family_id.value, x.profile_id.value, x.revision.value) for x in root.entries) == (
        ("gpt2_decoder_v1", "gpt2_tiny_fixture_v1", "fixture-v1"),
        ("gpt2_decoder_v1", "gpt2_base_124m_f32", "metadata-v1"),
    )
    tiny, full = root.entries
    assert tiny.tokenizer_id == TokenizerIdV1("utf8_bytes_258_v1")
    assert tiny.config == ModelProfileConfigV1(
        258, 8, 8, 2, 2, 2, 4, 32, 1, False,
        28, 29, 3888, 15552, 1024 * 1024, 64 * 1024, 32, 256 * 1024, 8, 100_000_000,
    )
    assert tiny.architecture == ModelArchitectureV1(
        ModelPositionEmbeddingV1.LEARNED_ABSOLUTE, ModelNormalizationV1.PRE_LN,
        ModelQKVLayoutV1.FUSED_Q_K_V, ModelAttentionV1.CAUSAL_DENSE_MHA,
        ModelActivationV1.GELU_TANH, True, ModelDTypeV1.F32, ModelDTypeV1.F32,
        ModelDTypeV1.F32,
    )
    assert tiny.capabilities == tuple(ModelCapabilityV1)
    assert tiny.status is ModelProfileStatusV1.IMPLEMENTED_FIXTURE_ONLY
    assert tiny.loadable is True
    assert tiny.package_selector == "builtin:gpt2_tiny_fixture_v1/fixture-v1"
    assert tiny.tokenizer_selector == "builtin:utf8_bytes_258_v1"
    assert tiny.provider_selector == "stdlib:gpt2_tiny_fixture_v1"
    assert tiny.provenance_policy == ModelProvenancePolicyV1(
        "NO_REDISTRIBUTION_TEST_FIXTURE", False, False, False
    )

    assert full.config.vocab_size == 50257
    assert (full.config.context_length, full.config.hidden_size, full.config.layers) == (1024, 768, 12)
    assert (full.config.attention_heads, full.config.kv_heads, full.config.head_dim, full.config.ffn_size) == (12, 12, 64, 3072)
    assert full.status is ModelProfileStatusV1.UNSUPPORTED_METADATA_ONLY
    assert full.loadable is False
    assert full.capabilities == ()
    assert full.tokenizer_id is None
    assert full.package_selector is full.tokenizer_selector is full.provider_selector is None


def test_slice1_canonical_dump_hash_concurrency_and_fresh_process_are_deterministic():
    root = registry()
    dumped = dump_model_registry_v1(root)
    assert type(dumped) is bytes and dumped.endswith(b"\n") and not dumped.endswith(b"\n\n")
    assert dumped.decode("ascii") == json.dumps(
        json.loads(dumped), ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ) + "\n"
    digest = hashlib.sha256(dumped).hexdigest()
    assert model_registry_sha256_v1(root) == digest
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert set(pool.map(lambda _: dump_model_registry_v1(root), range(64))) == {dumped}
        assert set(pool.map(lambda _: model_registry_sha256_v1(root), range(64))) == {digest}
    repo = Path(__file__).resolve().parents[1]
    script = (
        "from relativity_kernel_dsl.model_runtime_registry_v1 import *\n"
        "import sys\nsys.stdout.buffer.write(dump_model_registry_v1(build_model_registry_v1()))"
    )
    outputs = []
    for seed in ("1", "777"):
        env = os.environ.copy(); env["PYTHONHASHSEED"] = seed; env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(repo / "src")
        outputs.append(subprocess.run([sys.executable, "-c", script], cwd=repo, env=env,
                                      check=True, capture_output=True).stdout)
    assert outputs == [dumped, dumped]


@pytest.mark.parametrize("attack", (
    "wrong_root", "mutable_entries", "alias", "cycle", "custom", "throwing", "subclass",
    "wrong_schema_type", "wrong_schema", "bool_int", "string_enum", "int_bool", "list_caps",
    "unknown_capability", "bad_optional", "bad_origin", "bad_policy_bool",
))
def test_slice1_malformed_exact_type_schema_and_tree_attacks_are_mr001(attack):
    root = registry(); tiny, full = root.entries
    if attack == "wrong_root": bad = object()
    elif attack == "mutable_entries": bad = root; object.__setattr__(bad, "entries", list(root.entries))
    elif attack == "alias": bad = replace(root, entries=(tiny, tiny))
    elif attack == "cycle": bad = root; object.__setattr__(bad, "schema", bad)
    elif attack == "custom": bad = replace(root, schema=object())
    elif attack == "throwing":
        class Throwing:
            def __getattribute__(self, name): raise RuntimeError("boom")
        bad = replace(root, schema=Throwing())
    elif attack == "subclass":
        class FamilySubclass(ModelFamilyIdV1): pass
        bad = replace(root, entries=(replace(tiny, family_id=FamilySubclass("gpt2_decoder_v1")), full))
    elif attack == "wrong_schema_type": bad = replace(root, schema=1)
    elif attack == "wrong_schema": bad = replace(root, schema="relativity.model-registry/v2")
    elif attack == "bool_int": bad = replace(root, entries=(replace(tiny, config=replace(tiny.config, layers=True)), full))
    elif attack == "string_enum": bad = replace(root, entries=(replace(tiny, status="IMPLEMENTED_FIXTURE_ONLY"), full))
    elif attack == "int_bool": bad = replace(root, entries=(replace(tiny, loadable=1), full))
    elif attack == "list_caps": bad = replace(root, entries=(replace(tiny, capabilities=list(tiny.capabilities)), full))
    elif attack == "unknown_capability": bad = replace(root, entries=(replace(tiny, capabilities=("PREFILL",)), full))
    elif attack == "bad_optional": bad = replace(root, entries=(replace(tiny, package_selector=7), full))
    elif attack == "bad_origin": bad = replace(root, entries=(replace(tiny, origin="local"), full))
    else: bad = replace(root, entries=(replace(tiny, provenance_policy=replace(tiny.provenance_policy, license_cleared=0)), full))
    assert codes(bad)[0] == "MR001"
    with pytest.raises(ModelRegistryDumpErrorV1, match="MR001"):
        dump_model_registry_v1(bad)


@pytest.mark.parametrize("text", ("", "nul\x00id", "caf\u00e9", "x" * 257))
def test_slice1_all_stable_identity_and_selector_text_is_bounded_ascii(text):
    root = registry(); tiny, full = root.entries
    attacks = (
        replace(tiny, family_id=ModelFamilyIdV1(text)),
        replace(tiny, profile_id=ModelProfileIdV1(text)),
        replace(tiny, revision=ModelRevisionV1(text)),
        replace(tiny, tokenizer_id=TokenizerIdV1(text)),
        replace(tiny, package_selector=text),
        replace(tiny, origin=replace(tiny.origin, source_id=text)),
        replace(tiny, provenance_policy=replace(tiny.provenance_policy, redistribution_policy=text)),
    )
    for attacked in attacks:
        assert codes(replace(root, entries=(attacked, full)))[0] in ("MR001", "MR002")


@pytest.mark.parametrize("attack", (
    "reordered", "duplicate_identity", "duplicate_revision", "wrong_tiny_identity",
    "wrong_full_revision", "capability_order", "duplicate_capability", "tiny_selector_absent",
    "full_selector_present", "full_tokenizer_present", "full_capability", "full_loadable",
    "full_implemented", "tiny_not_loadable", "tiny_unsupported",
))
def test_slice1_identity_order_and_closed_registry_policy_are_mr002_or_mr004(attack):
    root = registry(); tiny, full = root.entries
    if attack == "reordered": bad = replace(root, entries=(full, tiny)); expected = "MR002"
    elif attack == "duplicate_identity": bad = replace(root, entries=(tiny, replace(full, profile_id=ModelProfileIdV1(tiny.profile_id.value)))); expected = "MR002"
    elif attack == "duplicate_revision": bad = replace(root, entries=(tiny, replace(full, revision=ModelRevisionV1(tiny.revision.value)))); expected = "MR002"
    elif attack == "wrong_tiny_identity": bad = replace(root, entries=(replace(tiny, profile_id=ModelProfileIdV1("other")), full)); expected = "MR002"
    elif attack == "wrong_full_revision": bad = replace(root, entries=(tiny, replace(full, revision=ModelRevisionV1("latest")))); expected = "MR002"
    elif attack == "capability_order": bad = replace(root, entries=(replace(tiny, capabilities=tuple(reversed(tiny.capabilities))), full)); expected = "MR002"
    elif attack == "duplicate_capability": bad = replace(root, entries=(replace(tiny, capabilities=tiny.capabilities + (tiny.capabilities[0],)), full)); expected = "MR002"
    elif attack == "tiny_selector_absent": bad = replace(root, entries=(replace(tiny, provider_selector=None), full)); expected = "MR004"
    elif attack == "full_selector_present": bad = replace(root, entries=(tiny, replace(full, provider_selector="stdlib:x"))); expected = "MR004"
    elif attack == "full_tokenizer_present": bad = replace(root, entries=(tiny, replace(full, tokenizer_id=TokenizerIdV1("x")))); expected = "MR004"
    elif attack == "full_capability": bad = replace(root, entries=(tiny, replace(full, capabilities=(ModelCapabilityV1.PREFILL,)))); expected = "MR004"
    elif attack == "full_loadable": bad = replace(root, entries=(tiny, replace(full, loadable=True))); expected = "MR004"
    elif attack == "full_implemented": bad = replace(root, entries=(tiny, replace(full, status=ModelProfileStatusV1.IMPLEMENTED_FIXTURE_ONLY))); expected = "MR004"
    elif attack == "tiny_not_loadable": bad = replace(root, entries=(replace(tiny, loadable=False), full)); expected = "MR004"
    else: bad = replace(root, entries=(replace(tiny, status=ModelProfileStatusV1.UNSUPPORTED_METADATA_ONLY), full)); expected = "MR004"
    assert codes(bad)[0] == expected


@pytest.mark.parametrize("attack", (
    "zero_vocab", "context_over_bound", "hidden_mismatch", "kv_gt_heads", "heads_division",
    "ffn_small", "batch", "dropout", "physical", "logical", "elements", "bytes",
    "package_budget", "manifest_budget", "tensor_budget", "weight_budget", "sessions", "steps",
    "architecture", "full_geometry",
))
def test_slice1_config_arithmetic_bounds_and_reserved_facts_are_mr003(attack):
    root = registry(); tiny, full = root.entries; c = tiny.config
    changes = {
        "zero_vocab": dict(vocab_size=0), "context_over_bound": dict(context_length=9),
        "hidden_mismatch": dict(hidden_size=9), "kv_gt_heads": dict(kv_heads=3),
        "heads_division": dict(attention_heads=3), "ffn_small": dict(ffn_size=31),
        "batch": dict(batch_size=2), "dropout": dict(dropout_enabled=True),
        "physical": dict(expected_physical_tensors=27), "logical": dict(expected_logical_tensors=28),
        "elements": dict(expected_weight_elements=3889), "bytes": dict(expected_weight_bytes=15553),
        "package_budget": dict(max_package_bytes=1024 * 1024 + 1),
        "manifest_budget": dict(max_manifest_bytes=64 * 1024 + 1),
        "tensor_budget": dict(max_physical_tensors=33),
        "weight_budget": dict(max_total_weight_bytes=256 * 1024 + 1),
        "sessions": dict(max_live_sessions=9), "steps": dict(max_scalar_reference_steps=100_000_001),
    }
    if attack == "architecture":
        bad = replace(root, entries=(replace(tiny, architecture=replace(tiny.architecture, tied_embedding_head=False)), full))
    elif attack == "full_geometry":
        bad = replace(root, entries=(tiny, replace(full, config=replace(full.config, ffn_size=4096))))
    else:
        bad = replace(root, entries=(replace(tiny, config=replace(c, **changes[attack])), full))
    assert codes(bad)[0] == "MR003"


def test_slice1_exact_resolution_has_no_default_alias_latest_or_fallback():
    tiny, full = registry().entries
    resolved = request(tiny, (ModelCapabilityV1.PREFILL, ModelCapabilityV1.DECODE_ONE))
    assert resolved.entry == tiny and resolved.diagnostics == ()
    assert resolved.required_capabilities == (ModelCapabilityV1.PREFILL, ModelCapabilityV1.DECODE_ONE)
    for family, profile, revision in (
        (None, tiny.profile_id, tiny.revision), (tiny.family_id, None, tiny.revision),
        (tiny.family_id, tiny.profile_id, None),
        (ModelFamilyIdV1("unknown"), tiny.profile_id, tiny.revision),
        (tiny.family_id, ModelProfileIdV1("unknown"), tiny.revision),
        (tiny.family_id, tiny.profile_id, ModelRevisionV1("latest")),
        (tiny.family_id, full.profile_id, tiny.revision),
    ):
        result = resolve_model_registry_v1(registry(), family, profile, revision, ())
        assert result.entry is None
        assert result.diagnostics and result.diagnostics[0].code in ("MR001", "MR002")


def test_slice1_unsupported_full_profile_and_capability_close_as_mr004_without_fallback():
    tiny, full = registry().entries
    result = request(full)
    assert result.entry is None
    assert result.diagnostics == (ModelRegistryDiagnosticV1("MR004", "profile is unsupported metadata only"),)
    assert result.profile_id == full.profile_id and result.profile_id != tiny.profile_id
    missing = request(tiny, (ModelCapabilityV1.PREFILL, ModelCapabilityV1.GREEDY))
    assert missing.entry == tiny and missing.diagnostics == ()
    malformed = resolve_model_registry_v1(registry(), tiny.family_id, tiny.profile_id, tiny.revision,
                                          (ModelCapabilityV1.PREFILL, ModelCapabilityV1.PREFILL))
    assert malformed.entry is None and malformed.diagnostics[0].code == "MR001"
    unavailable = replace(registry(), entries=(replace(
        tiny, capabilities=tuple(x for x in tiny.capabilities if x is not ModelCapabilityV1.DECODE_ONE)
    ), full))
    result = resolve_model_registry_v1(unavailable, tiny.family_id, tiny.profile_id, tiny.revision,
                                       (ModelCapabilityV1.DECODE_ONE,))
    assert result.entry is None and result.diagnostics[0].code == "MR004"


def test_slice1_source_is_private_registry_only_and_tensor_ir_identity_is_unchanged():
    repo = Path(__file__).resolve().parents[1]
    source = (repo / "src" / "relativity_kernel_dsl" / "model_runtime_registry_v1.py").read_text("utf-8")
    lowered = source.lower()
    for forbidden in ("numpy", "torch", "transformers", "mlx", "importlib", "tokenize(", "open("):
        assert forbidden not in lowered
    package_root = (repo / "src" / "relativity_kernel_dsl" / "__init__.py").read_text("utf-8")
    assert "model_runtime_registry_v1" not in package_root
    from relativity_kernel_dsl.tensor_ir_v1 import TensorOpcodeV1
    assert len(TensorOpcodeV1) == 16
