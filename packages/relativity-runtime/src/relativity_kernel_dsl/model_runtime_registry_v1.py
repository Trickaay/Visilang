"""Immutable ModelRuntime-v1 profile registry and exact resolution policy.

This first Windows slice contains metadata only.  It deliberately performs no
package access, tokenization, provider import, model load, or execution.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from enum import Enum

_SCHEMA = "relativity.model-registry/v1"
_MAX_TEXT = 256


class ModelCapabilityV1(str, Enum):
    TOKENIZE_UTF8_BYTES_258_V1 = "TOKENIZE_UTF8_BYTES_258_V1"
    NEXT_LOGITS_F32 = "NEXT_LOGITS_F32"
    GREEDY = "GREEDY"
    PREFILL = "PREFILL"
    DECODE_ONE = "DECODE_ONE"
    KV_CACHE_DENSE_F32_FIXED_V1 = "KV_CACHE_DENSE_F32_FIXED_V1"


class ModelProfileStatusV1(str, Enum):
    IMPLEMENTED_FIXTURE_ONLY = "IMPLEMENTED_FIXTURE_ONLY"
    UNSUPPORTED_METADATA_ONLY = "UNSUPPORTED_METADATA_ONLY"


class ModelPositionEmbeddingV1(str, Enum):
    LEARNED_ABSOLUTE = "LEARNED_ABSOLUTE"


class ModelNormalizationV1(str, Enum):
    PRE_LN = "PRE_LN"


class ModelQKVLayoutV1(str, Enum):
    FUSED_Q_K_V = "FUSED_Q_K_V"


class ModelAttentionV1(str, Enum):
    CAUSAL_DENSE_MHA = "CAUSAL_DENSE_MHA"


class ModelActivationV1(str, Enum):
    GELU_TANH = "GELU_TANH"


class ModelDTypeV1(str, Enum):
    F32 = "F32"


class ModelOriginKindV1(str, Enum):
    LOCAL_FROZEN_FIXTURE = "LOCAL_FROZEN_FIXTURE"
    METADATA_ONLY = "METADATA_ONLY"


@dataclass(frozen=True, slots=True)
class ModelFamilyIdV1:
    value: str


@dataclass(frozen=True, slots=True)
class ModelProfileIdV1:
    value: str


@dataclass(frozen=True, slots=True)
class ModelRevisionV1:
    value: str


@dataclass(frozen=True, slots=True)
class TokenizerIdV1:
    value: str


@dataclass(frozen=True, slots=True)
class ModelArchitectureV1:
    position_embedding: ModelPositionEmbeddingV1
    normalization: ModelNormalizationV1
    qkv_layout: ModelQKVLayoutV1
    attention: ModelAttentionV1
    activation: ModelActivationV1
    tied_embedding_head: bool
    weight_dtype: ModelDTypeV1
    logits_dtype: ModelDTypeV1
    kv_dtype: ModelDTypeV1


@dataclass(frozen=True, slots=True)
class ModelProfileConfigV1:
    vocab_size: int
    context_length: int
    hidden_size: int
    layers: int
    attention_heads: int
    kv_heads: int
    head_dim: int
    ffn_size: int
    batch_size: int
    dropout_enabled: bool
    expected_physical_tensors: int
    expected_logical_tensors: int
    expected_weight_elements: int
    expected_weight_bytes: int
    max_package_bytes: int
    max_manifest_bytes: int
    max_physical_tensors: int
    max_total_weight_bytes: int
    max_live_sessions: int
    max_scalar_reference_steps: int


@dataclass(frozen=True, slots=True)
class ModelOriginV1:
    kind: ModelOriginKindV1
    source_id: str
    revision: str


@dataclass(frozen=True, slots=True)
class ModelProvenancePolicyV1:
    redistribution_policy: str
    publisher_authenticated: bool
    provenance_proven: bool
    license_cleared: bool


@dataclass(frozen=True, slots=True)
class ModelRegistryEntryV1:
    family_id: ModelFamilyIdV1
    profile_id: ModelProfileIdV1
    revision: ModelRevisionV1
    tokenizer_id: TokenizerIdV1 | None
    architecture: ModelArchitectureV1
    config: ModelProfileConfigV1
    capabilities: tuple[ModelCapabilityV1, ...]
    status: ModelProfileStatusV1
    loadable: bool
    package_selector: str | None
    tokenizer_selector: str | None
    provider_selector: str | None
    origin: ModelOriginV1
    provenance_policy: ModelProvenancePolicyV1


@dataclass(frozen=True, slots=True)
class ModelRegistryV1:
    schema: str
    entries: tuple[ModelRegistryEntryV1, ...]


@dataclass(frozen=True, slots=True)
class ModelRegistryDiagnosticV1:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class ModelRegistryResolutionV1:
    family_id: ModelFamilyIdV1 | None
    profile_id: ModelProfileIdV1 | None
    revision: ModelRevisionV1 | None
    required_capabilities: tuple[ModelCapabilityV1, ...]
    entry: ModelRegistryEntryV1 | None
    diagnostics: tuple[ModelRegistryDiagnosticV1, ...]


class ModelRegistryDumpErrorV1(ValueError):
    """Canonical serialization was requested for an invalid registry."""


_ENUMS = (
    ModelCapabilityV1, ModelProfileStatusV1, ModelPositionEmbeddingV1,
    ModelNormalizationV1, ModelQKVLayoutV1, ModelAttentionV1,
    ModelActivationV1, ModelDTypeV1, ModelOriginKindV1,
)
_RECORDS = (
    ModelFamilyIdV1, ModelProfileIdV1, ModelRevisionV1, TokenizerIdV1,
    ModelArchitectureV1, ModelProfileConfigV1, ModelOriginV1,
    ModelProvenancePolicyV1, ModelRegistryEntryV1, ModelRegistryV1,
    ModelRegistryDiagnosticV1, ModelRegistryResolutionV1,
)


def _diagnostic(code: str, message: str) -> ModelRegistryDiagnosticV1:
    return ModelRegistryDiagnosticV1(code, message)


def _stable_ascii(value: object) -> bool:
    return (type(value) is str and 1 <= len(value) <= _MAX_TEXT
            and "\x00" not in value and value.isascii())


def _architecture() -> ModelArchitectureV1:
    return ModelArchitectureV1(
        ModelPositionEmbeddingV1.LEARNED_ABSOLUTE,
        ModelNormalizationV1.PRE_LN,
        ModelQKVLayoutV1.FUSED_Q_K_V,
        ModelAttentionV1.CAUSAL_DENSE_MHA,
        ModelActivationV1.GELU_TANH,
        True,
        ModelDTypeV1.F32,
        ModelDTypeV1.F32,
        ModelDTypeV1.F32,
    )


def _tiny_config() -> ModelProfileConfigV1:
    return ModelProfileConfigV1(
        258, 8, 8, 2, 2, 2, 4, 32, 1, False,
        28, 29, 3888, 15552,
        1024 * 1024, 64 * 1024, 32, 256 * 1024, 8, 100_000_000,
    )


def _full_config() -> ModelProfileConfigV1:
    return ModelProfileConfigV1(
        50257, 1024, 768, 12, 12, 12, 64, 3072, 1, False,
        0, 0, 0, 0,
        1024 * 1024, 64 * 1024, 32, 256 * 1024, 8, 100_000_000,
    )


def build_model_registry_v1() -> ModelRegistryV1:
    """Build a fresh, closed two-row registry in its only canonical order."""
    tiny = ModelRegistryEntryV1(
        ModelFamilyIdV1("gpt2_decoder_v1"),
        ModelProfileIdV1("gpt2_tiny_fixture_v1"),
        ModelRevisionV1("fixture-v1"),
        TokenizerIdV1("utf8_bytes_258_v1"),
        _architecture(),
        _tiny_config(),
        tuple(ModelCapabilityV1),
        ModelProfileStatusV1.IMPLEMENTED_FIXTURE_ONLY,
        True,
        "builtin:gpt2_tiny_fixture_v1/fixture-v1",
        "builtin:utf8_bytes_258_v1",
        "stdlib:gpt2_tiny_fixture_v1",
        ModelOriginV1(ModelOriginKindV1.LOCAL_FROZEN_FIXTURE,
                      "model-runtime/gpt2-tiny-fixture", "fixture-v1"),
        ModelProvenancePolicyV1(
            "NO_REDISTRIBUTION_TEST_FIXTURE", False, False, False),
    )
    full = ModelRegistryEntryV1(
        ModelFamilyIdV1("gpt2_decoder_v1"),
        ModelProfileIdV1("gpt2_base_124m_f32"),
        ModelRevisionV1("metadata-v1"),
        None,
        _architecture(),
        _full_config(),
        (),
        ModelProfileStatusV1.UNSUPPORTED_METADATA_ONLY,
        False,
        None, None, None,
        ModelOriginV1(ModelOriginKindV1.METADATA_ONLY,
                      "model-runtime/gpt2-base-metadata", "metadata-v1"),
        ModelProvenancePolicyV1("NO_ARTIFACT_FROZEN", False, False, False),
    )
    return ModelRegistryV1(_SCHEMA, (tiny, full))


def _check_exact_tree(root: object) -> tuple[ModelRegistryDiagnosticV1, ...]:
    if type(root) is not ModelRegistryV1:
        return (_diagnostic("MR001", "root must be exact ModelRegistryV1"),)
    active: set[int] = set()
    owned: set[int] = set()

    def walk(value: object, path: str) -> ModelRegistryDiagnosticV1 | None:
        value_type = type(value)
        if value is None or value_type in (str, int, bool) or value_type in _ENUMS:
            return None
        if value_type is tuple:
            for index, item in enumerate(value):
                failure = walk(item, f"{path}[{index}]")
                if failure is not None:
                    return failure
            return None
        if value_type not in _RECORDS:
            return _diagnostic("MR001", f"unsupported or mutable object at {path}: {value_type.__name__}")
        identity = id(value)
        if identity in active:
            return _diagnostic("MR001", f"cyclic record at {path}")
        if identity in owned:
            return _diagnostic("MR001", f"aliased record at {path}")
        params = getattr(value_type, "__dataclass_params__", None)
        if params is None or not params.frozen or not hasattr(value_type, "__slots__"):
            return _diagnostic("MR001", f"mutable record at {path}")
        active.add(identity); owned.add(identity)
        for field in dataclasses.fields(value):
            failure = walk(getattr(value, field.name), f"{path}.{field.name}")
            if failure is not None:
                return failure
        active.remove(identity)
        return None

    try:
        failure = walk(root, "$")
    except Exception as exc:
        return (_diagnostic("MR001", f"record validation failed closed: {type(exc).__name__}"),)
    return () if failure is None else (failure,)


def _check_types(root: ModelRegistryV1) -> tuple[ModelRegistryDiagnosticV1, ...]:
    if type(root.schema) is not str or root.schema != _SCHEMA:
        return (_diagnostic("MR001", "unsupported model registry schema"),)
    if type(root.entries) is not tuple or any(type(x) is not ModelRegistryEntryV1 for x in root.entries):
        return (_diagnostic("MR001", "entries must contain exact ModelRegistryEntryV1 records"),)
    for entry in root.entries:
        if (type(entry.family_id) is not ModelFamilyIdV1
                or type(entry.profile_id) is not ModelProfileIdV1
                or type(entry.revision) is not ModelRevisionV1
                or (entry.tokenizer_id is not None and type(entry.tokenizer_id) is not TokenizerIdV1)
                or type(entry.architecture) is not ModelArchitectureV1
                or type(entry.config) is not ModelProfileConfigV1
                or type(entry.capabilities) is not tuple
                or any(type(x) is not ModelCapabilityV1 for x in entry.capabilities)
                or type(entry.status) is not ModelProfileStatusV1
                or type(entry.loadable) is not bool
                or any(x is not None and type(x) is not str for x in (
                    entry.package_selector, entry.tokenizer_selector, entry.provider_selector))
                or type(entry.origin) is not ModelOriginV1
                or type(entry.provenance_policy) is not ModelProvenancePolicyV1):
            return (_diagnostic("MR001", "registry entry fields have nonexact types"),)
        architecture = entry.architecture
        expected_arch_types = (
            ModelPositionEmbeddingV1, ModelNormalizationV1, ModelQKVLayoutV1,
            ModelAttentionV1, ModelActivationV1, bool, ModelDTypeV1,
            ModelDTypeV1, ModelDTypeV1,
        )
        if any(type(getattr(architecture, field.name)) is not expected
               for field, expected in zip(dataclasses.fields(architecture), expected_arch_types)):
            return (_diagnostic("MR001", "architecture fields have nonexact types"),)
        config = entry.config
        for field in dataclasses.fields(config):
            value = getattr(config, field.name)
            expected = bool if field.name == "dropout_enabled" else int
            if type(value) is not expected:
                return (_diagnostic("MR001", "config fields have nonexact types"),)
        if (type(entry.origin.kind) is not ModelOriginKindV1
                or type(entry.origin.source_id) is not str
                or type(entry.origin.revision) is not str):
            return (_diagnostic("MR001", "origin fields have nonexact types"),)
        policy = entry.provenance_policy
        if (type(policy.redistribution_policy) is not str
                or any(type(x) is not bool for x in (
                    policy.publisher_authenticated, policy.provenance_proven, policy.license_cleared))):
            return (_diagnostic("MR001", "provenance policy fields have nonexact types"),)
    return ()


def _check_text_and_identity(root: ModelRegistryV1) -> tuple[ModelRegistryDiagnosticV1, ...]:
    expected = (
        ("gpt2_decoder_v1", "gpt2_tiny_fixture_v1", "fixture-v1"),
        ("gpt2_decoder_v1", "gpt2_base_124m_f32", "metadata-v1"),
    )
    actual: list[tuple[str, str, str]] = []
    revisions: set[str] = set()
    identities: set[tuple[str, str, str]] = set()
    for entry in root.entries:
        text_values = [entry.family_id.value, entry.profile_id.value, entry.revision.value,
                       entry.origin.source_id, entry.origin.revision,
                       entry.provenance_policy.redistribution_policy]
        if entry.tokenizer_id is not None:
            text_values.append(entry.tokenizer_id.value)
        text_values.extend(x for x in (
            entry.package_selector, entry.tokenizer_selector, entry.provider_selector) if x is not None)
        if any(not _stable_ascii(x) for x in text_values):
            return (_diagnostic("MR002", "identities and selectors must be bounded nonempty NUL-free ASCII"),)
        identity = (entry.family_id.value, entry.profile_id.value, entry.revision.value)
        if identity in identities or entry.revision.value in revisions:
            return (_diagnostic("MR002", "registry identities and revisions must be unique"),)
        identities.add(identity); revisions.add(entry.revision.value); actual.append(identity)
        if len(set(entry.capabilities)) != len(entry.capabilities):
            return (_diagnostic("MR002", "capabilities must be duplicate-free"),)
        canonical_caps = tuple(x for x in ModelCapabilityV1 if x in entry.capabilities)
        if entry.capabilities != canonical_caps:
            return (_diagnostic("MR002", "capabilities must use canonical order"),)
    if tuple(actual) != expected:
        return (_diagnostic("MR002", "registry must contain exactly two rows in canonical order"),)
    return ()


def _check_configs(root: ModelRegistryV1) -> tuple[ModelRegistryDiagnosticV1, ...]:
    tiny, full = root.entries
    for entry in root.entries:
        c = entry.config
        positive = (c.vocab_size, c.context_length, c.hidden_size, c.layers,
                    c.attention_heads, c.kv_heads, c.head_dim, c.ffn_size, c.batch_size,
                    c.max_package_bytes, c.max_manifest_bytes, c.max_physical_tensors,
                    c.max_total_weight_bytes, c.max_live_sessions, c.max_scalar_reference_steps)
        if any(x <= 0 for x in positive) or c.attention_heads * c.head_dim != c.hidden_size:
            return (_diagnostic("MR003", "profile dimensions are contradictory"),)
        if c.kv_heads > c.attention_heads or c.attention_heads % c.kv_heads != 0:
            return (_diagnostic("MR003", "attention and KV head geometry is contradictory"),)
        if c.expected_weight_bytes != c.expected_weight_elements * 4:
            return (_diagnostic("MR003", "reserved weight element and byte facts contradict"),)
        if (c.max_package_bytes > 1024 * 1024 or c.max_manifest_bytes > 64 * 1024
                or c.max_physical_tensors > 32 or c.max_total_weight_bytes > 256 * 1024
                or c.max_live_sessions > 8 or c.max_scalar_reference_steps > 100_000_000):
            return (_diagnostic("MR003", "profile budget exceeds the frozen Windows Slice 1 bound"),)
        if entry.architecture != _architecture():
            return (_diagnostic("MR003", "architecture contradicts gpt2_decoder_v1"),)
    if tiny.config != _tiny_config() or full.config != _full_config():
        return (_diagnostic("MR003", "profile config contradicts frozen registry metadata"),)
    return ()


def _check_support(root: ModelRegistryV1) -> tuple[ModelRegistryDiagnosticV1, ...]:
    tiny, full = root.entries
    if (tiny.tokenizer_id != TokenizerIdV1("utf8_bytes_258_v1")
            or tiny.capabilities != tuple(ModelCapabilityV1)
            or tiny.status is not ModelProfileStatusV1.IMPLEMENTED_FIXTURE_ONLY
            or tiny.loadable is not True
            or None in (tiny.package_selector, tiny.tokenizer_selector, tiny.provider_selector)
            or tiny.origin.kind is not ModelOriginKindV1.LOCAL_FROZEN_FIXTURE):
        return (_diagnostic("MR004", "tiny fixture support metadata is contradictory"),)
    if (full.tokenizer_id is not None or full.capabilities != ()
            or full.status is not ModelProfileStatusV1.UNSUPPORTED_METADATA_ONLY
            or full.loadable is not False
            or any(x is not None for x in (
                full.package_selector, full.tokenizer_selector, full.provider_selector))
            or full.origin.kind is not ModelOriginKindV1.METADATA_ONLY):
        return (_diagnostic("MR004", "full profile must remain unsupported metadata only"),)
    return ()


def validate_model_registry_v1(root: object) -> tuple[ModelRegistryDiagnosticV1, ...]:
    """Fail closed with MR001..MR004 diagnostics in precedence order."""
    try:
        diagnostics = _check_exact_tree(root)
        if diagnostics:
            return diagnostics
        assert type(root) is ModelRegistryV1
        for check in (_check_types, _check_text_and_identity, _check_configs, _check_support):
            diagnostics = check(root)
            if diagnostics:
                return diagnostics
        return ()
    except Exception as exc:
        return (_diagnostic("MR001", f"registry validation failed closed: {type(exc).__name__}"),)


def _plain(value: object) -> object:
    value_type = type(value)
    if value is None:
        return None
    if value_type in _ENUMS:
        return value.value
    if value_type in _RECORDS:
        result: dict[str, object] = {"kind": value_type.__name__}
        for field in dataclasses.fields(value):
            result[field.name] = _plain(getattr(value, field.name))
        return result
    if value_type is tuple:
        return [_plain(x) for x in value]
    if value_type in (str, int, bool):
        return value
    raise TypeError(f"noncanonical model registry value: {value_type.__name__}")


def dump_model_registry_v1(root: object) -> bytes:
    diagnostics = validate_model_registry_v1(root)
    if diagnostics:
        first = diagnostics[0]
        raise ModelRegistryDumpErrorV1(f"{first.code}: {first.message}")
    text = json.dumps(_plain(root), ensure_ascii=True, allow_nan=False,
                      sort_keys=True, separators=(",", ":"))
    return text.encode("ascii") + b"\n"


def model_registry_sha256_v1(root: object) -> str:
    return hashlib.sha256(dump_model_registry_v1(root)).hexdigest()


def _resolution(family_id: object, profile_id: object, revision: object,
                required: object, entry: ModelRegistryEntryV1 | None,
                diagnostic: ModelRegistryDiagnosticV1 | None) -> ModelRegistryResolutionV1:
    return ModelRegistryResolutionV1(
        family_id if type(family_id) is ModelFamilyIdV1 else None,
        profile_id if type(profile_id) is ModelProfileIdV1 else None,
        revision if type(revision) is ModelRevisionV1 else None,
        required if type(required) is tuple else (),
        entry,
        () if diagnostic is None else (diagnostic,),
    )


def resolve_model_registry_v1(
    root: object,
    family_id: object,
    profile_id: object,
    revision: object,
    required_capabilities: object,
) -> ModelRegistryResolutionV1:
    """Resolve one exact identity; never apply defaults, aliases, latest, or fallback."""
    malformed = (
        type(family_id) is not ModelFamilyIdV1
        or type(profile_id) is not ModelProfileIdV1
        or type(revision) is not ModelRevisionV1
        or type(required_capabilities) is not tuple
        or any(type(x) is not ModelCapabilityV1 for x in required_capabilities)
        or len(set(required_capabilities)) != len(required_capabilities)
        or any(not _stable_ascii(x.value) for x in (family_id, profile_id, revision)
               if type(x) in (ModelFamilyIdV1, ModelProfileIdV1, ModelRevisionV1))
    )
    if malformed:
        return _resolution(family_id, profile_id, revision, required_capabilities, None,
                           _diagnostic("MR001", "resolution request has malformed exact types"))
    tree_diagnostics = _check_exact_tree(root)
    if tree_diagnostics:
        return _resolution(family_id, profile_id, revision, required_capabilities, None,
                           tree_diagnostics[0])
    assert type(root) is ModelRegistryV1
    type_diagnostics = _check_types(root)
    if type_diagnostics:
        return _resolution(family_id, profile_id, revision, required_capabilities, None,
                           type_diagnostics[0])
    identity_diagnostics = _check_text_and_identity(root)
    if identity_diagnostics:
        return _resolution(family_id, profile_id, revision, required_capabilities, None,
                           identity_diagnostics[0])
    matches = tuple(entry for entry in root.entries if (
        entry.family_id == family_id and entry.profile_id == profile_id and entry.revision == revision))
    if len(matches) != 1:
        return _resolution(family_id, profile_id, revision, required_capabilities, None,
                           _diagnostic("MR002", "exact family/profile/revision was not uniquely found"))
    entry = matches[0]
    if (entry.status is ModelProfileStatusV1.UNSUPPORTED_METADATA_ONLY
            or entry.loadable is False):
        return _resolution(family_id, profile_id, revision, required_capabilities, None,
                           _diagnostic("MR004", "profile is unsupported metadata only"))
    missing = tuple(x for x in required_capabilities if x not in entry.capabilities)
    if missing:
        return _resolution(family_id, profile_id, revision, required_capabilities, None,
                           _diagnostic("MR004", "required capability is unsupported"))
    remaining = validate_model_registry_v1(root)
    if remaining:
        return _resolution(family_id, profile_id, revision, required_capabilities, None, remaining[0])
    return _resolution(family_id, profile_id, revision, required_capabilities, entry, None)


__all__ = (
    "ModelActivationV1", "ModelArchitectureV1", "ModelAttentionV1", "ModelCapabilityV1",
    "ModelDTypeV1", "ModelFamilyIdV1", "ModelNormalizationV1", "ModelOriginKindV1",
    "ModelOriginV1", "ModelPositionEmbeddingV1", "ModelProfileConfigV1", "ModelProfileIdV1",
    "ModelProfileStatusV1", "ModelProvenancePolicyV1", "ModelQKVLayoutV1",
    "ModelRegistryDiagnosticV1", "ModelRegistryDumpErrorV1", "ModelRegistryEntryV1",
    "ModelRegistryResolutionV1", "ModelRegistryV1", "ModelRevisionV1", "TokenizerIdV1",
    "build_model_registry_v1", "dump_model_registry_v1", "model_registry_sha256_v1",
    "resolve_model_registry_v1", "validate_model_registry_v1",
)
