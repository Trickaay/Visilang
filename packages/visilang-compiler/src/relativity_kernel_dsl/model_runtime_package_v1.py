"""Canonical, deterministic ModelRuntime-v1 tiny fixture package.

This private Windows Slice 2 module generates only a synthetic stdlib fixture and
validates packages against caller-supplied, independently reconstructed trust.
It performs no tokenization, model loading, provider import, or execution.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import struct
from dataclasses import dataclass
from typing import Any

from .model_runtime_registry_v1 import (
    ModelRegistryEntryV1,
    ModelRegistryV1,
    build_model_registry_v1,
    dump_model_registry_v1,
    validate_model_registry_v1,
)

MAGIC_V1 = b"RMPKGV1\x00"
FORMAT_VERSION_V1 = 1
_HEADER_BYTES = 16
_SCHEMA = "relativity.model-package/v1"
_MAX_PACKAGE_BYTES = 1024 * 1024
_MAX_MANIFEST_BYTES = 64 * 1024
_MAX_TENSORS = 32
_MAX_PAYLOAD_BYTES = 256 * 1024
_SHA_HEX_LENGTH = 64

_GENERATOR_SOURCE_V1 = (
    "relativity.model-fixture-generator-source/v1\n"
    "signed=((ordinal+1)*104729+(index+1)*13007)%65521-32760\n"
    "matrix=round_binary32(signed*2^-20)\n"
    "bias=round_binary32(signed*2^-14)\n"
    "layernorm_weight=round_binary32(1+signed*2^-18)\n"
    "little-endian IEEE754 binary32; no RNG; no network\n"
).encode("ascii")

_RECIPE = {
    "bias_scale_hex": "0x1.0000000000000p-14",
    "formula": "signed=((ordinal+1)*104729+(index+1)*13007)%65521-32760",
    "layernorm_scale_hex": "0x1.0000000000000p-18",
    "matrix_scale_hex": "0x1.0000000000000p-20",
    "packing": "IEEE754_BINARY32_LITTLE_ENDIAN_ROUND_TO_NEAREST_EVEN",
    "version": "stdlib_integer_f32_v1",
}
_TOKENIZER_DESCRIPTOR = {
    "bos_token_id": 256,
    "byte_token_ids": [0, 255],
    "eos_token_id": 257,
    "normalization": "NONE",
    "strict_utf8": True,
    "tokenizer_id": "utf8_bytes_258_v1",
    "vocab_size": 258,
}
_POLICY = {
    "license_clearance": False,
    "redistribution": "NO_REDISTRIBUTION_TEST_FIXTURE",
}


@dataclass(frozen=True, slots=True)
class TensorPackageTrustV1:
    name: str
    shape: tuple[int, ...]
    dtype: str
    orientation: str
    qkv_order: str | None
    offset: int | None
    length: int
    sha256: str
    alias_of: str | None


@dataclass(frozen=True, slots=True)
class ModelPackageTrustV1:
    registry_sha256: str
    package_sha256: str
    generator_source_sha256: str
    generator_recipe_sha256: str
    tokenizer_descriptor_sha256: str
    profile_config_sha256: str
    tensors: tuple[TensorPackageTrustV1, ...]


@dataclass(frozen=True, slots=True)
class ModelPackageDiagnosticV1:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class ValidatedModelTensorV1:
    name: str
    shape: tuple[int, ...]
    dtype: str
    orientation: str
    qkv_order: str | None
    offset: int | None
    length: int
    element_count: int
    sha256: str
    alias_of: str | None
    data: bytes


@dataclass(frozen=True, slots=True)
class ValidatedModelPackageV1:
    package_bytes: bytes
    package_sha256: str
    manifest_bytes: bytes
    payload_bytes: bytes
    registry_sha256: str
    profile_config_sha256: str
    tokenizer_descriptor_sha256: str
    generator_recipe_sha256: str
    generator_source_sha256: str
    tensors: tuple[ValidatedModelTensorV1, ...]


class ModelPackageValidationErrorV1(ValueError):
    """Fail-closed package rejection; a failed parse never exposes a partial value."""

    def __init__(self, diagnostics: tuple[ModelPackageDiagnosticV1, ...]):
        self.diagnostics = diagnostics
        self.validated = None
        first = diagnostics[0]
        super().__init__(f"{first.code}: {first.message}")


def _canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tiny_entry(registry: object) -> ModelRegistryEntryV1:
    if type(registry) is not ModelRegistryV1 or validate_model_registry_v1(registry):
        raise ValueError("MR005: exact valid ModelRegistryV1 required")
    entry = registry.entries[0]
    if (entry.family_id.value, entry.profile_id.value, entry.revision.value) != (
        "gpt2_decoder_v1", "gpt2_tiny_fixture_v1", "fixture-v1"
    ):
        raise ValueError("MR005: tiny fixture registry identity required")
    return entry


def _profile_config_plain(entry: ModelRegistryEntryV1) -> dict[str, object]:
    architecture = entry.architecture
    config = entry.config
    return {
        "architecture": {
            "activation": architecture.activation.value,
            "attention": architecture.attention.value,
            "kv_dtype": architecture.kv_dtype.value,
            "logits_dtype": architecture.logits_dtype.value,
            "normalization": architecture.normalization.value,
            "position_embedding": architecture.position_embedding.value,
            "qkv_layout": architecture.qkv_layout.value,
            "tied_embedding_head": architecture.tied_embedding_head,
            "weight_dtype": architecture.weight_dtype.value,
        },
        "config": {field.name: getattr(config, field.name) for field in dataclasses.fields(config)},
        "family_id": entry.family_id.value,
        "profile_id": entry.profile_id.value,
        "revision": entry.revision.value,
    }


def _tensor_closure() -> tuple[tuple[str, tuple[int, ...], str, str | None, str | None], ...]:
    tensors: list[tuple[str, tuple[int, ...], str, str | None, str | None]] = [
        ("transformer.wte.weight", (258, 8), "TOKEN_EMBEDDING", None, None),
        ("transformer.wpe.weight", (8, 8), "POSITION_EMBEDDING", None, None),
        ("transformer.ln_f.weight", (8,), "VECTOR", None, None),
        ("transformer.ln_f.bias", (8,), "VECTOR", None, None),
    ]
    for layer in (0, 1):
        prefix = f"transformer.h.{layer}"
        tensors.extend((
            (f"{prefix}.ln_1.weight", (8,), "VECTOR", None, None),
            (f"{prefix}.ln_1.bias", (8,), "VECTOR", None, None),
            (f"{prefix}.attn.c_attn.weight", (8, 24), "IN_OUT", "Q_K_V", None),
            (f"{prefix}.attn.c_attn.bias", (24,), "VECTOR", "Q_K_V", None),
            (f"{prefix}.attn.c_proj.weight", (8, 8), "IN_OUT", None, None),
            (f"{prefix}.attn.c_proj.bias", (8,), "VECTOR", None, None),
            (f"{prefix}.ln_2.weight", (8,), "VECTOR", None, None),
            (f"{prefix}.ln_2.bias", (8,), "VECTOR", None, None),
            (f"{prefix}.mlp.c_fc.weight", (8, 32), "IN_OUT", None, None),
            (f"{prefix}.mlp.c_fc.bias", (32,), "VECTOR", None, None),
            (f"{prefix}.mlp.c_proj.weight", (32, 8), "IN_OUT", None, None),
            (f"{prefix}.mlp.c_proj.bias", (8,), "VECTOR", None, None),
        ))
    tensors.append(("lm_head.weight", (258, 8), "TOKEN_EMBEDDING", None,
                    "transformer.wte.weight"))
    return tuple(tensors)


def _element_count(shape: tuple[int, ...]) -> int:
    count = 1
    for extent in shape:
        count *= extent
    return count


def _generator_tensor_bytes(ordinal: int, name: str, count: int) -> bytes:
    result = bytearray(count * 4)
    layernorm_weight = name.endswith(("ln_1.weight", "ln_2.weight", "ln_f.weight"))
    bias = name.endswith(".bias")
    for index in range(count):
        signed = ((ordinal + 1) * 104729 + (index + 1) * 13007) % 65521 - 32760
        if layernorm_weight:
            value = 1.0 + signed * (2.0 ** -18)
        elif bias:
            value = signed * (2.0 ** -14)
        else:
            value = signed * (2.0 ** -20)
        struct.pack_into("<f", result, index * 4, value)
    return bytes(result)


def _validator_tensor_bytes(ordinal: int, name: str, count: int) -> bytes:
    # Deliberately independent implementation: parser never calls the generator.
    packed: list[bytes] = []
    ln_weight = any(name.endswith(suffix) for suffix in
                    ("ln_1.weight", "ln_2.weight", "ln_f.weight"))
    is_bias = name.rsplit(".", 1)[-1] == "bias"
    for index in range(count):
        numerator = (((ordinal + 1) * 104729 + (index + 1) * 13007) % 65521) - 32760
        value = ((1.0 + math.ldexp(float(numerator), -18)) if ln_weight else
                 math.ldexp(float(numerator), -14 if is_bias else -20))
        packed.append(struct.pack("<f", value))
    return b"".join(packed)


def _manifest_and_payload(registry: ModelRegistryV1, *, validator: bool) -> tuple[dict[str, object], bytes]:
    entry = _tiny_entry(registry)
    registry_sha = _sha(dump_model_registry_v1(registry))
    config_sha = _sha(_canonical(_profile_config_plain(entry)))
    tokenizer_sha = _sha(_canonical(_TOKENIZER_DESCRIPTOR))
    recipe_sha = _sha(_canonical(_RECIPE))
    source_sha = _sha(_GENERATOR_SOURCE_V1)
    payload = bytearray()
    tensors: list[dict[str, object]] = []
    target_hash = ""
    formula = _validator_tensor_bytes if validator else _generator_tensor_bytes
    for ordinal, (name, shape, orientation, qkv_order, alias_of) in enumerate(_tensor_closure()):
        count = _element_count(shape)
        if alias_of is None:
            data = formula(ordinal, name, count)
            offset: int | None = len(payload)
            length = len(data)
            digest = _sha(data)
            payload.extend(data)
            if name == "transformer.wte.weight":
                target_hash = digest
        else:
            offset = None
            length = 0
            digest = target_hash
        tensors.append({
            "alias_of": alias_of,
            "dtype": "F32",
            "length": length,
            "name": name,
            "offset": offset,
            "orientation": orientation,
            "qkv_order": qkv_order,
            "sha256": digest,
            "shape": list(shape),
        })
    manifest: dict[str, object] = {
        "format_version": FORMAT_VERSION_V1,
        "generator_recipe": _RECIPE,
        "generator_recipe_sha256": recipe_sha,
        "generator_source_sha256": source_sha,
        "policy": _POLICY,
        "profile": {
            "family_id": entry.family_id.value,
            "profile_id": entry.profile_id.value,
            "revision": entry.revision.value,
        },
        "profile_config_sha256": config_sha,
        "registry_sha256": registry_sha,
        "schema": _SCHEMA,
        "tensors": tensors,
        "tokenizer_descriptor": _TOKENIZER_DESCRIPTOR,
        "tokenizer_descriptor_sha256": tokenizer_sha,
    }
    return manifest, bytes(payload)


def _assemble(manifest: dict[str, object], payload: bytes) -> bytes:
    manifest_bytes = _canonical(manifest)
    return MAGIC_V1 + struct.pack("<II", FORMAT_VERSION_V1, len(manifest_bytes)) + manifest_bytes + payload


def generate_tiny_model_package_v1(registry: object) -> bytes:
    """Generate fresh owned canonical bytes using the frozen no-RNG recipe."""
    entry = _tiny_entry(registry)
    assert type(registry) is ModelRegistryV1 and type(entry) is ModelRegistryEntryV1
    manifest, payload = _manifest_and_payload(registry, validator=False)
    package = _assemble(manifest, payload)
    if (len(payload) != entry.config.expected_weight_bytes
            or len(package) > entry.config.max_package_bytes):
        raise RuntimeError("frozen fixture generation contradicted registry budgets")
    return bytes(package)


def _trust_from_expected(registry: ModelRegistryV1) -> ModelPackageTrustV1:
    manifest, payload = _manifest_and_payload(registry, validator=True)
    package = _assemble(manifest, payload)
    tensors = tuple(TensorPackageTrustV1(
        item["name"], tuple(item["shape"]), item["dtype"], item["orientation"],
        item["qkv_order"], item["offset"], item["length"], item["sha256"], item["alias_of"]
    ) for item in manifest["tensors"])
    return ModelPackageTrustV1(
        manifest["registry_sha256"], _sha(package), manifest["generator_source_sha256"],
        manifest["generator_recipe_sha256"], manifest["tokenizer_descriptor_sha256"],
        manifest["profile_config_sha256"], tensors,
    )


def build_tiny_model_package_trust_v1(registry: object) -> ModelPackageTrustV1:
    """Return the external authority record for the one frozen package (no candidate input)."""
    _tiny_entry(registry)
    assert type(registry) is ModelRegistryV1
    return _trust_from_expected(registry)


def _fail(code: str, message: str) -> None:
    raise ModelPackageValidationErrorV1((ModelPackageDiagnosticV1(code, message),))


def _check_trust(trust: object, expected: ModelPackageTrustV1) -> None:
    if type(trust) is not ModelPackageTrustV1:
        _fail("MR005", "caller trust must be exact ModelPackageTrustV1")
    assert type(trust) is ModelPackageTrustV1
    if (type(trust.tensors) is not tuple
            or any(type(item) is not TensorPackageTrustV1 for item in trust.tensors)):
        _fail("MR005", "caller trust tensor closure must be an exact immutable tuple")
    for field in dataclasses.fields(ModelPackageTrustV1):
        value = getattr(trust, field.name)
        if field.name != "tensors" and (type(value) is not str or len(value) != _SHA_HEX_LENGTH):
            _fail("MR005", "caller trust hash fields must be exact SHA-256 text")
    for item in trust.tensors:
        if (type(item.name) is not str or type(item.shape) is not tuple
                or any(type(x) is not int for x in item.shape)
                or type(item.dtype) is not str or type(item.orientation) is not str
                or (item.qkv_order is not None and type(item.qkv_order) is not str)
                or (item.offset is not None and type(item.offset) is not int)
                or type(item.length) is not int or type(item.sha256) is not str
                or (item.alias_of is not None and type(item.alias_of) is not str)):
            _fail("MR005", "caller trust tensor fields have nonexact types")
    if trust != expected:
        _fail("MR005", "caller trust does not equal the independently frozen authority record")


def _json_no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def _exact_keys(value: object, keys: set[str], where: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != keys:
        _fail("MR006", f"{where} has missing or unknown fields")
    return value


def _validate_manifest_and_payload(manifest: object, payload: bytes,
                                   expected_manifest: dict[str, object],
                                   entry: ModelRegistryEntryV1) -> tuple[ValidatedModelTensorV1, ...]:
    root = _exact_keys(manifest, {
        "format_version", "generator_recipe", "generator_recipe_sha256",
        "generator_source_sha256", "policy", "profile", "profile_config_sha256",
        "registry_sha256", "schema", "tensors", "tokenizer_descriptor",
        "tokenizer_descriptor_sha256",
    }, "manifest")
    if root.get("policy") != _POLICY:
        _fail("MR012", "fixture redistribution/license claims contradict policy")
    if (root.get("schema") != _SCHEMA or type(root.get("format_version")) is not int
            or root.get("format_version") != FORMAT_VERSION_V1):
        _fail("MR006", "manifest schema/version mismatch")
    for nested, keys in ((root.get("profile"), {"family_id", "profile_id", "revision"}),
                         (root.get("policy"), {"license_clearance", "redistribution"}),
                         (root.get("generator_recipe"), set(_RECIPE)),
                         (root.get("tokenizer_descriptor"), set(_TOKENIZER_DESCRIPTOR))):
        _exact_keys(nested, keys, "manifest record")
    tensors = root.get("tensors")
    if type(tensors) is not list:
        _fail("MR006", "tensor inventory must be an array")
    if len(tensors) > entry.config.max_physical_tensors:
        _fail("MR007", "tensor inventory exceeds frozen bound")
    if len(tensors) != entry.config.expected_logical_tensors:
        _fail("MR006", "logical tensor count mismatch")
    expected_tensors = expected_manifest["tensors"]
    if type(expected_tensors) is not list:
        raise AssertionError("internal expected tensor inventory")
    validated: list[ValidatedModelTensorV1] = []
    cursor = 0
    physical = 0
    elements = 0
    names: set[str] = set()
    for ordinal, (item, expected) in enumerate(zip(tensors, expected_tensors)):
        tensor = _exact_keys(item, {"alias_of", "dtype", "length", "name", "offset",
                                    "orientation", "qkv_order", "sha256", "shape"},
                             f"tensor[{ordinal}]")
        if tensor.get("name") in names:
            _fail("MR006", "duplicate tensor name")
        if type(tensor.get("name")) is not str:
            _fail("MR006", "tensor name has nonexact type")
        names.add(tensor["name"])
        if tensor != expected:
            _fail("MR006", f"tensor[{ordinal}] metadata contradicts profile closure")
        shape = tensor["shape"]
        if type(shape) is not list or any(type(x) is not int or x <= 0 for x in shape):
            _fail("MR006", "tensor shape is invalid")
        count = 1
        for extent in shape:
            count *= extent
        offset = tensor["offset"]
        length = tensor["length"]
        alias_of = tensor["alias_of"]
        if alias_of is None:
            if type(offset) is not int or offset != cursor or type(length) is not int or length != count * 4:
                _fail("MR006", "physical tensor offsets must be contiguous and lengths exact")
            end = offset + length
            if end > len(payload):
                _fail("MR006", "physical tensor range exceeds payload")
            data = bytes(payload[offset:end])
            if _sha(data) != tensor["sha256"]:
                _fail("MR006", "physical tensor hash mismatch")
            expected_data = _validator_tensor_bytes(ordinal, tensor["name"], count)
            if data != expected_data:
                _fail("MR006", "tensor bytes contradict frozen generator recipe")
            for (value,) in struct.iter_unpack("<f", data):
                if not math.isfinite(value):
                    _fail("MR006", "tensor contains nonfinite F32")
            cursor = end; physical += 1; elements += count
        else:
            if (tensor["name"] != "lm_head.weight"
                    or alias_of != "transformer.wte.weight"
                    or offset is not None or length != 0):
                _fail("MR006", "tied LM head must be the one payload-free exact alias")
            target = tensors[0]
            for field in ("shape", "dtype", "orientation", "sha256"):
                if tensor[field] != target[field]:
                    _fail("MR006", "tied LM head metadata differs from embedding target")
            data = b""
        validated.append(ValidatedModelTensorV1(
            tensor["name"], tuple(shape), tensor["dtype"], tensor["orientation"],
            tensor["qkv_order"], offset, length, count, tensor["sha256"], alias_of, data,
        ))
    if cursor != len(payload):
        _fail("MR006", "payload has gaps or trailing bytes")
    if (physical != entry.config.expected_physical_tensors
            or elements != entry.config.expected_weight_elements
            or cursor != entry.config.expected_weight_bytes):
        _fail("MR006", "physical tensor totals contradict profile")
    if root != expected_manifest:
        _fail("MR006", "manifest claims contradict frozen config/tokenizer/recipe/source")
    return tuple(validated)


def parse_model_package_v1(package: object, trust: object,
                           registry: object) -> ValidatedModelPackageV1:
    """Validate exact package bytes against external trust, returning owned records only."""
    try:
        entry = _tiny_entry(registry)
        assert type(registry) is ModelRegistryV1
        expected_manifest, expected_payload = _manifest_and_payload(registry, validator=True)
        expected_trust = _trust_from_expected(registry)
        _check_trust(trust, expected_trust)
        if type(package) is not bytes:
            _fail("MR006", "package must be exact immutable bytes")
        owned = bytes(bytearray(package))
        if len(owned) > min(_MAX_PACKAGE_BYTES, entry.config.max_package_bytes):
            _fail("MR007", "package exceeds frozen byte bound")
        if len(owned) < _HEADER_BYTES or owned[:8] != MAGIC_V1:
            _fail("MR006", "package magic mismatch or truncated header")
        version, manifest_length = struct.unpack_from("<II", owned, 8)
        if version != FORMAT_VERSION_V1:
            _fail("MR006", "package format version mismatch")
        if manifest_length > min(_MAX_MANIFEST_BYTES, entry.config.max_manifest_bytes):
            _fail("MR007", "manifest exceeds frozen byte bound")
        manifest_end = _HEADER_BYTES + manifest_length
        if manifest_length == 0 or manifest_end > len(owned):
            _fail("MR006", "manifest length is invalid")
        manifest_bytes = bytes(owned[_HEADER_BYTES:manifest_end])
        payload = bytes(owned[manifest_end:])
        if len(payload) > min(_MAX_PAYLOAD_BYTES, entry.config.max_total_weight_bytes):
            _fail("MR007", "payload exceeds frozen byte bound")
        try:
            manifest = json.loads(manifest_bytes.decode("ascii"), object_pairs_hook=_json_no_duplicates,
                                  parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        except Exception:
            _fail("MR006", "manifest is not duplicate-free canonical ASCII JSON")
        if _canonical(manifest) != manifest_bytes:
            _fail("MR006", "manifest JSON is not canonical")
        if type(manifest) is dict and type(manifest.get("tensors")) is list \
                and len(manifest["tensors"]) > min(_MAX_TENSORS, entry.config.max_physical_tensors):
            _fail("MR007", "tensor inventory exceeds frozen bound")
        tensors = _validate_manifest_and_payload(manifest, payload, expected_manifest, entry)
        assert type(trust) is ModelPackageTrustV1
        if _sha(owned) != trust.package_sha256:
            _fail("MR006", "package SHA-256 does not match external trust")
        if payload != expected_payload:
            _fail("MR006", "payload does not match independently reconstructed fixture")
        return ValidatedModelPackageV1(
            owned, _sha(owned), manifest_bytes, payload, trust.registry_sha256,
            trust.profile_config_sha256, trust.tokenizer_descriptor_sha256,
            trust.generator_recipe_sha256, trust.generator_source_sha256, tensors,
        )
    except ModelPackageValidationErrorV1:
        raise
    except Exception as exc:
        _fail("MR006", f"package validation failed closed: {type(exc).__name__}")


# Compatibility spelling for callers that prefer an explicit validator name.
validate_model_package_v1 = parse_model_package_v1
