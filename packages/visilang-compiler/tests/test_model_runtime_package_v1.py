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

import pytest

from relativity_kernel_dsl.model_runtime_package_v1 import (
    FORMAT_VERSION_V1,
    MAGIC_V1,
    ModelPackageDiagnosticV1,
    ModelPackageTrustV1,
    ModelPackageValidationErrorV1,
    TensorPackageTrustV1,
    ValidatedModelPackageV1,
    build_tiny_model_package_trust_v1,
    generate_tiny_model_package_v1,
    parse_model_package_v1,
)
from relativity_kernel_dsl.model_runtime_registry_v1 import (
    build_model_registry_v1,
    model_registry_sha256_v1,
)


def fixture():
    registry = build_model_registry_v1()
    package = generate_tiny_model_package_v1(registry)
    trust = build_tiny_model_package_trust_v1(registry)
    return registry, package, trust


def unpack_package(package: bytes):
    assert package[:8] == MAGIC_V1
    version, size = struct.unpack_from("<II", package, 8)
    manifest_bytes = package[16:16 + size]
    return version, json.loads(manifest_bytes), manifest_bytes, package[16 + size:]


def repack(manifest: dict, payload: bytes, *, canonical: bool = True) -> bytes:
    if canonical:
        manifest_bytes = json.dumps(manifest, ensure_ascii=True, allow_nan=False,
                                    sort_keys=True, separators=(",", ":")).encode("ascii")
    else:
        manifest_bytes = json.dumps(manifest, indent=2).encode("ascii")
    return MAGIC_V1 + struct.pack("<II", FORMAT_VERSION_V1, len(manifest_bytes)) + manifest_bytes + payload


def error_code(package, trust, registry=None):
    registry = registry or build_model_registry_v1()
    with pytest.raises(ModelPackageValidationErrorV1) as caught:
        parse_model_package_v1(package, trust, registry)
    assert caught.value.diagnostics
    return caught.value.diagnostics[0].code


def test_slice2_exact_tensor_closure_alias_and_owned_validation():
    registry, package, trust = fixture()
    validated = parse_model_package_v1(package, trust, registry)
    assert type(validated) is ValidatedModelPackageV1
    assert type(validated.package_bytes) is bytes and validated.package_bytes == package
    assert validated.package_bytes is not package
    assert type(validated.manifest_bytes) is bytes
    assert type(validated.payload_bytes) is bytes
    assert type(validated.tensors) is tuple and len(validated.tensors) == 29
    assert sum(t.element_count for t in validated.tensors if t.alias_of is None) == 3888
    assert sum(t.length for t in validated.tensors if t.alias_of is None) == 15552
    assert len([t for t in validated.tensors if t.alias_of is None]) == 28
    alias = validated.tensors[-1]
    target = validated.tensors[0]
    assert alias.name == "lm_head.weight"
    assert alias.alias_of == "transformer.wte.weight"
    assert alias.offset is None and alias.length == 0 and alias.data == b""
    assert (alias.shape, alias.dtype, alias.orientation, alias.sha256) == (
        target.shape, target.dtype, target.orientation, target.sha256
    )
    assert [t.name for t in validated.tensors[:4]] == [
        "transformer.wte.weight", "transformer.wpe.weight",
        "transformer.ln_f.weight", "transformer.ln_f.bias",
    ]
    for layer in (0, 1):
        names = [t.name for t in validated.tensors if t.name.startswith(f"transformer.h.{layer}.")]
        assert len(names) == 12
    conv = [t for t in validated.tensors if t.name.endswith(("c_attn.weight", "c_proj.weight", "c_fc.weight"))]
    assert conv and all(t.orientation == "IN_OUT" for t in conv)
    assert all(t.qkv_order == ("Q_K_V" if t.name.endswith("c_attn.weight") else None) for t in conv)
    with pytest.raises(FrozenInstanceError):
        validated.package_sha256 = "0" * 64
    assert all(type(t.data) is bytes for t in validated.tensors)


def test_slice2_canonical_package_recipe_policy_and_external_trust_are_exact():
    registry, package, trust = fixture()
    version, manifest, manifest_bytes, payload = unpack_package(package)
    assert version == 1 and len(package) <= 1024 * 1024
    assert len(manifest_bytes) <= 64 * 1024 and len(payload) == 15552
    assert manifest_bytes == json.dumps(manifest, ensure_ascii=True, allow_nan=False,
                                        sort_keys=True, separators=(",", ":")).encode("ascii")
    assert manifest["schema"] == "relativity.model-package/v1"
    assert manifest["profile"] == {
        "family_id": "gpt2_decoder_v1", "profile_id": "gpt2_tiny_fixture_v1",
        "revision": "fixture-v1",
    }
    assert manifest["registry_sha256"] == model_registry_sha256_v1(registry)
    assert manifest["policy"] == {
        "license_clearance": False, "redistribution": "NO_REDISTRIBUTION_TEST_FIXTURE"
    }
    recipe = manifest["generator_recipe"]
    assert recipe == {
        "bias_scale_hex": "0x1.0000000000000p-14",
        "formula": "signed=((ordinal+1)*104729+(index+1)*13007)%65521-32760",
        "layernorm_scale_hex": "0x1.0000000000000p-18",
        "matrix_scale_hex": "0x1.0000000000000p-20",
        "packing": "IEEE754_BINARY32_LITTLE_ENDIAN_ROUND_TO_NEAREST_EVEN",
        "version": "stdlib_integer_f32_v1",
    }
    assert hashlib.sha256(package).hexdigest() == trust.package_sha256
    assert trust.registry_sha256 == model_registry_sha256_v1(registry)
    assert tuple(t.name for t in trust.tensors) == tuple(t["name"] for t in manifest["tensors"])
    assert tuple(field.name for field in fields(ModelPackageTrustV1)) == (
        "registry_sha256", "package_sha256", "generator_source_sha256",
        "generator_recipe_sha256", "tokenizer_descriptor_sha256",
        "profile_config_sha256", "tensors",
    )
    assert ModelPackageTrustV1.__dataclass_params__.frozen and "__dict__" not in ModelPackageTrustV1.__slots__
    assert TensorPackageTrustV1.__dataclass_params__.frozen and "__dict__" not in TensorPackageTrustV1.__slots__
    with pytest.raises(TypeError):
        ModelPackageTrustV1()  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        parse_model_package_v1(package, registry=registry)  # type: ignore[call-arg]


def test_slice2_generation_is_exact_twice_concurrently_and_in_fresh_processes():
    registry, package, trust = fixture()
    assert generate_tiny_model_package_v1(registry) == package
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert set(pool.map(lambda _: generate_tiny_model_package_v1(registry), range(32))) == {package}
    repo = Path(__file__).resolve().parents[1]
    script = (
        "from relativity_kernel_dsl.model_runtime_registry_v1 import build_model_registry_v1\n"
        "from relativity_kernel_dsl.model_runtime_package_v1 import generate_tiny_model_package_v1\n"
        "import sys\nsys.stdout.buffer.write(generate_tiny_model_package_v1(build_model_registry_v1()))"
    )
    outputs = []
    for seed in ("1", "777"):
        env = os.environ.copy(); env["PYTHONHASHSEED"] = seed; env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(repo / "src")
        outputs.append(subprocess.run([sys.executable, "-c", script], cwd=repo, env=env,
                                      check=True, capture_output=True).stdout)
    assert outputs == [package, package]
    assert parse_model_package_v1(package, trust, registry).package_sha256 == hashlib.sha256(package).hexdigest()


@pytest.mark.parametrize("attack", (
    "magic", "version", "manifest_length", "noncanonical", "trailing", "unknown_root",
    "duplicate_json_key", "tensor_order", "tensor_name", "tensor_shape", "tensor_dtype",
    "orientation", "qkv", "layer", "offset", "length", "tensor_hash", "payload_byte",
    "swap_equal", "config_hash", "tokenizer_hash", "recipe_hash", "source_hash",
    "registry_hash", "policy", "license", "duplicate_lm_payload",
))
def test_slice2_package_and_tensor_mutations_fail_closed(attack):
    registry, package, trust = fixture()
    version, manifest, manifest_bytes, payload = unpack_package(package)
    if attack == "magic": bad = b"X" + package[1:]
    elif attack == "version": bad = package[:8] + struct.pack("<I", 2) + package[12:]
    elif attack == "manifest_length": bad = package[:12] + struct.pack("<I", len(manifest_bytes) + 1) + package[16:]
    elif attack == "noncanonical": bad = repack(manifest, payload, canonical=False)
    elif attack == "trailing": bad = package + b"x"
    elif attack == "duplicate_json_key":
        text = manifest_bytes.decode("ascii").replace('"schema":', '"schema":"relativity.model-package/v1","schema":', 1)
        bad = MAGIC_V1 + struct.pack("<II", 1, len(text)) + text.encode("ascii") + payload
    else:
        m = json.loads(manifest_bytes)
        tensors = m["tensors"]
        if attack == "unknown_root": m["unknown"] = 1
        elif attack == "tensor_order": tensors[1], tensors[2] = tensors[2], tensors[1]
        elif attack == "tensor_name": tensors[5]["name"] = "transformer.h.9.ln_1.weight"
        elif attack == "tensor_shape": tensors[0]["shape"] = [257, 8]
        elif attack == "tensor_dtype": tensors[0]["dtype"] = "F16"
        elif attack == "orientation": tensors[5]["orientation"] = "OUT_IN"
        elif attack == "qkv": tensors[6]["qkv_order"] = "K_Q_V"
        elif attack == "layer": tensors[16]["name"] = tensors[16]["name"].replace(".1.", ".2.")
        elif attack == "offset": tensors[2]["offset"] += 4
        elif attack == "length": tensors[2]["length"] += 4
        elif attack == "tensor_hash": tensors[2]["sha256"] = "0" * 64
        elif attack == "config_hash": m["profile_config_sha256"] = "0" * 64
        elif attack == "tokenizer_hash": m["tokenizer_descriptor_sha256"] = "0" * 64
        elif attack == "recipe_hash": m["generator_recipe_sha256"] = "0" * 64
        elif attack == "source_hash": m["generator_source_sha256"] = "0" * 64
        elif attack == "registry_hash": m["registry_sha256"] = "0" * 64
        elif attack == "policy": m["policy"]["redistribution"] = "OK"
        elif attack == "license": m["policy"]["license_clearance"] = True
        elif attack == "duplicate_lm_payload":
            tensors[-1]["alias_of"] = None; tensors[-1]["offset"] = len(payload)
            tensors[-1]["length"] = tensors[0]["length"]; payload += payload[:tensors[0]["length"]]
        elif attack == "payload_byte":
            mutable = bytearray(payload); mutable[101] ^= 1; payload = bytes(mutable)
        elif attack == "swap_equal":
            a, b = tensors[2], tensors[3]
            start_a, start_b = a["offset"], b["offset"]
            mutable = bytearray(payload)
            mutable[start_a:start_a + a["length"]], mutable[start_b:start_b + b["length"]] = (
                mutable[start_b:start_b + b["length"]], mutable[start_a:start_a + a["length"]]
            )
            payload = bytes(mutable)
        bad = repack(m, payload)
    assert error_code(bad, trust, registry) in ("MR006", "MR007", "MR012")


@pytest.mark.parametrize("attack", (
    "wrong_type", "mutable_tensors", "subclass", "registry", "package", "source", "recipe",
    "tokenizer", "config", "tensor_name", "tensor_shape", "tensor_offset", "tensor_hash", "alias",
))
def test_slice2_external_trust_is_exact_immutable_and_every_binding_is_checked(attack):
    registry, package, trust = fixture()
    if attack == "wrong_type": bad = object()
    elif attack == "mutable_tensors": bad = replace(trust, tensors=list(trust.tensors))
    elif attack == "subclass":
        class TrustSubclass(ModelPackageTrustV1): pass
        bad = TrustSubclass(*[getattr(trust, f.name) for f in fields(trust)])
    elif attack in ("registry", "package", "source", "recipe", "tokenizer", "config"):
        field = {"registry": "registry_sha256", "package": "package_sha256",
                 "source": "generator_source_sha256", "recipe": "generator_recipe_sha256",
                 "tokenizer": "tokenizer_descriptor_sha256", "config": "profile_config_sha256"}[attack]
        bad = replace(trust, **{field: "0" * 64})
    else:
        tensors = list(trust.tensors); first = tensors[0]
        if attack == "tensor_name": first = replace(first, name="other")
        elif attack == "tensor_shape": first = replace(first, shape=(258, 7))
        elif attack == "tensor_offset": first = replace(first, offset=4)
        elif attack == "tensor_hash": first = replace(first, sha256="0" * 64)
        else: first = replace(first, alias_of="transformer.wpe.weight")
        tensors[0] = first; bad = replace(trust, tensors=tuple(tensors))
    assert error_code(package, bad, registry) == "MR005"


def test_slice2_candidate_cannot_self_reseal_package_and_trust():
    registry, package, trust = fixture()
    _, manifest, _, payload = unpack_package(package)
    mutable = bytearray(payload); mutable[0] ^= 1; payload = bytes(mutable)
    manifest["tensors"][0]["sha256"] = hashlib.sha256(payload[:manifest["tensors"][0]["length"]]).hexdigest()
    candidate = repack(manifest, payload)
    candidate_trust = replace(
        trust, package_sha256=hashlib.sha256(candidate).hexdigest(),
        tensors=(replace(trust.tensors[0], sha256=manifest["tensors"][0]["sha256"]),) + trust.tensors[1:],
    )
    # Re-sealing both inputs first violates the externally frozen authority record.
    assert error_code(candidate, candidate_trust, registry) == "MR005"


@pytest.mark.parametrize("kind", ("package", "manifest", "tensors", "payload"))
def test_slice2_all_budgets_fail_closed_as_mr007(kind):
    registry, package, trust = fixture()
    _, manifest, _, payload = unpack_package(package)
    if kind == "package": bad = package + b"x" * (1024 * 1024)
    elif kind == "manifest":
        manifest["padding"] = "x" * (64 * 1024); bad = repack(manifest, payload)
    elif kind == "tensors":
        manifest["tensors"] = manifest["tensors"] + [manifest["tensors"][1]] * 4; bad = repack(manifest, payload)
    else:
        bad = repack(manifest, payload + b"x" * (256 * 1024))
    assert error_code(bad, trust, registry) == "MR007"


def test_slice2_diagnostic_record_and_failure_are_atomic_with_no_partial_value():
    registry, package, trust = fixture()
    assert ModelPackageDiagnosticV1("MR006", "x").code == "MR006"
    with pytest.raises(ModelPackageValidationErrorV1) as caught:
        parse_model_package_v1(package + b"x", trust, registry)
    assert caught.value.validated is None
    assert caught.value.diagnostics[0].code == "MR006"


def test_slice2_source_is_stdlib_private_independent_and_has_no_runtime_side_effects():
    repo = Path(__file__).resolve().parents[1]
    source = (repo / "src" / "relativity_kernel_dsl" / "model_runtime_package_v1.py").read_text("utf-8")
    lowered = source.lower()
    for forbidden in ("numpy", "torch", "transformers", "mlx", "random", "urllib", "requests", "socket", "tokenize("):
        assert forbidden not in lowered
    assert "generate_tiny_model_package_v1(" not in source[source.index("def parse_model_package_v1"):]
    package_root = (repo / "src" / "relativity_kernel_dsl" / "__init__.py").read_text("utf-8")
    assert "model_runtime_package_v1" not in package_root
