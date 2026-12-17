from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass, replace
import hashlib
import inspect
import json
from pathlib import Path

import pytest

import relativity_kernel_dsl.scan_v1 as scan_v1
from relativity_kernel_dsl._ir_codegen_glsl import DirectBinding, DirectShader, DirectUniformParam


SOURCE = """\
field hist: u32[]
field prefix: u32[]

kernel radix_bucket_offsets_scan_v1(count: u32):
    scan exclusive input=hist output=prefix count=count operator=add type=u32 identity=0u scope=dispatch order=forward initialization=identity
"""
DUMP_SHA256 = "00174c1c8d16fe65d882e68a2adb4592410d9474ef5fb0a34fbd2be6c2d7ac8d"
GLSL_SHA256 = "9b4ab057aa379a93e116f57498649d28be265094011b1561a7f23d9dfa86597e"


def _compile(tmp_path: Path, name: str = "artifact") -> scan_v1.ScanV1Artifact:
    return scan_v1.compile_scan_v1(
        SOURCE, source_id="scan/canonical.rfrk", workdir=tmp_path / name
    )


def _mutated(artifact: scan_v1.ScanV1Artifact, name: str, value: object):
    candidate = replace(artifact)
    object.__setattr__(candidate, name, value)
    return candidate


def _canonical(document: object) -> str:
    return json.dumps(
        document, ensure_ascii=True, allow_nan=False, sort_keys=True,
        separators=(",", ":"),
    ) + "\n"


def _expected_metadata() -> dict:
    return {
        "schema": "relativity.scan-v1.metadata/v1",
        "compiler_route": "scan-v1-direct",
        "profile": ["poc0", "scan_region_u32_add_v1"],
        "name": "radix_bucket_offsets_scan_v1",
        "stage": "compute",
        "logical_type": "u32",
        "operator": "add",
        "identity": "0u",
        "mode": "exclusive",
        "scope": "dispatch",
        "order": "forward",
        "overflow": "wrap_u32",
        "initialization": "identity",
        "host_prefill": False,
        "implementation": "serial-single-invocation",
        "local_size": 64,
        "dispatch_policy": "zero-or-one-workgroup",
        "scratch_bytes": 0,
        "dispatch_parameter": "count",
        "uniform_parameters": [{"name": "count", "type": "u32"}],
        "bindings": [
            {
                "name": "hist", "kind": "field", "binding": 0,
                "mode": "readonly", "element_type": "u32", "struct_name": "Hist",
            },
            {
                "name": "prefix", "kind": "field", "binding": 1,
                "mode": "readwrite", "element_type": "u32", "struct_name": "Prefix",
            },
        ],
        "externally_observed_msl_slots": {
            "observation_scope": "local/nonportable",
            "portable_semantic_requirement": False,
            "uniforms": [{"name": "count", "struct_name": "UBO", "slot": 0}],
            "bindings": [
                {"name": "hist", "struct_name": "Hist", "slot": 1},
                {"name": "prefix", "struct_name": "Prefix", "slot": 2},
            ],
        },
    }


def test_scan_artifact_requires_separate_integrity_for_every_compiler_product(
    tmp_path: Path,
) -> None:
    artifact = _compile(tmp_path)
    integrity = scan_v1.seal_scan_v1_artifact(artifact)
    assert scan_v1.validate_scan_v1_artifact(artifact, integrity) is None

    attacks = (
        ("source", _mutated(artifact, "source", artifact.source + "\n")),
        ("typed-ir", _mutated(artifact, "typed_ir_dump", artifact.typed_ir_dump + "\n")),
        ("metadata", _mutated(artifact, "metadata_json", artifact.metadata_json + " ")),
        ("shader-glsl", _mutated(artifact, "shader", replace(
            artifact.shader, glsl_source=artifact.shader.glsl_source + "\n"
        ))),
        ("facade-glsl", _mutated(artifact, "glsl_source", artifact.glsl_source + "\n")),
        ("spirv", _mutated(artifact, "spirv", artifact.spirv + b"\x00")),
        ("msl", _mutated(artifact, "msl_source", artifact.msl_source + "\n")),
    )
    for name, forged in attacks:
        with pytest.raises((TypeError, ValueError, scan_v1.ScanV1ArtifactError), match="artifact|integrity|metadata|MSL|field|GLSL"):
            scan_v1.validate_scan_v1_artifact(forged, integrity)


def test_metadata_is_exact_canonical_complete_and_rebuild_stable(tmp_path: Path) -> None:
    first = _compile(tmp_path, "first")
    second = _compile(tmp_path, "second")
    expected = _expected_metadata()
    assert first == second
    assert first.metadata_json == second.metadata_json == _canonical(expected)
    assert json.loads(first.metadata_json) == expected
    assert hashlib.sha256(first.typed_ir_dump.encode()).hexdigest() == DUMP_SHA256
    assert hashlib.sha256(first.glsl_source.encode()).hexdigest() == GLSL_SHA256

    integrity = scan_v1.seal_scan_v1_artifact(first)
    assert type(integrity) is scan_v1.ScanArtifactIntegrity
    assert not hasattr(first, "__dict__") and not hasattr(integrity, "__dict__")
    with pytest.raises(FrozenInstanceError):
        integrity.compiler_route = "attack"
    assert integrity == scan_v1.seal_scan_v1_artifact(second)
    assert integrity.compiler_route == "scan-v1-direct"
    assert integrity.provenance_authenticated is False
    assert integrity.portable_artifacts_authenticated is False
    expected_hashes = {
        "source_sha256": hashlib.sha256(first.source.encode()).hexdigest(),
        "typed_ir_sha256": hashlib.sha256(first.typed_ir_dump.encode()).hexdigest(),
        "metadata_sha256": hashlib.sha256(first.metadata_json.encode()).hexdigest(),
        "shader_glsl_sha256": hashlib.sha256(first.shader.glsl_source.encode()).hexdigest(),
        "glsl_sha256": hashlib.sha256(first.glsl_source.encode()).hexdigest(),
        "spirv_sha256": hashlib.sha256(first.spirv).hexdigest(),
        "msl_sha256": hashlib.sha256(first.msl_source.encode()).hexdigest(),
    }
    assert {name: getattr(integrity, name) for name in expected_hashes} == expected_hashes


def test_metadata_rejects_duplicate_nonfinite_noncanonical_and_field_drift(tmp_path: Path) -> None:
    artifact = _compile(tmp_path)
    base = json.loads(artifact.metadata_json)
    attacks: list[tuple[str, str]] = [
        ("duplicate", '{"schema":"relativity.scan-v1.metadata/v1","schema":"attack"}\n'),
        ("nonfinite", '{"schema":NaN}\n'),
        ("noncanonical", json.dumps(base, sort_keys=True, indent=2) + "\n"),
    ]
    changes = {
        "schema": "relativity.scan-v1.metadata/v2",
        "compiler_route": "reduce-v1-direct",
        "profile": ["poc0", "legacy_fold"],
        "name": "attack",
        "stage": "fragment",
        "logical_type": "i32",
        "operator": "multiply",
        "identity": "1u",
        "mode": "inclusive",
        "scope": "workgroup",
        "order": "reverse",
        "overflow": "checked",
        "initialization": "host",
        "host_prefill": True,
        "implementation": "parallel",
        "local_size": True,
        "dispatch_policy": "many-workgroups",
        "scratch_bytes": True,
        "dispatch_parameter": "other",
    }
    for key, value in changes.items():
        document = json.loads(artifact.metadata_json)
        document[key] = value
        attacks.append((key, _canonical(document)))
    for label, text in attacks:
        candidate = _mutated(artifact, "metadata_json", text)
        with pytest.raises(scan_v1.ScanV1ArtifactError, match="metadata|JSON"):
            scan_v1.seal_scan_v1_artifact(candidate)


@pytest.mark.parametrize("section,attack", (
    ("bindings", "missing"), ("bindings", "duplicate"), ("bindings", "reordered"),
    ("bindings", "name"), ("bindings", "binding-bool"), ("bindings", "mode"),
    ("uniform_parameters", "missing"), ("uniform_parameters", "duplicate"),
    ("uniform_parameters", "name"), ("uniform_parameters", "type"),
    ("externally_observed_msl_slots", "scope"),
    ("externally_observed_msl_slots", "portable-true"),
    ("externally_observed_msl_slots", "uniform-slot-bool"),
    ("externally_observed_msl_slots", "binding-slot"),
))
def test_metadata_rejects_logical_binding_uniform_and_local_slot_drift(
    tmp_path: Path, section: str, attack: str,
) -> None:
    artifact = _compile(tmp_path)
    document = json.loads(artifact.metadata_json)
    value = document[section]
    if section == "bindings":
        if attack == "missing": value.pop()
        elif attack == "duplicate": value.append(value[0])
        elif attack == "reordered": value.reverse()
        elif attack == "name": value[0]["name"] = "attack"
        elif attack == "binding-bool": value[0]["binding"] = False
        else: value[1]["mode"] = "readonly"
    elif section == "uniform_parameters":
        if attack == "missing": value.clear()
        elif attack == "duplicate": value.append(value[0])
        elif attack == "name": value[0]["name"] = "other"
        else: value[0]["type"] = "i32"
    else:
        if attack == "scope": value["observation_scope"] = "portable"
        elif attack == "portable-true": value["portable_semantic_requirement"] = True
        elif attack == "uniform-slot-bool": value["uniforms"][0]["slot"] = False
        else: value["bindings"][1]["slot"] = 3
    candidate = _mutated(artifact, "metadata_json", _canonical(document))
    with pytest.raises(scan_v1.ScanV1ArtifactError, match="metadata"):
        scan_v1.seal_scan_v1_artifact(candidate)


@pytest.mark.parametrize("attack", ("missing", "duplicate", "noncontiguous", "wrong-struct"))
def test_external_msl_slots_are_observed_exact_unique_and_contiguous(
    tmp_path: Path, attack: str,
) -> None:
    artifact = _compile(tmp_path)
    msl = artifact.msl_source
    if attack == "missing":
        msl = msl.replace(" [[buffer(2)]]", "")
    elif attack == "duplicate":
        msl = msl.replace("[[buffer(2)]]", "[[buffer(1)]]")
    elif attack == "noncontiguous":
        msl = msl.replace("[[buffer(2)]]", "[[buffer(3)]]")
    else:
        msl = msl.replace("device Hist&", "device Attack&")
    candidate = _mutated(artifact, "msl_source", msl)
    with pytest.raises(scan_v1.ScanV1ArtifactError, match="MSL"):
        scan_v1.seal_scan_v1_artifact(candidate)


def test_integrity_record_rejects_exact_type_hash_route_and_trust_attacks(tmp_path: Path) -> None:
    artifact = _compile(tmp_path)
    valid = scan_v1.seal_scan_v1_artifact(artifact)
    values = {name: getattr(valid, name) for name in valid.__dataclass_fields__}
    attacks = {
        "route": {"compiler_route": "reduce-v1-direct"},
        "route-type": {"compiler_route": b"scan-v1-direct"},
        "uppercase": {"source_sha256": valid.source_sha256.upper()},
        "short": {"typed_ir_sha256": "0" * 63},
        "hash-type": {"metadata_sha256": b"0" * 64},
        "provenance-true": {"provenance_authenticated": True},
        "provenance-int": {"provenance_authenticated": 0},
        "portable-true": {"portable_artifacts_authenticated": True},
        "portable-int": {"portable_artifacts_authenticated": 0},
    }
    for changes in attacks.values():
        with pytest.raises(TypeError):
            scan_v1.ScanArtifactIntegrity(**(values | changes))

    mutable = replace(valid)
    object.__setattr__(mutable, "source_sha256", "0" * 64)
    with pytest.raises(scan_v1.ScanV1ArtifactError, match="integrity"):
        scan_v1.validate_scan_v1_artifact(artifact, mutable)

    with pytest.raises(TypeError):
        scan_v1.validate_scan_v1_artifact(artifact)  # type: ignore[call-arg]
    with pytest.raises(scan_v1.ScanV1ArtifactError, match="exact ScanArtifactIntegrity"):
        scan_v1.validate_scan_v1_artifact(artifact, object())


def test_subclass_mutable_shader_and_artifact_cross_field_attacks_fail_closed(tmp_path: Path) -> None:
    artifact = _compile(tmp_path)
    integrity = scan_v1.seal_scan_v1_artifact(artifact)

    @dataclass(frozen=True, slots=True)
    class ForgedArtifact(scan_v1.ScanV1Artifact):
        pass

    with pytest.raises(TypeError, match="subclasses"):
        ForgedArtifact(
            artifact.source, artifact.typed_ir_dump, artifact.shader, artifact.metadata_json,
            artifact.glsl_source, artifact.spirv, artifact.msl_source, artifact.dispatch_workgroups,
        )

    @dataclass(frozen=True, slots=True)
    class ForgedIntegrity(scan_v1.ScanArtifactIntegrity):
        pass

    with pytest.raises(TypeError, match="subclasses"):
        ForgedIntegrity(**{
            name: getattr(integrity, name) for name in integrity.__dataclass_fields__
        })

    def forged_shader(name: str, value: object) -> DirectShader:
        candidate = replace(artifact.shader)
        object.__setattr__(candidate, name, value)
        return candidate

    bool_binding = replace(artifact.shader.bindings[0])
    object.__setattr__(bool_binding, "binding", True)
    shader_attacks = (
        replace(artifact.shader, name="attack"),
        forged_shader("stage", "fragment"),
        forged_shader("bindings", artifact.shader.bindings[::-1]),
        forged_shader("bindings", (bool_binding, artifact.shader.bindings[1])),
        forged_shader("uniform_params", (DirectUniformParam("other", "u32"),)),
        forged_shader("dispatch_param", "other"),
        forged_shader("local_size", True),
    )
    for shader in shader_attacks:
        candidate = _mutated(artifact, "shader", shader)
        with pytest.raises(scan_v1.ScanV1ArtifactError, match="shader|artifact|metadata"):
            scan_v1.validate_scan_v1_artifact(candidate, integrity)

    mutable_fields = (
        ("source", [artifact.source]),
        ("spirv", bytearray(artifact.spirv)),
        ("dispatch_workgroups", [1, 1, 1]),
        ("dispatch_workgroups", (True, 1, 1)),
    )
    for name, value in mutable_fields:
        candidate = _mutated(artifact, name, value)
        with pytest.raises(scan_v1.ScanV1ArtifactError, match="artifact|field|dispatch"):
            scan_v1.validate_scan_v1_artifact(candidate, integrity)


def test_unkeyed_hash_documentation_claims_substitution_integrity_only() -> None:
    record_docs = inspect.getdoc(scan_v1.ScanArtifactIntegrity) or ""
    seal_docs = inspect.getdoc(scan_v1.seal_scan_v1_artifact) or ""
    combined = (record_docs + " " + seal_docs).lower()
    assert "substitution integrity only" in combined
    assert "do not authenticate" in combined
    assert "provenance" in combined
    assert "portable" in combined
