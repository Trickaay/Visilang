from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass, replace
import hashlib
import inspect
import json
from pathlib import Path

import pytest

import relativity_kernel_dsl.compact_v1 as compact_v1
from relativity_kernel_dsl._ir_codegen_glsl import DirectShader, DirectUniformParam
from relativity_kernel_dsl.compact_v1 import (
    CompactArtifactIntegrity,
    CompactV1Artifact,
    CompactV1ArtifactError,
    compile_compact_v1,
    seal_compact_v1_artifact,
    validate_compact_v1_artifact,
)


SOURCE = """\
field candidate_cell_ids: u32[]
field occupancy: u32[]
field active_cell_ids: u32[]
field active_count: u32[]

kernel fmm_leaf_active_cells_compact_v1(count: u32):
    compact input=candidate_cell_ids selector=occupancy output=active_cell_ids result_count=active_count count=count type=u32 predicate=nonzero_u32 scope=dispatch order=source
"""
DUMP_SHA256 = "dcdf83412ec76e0e3b95ff0528185dc9997cf378a4ebd7c5513c338c43eb8cd7"
GLSL_SHA256 = "895fa34e89448091f668f9266bd8bed81d2f7e8f34e695d2e2eebaf96be446a2"


def _compile(tmp_path: Path, name: str = "artifact") -> CompactV1Artifact:
    return compile_compact_v1(
        SOURCE, source_id="compact/canonical.rfrk", workdir=tmp_path / name,
    )


def _mutated(artifact: CompactV1Artifact, name: str, value: object) -> CompactV1Artifact:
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
        "schema": "relativity.compact-v1.metadata/v1",
        "compiler_route": "compact-v1-direct",
        "profile": ["poc0", "compact_region_u32_nonzero_v1"],
        "name": "fmm_leaf_active_cells_compact_v1",
        "stage": "compute",
        "logical_type": "u32",
        "predicate": "nonzero_u32",
        "order": "source",
        "implementation": "serial-single-invocation",
        "local_size": 64,
        "dispatch_policy": "one-workgroup",
        "scratch_bytes": 0,
        "host_prefill": False,
        "result_count_write": "shader",
        "dispatch_parameter": "count",
        "uniform_parameters": [{"name": "count", "type": "u32"}],
        "bindings": [
            {
                "name": "candidate_cell_ids", "kind": "field", "binding": 0,
                "access": "readonly", "element_type": "u32",
                "struct_name": "Candidate_cell_ids",
            },
            {
                "name": "occupancy", "kind": "field", "binding": 1,
                "access": "readonly", "element_type": "u32",
                "struct_name": "Occupancy",
            },
            {
                "name": "active_cell_ids", "kind": "field", "binding": 2,
                "access": "readwrite", "element_type": "u32",
                "struct_name": "Active_cell_ids",
            },
            {
                "name": "active_count", "kind": "field", "binding": 3,
                "access": "readwrite", "element_type": "u32",
                "struct_name": "Active_count",
            },
        ],
        "externally_observed_msl_slots": {
            "observation_scope": "local/nonportable",
            "portable_semantic_requirement": False,
            "uniforms": [{"name": "count", "struct_name": "UBO", "slot": 0}],
            "bindings": [
                {"name": "occupancy", "struct_name": "Occupancy", "slot": 1},
                {"name": "active_cell_ids", "struct_name": "Active_cell_ids", "slot": 2},
                {"name": "candidate_cell_ids", "struct_name": "Candidate_cell_ids", "slot": 3},
                {"name": "active_count", "struct_name": "Active_count", "slot": 4},
            ],
        },
    }


def test_compact_metadata_integrity_rebuild_twice_and_freeze_slice1_hashes(tmp_path: Path) -> None:
    first = _compile(tmp_path, "first")
    second = _compile(tmp_path, "second")
    expected = _expected_metadata()

    assert first == second
    assert first.metadata_json == second.metadata_json == _canonical(expected)
    assert json.loads(first.metadata_json) == expected
    assert hashlib.sha256(first.typed_ir_dump.encode()).hexdigest() == DUMP_SHA256
    assert hashlib.sha256(first.glsl_source.encode()).hexdigest() == GLSL_SHA256

    integrity = seal_compact_v1_artifact(first)
    assert type(integrity) is CompactArtifactIntegrity
    assert not hasattr(first, "__dict__") and not hasattr(integrity, "__dict__")
    with pytest.raises(FrozenInstanceError):
        integrity.compiler_route = "attack"
    assert integrity == seal_compact_v1_artifact(second)
    assert validate_compact_v1_artifact(first, integrity) is None
    assert integrity.compiler_route == "compact-v1-direct"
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


def test_separate_integrity_binds_every_compiler_product(tmp_path: Path) -> None:
    artifact = _compile(tmp_path)
    integrity = seal_compact_v1_artifact(artifact)
    attacks = (
        _mutated(artifact, "source", artifact.source + "\n"),
        _mutated(artifact, "typed_ir_dump", artifact.typed_ir_dump + "\n"),
        _mutated(artifact, "metadata_json", artifact.metadata_json + " "),
        _mutated(artifact, "shader", replace(
            artifact.shader, glsl_source=artifact.shader.glsl_source + "\n",
        )),
        _mutated(artifact, "glsl_source", artifact.glsl_source + "\n"),
        _mutated(artifact, "spirv", artifact.spirv + b"\x00"),
        _mutated(artifact, "msl_source", artifact.msl_source + "\n"),
    )
    for forged in attacks:
        with pytest.raises(CompactV1ArtifactError, match="artifact|integrity|metadata|MSL|field|GLSL|source"):
            validate_compact_v1_artifact(forged, integrity)


def test_metadata_rejects_duplicate_nonfinite_noncanonical_type_bool_and_contract_drift(
    tmp_path: Path,
) -> None:
    artifact = _compile(tmp_path)
    base = json.loads(artifact.metadata_json)
    attacks = [
        '{"schema":"relativity.compact-v1.metadata/v1","schema":"attack"}\n',
        '{"schema":NaN}\n',
        json.dumps(base, sort_keys=True, indent=2) + "\n",
    ]
    changes = {
        "schema": "relativity.compact-v1.metadata/v2",
        "compiler_route": "scan-v1-direct",
        "profile": ["poc0", "legacy_fold"],
        "name": "attack",
        "stage": "fragment",
        "logical_type": "i32",
        "predicate": "zero",
        "order": "reverse",
        "implementation": "parallel",
        "local_size": True,
        "dispatch_policy": "zero-or-many-workgroups",
        "scratch_bytes": False,
        "host_prefill": True,
        "result_count_write": "host",
        "dispatch_parameter": "other",
    }
    for key, value in changes.items():
        document = json.loads(artifact.metadata_json)
        document[key] = value
        attacks.append(_canonical(document))
    for text in attacks:
        with pytest.raises(CompactV1ArtifactError, match="metadata|JSON"):
            seal_compact_v1_artifact(_mutated(artifact, "metadata_json", text))


@pytest.mark.parametrize("section,attack", (
    ("bindings", "missing"), ("bindings", "duplicate"),
    ("bindings", "reordered"), ("bindings", "name"),
    ("bindings", "binding-bool"), ("bindings", "access"),
    ("uniform_parameters", "missing"), ("uniform_parameters", "duplicate"),
    ("uniform_parameters", "name"), ("uniform_parameters", "type"),
    ("externally_observed_msl_slots", "scope"),
    ("externally_observed_msl_slots", "portable-true"),
    ("externally_observed_msl_slots", "uniform-slot-bool"),
    ("externally_observed_msl_slots", "binding-slot"),
))
def test_metadata_rejects_uniform_binding_access_and_observed_slot_drift(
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
        else: value[2]["access"] = "readonly"
    elif section == "uniform_parameters":
        if attack == "missing": value.clear()
        elif attack == "duplicate": value.append(value[0])
        elif attack == "name": value[0]["name"] = "other"
        else: value[0]["type"] = "i32"
    else:
        if attack == "scope": value["observation_scope"] = "portable"
        elif attack == "portable-true": value["portable_semantic_requirement"] = True
        elif attack == "uniform-slot-bool": value["uniforms"][0]["slot"] = False
        else: value["bindings"][3]["slot"] = 5
    with pytest.raises(CompactV1ArtifactError, match="metadata"):
        seal_compact_v1_artifact(_mutated(artifact, "metadata_json", _canonical(document)))


@pytest.mark.parametrize("attack", ("missing", "duplicate", "noncontiguous", "wrong-struct"))
def test_external_msl_slots_are_exact_unique_contiguous_local_observations(
    tmp_path: Path, attack: str,
) -> None:
    artifact = _compile(tmp_path)
    msl = artifact.msl_source
    if attack == "missing":
        msl = msl.replace(" [[buffer(4)]]", "")
    elif attack == "duplicate":
        msl = msl.replace("[[buffer(4)]]", "[[buffer(3)]]")
    elif attack == "noncontiguous":
        msl = msl.replace("[[buffer(4)]]", "[[buffer(5)]]")
    else:
        msl = msl.replace("device Occupancy&", "device Attack&")
    with pytest.raises(CompactV1ArtifactError, match="MSL"):
        seal_compact_v1_artifact(_mutated(artifact, "msl_source", msl))


def test_integrity_rejects_route_type_bool_hash_mutation_and_subclass_attacks(tmp_path: Path) -> None:
    artifact = _compile(tmp_path)
    valid = seal_compact_v1_artifact(artifact)
    values = {name: getattr(valid, name) for name in valid.__dataclass_fields__}
    attacks = (
        {"compiler_route": "scan-v1-direct"},
        {"compiler_route": b"compact-v1-direct"},
        {"source_sha256": valid.source_sha256.upper()},
        {"typed_ir_sha256": "0" * 63},
        {"metadata_sha256": b"0" * 64},
        {"provenance_authenticated": True},
        {"provenance_authenticated": 0},
        {"portable_artifacts_authenticated": True},
        {"portable_artifacts_authenticated": 0},
    )
    for changes in attacks:
        with pytest.raises(TypeError):
            CompactArtifactIntegrity(**(values | changes))

    mutable = replace(valid)
    object.__setattr__(mutable, "source_sha256", "0" * 64)
    with pytest.raises(CompactV1ArtifactError, match="integrity"):
        validate_compact_v1_artifact(artifact, mutable)
    with pytest.raises(TypeError):
        validate_compact_v1_artifact(artifact)  # type: ignore[call-arg]
    with pytest.raises(CompactV1ArtifactError, match="exact CompactArtifactIntegrity"):
        validate_compact_v1_artifact(artifact, object())

    @dataclass(frozen=True, slots=True)
    class ForgedIntegrity(CompactArtifactIntegrity):
        pass

    with pytest.raises(TypeError, match="subclasses"):
        ForgedIntegrity(**values)


def test_artifact_shader_mutable_subclass_slot_and_cross_field_drift_fail_closed(tmp_path: Path) -> None:
    artifact = _compile(tmp_path)
    integrity = seal_compact_v1_artifact(artifact)

    @dataclass(frozen=True, slots=True)
    class ForgedArtifact(CompactV1Artifact):
        pass

    with pytest.raises(TypeError, match="subclasses"):
        ForgedArtifact(
            artifact.source, artifact.typed_ir_dump, artifact.shader, artifact.metadata_json,
            artifact.glsl_source, artifact.spirv, artifact.msl_source,
            artifact.dispatch_workgroups,
        )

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
        forged_shader("bindings", (bool_binding,) + artifact.shader.bindings[1:]),
        forged_shader("uniform_params", (DirectUniformParam("other", "u32"),)),
        forged_shader("dispatch_param", "other"),
        forged_shader("local_size", True),
    )
    for shader in shader_attacks:
        with pytest.raises(CompactV1ArtifactError, match="shader|artifact|metadata"):
            validate_compact_v1_artifact(_mutated(artifact, "shader", shader), integrity)

    field_attacks = (
        ("source", [artifact.source]),
        ("spirv", bytearray(artifact.spirv)),
        ("dispatch_workgroups", [1, 1, 1]),
        ("dispatch_workgroups", (True, 1, 1)),
        ("glsl_source", artifact.shader.glsl_source + "\n"),
    )
    for name, value in field_attacks:
        with pytest.raises(CompactV1ArtifactError, match="artifact|field|dispatch|GLSL"):
            validate_compact_v1_artifact(_mutated(artifact, name, value), integrity)


def test_unkeyed_integrity_documentation_disclaims_provenance_and_portability() -> None:
    combined = " ".join((
        inspect.getdoc(CompactArtifactIntegrity) or "",
        inspect.getdoc(seal_compact_v1_artifact) or "",
    )).lower()
    assert "substitution integrity only" in combined
    assert "do not authenticate" in combined
    assert "provenance" in combined
    assert "portable" in combined
