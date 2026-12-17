from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import re
import shutil

import pytest

from relativity_kernel_dsl.scratch_contract_artifact_v1 import (
    ExternalBindingMetadataV1,
    ScratchContractArtifactErrorV1,
    ScratchContractArtifactMetadataV1,
    ScratchContractArtifactV1,
    compile_scratch_contract_artifact_v1,
    validate_scratch_contract_artifact_v1,
)
from relativity_kernel_dsl.scratch_contract_frontend_v1 import (
    CANONICAL_SCRATCH_SOURCE_V1,
    parse_scratch_contract_v1,
)
from relativity_kernel_dsl.scratch_contract_ir_v1 import (
    ScratchModuleV1,
    lower_scratch_module_v1,
)


SOURCE_ID = "scratch/canonical-v1.rfrk"
EXPECTED_GLSL_PREFIX = """#version 450

layout(local_size_x = 64) in;

layout(std430, binding = 0) buffer Hist { uint hist[]; };
layout(std430, binding = 1) readonly buffer Morton { uint morton[]; };

layout(binding = 2) uniform UBO {
    int one;
    int n;
    int shift;
} ubo;

shared uint _relativity_scratch_t0[256];

void main() {
    if (gl_LocalInvocationIndex != 0u) return;
"""


def _module() -> ScratchModuleV1:
    return lower_scratch_module_v1(
        parse_scratch_contract_v1(CANONICAL_SCRATCH_SOURCE_V1, source_id=SOURCE_ID)
    )


@pytest.fixture(scope="module")
def artifact_pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[ScratchContractArtifactV1, ScratchContractArtifactV1]:
    root = tmp_path_factory.mktemp("scratch-artifact-v1")
    return (
        compile_scratch_contract_artifact_v1(_module(), root / "first"),
        compile_scratch_contract_artifact_v1(_module(), root / "second"),
    )


def test_compile_seam_is_real_exact_and_deterministic_twice(artifact_pair: tuple[ScratchContractArtifactV1, ScratchContractArtifactV1]) -> None:
    first, second = artifact_pair
    assert first == second
    assert type(first) is ScratchContractArtifactV1
    assert not hasattr(first, "__dict__") and not hasattr(first.metadata, "__dict__")
    with pytest.raises(FrozenInstanceError):
        first.glsl_source = "forged"

    assert first.glsl_source.startswith(EXPECTED_GLSL_PREFIX)
    assert first.glsl_source.count("_relativity_scratch_t0[") == 260
    clear_lines = tuple(
        line.strip() for line in first.glsl_source.splitlines()
        if re.fullmatch(r"_relativity_scratch_t0\[\d+\] = 0u;", line.strip())
    )
    assert clear_lines == tuple(f"_relativity_scratch_t0[{index}] = 0u;" for index in range(256))
    assert first.glsl_source.endswith(
        "    for (int i = 0; i < int(ubo.n); i++) {\n"
        "        uint key = ((morton[i] >> uint(ubo.shift)) & 255u);\n"
        "        _relativity_scratch_t0[key] = (_relativity_scratch_t0[key] + 1u);\n"
        "    }\n"
        "    for (int b = 0; b < 256; b++) {\n"
        "        hist[b] = _relativity_scratch_t0[b];\n"
        "    }\n"
        "}\n"
    )
    assert first.spirv.startswith(b"\x03\x02#\x07")
    assert "OpEntryPoint GLCompute" in first.spirv_disassembly
    assert "kernel void main0" in first.msl_source


def test_real_translation_has_exact_static_address_spaces_and_no_scratch_descriptor(
    artifact_pair: tuple[ScratchContractArtifactV1, ScratchContractArtifactV1]
) -> None:
    artifact = artifact_pair[0]
    dis = artifact.spirv_disassembly
    assert re.search(r"OpTypeInt 32 0", dis)
    extent_id = re.search(r"(%\w+) = OpConstant %\w+ 256\b", dis)
    assert extent_id is not None
    array_id = re.search(rf"(%\w+) = OpTypeArray %\w+ {re.escape(extent_id.group(1))}\b", dis)
    assert array_id is not None
    assert re.search(rf"OpTypePointer Workgroup {re.escape(array_id.group(1))}\b", dis)
    assert re.search(r"OpVariable %\w+ Workgroup\b", dis)
    assert (
        re.search(r"threadgroup uint \(&?_relativity_scratch_t0\)?\[256\]", artifact.msl_source)
        or "threadgroup spvUnsafeArray<uint, 256> _relativity_scratch_t0;" in artifact.msl_source
        or (
            "threadgroup uint* _relativity_scratch_t0" in artifact.msl_source
            and "[[threadgroup(0)]]" in artifact.msl_source
        )
    )

    forbidden_spirv = ("OpControlBarrier", "OpMemoryBarrier", "OpAtomic", "GroupNonUniform", "Subgroup")
    forbidden_text = ("barrier", "atomic", "simdgroup", "subgroup")
    assert all(token not in dis for token in forbidden_spirv)
    assert all(token not in artifact.glsl_source.lower() for token in forbidden_text)
    assert all(token not in artifact.msl_source.lower() for token in forbidden_text)

    # Two storage descriptors plus one existing-compatible UBO; scratch is Workgroup/threadgroup only.
    assert len(re.findall(r"OpDecorate %\w+ DescriptorSet 0\b", dis)) == 3
    assert len(re.findall(r"OpDecorate %\w+ Binding [01]\b", dis)) == 2
    assert len(re.findall(r"OpDecorate %\w+ Binding 2\b", dis)) == 1
    assert len(re.findall(r"OpVariable %\w+ StorageBuffer\b", dis)) == 2
    assert len(re.findall(r"OpVariable %\w+ Workgroup\b", dis)) == 1
    assert not re.search(r"OpName (%\w+) \"_relativity_scratch_t0\"[\s\S]*?OpDecorate \1 Binding", dis)
    assert artifact.msl_source.count("[[buffer(") == 3
    assert "_relativity_scratch_t0 [[buffer(" not in artifact.msl_source


def test_canonical_metadata_is_exact_frozen_and_hash_bound(
    artifact_pair: tuple[ScratchContractArtifactV1, ScratchContractArtifactV1]
) -> None:
    artifact = artifact_pair[0]
    metadata = artifact.metadata
    assert type(metadata) is ScratchContractArtifactMetadataV1
    assert metadata.schema == "relativity.scratch-contract-artifact-metadata/v1"
    assert (
        metadata.scratch_id, metadata.element_type, metadata.rank, metadata.extent,
        metadata.byte_length, metadata.element_alignment, metadata.address_space,
        metadata.storage_class, metadata.lifetime, metadata.initialization, metadata.access,
    ) == (
        "t0", "u32", 1, 256, 1024, 4, "workgroup", "static_shader",
        "one_workgroup_execution", "undefined_then_shader_explicit", "readwrite",
    )
    assert (
        metadata.host_binding, metadata.host_allocation_id, metadata.host_prefill,
        metadata.host_readback, metadata.dynamic_bytes,
    ) == (None, None, False, False, 0)
    assert (metadata.local_size, metadata.workgroups, metadata.active_invocation,
            metadata.execution_mode, metadata.external_binding_change) == (
        (64, 1, 1), (1, 1, 1), (0, 0, 0), "serial_invocation_zero", 0
    )
    assert metadata.external_bindings == (
        ExternalBindingMetadataV1("r0", "hist", 0, "readwrite"),
        ExternalBindingMetadataV1("r1", "morton", 1, "readonly"),
    )
    assert (
        metadata.native_execution_verified, metadata.cooperative_execution_verified,
        metadata.performance_verified, metadata.uses_barrier, metadata.uses_atomic,
        metadata.uses_subgroup,
    ) == (False, False, False, False, False, False)
    assert all(type(value) is str and value for value in (
        metadata.glslang_version, metadata.spirv_dis_version, metadata.spirv_cross_version
    ))
    for executable, recorded in (
        ("glslangValidator", metadata.glslang_sha256),
        ("spirv-dis", metadata.spirv_dis_sha256),
        ("spirv-cross", metadata.spirv_cross_sha256),
    ):
        located = shutil.which(executable)
        assert located is not None
        assert recorded == hashlib.sha256(Path(located).resolve().read_bytes()).hexdigest()
    assert metadata.glsl_sha256 == hashlib.sha256(artifact.glsl_source.encode()).hexdigest()
    assert metadata.spirv_sha256 == hashlib.sha256(artifact.spirv).hexdigest()
    assert metadata.spirv_disassembly_sha256 == hashlib.sha256(artifact.spirv_disassembly.encode()).hexdigest()
    assert metadata.msl_sha256 == hashlib.sha256(artifact.msl_source.encode()).hexdigest()
    document = json.loads(artifact.metadata_json)
    assert document["schema"] == metadata.schema
    assert document["scratch"]["host_binding"] is None
    assert document["claims"] == {
        "cooperative_execution_verified": False,
        "native_execution_verified": False,
        "performance_verified": False,
    }


@pytest.mark.parametrize("attack", ("artifact", "type", "hash", "schema", "metadata"))
def test_artifact_substitution_type_hash_schema_and_metadata_drift_fail_closed(
    artifact_pair: tuple[ScratchContractArtifactV1, ScratchContractArtifactV1], attack: str
) -> None:
    artifact = artifact_pair[0]
    if attack == "artifact":
        forged = object.__new__(ScratchContractArtifactV1)
        for field in artifact.__dataclass_fields__:
            object.__setattr__(forged, field, getattr(artifact, field))
        object.__setattr__(forged, "msl_source", artifact.msl_source + "\n// substituted")
    elif attack == "type":
        forged = object.__new__(ScratchContractArtifactV1)
        for field in artifact.__dataclass_fields__:
            object.__setattr__(forged, field, getattr(artifact, field))
        object.__setattr__(forged, "spirv", bytearray(artifact.spirv))
    else:
        metadata = object.__new__(ScratchContractArtifactMetadataV1)
        for field in artifact.metadata.__dataclass_fields__:
            object.__setattr__(metadata, field, getattr(artifact.metadata, field))
        if attack == "hash": object.__setattr__(metadata, "spirv_sha256", "0" * 64)
        if attack == "schema": object.__setattr__(metadata, "schema", "relativity.scratch-contract-artifact-metadata/v2")
        if attack == "metadata": object.__setattr__(metadata, "native_execution_verified", True)
        forged = object.__new__(ScratchContractArtifactV1)
        for field in artifact.__dataclass_fields__:
            object.__setattr__(forged, field, getattr(artifact, field))
        object.__setattr__(forged, "metadata", metadata)
    with pytest.raises(ScratchContractArtifactErrorV1, match="invalid Scratch-v1 artifact"):
        validate_scratch_contract_artifact_v1(forged)


def test_compile_validates_private_ir_before_any_emission(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    module = _module()
    forged = replace(module, scratch=(replace(module.scratch[0], extent=255),))
    called = False

    def forbidden(*_args: object, **_kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("toolchain must not run")

    monkeypatch.setattr("subprocess.run", forbidden)
    with pytest.raises(Exception, match="invalid Scratch-v1 candidate IR"):
        compile_scratch_contract_artifact_v1(forged, tmp_path)
    assert called is False
