"""Synchronization Contract Slice 7: exact GLSL/SPIR-V/translated-MSL evidence."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from relativity_kernel_dsl.synchronization_contract_artifact_v1 import (
    ExternalBindingMetadataV1,
    SynchronizationContractArtifactErrorV1,
    SynchronizationContractArtifactMetadataV1,
    SynchronizationContractArtifactV1,
    compile_synchronization_contract_artifact_v1,
    validate_synchronization_contract_artifact_v1,
)
from relativity_kernel_dsl.synchronization_contract_frontend_v1 import (
    CANONICAL_SYNCHRONIZATION_SOURCE_V1,
    parse_synchronization_contract_v1,
)
from relativity_kernel_dsl.synchronization_contract_ir_v1 import (
    SynchronizationModuleV1,
    lower_synchronization_module_v1,
)

SOURCE_ID = "synchronization/radix-histogram-cooperative-v1.rfrk"
ERROR = "invalid Synchronization-v1 artifact"
EXPECTED_GLSL = """#version 450

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) buffer Hist { uint hist[]; };
layout(std430, binding = 1) readonly buffer Morton { uint morton[]; };
layout(std140, binding = 2) uniform Parameters { uint n; uint shift; } parameters;

shared uint bins[256];

void main() {
    uint lane = gl_LocalInvocationIndex;
    for (uint stripe = 0u; stripe < 4u; ++stripe) {
        uint bin = lane + stripe * 64u;
        bins[bin] = 0u;
    }
    memoryBarrierShared();
    barrier();
    for (uint stripe = 0u; stripe < 4u; ++stripe) {
        uint item = lane + stripe * 64u;
        if (item < parameters.n) {
            uint key = (morton[item] >> parameters.shift) & 255u;
            atomicAdd(bins[key], 1u);
        }
    }
    memoryBarrierShared();
    barrier();
    for (uint stripe = 0u; stripe < 4u; ++stripe) {
        uint bin = lane + stripe * 64u;
        hist[bin] = bins[bin];
    }
}
"""


def _module() -> SynchronizationModuleV1:
    return lower_synchronization_module_v1(parse_synchronization_contract_v1(
        CANONICAL_SYNCHRONIZATION_SOURCE_V1, source_id=SOURCE_ID
    ))


@pytest.fixture(scope="module")
def artifact_pair(tmp_path_factory: pytest.TempPathFactory) -> tuple[SynchronizationContractArtifactV1, SynchronizationContractArtifactV1]:
    root = tmp_path_factory.mktemp("synchronization-artifact-v1")
    return (
        compile_synchronization_contract_artifact_v1(_module(), root / "first"),
        compile_synchronization_contract_artifact_v1(_module(), root / "second"),
    )


def _forge(artifact: SynchronizationContractArtifactV1, **changes: object) -> SynchronizationContractArtifactV1:
    forged = object.__new__(SynchronizationContractArtifactV1)
    for name in artifact.__dataclass_fields__:
        object.__setattr__(forged, name, changes.get(name, getattr(artifact, name)))
    return forged


def _rehash_disassembly(artifact: SynchronizationContractArtifactV1, disassembly: str) -> SynchronizationContractArtifactV1:
    metadata = replace(
        artifact.metadata,
        spirv_disassembly_sha256=hashlib.sha256(disassembly.encode("utf-8")).hexdigest(),
    )
    return _forge(
        artifact,
        spirv_disassembly=disassembly,
        metadata=metadata,
        metadata_json=artifact.metadata_json.replace(
            artifact.metadata.spirv_disassembly_sha256,
            metadata.spirv_disassembly_sha256,
        ),
    )


def test_real_toolchain_is_exact_and_deterministic_twice(artifact_pair):
    first, second = artifact_pair
    assert first == second
    assert type(first) is SynchronizationContractArtifactV1
    assert not hasattr(first, "__dict__") and not hasattr(first.metadata, "__dict__")
    with pytest.raises(FrozenInstanceError):
        first.glsl_source = "forged"
    assert first.glsl_source == EXPECTED_GLSL
    assert first.spirv.startswith(b"\x03\x02#\x07")
    assert "OpEntryPoint GLCompute" in first.spirv_disassembly
    assert "kernel void main0" in first.msl_source


def test_decoded_spirv_proves_exact_scopes_provenance_and_phase_order(artifact_pair):
    proof = artifact_pair[0].spirv_inspection
    assert proof.local_size == (64, 1, 1)
    assert (proof.workgroup_variable_count, proof.scratch_element_type,
            proof.scratch_extent, proof.scratch_storage_class) == (1, "u32", 256, "Workgroup")
    assert proof.phase_order == (
        "ordinary_stores", "memory_barrier_0", "control_barrier_0",
        "atomic_add", "memory_barrier_1", "control_barrier_1", "ordinary_loads",
    )
    assert proof.memory_barriers == (
        ("Device", "AcquireRelease|WorkgroupMemory"),
        ("Device", "AcquireRelease|WorkgroupMemory"),
    )
    assert proof.control_barriers == (
        ("Workgroup", "Workgroup", "AcquireRelease|WorkgroupMemory"),
        ("Workgroup", "Workgroup", "AcquireRelease|WorkgroupMemory"),
    )
    assert proof.atomic_adds == (("Device", "Relaxed", "Workgroup", "u32", False),)
    assert proof.ordinary_store_count >= 1 and proof.ordinary_load_count >= 1
    assert proof.extra_atomic_count == 0 and proof.extra_barrier_count == 0
    assert proof.subgroup_operation_count == 0 and proof.device_scratch_count == 0


def test_translated_msl_is_structurally_exact_and_claims_are_honest(artifact_pair):
    artifact = artifact_pair[0]
    proof = artifact.msl_inspection
    assert proof.threadgroup_u32_extent == 256
    assert proof.threadgroup_barriers == 2
    assert proof.relaxed_atomic_fetch_adds == 1
    assert proof.threadgroup_atomic_uint_pointer_casts == 1
    assert proof.ordinary_init and proof.ordinary_publish
    assert proof.translation_cast_risk == "ordinary_uint_to_atomic_uint_pointer_cast_unresolved"
    assert artifact.msl_source.count("threadgroup_barrier(mem_flags::mem_threadgroup)") == 2
    assert "memory_order_relaxed" in artifact.msl_source
    assert "threadgroup atomic_uint*" in artifact.msl_source


def test_metadata_tools_hashes_and_nonclaims_are_exact(artifact_pair):
    artifact = artifact_pair[0]
    metadata = artifact.metadata
    assert type(metadata) is SynchronizationContractArtifactMetadataV1
    assert metadata.schema == "relativity.synchronization-contract-artifact-metadata/v1"
    assert (metadata.scratch_id, metadata.element_type, metadata.extent,
            metadata.address_space, metadata.local_size, metadata.workgroups) == (
        "t0", "u32", 256, "workgroup", (64, 1, 1), (1, 1, 1)
    )
    assert metadata.external_bindings == (
        ExternalBindingMetadataV1("r0", "hist", 0, "readwrite"),
        ExternalBindingMetadataV1("r1", "morton", 1, "readonly"),
        ExternalBindingMetadataV1("p0", "parameters", 2, "readonly"),
    )
    assert (metadata.spirv_memory_scope, metadata.spirv_atomic_scope,
            metadata.pointer_storage_class, metadata.atomic_memory_order) == (
        "Device", "Device", "Workgroup", "Relaxed"
    )
    assert (metadata.translation_only, metadata.native_compilation_verified,
            metadata.native_execution_verified, metadata.runtime_verified,
            metadata.performance_verified, metadata.uses_subgroup,
            metadata.uses_device_scratch) == (True, False, False, False, False, False, False)
    for executable, recorded in (
        ("glslangValidator", metadata.glslang_sha256),
        ("spirv-val", metadata.spirv_val_sha256),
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
    assert document["claims"] == {
        "native_compilation_verified": False,
        "native_execution_verified": False,
        "performance_verified": False,
        "runtime_verified": False,
        "translation_only": True,
    }


@pytest.mark.parametrize("attack", (
    "missing_memory", "reordered", "memory_workgroup_scope", "atomic_workgroup_scope",
    "pointer_drift", "atomic_store", "atomic_load", "fence_only", "extra_atomic",
    "subgroup", "device_scratch",
))
def test_semantic_spirv_attacks_fail_closed_even_when_disassembly_hash_is_resealed(artifact_pair, attack):
    artifact = artifact_pair[0]
    dis = artifact.spirv_disassembly
    memory = next(line for line in dis.splitlines() if "OpMemoryBarrier" in line)
    control = next(line for line in dis.splitlines() if "OpControlBarrier" in line)
    atomic = next(line for line in dis.splitlines() if "OpAtomicIAdd" in line)
    if attack == "missing_memory": mutated = dis.replace(memory + "\n", "", 1)
    elif attack == "reordered": mutated = dis.replace(memory + "\n" + control + "\n", control + "\n" + memory + "\n", 1)
    elif attack == "memory_workgroup_scope": mutated = dis.replace(memory, memory.replace("%uint_1", "%uint_2", 1), 1)
    elif attack == "atomic_workgroup_scope": mutated = dis.replace(atomic, atomic.replace("%uint_1", "%uint_2", 1), 1)
    elif attack == "pointer_drift":
        pointer_id = atomic.split()[4]
        pointer_def = next(line for line in dis.splitlines() if line.strip().startswith(pointer_id + " = OpAccessChain"))
        mutated = dis.replace(pointer_def, pointer_def.replace("%_ptr_Workgroup_uint", "%_ptr_StorageBuffer_uint"), 1)
    elif attack == "atomic_store": mutated = dis.replace("OpAtomicIAdd", "OpAtomicStore", 1)
    elif attack == "atomic_load": mutated = dis.replace("OpAtomicIAdd", "OpAtomicLoad", 1)
    elif attack == "fence_only": mutated = dis.replace(control + "\n", "", 1)
    elif attack == "extra_atomic": mutated = dis.replace(atomic + "\n", atomic + "\n" + atomic + "\n", 1)
    elif attack == "subgroup": mutated = dis + "%bad = OpGroupNonUniformIAdd %uint %uint_3 Reduce %uint_1\n"
    else: mutated = dis + "%bad = OpVariable %_ptr_StorageBuffer_uint StorageBuffer\n"
    assert mutated != dis
    with pytest.raises(SynchronizationContractArtifactErrorV1, match=ERROR):
        validate_synchronization_contract_artifact_v1(_rehash_disassembly(artifact, mutated))


@pytest.mark.parametrize("attack", (
    "artifact", "field_type", "hash", "schema", "tool", "tool_version",
    "binary_resealed", "claim", "metadata_json",
))
def test_artifact_metadata_tool_hash_type_and_trust_attacks_fail_closed(artifact_pair, attack):
    artifact = artifact_pair[0]
    if attack == "artifact": forged = _forge(artifact, msl_source=artifact.msl_source + "\n// forged")
    elif attack == "field_type": forged = _forge(artifact, spirv=bytearray(artifact.spirv))
    elif attack == "metadata_json": forged = _forge(artifact, metadata_json=artifact.metadata_json + " ")
    elif attack == "binary_resealed":
        spirv = artifact.spirv[:-4] + bytes((artifact.spirv[-4] ^ 1,)) + artifact.spirv[-3:]
        metadata = replace(artifact.metadata, spirv_sha256=hashlib.sha256(spirv).hexdigest())
        forged = _forge(
            artifact, spirv=spirv, metadata=metadata,
            metadata_json=artifact.metadata_json.replace(
                artifact.metadata.spirv_sha256, metadata.spirv_sha256,
            ),
        )
    else:
        changes = {
            "hash": {"spirv_sha256": "0" * 64},
            "schema": {"schema": "relativity.synchronization-contract-artifact-metadata/v2"},
            "tool": {"spirv_val_sha256": "f" * 64},
            "tool_version": {"spirv_val_version": artifact.metadata.spirv_val_version + " forged"},
            "claim": {"native_execution_verified": True},
        }[attack]
        metadata = replace(artifact.metadata, **changes)
        metadata_json = artifact.metadata_json
        if attack == "tool_version":
            metadata_json = metadata_json.replace(
                artifact.metadata.spirv_val_version, metadata.spirv_val_version,
            )
        forged = _forge(artifact, metadata=metadata, metadata_json=metadata_json)
    with pytest.raises(SynchronizationContractArtifactErrorV1, match=ERROR):
        validate_synchronization_contract_artifact_v1(forged)


def test_compile_validates_exact_ir_and_static_proof_before_any_tool(monkeypatch, tmp_path):
    module = _module()
    forged = replace(module, scratch=(replace(module.scratch[0], extent=255),))
    called = False

    def forbidden(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("toolchain must not run")

    monkeypatch.setattr("subprocess.run", forbidden)
    with pytest.raises(Exception, match="invalid Synchronization-v1 candidate IR"):
        compile_synchronization_contract_artifact_v1(forged, tmp_path)
    assert called is False
