"""Private exact headless artifact evidence for ADR-0020 Synchronization Slice 7.

The shared backend is intentionally not used or modified.  This module validates
both the exact private IR and its static proof before invoking real Vulkan tools.
SPIR-V is decoded into typed constants, pointer provenance, and ordered operations;
the translated MSL remains translation-only evidence, never a native claim.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from .synchronization_contract_ir_v1 import (
    SynchronizationModuleV1,
    validate_synchronization_module_v1,
)
from .synchronization_static_proof_v1 import prove_synchronization_static_v1

_SCHEMA = "relativity.synchronization-contract-artifact-metadata/v1"
_ERROR = "invalid Synchronization-v1 artifact"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_ID = "synchronization/radix-histogram-cooperative-v1.rfrk"


class SynchronizationContractArtifactErrorV1(ValueError):
    """The exact private Slice-7 artifact contract was not established."""


@dataclass(frozen=True, slots=True)
class ExternalBindingMetadataV1:
    resource_id: str
    name: str
    binding: int
    access: str


@dataclass(frozen=True, slots=True)
class SpirvInspectionV1:
    local_size: tuple[int, int, int]
    workgroup_variable_count: int
    scratch_element_type: str
    scratch_extent: int
    scratch_storage_class: str
    phase_order: tuple[str, ...]
    memory_barriers: tuple[tuple[str, str], ...]
    control_barriers: tuple[tuple[str, str, str], ...]
    atomic_adds: tuple[tuple[str, str, str, str, bool], ...]
    ordinary_store_count: int
    ordinary_load_count: int
    extra_atomic_count: int
    extra_barrier_count: int
    subgroup_operation_count: int
    device_scratch_count: int


@dataclass(frozen=True, slots=True)
class MslInspectionV1:
    threadgroup_u32_extent: int
    threadgroup_barriers: int
    relaxed_atomic_fetch_adds: int
    threadgroup_atomic_uint_pointer_casts: int
    ordinary_init: bool
    ordinary_publish: bool
    translation_cast_risk: str


@dataclass(frozen=True, slots=True)
class SynchronizationContractArtifactMetadataV1:
    schema: str
    scratch_id: str
    element_type: str
    extent: int
    address_space: str
    local_size: tuple[int, int, int]
    workgroups: tuple[int, int, int]
    external_bindings: tuple[ExternalBindingMetadataV1, ...]
    spirv_memory_scope: str
    spirv_atomic_scope: str
    pointer_storage_class: str
    atomic_memory_order: str
    translation_cast_risk: str
    glslang_version: str
    glslang_sha256: str
    spirv_val_version: str
    spirv_val_sha256: str
    spirv_dis_version: str
    spirv_dis_sha256: str
    spirv_cross_version: str
    spirv_cross_sha256: str
    glsl_sha256: str
    spirv_sha256: str
    spirv_disassembly_sha256: str
    msl_sha256: str
    translation_only: bool
    native_compilation_verified: bool
    native_execution_verified: bool
    runtime_verified: bool
    performance_verified: bool
    uses_subgroup: bool
    uses_device_scratch: bool


@dataclass(frozen=True, slots=True)
class SynchronizationContractArtifactV1:
    source_id: str
    glsl_source: str
    spirv: bytes
    spirv_disassembly: str
    msl_source: str
    spirv_inspection: SpirvInspectionV1
    msl_inspection: MslInspectionV1
    metadata: SynchronizationContractArtifactMetadataV1
    metadata_json: str

    def __post_init__(self) -> None:
        validate_synchronization_contract_artifact_v1(self)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _emit_glsl() -> str:
    return """#version 450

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


def _tool(name: str) -> Path:
    located = shutil.which(name)
    if located is None:
        raise SynchronizationContractArtifactErrorV1(
            f"required Synchronization-v1 tool is unavailable: {name}"
        )
    path = Path(located).resolve()
    if not path.is_file():
        raise SynchronizationContractArtifactErrorV1(
            f"required Synchronization-v1 tool is unavailable: {name}"
        )
    return path


def _run(
    command: list[str], context: str, *, accepted: tuple[int, ...] = (0,)
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        command, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode not in accepted:
        raise SynchronizationContractArtifactErrorV1(
            f"{context} failed with status {result.returncode}:\n{result.stdout}\n{result.stderr}"
        )
    return result


def _version(path: Path, option: str = "--version", *, accepted: tuple[int, ...] = (0,)) -> str:
    result = _run([str(path), option], f"{path.name} version", accepted=accepted)
    lines = tuple(
        line.strip() for line in (result.stdout + "\n" + result.stderr).splitlines()
        if line.strip()
    )
    if not lines:
        raise SynchronizationContractArtifactErrorV1(
            f"{path.name} returned no version identity"
        )
    return lines[0]


def _validate_spirv_binary_pair(
    spirv: bytes, disassembly: str, spirv_val: Path, spirv_dis: Path,
) -> None:
    """Revalidate bytes and prove the supplied text is their exact disassembly."""
    with tempfile.TemporaryDirectory(prefix="synchronization-artifact-v1-") as directory:
        root = Path(directory)
        binary_path = root / "candidate.spv"
        disassembly_path = root / "candidate.spvasm"
        binary_path.write_bytes(spirv)
        _run(
            [str(spirv_val), "--target-env", "vulkan1.1", str(binary_path)],
            "spirv-val Synchronization-v1 artifact validation",
        )
        _run(
            [str(spirv_dis), str(binary_path), "-o", str(disassembly_path)],
            "spirv-dis Synchronization-v1 artifact validation",
        )
        if disassembly_path.read_text(encoding="utf-8") != disassembly:
            raise SynchronizationContractArtifactErrorV1(_ERROR)


@dataclass(frozen=True, slots=True)
class _Instruction:
    index: int
    result: str | None
    opcode: str
    operands: tuple[str, ...]


def _instructions(disassembly: str) -> tuple[_Instruction, ...]:
    instructions: list[_Instruction] = []
    for line in disassembly.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(";"):
            continue
        tokens = stripped.split()
        if len(tokens) >= 3 and tokens[1] == "=":
            result, opcode, operands = tokens[0], tokens[2], tuple(tokens[3:])
        else:
            result, opcode, operands = None, tokens[0], tuple(tokens[1:])
        if not opcode.startswith("Op"):
            raise SynchronizationContractArtifactErrorV1(_ERROR)
        instructions.append(_Instruction(len(instructions), result, opcode, operands))
    return tuple(instructions)


def _decode_spirv(disassembly: str) -> SpirvInspectionV1:
    try:
        ins = _instructions(disassembly)
        by_result = {item.result: item for item in ins if item.result is not None}
        if len(by_result) != sum(item.result is not None for item in ins):
            raise SynchronizationContractArtifactErrorV1(_ERROR)

        constants: dict[str, int] = {}
        unsigned_u32: set[str] = set()
        pointers: dict[str, tuple[str, str]] = {}
        arrays: dict[str, tuple[str, str]] = {}
        variables: dict[str, tuple[str, str]] = {}
        access_chains: dict[str, tuple[str, str]] = {}
        for item in ins:
            if item.result is None:
                continue
            if item.opcode == "OpTypeInt" and item.operands == ("32", "0"):
                unsigned_u32.add(item.result)
            elif item.opcode == "OpConstant" and len(item.operands) == 2:
                constants[item.result] = int(item.operands[1], 0)
            elif item.opcode == "OpTypePointer" and len(item.operands) == 2:
                pointers[item.result] = (item.operands[0], item.operands[1])
            elif item.opcode == "OpTypeArray" and len(item.operands) == 2:
                arrays[item.result] = (item.operands[0], item.operands[1])
            elif item.opcode == "OpVariable" and len(item.operands) >= 2:
                variables[item.result] = (item.operands[0], item.operands[1])
            elif item.opcode in {"OpAccessChain", "OpInBoundsAccessChain", "OpPtrAccessChain"} and len(item.operands) >= 2:
                access_chains[item.result] = (item.operands[0], item.operands[1])

        local_modes = tuple(
            item for item in ins
            if item.opcode == "OpExecutionMode" and len(item.operands) == 5
            and item.operands[1] == "LocalSize"
        )
        if len(local_modes) != 1:
            raise SynchronizationContractArtifactErrorV1(_ERROR)
        local_size = tuple(int(value) for value in local_modes[0].operands[2:])
        if local_size != (64, 1, 1):
            raise SynchronizationContractArtifactErrorV1(_ERROR)

        array_types = tuple(
            array_id for array_id, (element, length) in arrays.items()
            if element in unsigned_u32 and constants.get(length) == 256
        )
        workgroup_vars = tuple(
            variable_id for variable_id, (pointer_id, storage) in variables.items()
            if storage == "Workgroup"
            and pointer_id in pointers
            and pointers[pointer_id] == ("Workgroup", array_types[0])
        ) if len(array_types) == 1 else ()
        all_workgroup_vars = tuple(
            variable_id for variable_id, (_pointer_id, storage) in variables.items()
            if storage == "Workgroup"
        )
        if len(array_types) != 1 or len(workgroup_vars) != 1 or all_workgroup_vars != workgroup_vars:
            raise SynchronizationContractArtifactErrorV1(_ERROR)
        scratch = workgroup_vars[0]

        def provenance(pointer_id: str) -> tuple[str, str] | None:
            if pointer_id in variables:
                pointer_type, storage = variables[pointer_id]
                target = pointers.get(pointer_type)
                return (pointer_id, storage) if target is not None else None
            if pointer_id in access_chains:
                result_type, base = access_chains[pointer_id]
                storage_target = pointers.get(result_type)
                base_provenance = provenance(base)
                if storage_target is None or base_provenance is None:
                    return None
                if storage_target[0] != base_provenance[1]:
                    return None
                return base_provenance
            return None

        scratch_stores = tuple(
            item for item in ins if item.opcode == "OpStore" and item.operands
            and provenance(item.operands[0]) == (scratch, "Workgroup")
        )
        scratch_loads = tuple(
            item for item in ins if item.opcode == "OpLoad" and len(item.operands) >= 2
            and provenance(item.operands[1]) == (scratch, "Workgroup")
        )
        memory = tuple(item for item in ins if item.opcode == "OpMemoryBarrier")
        control = tuple(item for item in ins if item.opcode == "OpControlBarrier")
        atomics = tuple(item for item in ins if item.opcode.startswith("OpAtomic"))
        atomic_adds = tuple(item for item in atomics if item.opcode == "OpAtomicIAdd")
        if not (len(memory) == len(control) == 2 and len(atomics) == len(atomic_adds) == 1):
            raise SynchronizationContractArtifactErrorV1(_ERROR)

        def constant(identifier: str) -> int:
            if identifier not in constants:
                raise SynchronizationContractArtifactErrorV1(_ERROR)
            return constants[identifier]

        decoded_memory = tuple(
            ("Device", "AcquireRelease|WorkgroupMemory")
            for item in memory
            if len(item.operands) == 2
            and constant(item.operands[0]) == 1
            and constant(item.operands[1]) == 0x108
        )
        decoded_control = tuple(
            ("Workgroup", "Workgroup", "AcquireRelease|WorkgroupMemory")
            for item in control
            if len(item.operands) == 3
            and constant(item.operands[0]) == 2
            and constant(item.operands[1]) == 2
            and constant(item.operands[2]) == 0x108
        )
        if len(decoded_memory) != 2 or len(decoded_control) != 2:
            raise SynchronizationContractArtifactErrorV1(_ERROR)

        atomic = atomic_adds[0]
        if len(atomic.operands) != 5 or atomic.result is None:
            raise SynchronizationContractArtifactErrorV1(_ERROR)
        result_type, target, scope, semantics, _delta = atomic.operands
        target_instruction = by_result.get(target)
        if (
            result_type not in unsigned_u32
            or target_instruction is None
            or target_instruction.opcode not in {"OpAccessChain", "OpInBoundsAccessChain"}
            or not target_instruction.operands
            or pointers.get(target_instruction.operands[0]) not in {
                ("Workgroup", type_id) for type_id in unsigned_u32
            }
            or provenance(target) != (scratch, "Workgroup")
            or constant(scope) != 1
            or constant(semantics) != 0
            or constant(atomic.operands[4]) != 1
        ):
            raise SynchronizationContractArtifactErrorV1(_ERROR)
        uses = sum(
            atomic.result in item.operands for item in ins if item is not atomic
        )
        if uses != 0:
            raise SynchronizationContractArtifactErrorV1(_ERROR)

        m0, m1 = memory
        c0, c1 = control
        if not (
            scratch_stores and scratch_loads
            and all(item.index < m0.index for item in scratch_stores)
            and m0.index < c0.index < atomic.index < m1.index < c1.index
            and all(item.index > c1.index for item in scratch_loads)
        ):
            raise SynchronizationContractArtifactErrorV1(_ERROR)
        ordered_sync = tuple(
            item.opcode for item in ins
            if item.opcode in {"OpMemoryBarrier", "OpControlBarrier", "OpAtomicIAdd"}
        )
        if ordered_sync != (
            "OpMemoryBarrier", "OpControlBarrier", "OpAtomicIAdd",
            "OpMemoryBarrier", "OpControlBarrier",
        ):
            raise SynchronizationContractArtifactErrorV1(_ERROR)

        subgroup_count = sum(
            "GroupNonUniform" in item.opcode or "Subgroup" in item.opcode
            or any("Subgroup" in operand for operand in item.operands)
            for item in ins
        )
        storage_buffer_variables = sum(
            storage == "StorageBuffer" for _pointer, storage in variables.values()
        )
        device_scratch_count = max(0, storage_buffer_variables - 2)
        extra_atomic_count = len(atomics) - 1
        extra_barrier_count = len(memory) + len(control) - 4
        if subgroup_count or device_scratch_count or extra_atomic_count or extra_barrier_count:
            raise SynchronizationContractArtifactErrorV1(_ERROR)

        return SpirvInspectionV1(
            local_size, 1, "u32", 256, "Workgroup",
            ("ordinary_stores", "memory_barrier_0", "control_barrier_0",
             "atomic_add", "memory_barrier_1", "control_barrier_1", "ordinary_loads"),
            decoded_memory, decoded_control,
            (("Device", "Relaxed", "Workgroup", "u32", False),),
            len(scratch_stores), len(scratch_loads), extra_atomic_count,
            extra_barrier_count, subgroup_count, device_scratch_count,
        )
    except SynchronizationContractArtifactErrorV1:
        raise
    except Exception as exc:
        raise SynchronizationContractArtifactErrorV1(_ERROR) from exc


def _inspect_msl(msl: str) -> MslInspectionV1:
    try:
        arrays = re.findall(r"threadgroup\s+spvUnsafeArray<uint,\s*(\d+)>\s+bins\s*;", msl)
        direct_arrays = re.findall(r"threadgroup\s+uint\s+bins\s*\[(\d+)\]\s*;", msl)
        extents = arrays + direct_arrays
        barriers = msl.count("threadgroup_barrier(mem_flags::mem_threadgroup)")
        fetches = len(re.findall(r"\batomic_fetch_add_explicit\s*\(", msl))
        casts = len(re.findall(r"\(threadgroup\s+atomic_uint\s*\*\)\s*&bins\s*\[", msl))
        ordinary_init = re.search(r"bins\s*\[\s*bin\s*\]\s*=\s*0u\s*;", msl) is not None
        ordinary_publish = re.search(r"\.hist\s*\[\s*bin_1\s*\]\s*=\s*bins\s*\[\s*bin_1\s*\]\s*;", msl) is not None
        forbidden_atomic = re.search(r"\batomic_(?:load|store)(?:_explicit)?\s*\(", msl)
        subgroup = re.search(r"\b(?:simdgroup|quadgroup|subgroup)_\w+\s*\(", msl)
        if not (
            extents == ["256"] and barriers == 2 and fetches == 1 and casts == 1
            and msl.count("memory_order_relaxed") == 1
            and ordinary_init and ordinary_publish
            and forbidden_atomic is None and subgroup is None
        ):
            raise SynchronizationContractArtifactErrorV1(_ERROR)
        return MslInspectionV1(
            256, barriers, fetches, casts, ordinary_init, ordinary_publish,
            "ordinary_uint_to_atomic_uint_pointer_cast_unresolved",
        )
    except SynchronizationContractArtifactErrorV1:
        raise
    except Exception as exc:
        raise SynchronizationContractArtifactErrorV1(_ERROR) from exc


def _metadata_document(metadata: SynchronizationContractArtifactMetadataV1) -> dict[str, object]:
    return {
        "schema": metadata.schema,
        "scratch": {
            "id": metadata.scratch_id,
            "element_type": metadata.element_type,
            "extent": metadata.extent,
            "address_space": metadata.address_space,
        },
        "execution": {
            "local_size": list(metadata.local_size),
            "workgroups": list(metadata.workgroups),
        },
        "external_bindings": [
            {"resource_id": item.resource_id, "name": item.name,
             "binding": item.binding, "access": item.access}
            for item in metadata.external_bindings
        ],
        "spirv_contract": {
            "memory_scope": metadata.spirv_memory_scope,
            "atomic_scope": metadata.spirv_atomic_scope,
            "pointer_storage_class": metadata.pointer_storage_class,
            "atomic_memory_order": metadata.atomic_memory_order,
        },
        "translation_risk": metadata.translation_cast_risk,
        "tools": {
            "glslangValidator": {"version": metadata.glslang_version, "sha256": metadata.glslang_sha256},
            "spirv-val": {"version": metadata.spirv_val_version, "sha256": metadata.spirv_val_sha256},
            "spirv-dis": {"version": metadata.spirv_dis_version, "sha256": metadata.spirv_dis_sha256},
            "spirv-cross": {"version": metadata.spirv_cross_version, "sha256": metadata.spirv_cross_sha256},
        },
        "artifacts": {
            "glsl_sha256": metadata.glsl_sha256,
            "spirv_sha256": metadata.spirv_sha256,
            "spirv_disassembly_sha256": metadata.spirv_disassembly_sha256,
            "msl_sha256": metadata.msl_sha256,
        },
        "forbidden_features": {
            "uses_subgroup": metadata.uses_subgroup,
            "uses_device_scratch": metadata.uses_device_scratch,
        },
        "claims": {
            "translation_only": metadata.translation_only,
            "native_compilation_verified": metadata.native_compilation_verified,
            "native_execution_verified": metadata.native_execution_verified,
            "runtime_verified": metadata.runtime_verified,
            "performance_verified": metadata.performance_verified,
        },
    }


def _metadata_json(metadata: SynchronizationContractArtifactMetadataV1) -> str:
    return json.dumps(
        _metadata_document(metadata), sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    ) + "\n"


def _validate_metadata(metadata: object) -> None:
    if type(metadata) is not SynchronizationContractArtifactMetadataV1:
        raise SynchronizationContractArtifactErrorV1(_ERROR)
    expected: dict[str, object] = {
        "schema": _SCHEMA,
        "scratch_id": "t0", "element_type": "u32", "extent": 256,
        "address_space": "workgroup", "local_size": (64, 1, 1),
        "workgroups": (1, 1, 1),
        "external_bindings": (
            ExternalBindingMetadataV1("r0", "hist", 0, "readwrite"),
            ExternalBindingMetadataV1("r1", "morton", 1, "readonly"),
            ExternalBindingMetadataV1("p0", "parameters", 2, "readonly"),
        ),
        "spirv_memory_scope": "Device", "spirv_atomic_scope": "Device",
        "pointer_storage_class": "Workgroup", "atomic_memory_order": "Relaxed",
        "translation_cast_risk": "ordinary_uint_to_atomic_uint_pointer_cast_unresolved",
        "translation_only": True, "native_compilation_verified": False,
        "native_execution_verified": False, "runtime_verified": False,
        "performance_verified": False, "uses_subgroup": False,
        "uses_device_scratch": False,
    }
    for name, wanted in expected.items():
        value = getattr(metadata, name)
        if type(value) is not type(wanted) or value != wanted:
            raise SynchronizationContractArtifactErrorV1(_ERROR)
    for item in metadata.external_bindings:
        if type(item) is not ExternalBindingMetadataV1:
            raise SynchronizationContractArtifactErrorV1(_ERROR)
        if any(type(getattr(item, name)) is not kind for name, kind in (
            ("resource_id", str), ("name", str), ("binding", int), ("access", str)
        )):
            raise SynchronizationContractArtifactErrorV1(_ERROR)
    for name in (
        "glslang_version", "spirv_val_version", "spirv_dis_version", "spirv_cross_version"
    ):
        value = getattr(metadata, name)
        if type(value) is not str or not value or "\x00" in value:
            raise SynchronizationContractArtifactErrorV1(_ERROR)
    for name in (
        "glslang_sha256", "spirv_val_sha256", "spirv_dis_sha256", "spirv_cross_sha256",
        "glsl_sha256", "spirv_sha256", "spirv_disassembly_sha256", "msl_sha256",
    ):
        value = getattr(metadata, name)
        if type(value) is not str or _HEX64.fullmatch(value) is None:
            raise SynchronizationContractArtifactErrorV1(_ERROR)


def validate_synchronization_contract_artifact_v1(artifact: object) -> None:
    """Fail closed on types, metadata, hashes, scopes, provenance, order, or trust drift."""
    try:
        if type(artifact) is not SynchronizationContractArtifactV1:
            raise SynchronizationContractArtifactErrorV1(_ERROR)
        exact_types = {
            "source_id": str, "glsl_source": str, "spirv": bytes,
            "spirv_disassembly": str, "msl_source": str,
            "spirv_inspection": SpirvInspectionV1, "msl_inspection": MslInspectionV1,
            "metadata": SynchronizationContractArtifactMetadataV1, "metadata_json": str,
        }
        if any(type(getattr(artifact, item.name)) is not exact_types[item.name] for item in fields(artifact)):
            raise SynchronizationContractArtifactErrorV1(_ERROR)
        if artifact.source_id != _SOURCE_ID or artifact.glsl_source != _emit_glsl():
            raise SynchronizationContractArtifactErrorV1(_ERROR)
        _validate_metadata(artifact.metadata)
        hashes = {
            "glsl_sha256": _sha(artifact.glsl_source.encode("utf-8")),
            "spirv_sha256": _sha(artifact.spirv),
            "spirv_disassembly_sha256": _sha(artifact.spirv_disassembly.encode("utf-8")),
            "msl_sha256": _sha(artifact.msl_source.encode("utf-8")),
        }
        if any(getattr(artifact.metadata, name) != value for name, value in hashes.items()):
            raise SynchronizationContractArtifactErrorV1(_ERROR)
        tool_records = (
            ("glslangValidator", artifact.metadata.glslang_sha256,
             artifact.metadata.glslang_version, (0,)),
            ("spirv-val", artifact.metadata.spirv_val_sha256,
             artifact.metadata.spirv_val_version, (0,)),
            ("spirv-dis", artifact.metadata.spirv_dis_sha256,
             artifact.metadata.spirv_dis_version, (0,)),
            ("spirv-cross", artifact.metadata.spirv_cross_sha256,
             artifact.metadata.spirv_cross_version, (0, 1)),
        )
        resolved_tools: dict[str, Path] = {}
        for executable, recorded_hash, recorded_version, accepted in tool_records:
            tool_path = _tool(executable)
            resolved_tools[executable] = tool_path
            if (
                _sha(tool_path.read_bytes()) != recorded_hash
                or _version(tool_path, accepted=accepted) != recorded_version
            ):
                raise SynchronizationContractArtifactErrorV1(_ERROR)
        _validate_spirv_binary_pair(
            artifact.spirv, artifact.spirv_disassembly,
            resolved_tools["spirv-val"], resolved_tools["spirv-dis"],
        )
        decoded_spirv = _decode_spirv(artifact.spirv_disassembly)
        decoded_msl = _inspect_msl(artifact.msl_source)
        if artifact.spirv_inspection != decoded_spirv or artifact.msl_inspection != decoded_msl:
            raise SynchronizationContractArtifactErrorV1(_ERROR)
        if artifact.metadata_json != _metadata_json(artifact.metadata):
            raise SynchronizationContractArtifactErrorV1(_ERROR)
    except SynchronizationContractArtifactErrorV1 as exc:
        if str(exc) == _ERROR:
            raise
        raise SynchronizationContractArtifactErrorV1(_ERROR) from exc
    except Exception as exc:
        raise SynchronizationContractArtifactErrorV1(_ERROR) from exc


def compile_synchronization_contract_artifact_v1(
    module: SynchronizationModuleV1, workdir: str | Path,
) -> SynchronizationContractArtifactV1:
    """Validate exact IR/static proof first, then run the real headless toolchain."""
    validate_synchronization_module_v1(module)
    proof = prove_synchronization_static_v1(module)
    if module.source_id != _SOURCE_ID or proof.source_id != _SOURCE_ID:
        raise SynchronizationContractArtifactErrorV1(
            "invalid Synchronization-v1 artifact source identity"
        )

    glslang = _tool("glslangValidator")
    spirv_val = _tool("spirv-val")
    spirv_dis = _tool("spirv-dis")
    spirv_cross = _tool("spirv-cross")
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    glsl_path = root / "synchronization_contract_v1.comp"
    spirv_path = root / "synchronization_contract_v1.spv"
    disassembly_path = root / "synchronization_contract_v1.spvasm"
    msl_path = root / "synchronization_contract_v1.msl"
    glsl = _emit_glsl()
    glsl_path.write_text(glsl, encoding="utf-8", newline="\n")

    _run([
        str(glslang), "-V", "--target-env", "vulkan1.1", str(glsl_path),
        "-o", str(spirv_path),
    ], "glslangValidator Synchronization-v1")
    _run([
        str(spirv_val), "--target-env", "vulkan1.1", str(spirv_path),
    ], "spirv-val Synchronization-v1")
    _run([
        str(spirv_dis), str(spirv_path), "-o", str(disassembly_path),
    ], "spirv-dis Synchronization-v1")
    _run([
        str(spirv_cross), "--msl", str(spirv_path), "--output", str(msl_path),
    ], "spirv-cross Synchronization-v1")

    spirv = spirv_path.read_bytes()
    disassembly = disassembly_path.read_text(encoding="utf-8")
    msl = msl_path.read_text(encoding="utf-8")
    spirv_inspection = _decode_spirv(disassembly)
    msl_inspection = _inspect_msl(msl)
    metadata = SynchronizationContractArtifactMetadataV1(
        schema=_SCHEMA, scratch_id="t0", element_type="u32", extent=256,
        address_space="workgroup", local_size=(64, 1, 1), workgroups=(1, 1, 1),
        external_bindings=(
            ExternalBindingMetadataV1("r0", "hist", 0, "readwrite"),
            ExternalBindingMetadataV1("r1", "morton", 1, "readonly"),
            ExternalBindingMetadataV1("p0", "parameters", 2, "readonly"),
        ),
        spirv_memory_scope="Device", spirv_atomic_scope="Device",
        pointer_storage_class="Workgroup", atomic_memory_order="Relaxed",
        translation_cast_risk="ordinary_uint_to_atomic_uint_pointer_cast_unresolved",
        glslang_version=_version(glslang), glslang_sha256=_sha(glslang.read_bytes()),
        spirv_val_version=_version(spirv_val), spirv_val_sha256=_sha(spirv_val.read_bytes()),
        spirv_dis_version=_version(spirv_dis), spirv_dis_sha256=_sha(spirv_dis.read_bytes()),
        spirv_cross_version=_version(spirv_cross, accepted=(0, 1)),
        spirv_cross_sha256=_sha(spirv_cross.read_bytes()),
        glsl_sha256=_sha(glsl.encode("utf-8")), spirv_sha256=_sha(spirv),
        spirv_disassembly_sha256=_sha(disassembly.encode("utf-8")),
        msl_sha256=_sha(msl.encode("utf-8")), translation_only=True,
        native_compilation_verified=False, native_execution_verified=False,
        runtime_verified=False, performance_verified=False,
        uses_subgroup=False, uses_device_scratch=False,
    )
    return SynchronizationContractArtifactV1(
        source_id=module.source_id, glsl_source=glsl, spirv=spirv,
        spirv_disassembly=disassembly, msl_source=msl,
        spirv_inspection=spirv_inspection, msl_inspection=msl_inspection,
        metadata=metadata, metadata_json=_metadata_json(metadata),
    )
