"""Private headless artifact compiler for ADR-0018 Scratch Contract Slice 4.

This add-only module consumes only the separately validated private candidate IR.
It does not modify or route through the shared backend, runtime, or native path.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from .scratch_contract_ir_v1 import ScratchModuleV1, validate_scratch_module_v1


_SCHEMA = "relativity.scratch-contract-artifact-metadata/v1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_SPIRV = ("OpControlBarrier", "OpMemoryBarrier", "OpAtomic", "GroupNonUniform", "Subgroup")
_FORBIDDEN_TEXT = ("barrier", "atomic", "simdgroup", "subgroup")


class ScratchContractArtifactErrorV1(ValueError):
    """The private artifact or toolchain failed the exact Slice 4 contract."""


@dataclass(frozen=True, slots=True)
class ExternalBindingMetadataV1:
    resource_id: str
    name: str
    binding: int
    access: str

    def __post_init__(self) -> None:
        expected = {
            ("r0", "hist", 0, "readwrite"),
            ("r1", "morton", 1, "readonly"),
        }
        if type(self) is not ExternalBindingMetadataV1:
            raise ScratchContractArtifactErrorV1("invalid Scratch-v1 artifact metadata")
        if (self.resource_id, self.name, self.binding, self.access) not in expected:
            raise ScratchContractArtifactErrorV1("invalid Scratch-v1 artifact metadata")
        if any(type(value) is not str for value in (self.resource_id, self.name, self.access)):
            raise ScratchContractArtifactErrorV1("invalid Scratch-v1 artifact metadata")
        if type(self.binding) is not int:
            raise ScratchContractArtifactErrorV1("invalid Scratch-v1 artifact metadata")


@dataclass(frozen=True, slots=True)
class ScratchContractArtifactMetadataV1:
    schema: str
    scratch_id: str
    element_type: str
    rank: int
    extent: int
    byte_length: int
    element_alignment: int
    address_space: str
    storage_class: str
    lifetime: str
    initialization: str
    access: str
    host_binding: None
    host_allocation_id: None
    host_prefill: bool
    host_readback: bool
    dynamic_bytes: int
    local_size: tuple[int, int, int]
    workgroups: tuple[int, int, int]
    active_invocation: tuple[int, int, int]
    execution_mode: str
    external_bindings: tuple[ExternalBindingMetadataV1, ExternalBindingMetadataV1]
    external_binding_change: int
    glslang_version: str
    glslang_sha256: str
    spirv_dis_version: str
    spirv_dis_sha256: str
    spirv_cross_version: str
    spirv_cross_sha256: str
    glsl_sha256: str
    spirv_sha256: str
    spirv_disassembly_sha256: str
    msl_sha256: str
    native_execution_verified: bool
    cooperative_execution_verified: bool
    performance_verified: bool
    uses_barrier: bool
    uses_atomic: bool
    uses_subgroup: bool

    def __post_init__(self) -> None:
        _validate_metadata(self)


@dataclass(frozen=True, slots=True)
class ScratchContractArtifactV1:
    source_id: str
    glsl_source: str
    spirv: bytes
    spirv_disassembly: str
    msl_source: str
    metadata: ScratchContractArtifactMetadataV1
    metadata_json: str

    def __post_init__(self) -> None:
        validate_scratch_contract_artifact_v1(self)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _emit_glsl() -> str:
    clears = "".join(
        f"    _relativity_scratch_t0[{index}] = 0u;\n" for index in range(256)
    )
    return (
        "#version 450\n\n"
        "layout(local_size_x = 64) in;\n\n"
        "layout(std430, binding = 0) buffer Hist { uint hist[]; };\n"
        "layout(std430, binding = 1) readonly buffer Morton { uint morton[]; };\n\n"
        "layout(binding = 2) uniform UBO {\n"
        "    int one;\n"
        "    int n;\n"
        "    int shift;\n"
        "} ubo;\n\n"
        "shared uint _relativity_scratch_t0[256];\n\n"
        "void main() {\n"
        "    if (gl_LocalInvocationIndex != 0u) return;\n"
        f"{clears}"
        "    for (int i = 0; i < int(ubo.n); i++) {\n"
        "        uint key = ((morton[i] >> uint(ubo.shift)) & 255u);\n"
        "        _relativity_scratch_t0[key] = (_relativity_scratch_t0[key] + 1u);\n"
        "    }\n"
        "    for (int b = 0; b < 256; b++) {\n"
        "        hist[b] = _relativity_scratch_t0[b];\n"
        "    }\n"
        "}\n"
    )


def _tool(name: str) -> Path:
    located = shutil.which(name)
    if located is None:
        raise ScratchContractArtifactErrorV1(f"required Scratch-v1 tool is unavailable: {name}")
    path = Path(located).resolve()
    if not path.is_file():
        raise ScratchContractArtifactErrorV1(f"required Scratch-v1 tool is unavailable: {name}")
    return path


def _run(command: list[str], context: str, *, accepted: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode not in accepted:
        raise ScratchContractArtifactErrorV1(
            f"{context} failed with status {result.returncode}:\n{result.stdout}\n{result.stderr}"
        )
    return result


def _version(path: Path, option: str, *, accepted: tuple[int, ...] = (0,)) -> str:
    result = _run([str(path), option], f"{path.name} version", accepted=accepted)
    lines = tuple(line.strip() for line in (result.stdout + "\n" + result.stderr).splitlines() if line.strip())
    if not lines:
        raise ScratchContractArtifactErrorV1(f"{path.name} returned no version identity")
    return lines[0]


def _metadata_document(metadata: ScratchContractArtifactMetadataV1) -> dict[str, object]:
    return {
        "schema": metadata.schema,
        "scratch": {
            "id": metadata.scratch_id,
            "element_type": metadata.element_type,
            "rank": metadata.rank,
            "extent": metadata.extent,
            "byte_length": metadata.byte_length,
            "element_alignment": metadata.element_alignment,
            "address_space": metadata.address_space,
            "storage_class": metadata.storage_class,
            "lifetime": metadata.lifetime,
            "initialization": metadata.initialization,
            "access": metadata.access,
            "host_binding": metadata.host_binding,
            "host_allocation_id": metadata.host_allocation_id,
            "host_prefill": metadata.host_prefill,
            "host_readback": metadata.host_readback,
            "dynamic_bytes": metadata.dynamic_bytes,
        },
        "execution": {
            "local_size": list(metadata.local_size),
            "workgroups": list(metadata.workgroups),
            "active_invocation": list(metadata.active_invocation),
            "mode": metadata.execution_mode,
        },
        "external_bindings": [
            {"resource_id": binding.resource_id, "name": binding.name,
             "binding": binding.binding, "access": binding.access}
            for binding in metadata.external_bindings
        ],
        "external_binding_change": metadata.external_binding_change,
        "tools": {
            "glslangValidator": {"version": metadata.glslang_version, "sha256": metadata.glslang_sha256},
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
            "uses_barrier": metadata.uses_barrier,
            "uses_atomic": metadata.uses_atomic,
            "uses_subgroup": metadata.uses_subgroup,
        },
        "claims": {
            "native_execution_verified": metadata.native_execution_verified,
            "cooperative_execution_verified": metadata.cooperative_execution_verified,
            "performance_verified": metadata.performance_verified,
        },
    }


def _metadata_json(metadata: ScratchContractArtifactMetadataV1) -> str:
    return json.dumps(
        _metadata_document(metadata), sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False,
    ) + "\n"


def _validate_metadata(metadata: object) -> None:
    message = "invalid Scratch-v1 artifact metadata"
    try:
        if type(metadata) is not ScratchContractArtifactMetadataV1:
            raise ScratchContractArtifactErrorV1(message)
        expected_scalars = {
            "schema": _SCHEMA,
            "scratch_id": "t0",
            "element_type": "u32",
            "rank": 1,
            "extent": 256,
            "byte_length": 1024,
            "element_alignment": 4,
            "address_space": "workgroup",
            "storage_class": "static_shader",
            "lifetime": "one_workgroup_execution",
            "initialization": "undefined_then_shader_explicit",
            "access": "readwrite",
            "host_binding": None,
            "host_allocation_id": None,
            "host_prefill": False,
            "host_readback": False,
            "dynamic_bytes": 0,
            "local_size": (64, 1, 1),
            "workgroups": (1, 1, 1),
            "active_invocation": (0, 0, 0),
            "execution_mode": "serial_invocation_zero",
            "external_binding_change": 0,
            "native_execution_verified": False,
            "cooperative_execution_verified": False,
            "performance_verified": False,
            "uses_barrier": False,
            "uses_atomic": False,
            "uses_subgroup": False,
        }
        for name, expected in expected_scalars.items():
            value = getattr(metadata, name)
            if type(value) is not type(expected) or value != expected:
                raise ScratchContractArtifactErrorV1(message)
        if type(metadata.external_bindings) is not tuple or metadata.external_bindings != (
            ExternalBindingMetadataV1("r0", "hist", 0, "readwrite"),
            ExternalBindingMetadataV1("r1", "morton", 1, "readonly"),
        ):
            raise ScratchContractArtifactErrorV1(message)
        for name in ("glslang_version", "spirv_dis_version", "spirv_cross_version"):
            value = getattr(metadata, name)
            if type(value) is not str or not value or "\x00" in value:
                raise ScratchContractArtifactErrorV1(message)
        for name in (
            "glslang_sha256", "spirv_dis_sha256", "spirv_cross_sha256", "glsl_sha256",
            "spirv_sha256", "spirv_disassembly_sha256", "msl_sha256",
        ):
            value = getattr(metadata, name)
            if type(value) is not str or _HEX64.fullmatch(value) is None:
                raise ScratchContractArtifactErrorV1(message)
    except ScratchContractArtifactErrorV1:
        raise
    except Exception as exc:
        raise ScratchContractArtifactErrorV1(message) from exc


def _validate_translation(glsl: str, disassembly: str, msl: str) -> None:
    message = "invalid Scratch-v1 artifact"
    if glsl != _emit_glsl():
        raise ScratchContractArtifactErrorV1(message)
    if any(token in disassembly for token in _FORBIDDEN_SPIRV):
        raise ScratchContractArtifactErrorV1(message)
    if any(token in glsl.lower() or token in msl.lower() for token in _FORBIDDEN_TEXT):
        raise ScratchContractArtifactErrorV1(message)
    uint_type = re.search(r"(%\w+) = OpTypeInt 32 0\b", disassembly)
    extent = re.search(r"(%\w+) = OpConstant %\w+ 256\b", disassembly)
    if uint_type is None or extent is None:
        raise ScratchContractArtifactErrorV1(message)
    array_type = re.search(
        rf"(%\w+) = OpTypeArray {re.escape(uint_type.group(1))} {re.escape(extent.group(1))}\b",
        disassembly,
    )
    if array_type is None:
        raise ScratchContractArtifactErrorV1(message)
    if re.search(rf"OpTypePointer Workgroup {re.escape(array_type.group(1))}\b", disassembly) is None:
        raise ScratchContractArtifactErrorV1(message)
    if re.search(r"OpVariable %\w+ Workgroup\b", disassembly) is None:
        raise ScratchContractArtifactErrorV1(message)
    if len(re.findall(r"OpDecorate %\w+ DescriptorSet 0\b", disassembly)) != 3:
        raise ScratchContractArtifactErrorV1(message)
    if len(re.findall(r"OpDecorate %\w+ Binding [01]\b", disassembly)) != 2:
        raise ScratchContractArtifactErrorV1(message)
    if len(re.findall(r"OpDecorate %\w+ Binding 2\b", disassembly)) != 1:
        raise ScratchContractArtifactErrorV1(message)
    if len(re.findall(r"OpVariable %\w+ StorageBuffer\b", disassembly)) != 2:
        raise ScratchContractArtifactErrorV1(message)
    if len(re.findall(r"OpVariable %\w+ Workgroup\b", disassembly)) != 1:
        raise ScratchContractArtifactErrorV1(message)
    threadgroup_extent = re.search(r"threadgroup uint \(&?\w+\)?\[256\]", msl)
    translated_array_extent = re.search(
        r"threadgroup spvUnsafeArray<uint, 256> _relativity_scratch_t0;", msl
    )
    threadgroup_pointer = "threadgroup uint*" in msl and "[[threadgroup(0)]]" in msl
    if threadgroup_extent is None and translated_array_extent is None and not threadgroup_pointer:
        raise ScratchContractArtifactErrorV1(message)
    if msl.count("[[buffer(") != 3 or "_relativity_scratch_t0 [[buffer(" in msl:
        raise ScratchContractArtifactErrorV1(message)


def validate_scratch_contract_artifact_v1(artifact: object) -> None:
    """Fail closed on type, schema, metadata, hash, or translated-artifact drift."""
    message = "invalid Scratch-v1 artifact"
    try:
        if type(artifact) is not ScratchContractArtifactV1:
            raise ScratchContractArtifactErrorV1(message)
        exact_types = {
            "source_id": str,
            "glsl_source": str,
            "spirv": bytes,
            "spirv_disassembly": str,
            "msl_source": str,
            "metadata": ScratchContractArtifactMetadataV1,
            "metadata_json": str,
        }
        if any(type(getattr(artifact, field.name)) is not exact_types[field.name] for field in fields(artifact)):
            raise ScratchContractArtifactErrorV1(message)
        if artifact.source_id != "scratch/canonical-v1.rfrk":
            raise ScratchContractArtifactErrorV1(message)
        _validate_metadata(artifact.metadata)
        expected_hashes = {
            "glsl_sha256": _sha(artifact.glsl_source.encode("utf-8")),
            "spirv_sha256": _sha(artifact.spirv),
            "spirv_disassembly_sha256": _sha(artifact.spirv_disassembly.encode("utf-8")),
            "msl_sha256": _sha(artifact.msl_source.encode("utf-8")),
        }
        if any(getattr(artifact.metadata, name) != digest for name, digest in expected_hashes.items()):
            raise ScratchContractArtifactErrorV1(message)
        if artifact.metadata_json != _metadata_json(artifact.metadata):
            raise ScratchContractArtifactErrorV1(message)
        _validate_translation(artifact.glsl_source, artifact.spirv_disassembly, artifact.msl_source)
    except ScratchContractArtifactErrorV1 as exc:
        if str(exc) == message:
            raise
        raise ScratchContractArtifactErrorV1(message) from exc
    except Exception as exc:
        raise ScratchContractArtifactErrorV1(message) from exc


def compile_scratch_contract_artifact_v1(
    module: ScratchModuleV1, workdir: str | Path
) -> ScratchContractArtifactV1:
    """Validate the exact private IR, then compile it through the real headless tools."""
    validate_scratch_module_v1(module)
    if module.source_id != "scratch/canonical-v1.rfrk":
        raise ScratchContractArtifactErrorV1("invalid Scratch-v1 artifact source identity")

    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    glsl_path = root / "scratch_contract_v1.comp"
    spirv_path = root / "scratch_contract_v1.spv"
    disassembly_path = root / "scratch_contract_v1.spvasm"
    msl_path = root / "scratch_contract_v1.msl"
    glsl = _emit_glsl()
    glsl_path.write_text(glsl, encoding="utf-8", newline="\n")

    glslang = _tool("glslangValidator")
    spirv_dis = _tool("spirv-dis")
    spirv_cross = _tool("spirv-cross")
    _run([
        str(glslang), "-V", "--target-env", "vulkan1.1", str(glsl_path),
        "-o", str(spirv_path),
    ], "glslangValidator Scratch-v1")
    _run([str(spirv_dis), str(spirv_path), "-o", str(disassembly_path)], "spirv-dis Scratch-v1")
    _run([
        str(spirv_cross), "--msl", str(spirv_path), "--output", str(msl_path),
    ], "spirv-cross Scratch-v1")

    spirv = spirv_path.read_bytes()
    disassembly = disassembly_path.read_text(encoding="utf-8")
    msl = msl_path.read_text(encoding="utf-8")
    _validate_translation(glsl, disassembly, msl)

    metadata = ScratchContractArtifactMetadataV1(
        schema=_SCHEMA,
        scratch_id="t0", element_type="u32", rank=1, extent=256,
        byte_length=1024, element_alignment=4, address_space="workgroup",
        storage_class="static_shader", lifetime="one_workgroup_execution",
        initialization="undefined_then_shader_explicit", access="readwrite",
        host_binding=None, host_allocation_id=None, host_prefill=False,
        host_readback=False, dynamic_bytes=0, local_size=(64, 1, 1),
        workgroups=(1, 1, 1), active_invocation=(0, 0, 0),
        execution_mode="serial_invocation_zero",
        external_bindings=(
            ExternalBindingMetadataV1("r0", "hist", 0, "readwrite"),
            ExternalBindingMetadataV1("r1", "morton", 1, "readonly"),
        ),
        external_binding_change=0,
        glslang_version=_version(glslang, "--version"),
        glslang_sha256=_sha(glslang.read_bytes()),
        spirv_dis_version=_version(spirv_dis, "--version"),
        spirv_dis_sha256=_sha(spirv_dis.read_bytes()),
        spirv_cross_version=_version(spirv_cross, "--version", accepted=(0, 1)),
        spirv_cross_sha256=_sha(spirv_cross.read_bytes()),
        glsl_sha256=_sha(glsl.encode("utf-8")), spirv_sha256=_sha(spirv),
        spirv_disassembly_sha256=_sha(disassembly.encode("utf-8")),
        msl_sha256=_sha(msl.encode("utf-8")),
        native_execution_verified=False, cooperative_execution_verified=False,
        performance_verified=False, uses_barrier=False, uses_atomic=False,
        uses_subgroup=False,
    )
    return ScratchContractArtifactV1(
        source_id=module.source_id, glsl_source=glsl, spirv=spirv,
        spirv_disassembly=disassembly, msl_source=msl, metadata=metadata,
        metadata_json=_metadata_json(metadata),
    )
