"""Private headless Morton dispatch shadow for ExecutionScope Contract Slice 5.

This add-only module compiles the exact validated private Morton DispatchFor and
records its one-dimensional execution with an independent scalar CPU adapter.
It does not route through the production BVH compiler, emitter, host, or oracle.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess

from .execution_scope_contract_ir_v1 import (
    ExecutionScopeModuleV1,
    validate_execution_scope_module_v1,
)
from .execution_scope_dispatch_plan_v1 import (
    DispatchPlanV1,
    DispatchPlanningErrorV1,
    plan_dispatch_v1,
)


_SCHEMA = "relativity.execution-scope-morton-shadow-artifact/v1"
_PROFILE = ("poc0", "execution_scope_ir_v1")
_LOCAL_SIZE = (64, 1, 1)
_BINDINGS = (
    ("r0", "positions", 0, "readonly", "vec4"),
    ("r1", "morton", 1, "writeonly", "u32"),
    ("r2", "prim_index", 2, "writeonly", "u32"),
)
_FORBIDDEN_SPIRV = ("OpControlBarrier", "OpMemoryBarrier", "OpAtomic", "GroupNonUniform", "Subgroup")
_FORBIDDEN_TEXT = ("barrier", "atomic", "simdgroup", "subgroup")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_U32_MAX = 0xFFFFFFFF


class MortonShadowArtifactErrorV1(ValueError):
    """The exact private Morton artifact or its toolchain failed closed."""


class MortonShadowExecutionErrorV1(ValueError):
    """The exact private Morton recording execution failed closed."""


@dataclass(frozen=True, slots=True)
class MortonShadowArtifactMetadataV1:
    schema: str
    profile: tuple[str, str]
    entry_name: str
    count_symbol: str
    local_size: tuple[int, int, int]
    bindings: tuple[tuple[str, str, int, str, str], ...]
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
    uses_barrier: bool
    uses_atomic: bool
    uses_subgroup: bool
    ordering_claim: None
    synchronization_claim: None
    native_execution_verified: bool
    performance_verified: bool

    def __post_init__(self) -> None:
        _validate_metadata(self)


@dataclass(frozen=True, slots=True)
class MortonShadowArtifactV1:
    source_id: str
    glsl_source: str
    spirv: bytes
    spirv_disassembly: str
    msl_source: str
    metadata: MortonShadowArtifactMetadataV1
    metadata_json: str

    def __post_init__(self) -> None:
        validate_execution_scope_morton_shadow_artifact_v1(self)


@dataclass(frozen=True, slots=True)
class MortonShadowExecutionV1:
    plan: DispatchPlanV1
    adapter_completion: str | None

    def __post_init__(self) -> None:
        if type(self) is not MortonShadowExecutionV1 or type(self.plan) is not DispatchPlanV1:
            raise MortonShadowExecutionErrorV1("invalid Morton shadow execution record")
        expected = None if self.plan.logical_count == 0 else "completed"
        if type(self.adapter_completion) is not type(expected) or self.adapter_completion != expected:
            raise MortonShadowExecutionErrorV1("invalid Morton shadow execution record")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _emit_glsl() -> str:
    return """#version 450

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) readonly buffer Positions { vec4 positions[]; };
layout(std430, binding = 1) writeonly buffer Morton { uint morton[]; };
layout(std430, binding = 2) writeonly buffer PrimIndex { uint prim_index[]; };

layout(std140, binding = 3) uniform UBO {
    uint n;
    vec3 scene_min;
    float scene_scale;
} ubo;

uint expand_bits_shadow(uint v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= ubo.n) return;
    vec3 p = (positions[i].xyz - ubo.scene_min) * ubo.scene_scale;
    uint x = uint(clamp(p.x, 0.0, 1023.0));
    uint y = uint(clamp(p.y, 0.0, 1023.0));
    uint z = uint(clamp(p.z, 0.0, 1023.0));
    morton[i] = (expand_bits_shadow(x) << 2u) | (expand_bits_shadow(y) << 1u) | expand_bits_shadow(z);
    prim_index[i] = i;
}
"""


def _tool(name: str) -> Path:
    located = shutil.which(name)
    if located is None:
        raise MortonShadowArtifactErrorV1(f"required Morton shadow tool is unavailable: {name}")
    path = Path(located).resolve()
    if not path.is_file():
        raise MortonShadowArtifactErrorV1(f"required Morton shadow tool is unavailable: {name}")
    return path


def _run(command: list[str], context: str, *, accepted: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode not in accepted:
        raise MortonShadowArtifactErrorV1(
            f"{context} failed with status {result.returncode}:\n{result.stdout}\n{result.stderr}"
        )
    return result


def _version(path: Path, option: str, *, accepted: tuple[int, ...] = (0,)) -> str:
    result = _run([str(path), option], f"{path.name} version", accepted=accepted)
    lines = tuple(line.strip() for line in (result.stdout + "\n" + result.stderr).splitlines() if line.strip())
    if not lines:
        raise MortonShadowArtifactErrorV1(f"{path.name} returned no version identity")
    return lines[0]


def _metadata_document(metadata: MortonShadowArtifactMetadataV1) -> dict[str, object]:
    return {
        "schema": metadata.schema,
        "profile": list(metadata.profile),
        "entry": {
            "name": metadata.entry_name,
            "count_symbol": metadata.count_symbol,
            "local_size": list(metadata.local_size),
        },
        "bindings": [
            {"resource_id": row[0], "name": row[1], "binding": row[2], "access": row[3], "element_type": row[4]}
            for row in metadata.bindings
        ],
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
            "ordering": metadata.ordering_claim,
            "performance_verified": metadata.performance_verified,
            "synchronization": metadata.synchronization_claim,
        },
    }


def _metadata_json(metadata: MortonShadowArtifactMetadataV1) -> str:
    return json.dumps(
        _metadata_document(metadata), ensure_ascii=True, allow_nan=False,
        sort_keys=True, separators=(",", ":"),
    ) + "\n"


def _validate_metadata(metadata: object) -> None:
    message = "invalid Morton shadow artifact metadata"
    try:
        if type(metadata) is not MortonShadowArtifactMetadataV1:
            raise MortonShadowArtifactErrorV1(message)
        exact = {
            "schema": _SCHEMA,
            "profile": _PROFILE,
            "entry_name": "morton_encode",
            "count_symbol": "s0",
            "local_size": _LOCAL_SIZE,
            "bindings": _BINDINGS,
            "uses_barrier": False,
            "uses_atomic": False,
            "uses_subgroup": False,
            "ordering_claim": None,
            "synchronization_claim": None,
            "native_execution_verified": False,
            "performance_verified": False,
        }
        for name, expected in exact.items():
            value = getattr(metadata, name)
            if type(value) is not type(expected) or value != expected:
                raise MortonShadowArtifactErrorV1(message)
        for name in ("glslang_version", "spirv_dis_version", "spirv_cross_version"):
            value = getattr(metadata, name)
            if type(value) is not str or not value or "\x00" in value:
                raise MortonShadowArtifactErrorV1(message)
        for name in (
            "glslang_sha256", "spirv_dis_sha256", "spirv_cross_sha256", "glsl_sha256",
            "spirv_sha256", "spirv_disassembly_sha256", "msl_sha256",
        ):
            value = getattr(metadata, name)
            if type(value) is not str or _HEX64.fullmatch(value) is None:
                raise MortonShadowArtifactErrorV1(message)
    except MortonShadowArtifactErrorV1:
        raise
    except Exception as exc:
        raise MortonShadowArtifactErrorV1(message) from exc


def _validate_translation(glsl: str, disassembly: str, msl: str) -> None:
    message = "invalid Morton shadow artifact"
    if glsl != _emit_glsl():
        raise MortonShadowArtifactErrorV1(message)
    if any(token in disassembly for token in _FORBIDDEN_SPIRV):
        raise MortonShadowArtifactErrorV1(message)
    if any(token in glsl.lower() or token in msl.lower() for token in _FORBIDDEN_TEXT):
        raise MortonShadowArtifactErrorV1(message)
    if "OpEntryPoint GLCompute" not in disassembly or "LocalSize 64 1 1" not in disassembly:
        raise MortonShadowArtifactErrorV1(message)
    if "OpBranchConditional" not in disassembly or "kernel void main0" not in msl:
        raise MortonShadowArtifactErrorV1(message)
    branch = disassembly.find("OpBranchConditional")
    position_name = re.search(r'OpMemberName (%\w+) 0 "positions"', disassembly)
    storage_access = disassembly.find("OpAccessChain %_ptr_StorageBuffer", branch)
    msl_guard = msl.find("if (i >= ubo.n)")
    msl_resource_access = msl.find(".positions[i]", msl_guard)
    if (
        position_name is None or storage_access < branch
        or msl_guard < 0 or msl_resource_access < msl_guard
    ):
        raise MortonShadowArtifactErrorV1(message)


def validate_execution_scope_morton_shadow_artifact_v1(artifact: object) -> None:
    """Reject any artifact type, metadata, hash, guard, or translation drift."""
    message = "invalid Morton shadow artifact"
    try:
        if type(artifact) is not MortonShadowArtifactV1:
            raise MortonShadowArtifactErrorV1(message)
        exact_types = {
            "source_id": str,
            "glsl_source": str,
            "spirv": bytes,
            "spirv_disassembly": str,
            "msl_source": str,
            "metadata": MortonShadowArtifactMetadataV1,
            "metadata_json": str,
        }
        if any(type(getattr(artifact, field.name)) is not exact_types[field.name] for field in fields(artifact)):
            raise MortonShadowArtifactErrorV1(message)
        if artifact.source_id != "execution-scope/morton-shadow-v1.rfrk":
            raise MortonShadowArtifactErrorV1(message)
        _validate_metadata(artifact.metadata)
        hashes = {
            "glsl_sha256": _sha(artifact.glsl_source.encode("utf-8")),
            "spirv_sha256": _sha(artifact.spirv),
            "spirv_disassembly_sha256": _sha(artifact.spirv_disassembly.encode("utf-8")),
            "msl_sha256": _sha(artifact.msl_source.encode("utf-8")),
        }
        if any(getattr(artifact.metadata, name) != digest for name, digest in hashes.items()):
            raise MortonShadowArtifactErrorV1(message)
        if artifact.metadata_json != _metadata_json(artifact.metadata):
            raise MortonShadowArtifactErrorV1(message)
        _validate_translation(artifact.glsl_source, artifact.spirv_disassembly, artifact.msl_source)
    except MortonShadowArtifactErrorV1 as exc:
        if str(exc) == message:
            raise
        raise MortonShadowArtifactErrorV1(message) from exc
    except Exception as exc:
        raise MortonShadowArtifactErrorV1(message) from exc


def compile_execution_scope_morton_shadow_v1(
    module: ExecutionScopeModuleV1, workdir: str | Path,
) -> MortonShadowArtifactV1:
    """Validate the exact canonical Morton DispatchFor, then compile real portable artifacts."""
    validate_execution_scope_module_v1(module)
    if (
        module.source_id != "execution-scope/morton-shadow-v1.rfrk"
        or module.entries[0].name != "morton_encode"
    ):
        raise MortonShadowArtifactErrorV1("invalid Morton shadow module identity")
    if type(workdir) is not str and not isinstance(workdir, Path):
        raise MortonShadowArtifactErrorV1("workdir must be str or Path")

    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    glsl_path = root / "execution_scope_morton_shadow_v1.comp"
    spirv_path = root / "execution_scope_morton_shadow_v1.spv"
    disassembly_path = root / "execution_scope_morton_shadow_v1.spvasm"
    msl_path = root / "execution_scope_morton_shadow_v1.msl"
    glsl = _emit_glsl()
    glsl_path.write_text(glsl, encoding="utf-8", newline="\n")

    glslang = _tool("glslangValidator")
    spirv_dis = _tool("spirv-dis")
    spirv_cross = _tool("spirv-cross")
    _run([str(glslang), "-V", "--target-env", "vulkan1.1", str(glsl_path), "-o", str(spirv_path)],
         "glslangValidator Morton shadow")
    _run([str(spirv_dis), str(spirv_path), "-o", str(disassembly_path)], "spirv-dis Morton shadow")
    _run([str(spirv_cross), "--msl", str(spirv_path), "--output", str(msl_path)], "spirv-cross Morton shadow")

    spirv = spirv_path.read_bytes()
    disassembly = disassembly_path.read_text(encoding="utf-8")
    msl = msl_path.read_text(encoding="utf-8")
    _validate_translation(glsl, disassembly, msl)
    metadata = MortonShadowArtifactMetadataV1(
        schema=_SCHEMA, profile=_PROFILE, entry_name="morton_encode", count_symbol="s0",
        local_size=_LOCAL_SIZE, bindings=_BINDINGS,
        glslang_version=_version(glslang, "--version"), glslang_sha256=_sha(glslang.read_bytes()),
        spirv_dis_version=_version(spirv_dis, "--version"), spirv_dis_sha256=_sha(spirv_dis.read_bytes()),
        spirv_cross_version=_version(spirv_cross, "--version", accepted=(0, 1)),
        spirv_cross_sha256=_sha(spirv_cross.read_bytes()),
        glsl_sha256=_sha(glsl.encode("utf-8")), spirv_sha256=_sha(spirv),
        spirv_disassembly_sha256=_sha(disassembly.encode("utf-8")), msl_sha256=_sha(msl.encode("utf-8")),
        uses_barrier=False, uses_atomic=False, uses_subgroup=False,
        ordering_claim=None, synchronization_claim=None,
        native_execution_verified=False, performance_verified=False,
    )
    return MortonShadowArtifactV1(
        source_id=module.source_id, glsl_source=glsl, spirv=spirv,
        spirv_disassembly=disassembly, msl_source=msl, metadata=metadata,
        metadata_json=_metadata_json(metadata),
    )


def _expand_bits(value: int) -> int:
    value = (value * 0x00010001) & 0xFF0000FF
    value = (value * 0x00000101) & 0x0F00F00F
    value = (value * 0x00000011) & 0xC30C30C3
    return (value * 0x00000005) & 0x49249249


class RecordingMortonCPUAdapterV1:
    """Independent completion adapter that visits every physical invocation."""

    __slots__ = (
        "_events", "_dispatch_calls", "_physical", "_active", "_padded",
        "_reads", "_morton_writes", "_prim_writes", "_completed",
    )

    def __init__(self) -> None:
        self._events: list[tuple[object, ...]] = []
        self._dispatch_calls = 0
        self._physical: list[int] = []
        self._active: list[int] = []
        self._padded: list[int] = []
        self._reads: list[int] = []
        self._morton_writes: list[int] = []
        self._prim_writes: list[int] = []
        self._completed: list[tuple[int, int, int]] = []

    @property
    def events(self) -> tuple[tuple[object, ...], ...]: return tuple(self._events)
    @property
    def dispatch_calls(self) -> int: return self._dispatch_calls
    @property
    def physical_invocations(self) -> tuple[int, ...]: return tuple(self._physical)
    @property
    def active_invocations(self) -> tuple[int, ...]: return tuple(self._active)
    @property
    def padded_invocations(self) -> tuple[int, ...]: return tuple(self._padded)
    @property
    def read_indices(self) -> tuple[int, ...]: return tuple(self._reads)
    @property
    def morton_write_indices(self) -> tuple[int, ...]: return tuple(self._morton_writes)
    @property
    def prim_index_write_indices(self) -> tuple[int, ...]: return tuple(self._prim_writes)
    @property
    def completed_dispatches(self) -> tuple[tuple[int, int, int], ...]: return tuple(self._completed)

    def _dispatch(
        self, plan: DispatchPlanV1, positions: list[tuple[float, float, float, float]],
        scene_min: tuple[float, float, float], scene_scale: float,
        morton: list[int], prim_index: list[int],
    ) -> str:
        self._dispatch_calls += 1
        self._events.append(("dispatch", plan.groups))
        physical_count = plan.groups[0] * plan.local_size[0]
        for i in range(physical_count):
            self._physical.append(i)
            self._events.append(("guard", i))
            if i >= plan.logical_count:
                self._padded.append(i)
                self._events.append(("return", i))
                continue
            self._active.append(i)
            self._reads.append(i)
            self._events.append(("read", "positions", i))
            row = positions[i]
            lanes = tuple(_f32(_f32(_f32(row[axis]) - _f32(scene_min[axis])) * scene_scale) for axis in range(3))
            x, y, z = (int(min(max(value, _f32(0.0)), _f32(1023.0))) for value in lanes)
            key = ((_expand_bits(x) << 2) | (_expand_bits(y) << 1) | _expand_bits(z)) & _U32_MAX
            morton[i] = key
            self._morton_writes.append(i)
            self._events.append(("write", "morton", i))
            prim_index[i] = i
            self._prim_writes.append(i)
            self._events.append(("write", "prim_index", i))
        self._completed.append(plan.groups)
        self._events.append(("complete", plan.groups))
        return "completed"


def _validate_execution_resources(
    count: int,
    positions: object,
    scene_min: object,
    scene_max: object,
    morton: object,
    prim_index: object,
) -> tuple[list[tuple[float, float, float, float]], tuple[float, float, float], tuple[float, float, float], list[int], list[int], float]:
    message = "invalid Morton shadow resources"
    try:
        if type(positions) is not list or len(positions) < count:
            raise MortonShadowExecutionErrorV1(message)
        for row in positions:
            if (
                type(row) is not tuple or len(row) != 4
                or any(type(value) is not float or not math.isfinite(value) for value in row)
            ):
                raise MortonShadowExecutionErrorV1(message)
        for bounds in (scene_min, scene_max):
            if (
                type(bounds) is not tuple or len(bounds) != 3
                or any(type(value) is not float or not math.isfinite(value) for value in bounds)
            ):
                raise MortonShadowExecutionErrorV1(message)
        if any(scene_min[axis] > scene_max[axis] for axis in range(3)):
            raise MortonShadowExecutionErrorV1(message)
        for output in (morton, prim_index):
            if (
                type(output) is not list or len(output) < count
                or any(type(value) is not int or not 0 <= value <= _U32_MAX for value in output)
            ):
                raise MortonShadowExecutionErrorV1(message)
        if len({id(positions), id(morton), id(prim_index)}) != 3:
            raise MortonShadowExecutionErrorV1(message)
        extents = tuple(_f32(_f32(scene_max[a]) - _f32(scene_min[a])) for a in range(3))
        extent = max(extents)
        scale = _f32(_f32(1023.0) / extent) if extent > _f32(1e-9) else _f32(1.0)
        if not math.isfinite(scale) or scale <= 0.0:
            raise MortonShadowExecutionErrorV1(message)
    except MortonShadowExecutionErrorV1:
        raise
    except Exception as exc:
        raise MortonShadowExecutionErrorV1(message) from exc
    return positions, scene_min, scene_max, morton, prim_index, scale


def execute_execution_scope_morton_shadow_v1(
    module: ExecutionScopeModuleV1,
    artifact: MortonShadowArtifactV1,
    logical_count: int,
    local_size: tuple[int, int, int],
    positions: list[tuple[float, float, float, float]],
    scene_min: tuple[float, float, float],
    scene_max: tuple[float, float, float],
    morton: list[int],
    prim_index: list[int],
    adapter: RecordingMortonCPUAdapterV1,
) -> MortonShadowExecutionV1:
    """Validate everything, then make zero or one completion-based adapter dispatch."""
    # Preserve validation precedence: authoritative IR and direct scalar planning
    # inputs fail before the artifact, resources, or adapter can be observed.
    validate_execution_scope_module_v1(module)
    if type(logical_count) is not int or not 0 <= logical_count <= _U32_MAX:
        raise MortonShadowExecutionErrorV1("logical_count must be an exact nonbool u32 int")
    if type(local_size) is not tuple or local_size != _LOCAL_SIZE or any(type(v) is not int for v in local_size):
        raise MortonShadowExecutionErrorV1("local_size must be exactly (64, 1, 1)")

    validate_execution_scope_morton_shadow_artifact_v1(artifact)
    if artifact.source_id != module.source_id or artifact.metadata.profile != module.profile:
        raise MortonShadowExecutionErrorV1("artifact and module disagree")
    try:
        plan = plan_dispatch_v1(
            module, logical_count, local_size,
            (
                artifact.metadata.profile, artifact.metadata.count_symbol,
                artifact.metadata.local_size, 64, _U32_MAX, None,
            ),
        )
    except DispatchPlanningErrorV1 as exc:
        raise MortonShadowExecutionErrorV1("invalid Morton shadow dispatch plan") from exc

    checked = _validate_execution_resources(
        logical_count, positions, scene_min, scene_max, morton, prim_index,
    )
    if type(adapter) is not RecordingMortonCPUAdapterV1:
        raise MortonShadowExecutionErrorV1("adapter must be an exact RecordingMortonCPUAdapterV1")
    if logical_count == 0:
        return MortonShadowExecutionV1(plan, None)
    completion = adapter._dispatch(plan, checked[0], checked[1], checked[5], checked[3], checked[4])
    if completion != "completed":
        raise MortonShadowExecutionErrorV1("Morton shadow adapter did not complete")
    return MortonShadowExecutionV1(plan, completion)


__all__ = (
    "MortonShadowArtifactErrorV1", "MortonShadowArtifactMetadataV1",
    "MortonShadowArtifactV1", "MortonShadowExecutionErrorV1",
    "MortonShadowExecutionV1", "RecordingMortonCPUAdapterV1",
    "compile_execution_scope_morton_shadow_v1",
    "execute_execution_scope_morton_shadow_v1",
    "validate_execution_scope_morton_shadow_artifact_v1",
)
