"""Private one-dispatch nested-serial radix workload for ExecutionScope Slice 6.

The exact validated canonical radix DispatchFor is compiled to portable headless
artifacts and completed by a bounded CPU recording adapter.  Data count zero is
purposefully *not* generic zero-dispatch: the workload dispatches logical
``one == 1`` once so all four passes establish deterministic histogram, prefix,
and final ping-pong roles.  This module makes no native or performance claim.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path
import re
import shutil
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


_SCHEMA = "relativity.execution-scope-radix-serial-artifact/v1"
_PROFILE = ("poc0", "execution_scope_ir_v1")
_LOCAL_SIZE = (64, 1, 1)
_GROUPS = (1, 1, 1)
_SHIFTS = (0, 8, 16, 24)
_MAX_N = 256
_U32_MAX = 0xFFFFFFFF
_BINDINGS = (
    ("r0", "hist", 0, "readwrite", "u32"),
    ("r1", "morton", 1, "readwrite", "u32"),
    ("r2", "prefix", 2, "readwrite", "u32"),
    ("r3", "morton_tmp", 3, "readwrite", "u32"),
    ("r4", "prim_index_tmp", 4, "readwrite", "u32"),
    ("r5", "prim_index", 5, "readwrite", "u32"),
)
_ZERO_POLICY = "dispatch-one-for-explicit-four-pass-role-completion"
_FORBIDDEN_SPIRV = ("OpControlBarrier", "OpMemoryBarrier", "OpAtomic", "GroupNonUniform", "Subgroup")
_FORBIDDEN_TEXT = ("barrier", "atomic", "simdgroup", "subgroup")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class RadixSerialArtifactErrorV1(ValueError):
    """The exact private radix artifact or toolchain failed closed."""


class RadixSerialExecutionErrorV1(ValueError):
    """The exact bounded radix recording execution failed closed."""


@dataclass(frozen=True, slots=True)
class RadixSerialArtifactMetadataV1:
    schema: str
    profile: tuple[str, str]
    entry_name: str
    count_symbol: str
    local_size: tuple[int, int, int]
    logical_dispatch_count: int
    groups: tuple[int, int, int]
    shifts: tuple[int, int, int, int]
    bindings: tuple[tuple[str, str, int, str, str], ...]
    final_key_role: str
    final_index_role: str
    zero_data_count_policy: str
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
    synchronization_claim: None
    native_execution_verified: bool
    performance_verified: bool

    def __post_init__(self) -> None:
        _validate_metadata(self)


@dataclass(frozen=True, slots=True)
class RadixSerialArtifactV1:
    source_id: str
    glsl_source: str
    spirv: bytes
    spirv_disassembly: str
    msl_source: str
    metadata: RadixSerialArtifactMetadataV1
    metadata_json: str

    def __post_init__(self) -> None:
        validate_execution_scope_radix_serial_artifact_v1(self)


@dataclass(frozen=True, slots=True)
class RadixSerialPassRecordV1:
    shift: int
    input_key_role: str
    output_key_role: str
    input_index_role: str
    output_index_role: str
    histogram: tuple[int, ...]
    exclusive_prefix: tuple[int, ...]
    destinations: tuple[int, ...]
    output: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        message = "invalid radix serial pass record"
        if (
            type(self) is not RadixSerialPassRecordV1
            or type(self.shift) is not int or self.shift not in _SHIFTS
            or any(type(value) is not str or not value for value in (
                self.input_key_role, self.output_key_role,
                self.input_index_role, self.output_index_role,
            ))
            or type(self.histogram) is not tuple or len(self.histogram) != 256
            or type(self.exclusive_prefix) is not tuple or len(self.exclusive_prefix) != 256
            or any(type(value) is not int or not 0 <= value <= _MAX_N for value in self.histogram + self.exclusive_prefix)
            or type(self.destinations) is not tuple
            or any(type(value) is not int for value in self.destinations)
            or type(self.output) is not tuple
            or any(type(row) is not tuple or len(row) != 2 or any(type(value) is not int or not 0 <= value <= _U32_MAX for value in row) for row in self.output)
        ):
            raise RadixSerialExecutionErrorV1(message)


@dataclass(frozen=True, slots=True)
class RadixSerialExecutionV1:
    plan: DispatchPlanV1
    passes: tuple[RadixSerialPassRecordV1, ...]
    adapter_completion: str

    def __post_init__(self) -> None:
        if (
            type(self) is not RadixSerialExecutionV1
            or type(self.plan) is not DispatchPlanV1
            or self.plan.logical_count != 1 or self.plan.groups != _GROUPS
            or type(self.passes) is not tuple or len(self.passes) != 4
            or any(type(record) is not RadixSerialPassRecordV1 for record in self.passes)
            or tuple(record.shift for record in self.passes) != _SHIFTS
            or type(self.adapter_completion) is not str or self.adapter_completion != "completed"
        ):
            raise RadixSerialExecutionErrorV1("invalid radix serial execution record")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pass_glsl(index: int, shift: int, key_in: str, key_out: str, prim_in: str, prim_out: str) -> str:
    return f"""    // pass shift {shift}
    for (uint clear_bin = 0u; clear_bin < 256u; ++clear_bin) {{
        hist[clear_bin] = 0u;
    }}
    for (uint item = 0u; item < ubo.n; ++item) {{
        uint key_{index} = ({key_in}[item] >> {shift}u) & 0xFFu;
        hist[key_{index}] = hist[key_{index}] + 1u;
    }}
    uint sum_{index} = 0u;
    for (uint prefix_bin = 0u; prefix_bin < 256u; ++prefix_bin) {{
        prefix[prefix_bin] = sum_{index};
        sum_{index} = sum_{index} + hist[prefix_bin];
    }}
    for (uint scatter_item = 0u; scatter_item < ubo.n; ++scatter_item) {{
        uint digit_{index} = ({key_in}[scatter_item] >> {shift}u) & 0xFFu;
        uint rank_{index} = prefix[digit_{index}];
        prefix[digit_{index}] = rank_{index} + 1u;
        {key_out}[rank_{index}] = {key_in}[scatter_item];
        {prim_out}[rank_{index}] = {prim_in}[scatter_item];
    }}
"""


def _emit_glsl() -> str:
    passes = (
        _pass_glsl(0, 0, "morton", "morton_tmp", "prim_index", "prim_index_tmp"),
        _pass_glsl(1, 8, "morton_tmp", "morton", "prim_index_tmp", "prim_index"),
        _pass_glsl(2, 16, "morton", "morton_tmp", "prim_index", "prim_index_tmp"),
        _pass_glsl(3, 24, "morton_tmp", "morton", "prim_index_tmp", "prim_index"),
    )
    return """#version 450

layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;

layout(std430, binding = 0) buffer Hist { uint hist[]; };
layout(std430, binding = 1) buffer Morton { uint morton[]; };
layout(std430, binding = 2) buffer Prefix { uint prefix[]; };
layout(std430, binding = 3) buffer MortonTmp { uint morton_tmp[]; };
layout(std430, binding = 4) buffer PrimIndexTmp { uint prim_index_tmp[]; };
layout(std430, binding = 5) buffer PrimIndex { uint prim_index[]; };

layout(std140, binding = 6) uniform UBO {
    uint one;
    uint n;
    uint shift;
} ubo;

void main() {
    uint invocation = gl_GlobalInvocationID.x;
    if (invocation >= ubo.one) return;
""" + "".join(passes) + "}\n"


def _tool(name: str) -> Path:
    located = shutil.which(name)
    if located is None:
        raise RadixSerialArtifactErrorV1(f"required radix serial tool is unavailable: {name}")
    path = Path(located).resolve()
    if not path.is_file():
        raise RadixSerialArtifactErrorV1(f"required radix serial tool is unavailable: {name}")
    return path


def _run(command: list[str], context: str, *, accepted: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode not in accepted:
        raise RadixSerialArtifactErrorV1(
            f"{context} failed with status {result.returncode}:\n{result.stdout}\n{result.stderr}"
        )
    return result


def _version(path: Path, option: str, *, accepted: tuple[int, ...] = (0,)) -> str:
    result = _run([str(path), option], f"{path.name} version", accepted=accepted)
    lines = tuple(line.strip() for line in (result.stdout + "\n" + result.stderr).splitlines() if line.strip())
    if not lines:
        raise RadixSerialArtifactErrorV1(f"{path.name} returned no version identity")
    return lines[0]


def _metadata_document(metadata: RadixSerialArtifactMetadataV1) -> dict[str, object]:
    return {
        "schema": metadata.schema,
        "profile": list(metadata.profile),
        "entry": {
            "name": metadata.entry_name, "count_symbol": metadata.count_symbol,
            "local_size": list(metadata.local_size),
            "logical_dispatch_count": metadata.logical_dispatch_count,
            "groups": list(metadata.groups),
        },
        "workload": {
            "shifts": list(metadata.shifts), "final_key_role": metadata.final_key_role,
            "final_index_role": metadata.final_index_role,
            "zero_data_count_policy": metadata.zero_data_count_policy,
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
            "glsl_sha256": metadata.glsl_sha256, "spirv_sha256": metadata.spirv_sha256,
            "spirv_disassembly_sha256": metadata.spirv_disassembly_sha256,
            "msl_sha256": metadata.msl_sha256,
        },
        "forbidden_features": {
            "uses_barrier": metadata.uses_barrier, "uses_atomic": metadata.uses_atomic,
            "uses_subgroup": metadata.uses_subgroup,
        },
        "claims": {
            "native_execution_verified": metadata.native_execution_verified,
            "performance_verified": metadata.performance_verified,
            "synchronization": metadata.synchronization_claim,
        },
    }


def _metadata_json(metadata: RadixSerialArtifactMetadataV1) -> str:
    return json.dumps(_metadata_document(metadata), ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"


def _validate_metadata(metadata: object) -> None:
    message = "invalid radix serial artifact metadata"
    try:
        if type(metadata) is not RadixSerialArtifactMetadataV1:
            raise RadixSerialArtifactErrorV1(message)
        exact = {
            "schema": _SCHEMA, "profile": _PROFILE, "entry_name": "radix_sort_pass",
            "count_symbol": "s0", "local_size": _LOCAL_SIZE,
            "logical_dispatch_count": 1, "groups": _GROUPS, "shifts": _SHIFTS,
            "bindings": _BINDINGS, "final_key_role": "morton",
            "final_index_role": "prim_index", "zero_data_count_policy": _ZERO_POLICY,
            "uses_barrier": False, "uses_atomic": False, "uses_subgroup": False,
            "synchronization_claim": None, "native_execution_verified": False,
            "performance_verified": False,
        }
        for name, expected in exact.items():
            value = getattr(metadata, name)
            if type(value) is not type(expected) or value != expected:
                raise RadixSerialArtifactErrorV1(message)
        for name in ("glslang_version", "spirv_dis_version", "spirv_cross_version"):
            value = getattr(metadata, name)
            if type(value) is not str or not value or "\x00" in value:
                raise RadixSerialArtifactErrorV1(message)
        for name in (
            "glslang_sha256", "spirv_dis_sha256", "spirv_cross_sha256", "glsl_sha256",
            "spirv_sha256", "spirv_disassembly_sha256", "msl_sha256",
        ):
            value = getattr(metadata, name)
            if type(value) is not str or _HEX64.fullmatch(value) is None:
                raise RadixSerialArtifactErrorV1(message)
    except RadixSerialArtifactErrorV1:
        raise
    except Exception as exc:
        raise RadixSerialArtifactErrorV1(message) from exc


def _validate_translation(glsl: str, disassembly: str, msl: str) -> None:
    message = "invalid radix serial artifact"
    if glsl != _emit_glsl():
        raise RadixSerialArtifactErrorV1(message)
    if any(token in disassembly for token in _FORBIDDEN_SPIRV):
        raise RadixSerialArtifactErrorV1(message)
    if any(token in glsl.lower() or token in msl.lower() for token in _FORBIDDEN_TEXT):
        raise RadixSerialArtifactErrorV1(message)
    if "OpEntryPoint GLCompute" not in disassembly or "LocalSize 64 1 1" not in disassembly:
        raise RadixSerialArtifactErrorV1(message)
    branch = disassembly.find("OpBranchConditional")
    access = disassembly.find("OpAccessChain %_ptr_StorageBuffer", branch)
    msl_guard = msl.find("if (invocation >= ubo.one)")
    msl_access = msl.find(".hist[", msl_guard)
    if branch < 0 or access < branch or "kernel void main0" not in msl or msl_guard < 0 or msl_access < msl_guard:
        raise RadixSerialArtifactErrorV1(message)


def validate_execution_scope_radix_serial_artifact_v1(artifact: object) -> None:
    """Reject any exact type, metadata, integrity, guard, or translation drift."""
    message = "invalid radix serial artifact"
    try:
        if type(artifact) is not RadixSerialArtifactV1:
            raise RadixSerialArtifactErrorV1(message)
        exact_types = {
            "source_id": str, "glsl_source": str, "spirv": bytes,
            "spirv_disassembly": str, "msl_source": str,
            "metadata": RadixSerialArtifactMetadataV1, "metadata_json": str,
        }
        if any(type(getattr(artifact, field.name)) is not exact_types[field.name] for field in fields(artifact)):
            raise RadixSerialArtifactErrorV1(message)
        if artifact.source_id != "execution-scope/radix-serial-v1.rfrk":
            raise RadixSerialArtifactErrorV1(message)
        _validate_metadata(artifact.metadata)
        hashes = {
            "glsl_sha256": _sha(artifact.glsl_source.encode()),
            "spirv_sha256": _sha(artifact.spirv),
            "spirv_disassembly_sha256": _sha(artifact.spirv_disassembly.encode()),
            "msl_sha256": _sha(artifact.msl_source.encode()),
        }
        if any(getattr(artifact.metadata, name) != digest for name, digest in hashes.items()):
            raise RadixSerialArtifactErrorV1(message)
        if artifact.metadata_json != _metadata_json(artifact.metadata):
            raise RadixSerialArtifactErrorV1(message)
        _validate_translation(artifact.glsl_source, artifact.spirv_disassembly, artifact.msl_source)
    except RadixSerialArtifactErrorV1 as exc:
        if str(exc) == message:
            raise
        raise RadixSerialArtifactErrorV1(message) from exc
    except Exception as exc:
        raise RadixSerialArtifactErrorV1(message) from exc


def compile_execution_scope_radix_serial_v1(module: ExecutionScopeModuleV1, workdir: str | Path) -> RadixSerialArtifactV1:
    """Validate the exact canonical radix DispatchFor and compile portable artifacts."""
    validate_execution_scope_module_v1(module)
    if module.source_id != "execution-scope/radix-serial-v1.rfrk" or module.entries[0].name != "radix_sort_pass":
        raise RadixSerialArtifactErrorV1("invalid radix serial module identity")
    if type(workdir) is not str and not isinstance(workdir, Path):
        raise RadixSerialArtifactErrorV1("workdir must be str or Path")
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=True)
    glsl_path = root / "execution_scope_radix_serial_v1.comp"
    spirv_path = root / "execution_scope_radix_serial_v1.spv"
    disassembly_path = root / "execution_scope_radix_serial_v1.spvasm"
    msl_path = root / "execution_scope_radix_serial_v1.msl"
    glsl = _emit_glsl()
    glsl_path.write_text(glsl, encoding="utf-8", newline="\n")
    glslang, spirv_dis, spirv_cross = _tool("glslangValidator"), _tool("spirv-dis"), _tool("spirv-cross")
    _run([str(glslang), "-V", "--target-env", "vulkan1.1", str(glsl_path), "-o", str(spirv_path)], "glslangValidator radix serial")
    _run([str(spirv_dis), str(spirv_path), "-o", str(disassembly_path)], "spirv-dis radix serial")
    _run([str(spirv_cross), "--msl", str(spirv_path), "--output", str(msl_path)], "spirv-cross radix serial")
    spirv = spirv_path.read_bytes()
    disassembly = disassembly_path.read_text(encoding="utf-8")
    msl = msl_path.read_text(encoding="utf-8")
    _validate_translation(glsl, disassembly, msl)
    metadata = RadixSerialArtifactMetadataV1(
        schema=_SCHEMA, profile=_PROFILE, entry_name="radix_sort_pass", count_symbol="s0",
        local_size=_LOCAL_SIZE, logical_dispatch_count=1, groups=_GROUPS, shifts=_SHIFTS,
        bindings=_BINDINGS, final_key_role="morton", final_index_role="prim_index",
        zero_data_count_policy=_ZERO_POLICY,
        glslang_version=_version(glslang, "--version"), glslang_sha256=_sha(glslang.read_bytes()),
        spirv_dis_version=_version(spirv_dis, "--version"), spirv_dis_sha256=_sha(spirv_dis.read_bytes()),
        spirv_cross_version=_version(spirv_cross, "--version", accepted=(0, 1)),
        spirv_cross_sha256=_sha(spirv_cross.read_bytes()),
        glsl_sha256=_sha(glsl.encode()), spirv_sha256=_sha(spirv),
        spirv_disassembly_sha256=_sha(disassembly.encode()), msl_sha256=_sha(msl.encode()),
        uses_barrier=False, uses_atomic=False, uses_subgroup=False,
        synchronization_claim=None, native_execution_verified=False, performance_verified=False,
    )
    return RadixSerialArtifactV1(
        module.source_id, glsl, spirv, disassembly, msl, metadata, _metadata_json(metadata),
    )


class RecordingRadixSerialCPUAdapterV1:
    """Completion adapter for one physical workgroup and invocation-zero serial work."""

    __slots__ = ("_events", "_dispatch_calls", "_physical", "_active", "_padded", "_completed")

    def __init__(self) -> None:
        self._events: list[tuple[object, ...]] = []
        self._dispatch_calls = 0
        self._physical: list[int] = []
        self._active: list[int] = []
        self._padded: list[int] = []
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
    def completed_dispatches(self) -> tuple[tuple[int, int, int], ...]: return tuple(self._completed)

    @staticmethod
    def _phase_order() -> tuple[str, ...]:
        return ("clear", "histogram", "prefix", "scatter")

    @staticmethod
    def _serial_indices(_phase: str, count: int) -> tuple[int, ...]:
        return tuple(range(count))

    @staticmethod
    def _destination(cursor: int, _source: int, _n: int) -> int:
        return cursor

    @staticmethod
    def _write_enabled(_source: int, _n: int) -> bool:
        return True

    def _dispatch(
        self, plan: DispatchPlanV1, n: int,
        hist: list[int], morton: list[int], prefix: list[int], morton_tmp: list[int],
        prim_index_tmp: list[int], prim_index: list[int],
    ) -> tuple[str, tuple[RadixSerialPassRecordV1, ...]]:
        self._dispatch_calls += 1
        self._events.append(("dispatch", plan.groups))
        for invocation in range(plan.groups[0] * plan.local_size[0]):
            self._physical.append(invocation)
            self._events.append(("guard", invocation))
            if invocation >= plan.logical_count:
                self._padded.append(invocation)
                self._events.append(("return", invocation))
            else:
                self._active.append(invocation)
        records: list[RadixSerialPassRecordV1] = []
        key_buffers = (morton, morton_tmp)
        index_buffers = (prim_index, prim_index_tmp)
        for pass_index, shift in enumerate(_SHIFTS):
            source_role, destination_role = pass_index & 1, (pass_index & 1) ^ 1
            keys_in, keys_out = key_buffers[source_role], key_buffers[destination_role]
            indices_in, indices_out = index_buffers[source_role], index_buffers[destination_role]
            destinations: list[int] = []
            exclusive: tuple[int, ...] | None = None
            for phase in self._phase_order():
                self._events.append((phase, shift))
                if phase == "clear":
                    for bin_index in self._serial_indices(phase, 256):
                        hist[bin_index] = 0
                elif phase == "histogram":
                    for source in self._serial_indices(phase, n):
                        digit = (keys_in[source] >> shift) & 0xFF
                        hist[digit] += 1
                elif phase == "prefix":
                    running = 0
                    for bin_index in self._serial_indices(phase, 256):
                        prefix[bin_index] = running
                        running += hist[bin_index]
                    exclusive = tuple(prefix[:256])
                elif phase == "scatter":
                    for source in self._serial_indices(phase, n):
                        digit = (keys_in[source] >> shift) & 0xFF
                        cursor = prefix[digit]
                        destination = self._destination(cursor, source, n)
                        destinations.append(destination)
                        prefix[digit] = cursor + 1
                        if self._write_enabled(source, n) and 0 <= destination < n:
                            keys_out[destination] = keys_in[source]
                            indices_out[destination] = indices_in[source]
                else:
                    raise RadixSerialExecutionErrorV1("invalid radix recording phase")
            if exclusive is None:
                raise RadixSerialExecutionErrorV1("radix recording prefix is incomplete")
            records.append(RadixSerialPassRecordV1(
                shift=shift,
                input_key_role=("morton", "morton_tmp")[source_role],
                output_key_role=("morton", "morton_tmp")[destination_role],
                input_index_role=("prim_index", "prim_index_tmp")[source_role],
                output_index_role=("prim_index", "prim_index_tmp")[destination_role],
                histogram=tuple(hist[:256]), exclusive_prefix=exclusive,
                destinations=tuple(destinations),
                output=tuple(zip(keys_out[:n], indices_out[:n])),
            ))
        self._completed.append(plan.groups)
        self._events.append(("complete", plan.groups))
        return "completed", tuple(records)


def _validate_resources(n: int, resources: tuple[object, ...]) -> tuple[list[int], ...]:
    message = "invalid bounded radix serial resources"
    try:
        if type(resources) is not tuple or len(resources) != 6:
            raise RadixSerialExecutionErrorV1(message)
        if len({id(resource) for resource in resources}) != 6:
            raise RadixSerialExecutionErrorV1(message)
        checked: list[list[int]] = []
        for index, resource in enumerate(resources):
            required = 256 if index in (0, 2) else n
            if (
                type(resource) is not list or len(resource) < required
                or any(type(value) is not int or not 0 <= value <= _U32_MAX for value in resource)
            ):
                raise RadixSerialExecutionErrorV1(message)
            checked.append(resource)
        return tuple(checked)
    except RadixSerialExecutionErrorV1:
        raise
    except Exception as exc:
        raise RadixSerialExecutionErrorV1(message) from exc


def _independent_expected(keys: tuple[int, ...], indices: tuple[int, ...], n: int):
    rows = tuple(zip(keys[:n], indices[:n]))
    expected = []
    for pass_index, shift in enumerate(_SHIFTS):
        histogram = [0] * 256
        for key, _index in rows:
            histogram[(key >> shift) & 0xFF] += 1
        exclusive, running = [], 0
        for amount in histogram:
            exclusive.append(running)
            running += amount
        cursors = exclusive.copy()
        destinations = []
        output: list[tuple[int, int] | None] = [None] * n
        for row in rows:
            digit = (row[0] >> shift) & 0xFF
            destination = cursors[digit]
            destinations.append(destination)
            output[destination] = row
            cursors[digit] += 1
        if any(row is None for row in output):
            raise AssertionError("independent radix oracle failed")
        rows = tuple(row for row in output if row is not None)
        expected.append((
            shift, ("morton", "morton_tmp")[pass_index & 1],
            ("morton", "morton_tmp")[(pass_index & 1) ^ 1],
            ("prim_index", "prim_index_tmp")[pass_index & 1],
            ("prim_index", "prim_index_tmp")[(pass_index & 1) ^ 1],
            tuple(histogram), tuple(exclusive), tuple(destinations), rows, tuple(cursors),
        ))
    return tuple(expected)


def _validate_recording(
    records: object, original_keys: tuple[int, ...], original_indices: tuple[int, ...], n: int,
    staged: tuple[list[int], ...],
) -> None:
    message = "radix recording invariant failed"
    try:
        expected = _independent_expected(original_keys, original_indices, n)
        if type(records) is not tuple or len(records) != 4:
            raise RadixSerialExecutionErrorV1(message)
        for record, oracle in zip(records, expected):
            if type(record) is not RadixSerialPassRecordV1:
                raise RadixSerialExecutionErrorV1(message)
            observed = (
                record.shift, record.input_key_role, record.output_key_role,
                record.input_index_role, record.output_index_role, record.histogram,
                record.exclusive_prefix, record.destinations, record.output,
            )
            if observed != oracle[:9]:
                raise RadixSerialExecutionErrorV1(message)
            if sum(record.histogram) != n or sorted(record.destinations) != list(range(n)):
                raise RadixSerialExecutionErrorV1(message)
            if len(set(record.destinations)) != n or len(record.output) != n:
                raise RadixSerialExecutionErrorV1(message)
        hist, morton, prefix, morton_tmp, prim_tmp, prim = staged
        final = expected[-1][8]
        third = expected[2][8]
        if tuple(zip(morton[:n], prim[:n])) != final:
            raise RadixSerialExecutionErrorV1(message)
        if tuple(zip(morton_tmp[:n], prim_tmp[:n])) != third:
            raise RadixSerialExecutionErrorV1(message)
        if tuple(hist[:256]) != expected[-1][5] or tuple(prefix[:256]) != expected[-1][9]:
            raise RadixSerialExecutionErrorV1(message)
    except RadixSerialExecutionErrorV1:
        raise
    except Exception as exc:
        raise RadixSerialExecutionErrorV1(message) from exc


def execute_execution_scope_radix_serial_v1(
    module: ExecutionScopeModuleV1,
    artifact: RadixSerialArtifactV1,
    data_count: int,
    local_size: tuple[int, int, int],
    hist: list[int],
    morton: list[int],
    prefix: list[int],
    morton_tmp: list[int],
    prim_index_tmp: list[int],
    prim_index: list[int],
    adapter: RecordingRadixSerialCPUAdapterV1,
) -> RadixSerialExecutionV1:
    """Validate, stage, execute exactly once, verify independently, then commit."""
    validate_execution_scope_module_v1(module)
    if type(data_count) is not int or not 0 <= data_count <= _MAX_N:
        raise RadixSerialExecutionErrorV1("data_count must be an exact nonbool u32 int bounded by 256")
    if type(local_size) is not tuple or local_size != _LOCAL_SIZE or any(type(value) is not int for value in local_size):
        raise RadixSerialExecutionErrorV1("local_size must be exactly (64, 1, 1)")
    validate_execution_scope_radix_serial_artifact_v1(artifact)
    if artifact.source_id != module.source_id or artifact.metadata.profile != module.profile:
        raise RadixSerialExecutionErrorV1("artifact and module disagree")
    try:
        plan = plan_dispatch_v1(
            module, 1, local_size,
            (
                artifact.metadata.profile, artifact.metadata.count_symbol,
                artifact.metadata.local_size, 64, _U32_MAX,
                artifact.metadata.logical_dispatch_count,
            ),
        )
    except DispatchPlanningErrorV1 as exc:
        raise RadixSerialExecutionErrorV1("invalid radix serial dispatch plan") from exc
    if plan.groups != _GROUPS:
        raise RadixSerialExecutionErrorV1("invalid radix serial dispatch plan")
    checked = _validate_resources(data_count, (hist, morton, prefix, morton_tmp, prim_index_tmp, prim_index))
    if type(adapter) is not RecordingRadixSerialCPUAdapterV1:
        raise RadixSerialExecutionErrorV1("adapter must be an exact RecordingRadixSerialCPUAdapterV1")

    original_keys, original_indices = tuple(checked[1]), tuple(checked[5])
    staged = tuple(list(resource) for resource in checked)
    try:
        completion, records = adapter._dispatch(plan, data_count, *staged)
        if completion != "completed":
            raise RadixSerialExecutionErrorV1("radix recording did not complete")
        _validate_recording(records, original_keys, original_indices, data_count, staged)
    except RadixSerialExecutionErrorV1:
        raise
    except Exception as exc:
        raise RadixSerialExecutionErrorV1("radix recording invariant failed") from exc
    for destination, source in zip(checked, staged):
        destination[:] = source
    return RadixSerialExecutionV1(plan, records, completion)


__all__ = (
    "RadixSerialArtifactErrorV1", "RadixSerialArtifactMetadataV1",
    "RadixSerialArtifactV1", "RadixSerialExecutionErrorV1",
    "RadixSerialExecutionV1", "RadixSerialPassRecordV1",
    "RecordingRadixSerialCPUAdapterV1", "compile_execution_scope_radix_serial_v1",
    "execute_execution_scope_radix_serial_v1",
    "validate_execution_scope_radix_serial_artifact_v1",
)
