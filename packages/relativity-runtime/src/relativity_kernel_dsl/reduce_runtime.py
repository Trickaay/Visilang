"""Private fail-closed runtime seam for direct Reduce-v1 artifacts.

The module owns external MSL slot observation, per-dispatch result
initialization, count UBO packing, dispatch ordering, and binary32 decoding.
It intentionally has no renderer or NumPy dependency.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
import struct
from typing import Any, Iterable, Mapping

from ._ir_codegen_glsl import (
    DirectBinding,
    DirectReductionDecode,
    DirectReductionMetadata,
    DirectShader,
    DirectUniformParam,
)
from .reduce_v1 import ReduceV1Artifact

_SCHEMA = "relativity.reduce-v1.metadata/v1"
_BUFFER_PATTERN = re.compile(
    r"\b(constant|device)\s+([A-Za-z_][A-Za-z0-9_]*)\s*&[^,\n]*?"
    r"\[\[buffer\((\d+)\)\]\]"
)
_CANONICAL_NAN = struct.unpack("<f", struct.pack("<I", 0x7FC00000))[0]


class ReduceRuntimeError(RuntimeError):
    """A Reduce artifact or adapter operation failed closed."""


@dataclass(frozen=True, slots=True)
class ReduceArtifactIntegrity:
    """Unkeyed exact hashes supplied by a separately trusted caller.

    This record detects artifact substitution only.  Its unkeyed hashes do not
    authenticate provenance or any portable compiler output.
    """

    compiler_route: str
    source_sha256: str
    typed_ir_sha256: str
    metadata_sha256: str
    shader_glsl_sha256: str
    glsl_sha256: str
    spirv_sha256: str
    msl_sha256: str
    provenance_authenticated: bool
    portable_artifacts_authenticated: bool

    def __post_init__(self) -> None:
        if type(self) is not ReduceArtifactIntegrity:
            raise TypeError("integrity record subclasses are unsupported")
        if type(self.compiler_route) is not str or self.compiler_route != "reduce-v1-direct":
            raise TypeError("integrity compiler route must be exact reduce-v1-direct")
        for name in (
            "source_sha256", "typed_ir_sha256", "metadata_sha256", "shader_glsl_sha256",
            "glsl_sha256", "spirv_sha256", "msl_sha256",
        ):
            value = getattr(self, name)
            if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise TypeError(f"integrity {name} must be an exact lowercase SHA-256 hex digest")
        if type(self.provenance_authenticated) is not bool or self.provenance_authenticated is not False:
            raise TypeError("integrity provenance authentication claim must be exact false")
        if (type(self.portable_artifacts_authenticated) is not bool
                or self.portable_artifacts_authenticated is not False):
            raise TypeError("integrity portable-artifact authentication claim must be exact false")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _artifact_integrity(artifact: object) -> ReduceArtifactIntegrity:
    if type(artifact) is not ReduceV1Artifact:
        raise TypeError("integrity sealing requires an exact ReduceV1Artifact")
    if (type(artifact.source) is not str or type(artifact.typed_ir_dump) is not str
            or type(artifact.metadata_json) is not str or type(artifact.glsl_source) is not str
            or type(artifact.spirv) is not bytes or type(artifact.msl_source) is not str
            or type(artifact.shader) is not DirectShader
            or type(artifact.shader.glsl_source) is not str):
        raise TypeError("integrity sealing requires exact immutable artifact fields")
    return ReduceArtifactIntegrity(
        compiler_route="reduce-v1-direct",
        source_sha256=_sha256(artifact.source.encode("utf-8")),
        typed_ir_sha256=_sha256(artifact.typed_ir_dump.encode("utf-8")),
        metadata_sha256=_sha256(artifact.metadata_json.encode("utf-8")),
        shader_glsl_sha256=_sha256(artifact.shader.glsl_source.encode("utf-8")),
        glsl_sha256=_sha256(artifact.glsl_source.encode("utf-8")),
        spirv_sha256=_sha256(artifact.spirv),
        msl_sha256=_sha256(artifact.msl_source.encode("utf-8")),
        provenance_authenticated=False,
        portable_artifacts_authenticated=False,
    )


def seal_reduce_v1_artifact(artifact: ReduceV1Artifact) -> ReduceArtifactIntegrity:
    """Hash one trusted artifact; this unkeyed seal does not authenticate origin."""
    return _artifact_integrity(artifact)


def _validate_integrity(artifact: object, integrity: object) -> None:
    if type(integrity) is not ReduceArtifactIntegrity:
        raise ReduceRuntimeError("integrity must be an exact ReduceArtifactIntegrity record")
    try:
        rebuilt = ReduceArtifactIntegrity(
            integrity.compiler_route, integrity.source_sha256, integrity.typed_ir_sha256,
            integrity.metadata_sha256, integrity.shader_glsl_sha256, integrity.glsl_sha256,
            integrity.spirv_sha256, integrity.msl_sha256,
            integrity.provenance_authenticated, integrity.portable_artifacts_authenticated,
        )
        # Compute observations only; never manufacture or default the caller's
        # separately trusted record at the execution boundary.
        observed = _artifact_integrity(artifact)
    except (AttributeError, TypeError, ValueError) as exc:
        raise ReduceRuntimeError(f"invalid artifact integrity record: {exc}") from exc
    if rebuilt != integrity or observed != integrity:
        raise ReduceRuntimeError("artifact integrity mismatch")


ScalarOrTuple = float | tuple[float, ...]


@dataclass(frozen=True, slots=True)
class ReduceDecodedValue:
    name: str
    value: ScalarOrTuple
    storage_slot: int

    def __post_init__(self) -> None:
        if type(self) is not ReduceDecodedValue:
            raise TypeError("ReduceDecodedValue subclasses are unsupported")
        if type(self.name) is not str or not self.name:
            raise TypeError("decoded value name must be exact non-empty str")
        if type(self.storage_slot) is not int or self.storage_slot < 0:
            raise TypeError("decoded value slot must be an exact nonnegative int")
        if type(self.value) is not float and not (
            type(self.value) is tuple and self.value and all(type(v) is float for v in self.value)
        ):
            raise TypeError("decoded value must be an exact float or nonempty tuple of exact floats")


@dataclass(frozen=True, slots=True)
class ReduceV1Plan:
    storage_slots: tuple[tuple[str, int], ...]
    uniform_slot: int
    groups: tuple[int, int, int]

    def __post_init__(self) -> None:
        if type(self) is not ReduceV1Plan:
            raise TypeError("ReduceV1Plan subclasses are unsupported")
        if type(self.storage_slots) is not tuple or any(
            type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str
            or not pair[0] or type(pair[1]) is not int or pair[1] < 0
            for pair in self.storage_slots
        ):
            raise TypeError("storage slots must be immutable exact name/slot pairs")
        if type(self.uniform_slot) is not int or self.uniform_slot < 0:
            raise TypeError("uniform slot must be an exact nonnegative int")
        if (type(self.groups) is not tuple or len(self.groups) != 3
                or any(type(v) is not int or v < 0 for v in self.groups)):
            raise TypeError("groups must be an immutable nonnegative integer triple")


@dataclass(frozen=True, slots=True)
class ReduceV1Execution:
    values: tuple[ReduceDecodedValue, ...]
    storage_slots: tuple[tuple[str, int], ...]
    uniform_slot: int
    groups: tuple[int, int, int]
    dispatched: bool

    def __post_init__(self) -> None:
        if type(self) is not ReduceV1Execution:
            raise TypeError("ReduceV1Execution subclasses are unsupported")
        if type(self.values) is not tuple or any(type(v) is not ReduceDecodedValue for v in self.values):
            raise TypeError("values must be a tuple of exact immutable decoded records")
        if type(self.storage_slots) is not tuple or any(
            type(pair) is not tuple or len(pair) != 2 or type(pair[0]) is not str
            or not pair[0] or type(pair[1]) is not int or pair[1] < 0
            for pair in self.storage_slots
        ):
            raise TypeError("storage slots must be immutable exact name/slot pairs")
        if type(self.uniform_slot) is not int or self.uniform_slot < 0:
            raise TypeError("uniform slot must be an exact nonnegative int")
        if (type(self.groups) is not tuple or len(self.groups) != 3
                or any(type(v) is not int or v < 0 for v in self.groups)):
            raise TypeError("groups must be an immutable nonnegative integer triple")
        if type(self.dispatched) is not bool:
            raise TypeError("dispatched must be exact bool")

    @property
    def named_values(self) -> tuple[tuple[str, ScalarOrTuple], ...]:
        return tuple((item.name, item.value) for item in self.values)

    @property
    def plan(self) -> ReduceV1Plan:
        return ReduceV1Plan(self.storage_slots, self.uniform_slot, self.groups)


def _json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ReduceRuntimeError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(token: str):
    raise ReduceRuntimeError(f"nonfinite JSON constant: {token}")


def _metadata_document(shader: DirectShader) -> dict[str, Any]:
    bindings = []
    for binding in shader.bindings:
        reduction = binding.reduction
        reduction_document = None
        if reduction is not None:
            decode = reduction.decode
            reduction_document = {
                "logical_type": reduction.logical_type,
                "operator": reduction.operator,
                "identity_lanes": list(reduction.identity_lanes),
                "scope": reduction.scope,
                "ordering": reduction.ordering,
                "initialization": reduction.initialization,
                "access": reduction.access,
                "synchronization": reduction.synchronization,
                "encoding": reduction.encoding,
                "lane_count": reduction.lane_count,
                "byte_size": reduction.byte_size,
                "initial_bytes": reduction.initial_bytes.hex(),
                "source_binding": reduction.source_binding,
                "translated_slot": reduction.translated_slot,
                "decode": {
                    "encoding": decode.encoding,
                    "logical_type": decode.logical_type,
                    "lane_count": decode.lane_count,
                    "byte_size": decode.byte_size,
                    "byte_order": decode.byte_order,
                    "result": decode.result,
                },
            }
        identity = list(binding.identity) if type(binding.identity) is tuple else binding.identity
        bindings.append({
            "name": binding.name,
            "kind": binding.kind,
            "binding": binding.binding,
            "mode": binding.mode,
            "element_type": binding.elem_type,
            "struct_name": binding.struct_name,
            "combine_operator": binding.combine_op,
            "identity": identity,
            "reduction": reduction_document,
        })
    return {
        "schema": _SCHEMA,
        "name": shader.name,
        "stage": shader.stage,
        "dispatch_parameter": shader.dispatch_param,
        "local_size": shader.local_size,
        "uniform_parameters": [{"name": p.name, "type": p.type} for p in shader.uniform_params],
        "bindings": bindings,
    }


def _revalidate_shader(shader: object) -> DirectShader:
    if type(shader) is not DirectShader:
        raise ReduceRuntimeError("artifact shader must be exact immutable DirectShader")
    try:
        rebuilt_bindings = []
        for binding in shader.bindings:
            if type(binding) is not DirectBinding:
                raise TypeError("non-exact binding")
            reduction = binding.reduction
            rebuilt_reduction = None
            if reduction is not None:
                if type(reduction) is not DirectReductionMetadata or type(reduction.decode) is not DirectReductionDecode:
                    raise TypeError("non-exact reduction metadata")
                decode = DirectReductionDecode(
                    reduction.decode.encoding, reduction.decode.logical_type,
                    reduction.decode.lane_count, reduction.decode.byte_size,
                    reduction.decode.byte_order, reduction.decode.result,
                )
                rebuilt_reduction = DirectReductionMetadata(
                    reduction.logical_type, reduction.operator, reduction.identity_lanes,
                    reduction.scope, reduction.ordering, reduction.initialization,
                    reduction.access, reduction.synchronization, reduction.encoding,
                    reduction.lane_count, reduction.byte_size, reduction.initial_bytes,
                    reduction.source_binding, reduction.translated_slot, decode,
                )
            rebuilt_bindings.append(DirectBinding(
                binding.name, binding.kind, binding.binding, binding.mode,
                binding.elem_type, binding.struct_name, binding.combine_op,
                binding.identity, rebuilt_reduction,
            ))
        rebuilt_uniforms = tuple(
            DirectUniformParam(param.name, param.type) for param in shader.uniform_params
        )
        rebuilt = DirectShader(
            shader.name, shader.stage, shader.glsl_source, tuple(rebuilt_bindings),
            rebuilt_uniforms, shader.dispatch_param, shader.local_size,
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ReduceRuntimeError(f"malformed or mutable shader metadata: {exc}") from exc
    if rebuilt != shader:
        raise ReduceRuntimeError("shader metadata does not round-trip exactly")
    return shader


def _validate_artifact(artifact: object) -> tuple[DirectShader, tuple[tuple[str, int], ...], int]:
    if type(artifact) is not ReduceV1Artifact:
        raise ReduceRuntimeError("artifact must be exact immutable ReduceV1Artifact")
    if (type(artifact.source) is not str or not artifact.source
            or type(artifact.typed_ir_dump) is not str
            or type(artifact.metadata_json) is not str
            or type(artifact.glsl_source) is not str
            or type(artifact.spirv) is not bytes or not artifact.spirv
            or type(artifact.msl_source) is not str):
        raise ReduceRuntimeError("artifact fields must retain their exact immutable schema")
    shader = _revalidate_shader(artifact.shader)
    if shader.stage != "compute" or shader.glsl_source != artifact.glsl_source:
        raise ReduceRuntimeError("artifact and compute shader cross-fields disagree")
    try:
        document = json.loads(
            artifact.metadata_json, object_pairs_hook=_json_pairs,
            parse_constant=_reject_constant,
        )
    except ReduceRuntimeError:
        raise
    except (TypeError, ValueError, UnicodeError) as exc:
        raise ReduceRuntimeError(f"malformed reduction metadata JSON: {exc}") from exc
    if type(document) is not dict or document != _metadata_document(shader):
        raise ReduceRuntimeError("artifact metadata does not exactly match shader records and schema")

    observed = [
        (qualifier, type_name, int(slot))
        for qualifier, type_name, slot in _BUFFER_PATTERN.findall(artifact.msl_source)
    ]
    slots = [slot for _, _, slot in observed]
    if not slots:
        raise ReduceRuntimeError("MSL exposes no buffer slots")
    if len(slots) != len(set(slots)):
        raise ReduceRuntimeError("MSL buffer slots are duplicate")
    if sorted(slots) != list(range(len(slots))):
        raise ReduceRuntimeError("MSL buffer slots are noncontiguous or missing")
    constants = [slot for qualifier, _, slot in observed if qualifier == "constant"]
    devices = [(type_name, slot) for qualifier, type_name, slot in observed if qualifier == "device"]
    if len(shader.uniform_params) != 1 or len(constants) != 1:
        raise ReduceRuntimeError("Reduce runtime requires exactly one externally observed MSL uniform slot")
    if len(devices) != len(shader.bindings):
        raise ReduceRuntimeError("MSL storage slot count disagrees with logical bindings")
    binding_by_struct = {binding.struct_name: binding for binding in shader.bindings}
    if len(binding_by_struct) != len(shader.bindings) or set(type_name for type_name, _ in devices) != set(binding_by_struct):
        raise ReduceRuntimeError("MSL storage struct names disagree with logical bindings")
    storage_slots = tuple(
        (binding_by_struct[type_name].name, slot)
        for type_name, slot in sorted(devices, key=lambda item: item[1])
    )
    return shader, storage_slots, constants[0]


def _logical_buffers(buffers: object, expected_names: tuple[str, ...]) -> dict[str, Any]:
    if isinstance(buffers, Mapping):
        pairs: Iterable[tuple[Any, Any]] = buffers.items()
    else:
        try:
            pairs = iter(buffers)  # type: ignore[arg-type]
        except TypeError as exc:
            raise ReduceRuntimeError("buffers must be a mapping or iterable of name/buffer pairs") from exc
    result: dict[str, Any] = {}
    try:
        for pair in pairs:
            if type(pair) not in (tuple, list) or len(pair) != 2 or type(pair[0]) is not str:
                raise ReduceRuntimeError("each logical buffer entry must be an exact name/buffer pair")
            name, handle = pair
            if name in result:
                raise ReduceRuntimeError(f"duplicate logical buffer: {name}")
            result[name] = handle
    except ReduceRuntimeError:
        raise
    except Exception as exc:
        raise ReduceRuntimeError(f"malformed logical buffers: {exc}") from exc
    if set(result) != set(expected_names) or len(result) != len(expected_names):
        missing = sorted(set(expected_names) - set(result))
        extra = sorted(set(result) - set(expected_names))
        raise ReduceRuntimeError(f"logical buffers mismatch; missing={missing}, extra={extra}")
    return result


def _decode_lanes(data: bytes, decode: DirectReductionDecode) -> tuple[float, ...]:
    if type(data) is not bytes or len(data) != decode.byte_size:
        raise ReduceRuntimeError("short or malformed reduction readback")
    words = struct.unpack("<" + "I" * decode.lane_count, data)
    values = []
    for word in words:
        if decode.encoding == "float_flip_u32_lanes":
            word ^= 0x80000000 if word & 0x80000000 else 0xFFFFFFFF
        elif decode.encoding != "raw_f32_u32_lanes":
            raise ReduceRuntimeError("unsupported reduction decode encoding")
        value = struct.unpack("<f", struct.pack("<I", word))[0]
        values.append(_CANONICAL_NAN if math_isnan(value) else value)
    return tuple(values)


def math_isnan(value: float) -> bool:
    return value != value


def execute_reduce_v1(artifact: ReduceV1Artifact, count: int, buffers: object,
                      adapter: object, *, integrity: ReduceArtifactIntegrity) -> ReduceV1Execution:
    """Validate a caller-trusted unkeyed seal, then initialize, dispatch, and decode."""
    _validate_integrity(artifact, integrity)
    shader, storage_slots, uniform_slot = _validate_artifact(artifact)
    if type(count) is not int:
        raise TypeError("count must be an exact int (bool is unsupported)")
    uniform = shader.uniform_params[0]
    if uniform.name != shader.dispatch_param or uniform.type not in ("i32", "u32"):
        raise ReduceRuntimeError("dispatch parameter must be the sole exact i32/u32 uniform")
    maximum = 0x7FFFFFFF if uniform.type == "i32" else 0xFFFFFFFF
    if count < 0:
        raise ValueError("count must be nonnegative")
    if count > maximum:
        raise OverflowError(f"count overflows {uniform.type}")

    logical = _logical_buffers(buffers, tuple(binding.name for binding in shader.bindings))
    reductions = tuple(binding for binding in shader.bindings if binding.reduction is not None)
    result_names = {binding.name for binding in reductions}
    for result_name in result_names:
        result_handle = logical[result_name]
        if any(
            other_name != result_name and other_handle is result_handle
            for other_name, other_handle in logical.items()
        ):
            raise ReduceRuntimeError("aliased result buffers are unsupported")
    for method in ("upload", "dispatch", "download"):
        if not callable(getattr(adapter, method, None)):
            raise ReduceRuntimeError(f"adapter is missing callable {method}")

    # This complete loop is deliberately separated from dispatch: a failed
    # initialization can never produce a partial dispatch.
    for binding in reductions:
        try:
            adapter.upload(logical[binding.name], binding.reduction.initial_bytes)
        except Exception as exc:
            raise ReduceRuntimeError(f"result upload failed for {binding.name}: {exc}") from exc

    groups_x = (count + shader.local_size - 1) // shader.local_size
    groups = (groups_x, 1, 1)
    uniform_bytes = struct.pack("<i" if uniform.type == "i32" else "<I", count)
    ordered_buffers = tuple(logical[name] for name, _ in storage_slots)
    dispatched = count > 0
    if dispatched:
        try:
            adapter.dispatch(ordered_buffers, uniform_bytes, groups)
        except Exception as exc:
            raise ReduceRuntimeError(f"dispatch failed: {exc}") from exc

    slot_by_name = dict(storage_slots)
    values = []
    for binding in reductions:
        reduction = binding.reduction
        try:
            raw = adapter.download(logical[binding.name], reduction.byte_size)
        except Exception as exc:
            raise ReduceRuntimeError(f"download failed for {binding.name}: {exc}") from exc
        if type(raw) is not bytes:
            raise ReduceRuntimeError(f"download for {binding.name} must return exact bytes")
        lanes = _decode_lanes(raw, reduction.decode)
        value: ScalarOrTuple = lanes[0] if reduction.logical_type == "f32" else lanes
        values.append(ReduceDecodedValue(binding.name, value, slot_by_name[binding.name]))
    return ReduceV1Execution(tuple(values), storage_slots, uniform_slot, groups, dispatched)


__all__ = (
    "ReduceArtifactIntegrity", "ReduceDecodedValue", "ReduceRuntimeError", "ReduceV1Execution",
    "ReduceV1Plan", "execute_reduce_v1", "seal_reduce_v1_artifact",
)
