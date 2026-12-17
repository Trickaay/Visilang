"""Independent, fail-closed TypedIR to portable GLSL backend for POC0.

The backend consumes only the validated immutable IR graph.  It neither
reconstructs source nodes nor delegates to another emission path.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from . import _ir_model as M
from ._ir_validation import validate_module

LOCAL_SIZE = 64
_SUPPORTED_CAPABILITIES = ("poc0", "legacy_fold")
_REDUCE_CAPABILITIES = ("poc0", "reduce_region_unordered_v1")
_SCAN_CAPABILITIES = ("poc0", "scan_region_u32_add_v1")
_COMPACT_CAPABILITIES = ("poc0", "compact_region_u32_nonzero_v1")
_ARTIFACT_TYPES = frozenset(("bool", "i32", "u32", "f32", "vec2", "vec3", "vec4"))
_RESOURCE_TYPES = _ARTIFACT_TYPES - {"bool"}

# GLSL 4.50 section 3.6.  Keep this explicit rather than relying on a host
# language lexer: these are precisely the current and future-reserved tokens.
GLSL_450_RESERVED_WORDS = frozenset("""
attribute const uniform varying buffer shared coherent volatile restrict readonly writeonly
atomic_uint layout centroid flat smooth noperspective patch sample break continue do for while
switch case default if else subroutine in out inout float double int void bool true false invariant
precise discard return mat2 mat3 mat4 dmat2 dmat3 dmat4 mat2x2 mat2x3 mat2x4 dmat2x2 dmat2x3
dmat2x4 mat3x2 mat3x3 mat3x4 dmat3x2 dmat3x3 dmat3x4 mat4x2 mat4x3 mat4x4 dmat4x2 dmat4x3
dmat4x4 vec2 vec3 vec4 ivec2 ivec3 ivec4 bvec2 bvec3 bvec4 dvec2 dvec3 dvec4 uint uvec2
uvec3 uvec4 lowp mediump highp precision sampler1D sampler2D sampler3D samplerCube
sampler1DShadow sampler2DShadow samplerCubeShadow sampler1DArray sampler2DArray
sampler1DArrayShadow sampler2DArrayShadow isampler1D isampler2D isampler3D isamplerCube
isampler1DArray isampler2DArray usampler1D usampler2D usampler3D usamplerCube usampler1DArray
usampler2DArray sampler2DRect sampler2DRectShadow isampler2DRect usampler2DRect samplerBuffer
isamplerBuffer usamplerBuffer sampler2DMS isampler2DMS usampler2DMS sampler2DMSArray
isampler2DMSArray usampler2DMSArray samplerCubeArray samplerCubeArrayShadow isamplerCubeArray
usamplerCubeArray image1D iimage1D uimage1D image2D iimage2D uimage2D image3D iimage3D uimage3D
image2DRect iimage2DRect uimage2DRect imageCube iimageCube uimageCube imageBuffer iimageBuffer
uimageBuffer image1DArray iimage1DArray uimage1DArray image2DArray iimage2DArray uimage2DArray
imageCubeArray iimageCubeArray uimageCubeArray image2DMS iimage2DMS uimage2DMS image2DMSArray
iimage2DMSArray uimage2DMSArray struct common partition active asm class union enum typedef template
this resource goto inline noinline public static extern external interface long short half fixed unsigned
superp input output hvec2 hvec3 hvec4 fvec2 fvec3 fvec4 sampler3DRect filter sizeof cast namespace using
""".split())

# Section 8 names are not keywords, but user declarations can collide with
# predeclared overload sets.  The direct backend never emits user declarations
# under any core 4.50 built-in function spelling.
GLSL_450_BUILTIN_NAMES = frozenset("""
radians degrees sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh pow exp log exp2 log2
sqrt inversesqrt abs sign floor trunc round roundEven ceil fract mod modf min max clamp mix step
smoothstep isnan isinf floatBitsToInt floatBitsToUint intBitsToFloat uintBitsToFloat fma frexp ldexp
packUnorm2x16 packSnorm2x16 packUnorm4x8 packSnorm4x8 unpackUnorm2x16 unpackSnorm2x16
unpackUnorm4x8 unpackSnorm4x8 packHalf2x16 unpackHalf2x16 packDouble2x32 unpackDouble2x32 length
distance dot cross normalize faceforward reflect refract matrixCompMult outerProduct transpose determinant
inverse lessThan lessThanEqual greaterThan greaterThanEqual equal notEqual any all not uaddCarry usubBorrow
umulExtended imulExtended bitfieldExtract bitfieldInsert bitfieldReverse bitCount findLSB findMSB
textureSize textureQueryLod textureQueryLevels textureSamples texture textureProj textureLod textureOffset
texture1D texture2D texture3D textureCube
texelFetch texelFetchOffset textureProjOffset textureLodOffset textureProjLod textureProjLodOffset
textureGrad textureGradOffset textureProjGrad textureProjGradOffset textureGather textureGatherOffset
textureGatherOffsets atomicCounterIncrement atomicCounterDecrement atomicCounter atomicAdd atomicMin
atomicMax atomicAnd atomicOr atomicXor atomicExchange atomicCompSwap imageSize imageSamples imageLoad
imageStore imageAtomicAdd imageAtomicMin imageAtomicMax imageAtomicAnd imageAtomicOr imageAtomicXor
imageAtomicExchange imageAtomicCompSwap dFdx dFdy fwidth dFdxFine dFdyFine fwidthFine dFdxCoarse
dFdyCoarse fwidthCoarse interpolateAtCentroid interpolateAtSample interpolateAtOffset noise1 noise2
noise3 noise4 EmitStreamVertex EndStreamPrimitive EmitVertex EndPrimitive barrier memoryBarrier
memoryBarrierAtomicCounter memoryBarrierBuffer memoryBarrierShared memoryBarrierImage groupMemoryBarrier
anyInvocation allInvocations allInvocationsEqual
""".split())

_BACKEND_EXACT_NAMES = frozenset(("main", "UBO", "ubo", "FragColor"))
_IDENTIFIER_PREFIX = "_relativity_user_"
_TYPE = {
    M.TypeKind.BOOL: "bool", M.TypeKind.I32: "int", M.TypeKind.U32: "uint",
    M.TypeKind.F32: "float", M.TypeKind.VEC2: "vec2", M.TypeKind.VEC3: "vec3",
    M.TypeKind.VEC4: "vec4", M.TypeKind.IVEC2: "ivec2", M.TypeKind.VOID: "void",
}
_FLOAT_FLIP_HELPERS = """\
uint _relativity_float_flip(float f) {
    uint bits = floatBitsToUint(f);
    uint mask = -int(bits >> 31) | 0x80000000u;
    return bits ^ mask;
}
float _relativity_float_unflip(uint bits) {
    uint mask = ((bits >> 31) - 1u) | 0x80000000u;
    return uintBitsToFloat(bits ^ mask);
}
"""

_WRAP_INDEX_HELPER = """\
int _relativity_wrap_index(int index, int width) {
    if (index >= 0) return index % width;
    return (width - 1) - ((-1 - index) % width);
}
"""


class DirectGLSLError(ValueError):
    """The supplied IR cannot be emitted by the bounded direct backend."""


def _is_ascii_identifier(name: str) -> bool:
    return (bool(name) and len(name) <= 1024 and
            (name[0] == "_" or "A" <= name[0] <= "Z" or "a" <= name[0] <= "z") and
            all(ch == "_" or "A" <= ch <= "Z" or "a" <= ch <= "z" or "0" <= ch <= "9"
                for ch in name[1:]))


def _identifier_is_reserved(name: str) -> bool:
    return (name in GLSL_450_RESERVED_WORDS or name in GLSL_450_BUILTIN_NAMES or
            name in _BACKEND_EXACT_NAMES or name.startswith("gl_") or
            name.startswith("_relativity_") or "__" in name)


def _mapped_identifier(logical: str) -> str:
    candidate = _IDENTIFIER_PREFIX + logical
    if "__" in candidate:
        payload = "_".join(f"{ord(ch):02x}" for ch in logical)
        candidate = _IDENTIFIER_PREFIX + "x" + payload
    return candidate


def _is_mapped_form(actual: str, logical: str) -> bool:
    base = _mapped_identifier(logical)
    if actual == base:
        return True
    suffix = actual[len(base):] if actual.startswith(base) else ""
    return suffix.startswith("_") and suffix[1:].isdigit() and int(suffix[1:]) >= 2


class _IdentifierMap:
    """Deterministic, injective identifier allocation for one emitted shader."""

    def __init__(self) -> None:
        self.used = set(_BACKEND_EXACT_NAMES)
        self.scoped_used: dict[object, set[str]] = {}
        self.names: dict[object, str] = {}

    @staticmethod
    def preferred(logical: str) -> str:
        if not _is_ascii_identifier(logical):
            raise DirectGLSLError(f"unrepresentable GLSL identifier {logical!r}")
        candidate = _mapped_identifier(logical) if _identifier_is_reserved(logical) else logical
        if len(candidate) > 1024:
            raise DirectGLSLError(f"unrepresentable GLSL identifier {logical!r}: mapped name is too long")
        return candidate

    def allocate(self, key: object, logical: str) -> str:
        if key in self.names:
            return self.names[key]
        preferred = self.preferred(logical)
        candidate = preferred
        suffix = 2
        if candidate in self.used:
            mapped_base = preferred if preferred.startswith(_IDENTIFIER_PREFIX) else _mapped_identifier(preferred)
            candidate = mapped_base
            while candidate in self.used:
                candidate = f"{mapped_base}_{suffix}"
                suffix += 1
        if len(candidate) > 1024:
            raise DirectGLSLError(f"unrepresentable GLSL identifier {logical!r}: collision suffix is too long")
        self.used.add(candidate)
        self.names[key] = candidate
        return candidate

    def allocate_scoped(self, key: object, logical: str, namespace: object) -> str:
        if key in self.names:
            return self.names[key]
        used = self.scoped_used.setdefault(namespace, set(self.used))
        preferred = self.preferred(logical)
        candidate = preferred
        suffix = 2
        if candidate in used:
            mapped_base = preferred if preferred.startswith(_IDENTIFIER_PREFIX) else _mapped_identifier(preferred)
            candidate = mapped_base
            while candidate in used:
                candidate = f"{mapped_base}_{suffix}"
                suffix += 1
        if len(candidate) > 1024:
            raise DirectGLSLError(f"unrepresentable GLSL identifier {logical!r}: collision suffix is too long")
        used.add(candidate)
        self.names[key] = candidate
        return candidate

    def get(self, key: object) -> str:
        try:
            return self.names[key]
        except KeyError as exc:
            raise DirectGLSLError("internal direct GLSL identifier was not allocated") from exc

    def fresh_generated(self, base: str, namespace: object) -> str:
        used = self.scoped_used.setdefault(namespace, set(self.used))
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        if not _is_ascii_identifier(candidate):
            raise DirectGLSLError("generated GLSL identifier is unrepresentable")
        used.add(candidate)
        return candidate


@dataclass(frozen=True, slots=True)
class DirectUniformParam:
    name: str
    type: str

    def __post_init__(self) -> None:
        if type(self) is not DirectUniformParam:
            raise TypeError("DirectUniformParam subclasses are unsupported")
        _require_text(self.name, "uniform name")
        if type(self.type) is not str or self.type not in _ARTIFACT_TYPES:
            raise TypeError("uniform type must be an exact represented type string")


@dataclass(frozen=True, slots=True)
class DirectReductionDecode:
    encoding: str
    logical_type: str
    lane_count: int
    byte_size: int
    byte_order: str
    result: str

    def __post_init__(self) -> None:
        if type(self) is not DirectReductionDecode:
            raise TypeError("DirectReductionDecode subclasses are unsupported")
        if type(self.encoding) is not str or self.encoding not in (
                "float_flip_u32_lanes", "raw_f32_u32_lanes"):
            raise ValueError("decode encoding is unsupported")
        expected_lanes = {"f32": 1, "vec2": 2, "vec3": 3, "vec4": 4}
        if type(self.logical_type) is not str or self.logical_type not in expected_lanes:
            raise TypeError("decode logical type must be exact f32/vec2/vec3/vec4")
        if type(self.lane_count) is not int or self.lane_count != expected_lanes[self.logical_type]:
            raise TypeError("decode lane count must exactly match logical type")
        if type(self.byte_size) is not int or self.byte_size != self.lane_count * 4:
            raise TypeError("decode byte size must be four bytes per lane")
        if self.byte_order != "little" or type(self.byte_order) is not str:
            raise ValueError("decode byte order must be exact 'little'")
        if self.result != "f32_lanes" or type(self.result) is not str:
            raise ValueError("decode result must be exact 'f32_lanes'")


@dataclass(frozen=True, slots=True)
class DirectReductionMetadata:
    logical_type: str
    operator: str
    identity_lanes: tuple[str, ...]
    scope: str
    ordering: str
    initialization: str
    access: str
    synchronization: str
    encoding: str
    lane_count: int
    byte_size: int
    initial_bytes: bytes
    source_binding: int
    translated_slot: None
    decode: DirectReductionDecode

    def __post_init__(self) -> None:
        if type(self) is not DirectReductionMetadata:
            raise TypeError("DirectReductionMetadata subclasses are unsupported")
        expected_lanes = {"f32": 1, "vec2": 2, "vec3": 3, "vec4": 4}
        if type(self.logical_type) is not str or self.logical_type not in expected_lanes:
            raise TypeError("reduction logical type must be exact f32/vec2/vec3/vec4")
        if type(self.operator) is not str or self.operator not in ("min", "max", "add"):
            raise ValueError("reduction operator is unsupported")
        if type(self.identity_lanes) is not tuple or any(
                type(lane) is not str for lane in self.identity_lanes):
            raise TypeError("reduction identity lanes must be an exact tuple of strings")
        if type(self.lane_count) is not int or self.lane_count != expected_lanes[self.logical_type]:
            raise TypeError("reduction lane count must exactly match logical type")
        expected_identity = {"min": "+inf", "max": "-inf", "add": "0.0"}[self.operator]
        if self.identity_lanes != (expected_identity,) * self.lane_count:
            raise ValueError("reduction identity lanes do not match operator and logical type")
        constants = (
            ("scope", self.scope, "dispatch"),
            ("ordering", self.ordering, "unordered"),
            ("initialization", self.initialization, "host-per-dispatch"),
            ("access", self.access, "readwrite"),
            ("synchronization", self.synchronization, "atomic"),
        )
        for label, value, expected in constants:
            if type(value) is not str or value != expected:
                raise ValueError(f"reduction {label} must be exact {expected!r}")
        expected_encoding = ("raw_f32_u32_lanes" if self.operator == "add"
                             else "float_flip_u32_lanes")
        if type(self.encoding) is not str or self.encoding != expected_encoding:
            raise ValueError("reduction encoding does not match operator")
        if type(self.byte_size) is not int or self.byte_size != self.lane_count * 4:
            raise TypeError("reduction byte size must be four bytes per lane")
        if type(self.initial_bytes) is not bytes:
            raise TypeError("reduction initial bytes must be exact immutable bytes")
        word = {"min": bytes.fromhex("000080ff"),
                "max": bytes.fromhex("ffff7f00"),
                "add": bytes.fromhex("00000000")}[self.operator]
        if self.initial_bytes != word * self.lane_count:
            raise ValueError("reduction initial bytes do not match operator and lane count")
        if type(self.source_binding) is not int or self.source_binding < 0:
            raise TypeError("reduction source binding must be an exact nonnegative int")
        if self.translated_slot is not None:
            raise ValueError("translated slot must remain None before translation")
        if type(self.decode) is not DirectReductionDecode:
            raise TypeError("reduction decode must be an exact DirectReductionDecode")
        if (self.decode.encoding != self.encoding or
                self.decode.logical_type != self.logical_type or
                self.decode.lane_count != self.lane_count or
                self.decode.byte_size != self.byte_size):
            raise ValueError("reduction decode descriptor disagrees with metadata")


@dataclass(frozen=True, slots=True)
class DirectBinding:
    name: str
    kind: str
    binding: int
    mode: str
    elem_type: str
    struct_name: str = ""
    combine_op: str | None = None
    identity: float | tuple[float, ...] | str | None = None
    reduction: DirectReductionMetadata | None = None

    def __post_init__(self) -> None:
        if type(self) is not DirectBinding:
            raise TypeError("DirectBinding subclasses are unsupported")
        _require_text(self.name, "binding name")
        if type(self.kind) is not str or self.kind not in ("field", "fold", "reduction"):
            raise TypeError("binding kind must be exact 'field', 'fold', or 'reduction'")
        if type(self.binding) is not int or self.binding < 0:
            raise TypeError("binding index must be an exact nonnegative int")
        if type(self.mode) is not str or self.mode not in ("readonly", "readwrite"):
            raise TypeError("binding mode must be exact 'readonly' or 'readwrite'")
        if type(self.elem_type) is not str or self.elem_type not in _RESOURCE_TYPES:
            raise TypeError("binding element type must be an exact represented resource type string")
        _require_text(self.struct_name, "binding struct name")
        if not _is_ascii_identifier(self.struct_name) or "__" in self.struct_name:
            raise ValueError("binding struct name must be a represented GLSL identifier")
        if self.combine_op is not None and type(self.combine_op) is not str:
            raise TypeError("combine operator must be an exact string or None")
        if self.identity is not None and self.kind != "reduction":
            if type(self.identity) is float:
                values = (self.identity,)
            elif type(self.identity) is tuple and all(type(x) is float for x in self.identity):
                values = self.identity
            else:
                raise TypeError("identity must be an exact float, tuple of exact floats, or None")
            if not values or not all(isfinite(x) for x in values):
                raise ValueError("identity values must be nonempty and finite")
        if self.kind == "field":
            expected_struct = _struct_name(self.name)
            if ((self.struct_name != expected_struct and
                 not _is_mapped_form(self.struct_name, expected_struct)) or
                    self.combine_op is not None or self.identity is not None or
                    self.reduction is not None):
                raise ValueError("field binding metadata is inconsistent")
        elif self.kind == "fold":
            expected_struct = _fold_struct_name(self.name)
            if (self.mode != "readwrite" or
                    (self.struct_name != expected_struct and
                     not _is_mapped_form(self.struct_name, expected_struct)) or
                    self.elem_type not in ("f32", "vec3") or
                    self.combine_op not in ("min", "max", "+") or
                    self.reduction is not None):
                raise ValueError("fold binding metadata is inconsistent")
            width = 1 if self.elem_type == "f32" else 3
            if width == 1 and type(self.identity) is not float:
                raise TypeError("scalar fold identity must be an exact float")
            if width > 1 and (type(self.identity) is not tuple or len(self.identity) != width):
                raise TypeError("vector fold identity must be an exact-width tuple")
            expected = {"min": 1e30, "max": -1e30, "+": 0.0}[self.combine_op]
            values = (self.identity,) if width == 1 else self.identity
            assert values is not None
            if any(value.hex() != expected.hex() for value in values):
                raise ValueError("fold identity does not match its operator")
        else:
            expected_struct = _fold_struct_name(self.name)
            expected_identity = {"min": "+inf", "max": "-inf", "add": "0.0"}
            if (self.mode != "readwrite" or self.elem_type not in ("f32", "vec2", "vec3", "vec4") or
                    (self.struct_name != expected_struct and
                     not _is_mapped_form(self.struct_name, expected_struct)) or
                    self.combine_op not in expected_identity or
                    type(self.identity) is not str or
                    self.identity != expected_identity[self.combine_op] or
                    type(self.reduction) is not DirectReductionMetadata):
                raise ValueError("reduction binding metadata is inconsistent")
            if (self.reduction.logical_type != self.elem_type or
                    self.reduction.operator != self.combine_op or
                    self.reduction.identity_lanes[0] != self.identity or
                    self.reduction.source_binding != self.binding):
                raise ValueError("reduction binding and initialization metadata disagree")


@dataclass(frozen=True, slots=True)
class DirectImageBinding:
    """A 2D storage image binding, in its own table (kept separate from the
    std430 buffer `DirectBinding`s, mirroring how a Vulkan/Metal binder lays
    sampler/image tables out apart from the buffer table)."""
    name: str
    descriptor_set: int   # read-only -> 0, read/write -> 1 (compute convention)
    binding: int          # per-set slot; 0 for a single image in its set
    mode: str             # "readonly" | "readwrite"
    format: str           # "rgba32f"
    elem_type: str        # "vec4"

    def __post_init__(self) -> None:
        if type(self) is not DirectImageBinding:
            raise TypeError("DirectImageBinding subclasses are unsupported")
        _require_text(self.name, "image binding name")
        for label, value in (("descriptor set", self.descriptor_set), ("binding", self.binding)):
            if type(value) is not int or value < 0:
                raise TypeError(f"image {label} must be an exact nonnegative int")
        if type(self.mode) is not str or self.mode not in ("readonly", "readwrite"):
            raise TypeError("image mode must be exact 'readonly' or 'readwrite'")
        if self.format != "rgba32f":
            raise ValueError("image format must be exact 'rgba32f'")
        if self.elem_type != "vec4":
            raise ValueError("image element type must be exact 'vec4'")


@dataclass(frozen=True, slots=True)
class DirectSamplerBinding:
    """A 2D sampled-texture binding, in its own table (kept separate from the
    std430 buffers and the storage-image table, mirroring how a Vulkan/Metal
    binder lays its sampler table out apart from the others). A sampled texture
    is always read-only, so there is no access mode to carry."""
    name: str
    binding: int          # flat GLSL binding, after the std430 buffers and the UBO
    format: str           # "rgba32f"
    elem_type: str        # "vec4"
    wrap: str = "clamp_to_edge"   # sampler wrap mode; the GLSL text is identical for
                                  # either mode (wrap is a sampler-object property),
                                  # so this is metadata the descriptor planner reads.
    filter: str = "nearest"       # sampler filter mode; like wrap, a sampler-object
                                  # property that leaves the GLSL text unchanged.

    def __post_init__(self) -> None:
        if type(self) is not DirectSamplerBinding:
            raise TypeError("DirectSamplerBinding subclasses are unsupported")
        _require_text(self.name, "sampler binding name")
        if type(self.binding) is not int or self.binding < 0:
            raise TypeError("sampler binding must be an exact nonnegative int")
        if self.format != "rgba32f":
            raise ValueError("sampler format must be exact 'rgba32f'")
        if self.elem_type != "vec4":
            raise ValueError("sampler element type must be exact 'vec4'")
        if self.wrap not in M.SAMPLER_WRAP_MODES:
            raise ValueError("sampler wrap must be an admitted mode")
        if self.filter not in M.SAMPLER_FILTER_MODES:
            raise ValueError("sampler filter must be an admitted mode")


@dataclass(frozen=True, slots=True)
class DirectShader:
    name: str
    stage: str
    glsl_source: str
    bindings: tuple[DirectBinding, ...]
    uniform_params: tuple[DirectUniformParam, ...]
    dispatch_param: str | None = None
    local_size: int = LOCAL_SIZE
    image_bindings: tuple[DirectImageBinding, ...] = ()
    sampler_bindings: tuple[DirectSamplerBinding, ...] = ()

    def __post_init__(self) -> None:
        if type(self) is not DirectShader:
            raise TypeError("DirectShader subclasses are unsupported")
        _require_text(self.name, "shader name")
        if type(self.stage) is not str or self.stage not in ("compute", "fragment"):
            raise TypeError("shader stage must be exact 'compute' or 'fragment'")
        _require_text(self.glsl_source, "GLSL source")
        if type(self.bindings) is not tuple or any(type(x) is not DirectBinding for x in self.bindings):
            raise TypeError("bindings must be a tuple of exact DirectBinding records")
        if (type(self.uniform_params) is not tuple or
                any(type(x) is not DirectUniformParam for x in self.uniform_params)):
            raise TypeError("uniform_params must be a tuple of exact DirectUniformParam records")
        if (type(self.image_bindings) is not tuple or
                any(type(x) is not DirectImageBinding for x in self.image_bindings)):
            raise TypeError("image_bindings must be a tuple of exact DirectImageBinding records")
        if (type(self.sampler_bindings) is not tuple or
                any(type(x) is not DirectSamplerBinding for x in self.sampler_bindings)):
            raise TypeError("sampler_bindings must be a tuple of exact DirectSamplerBinding records")
        if type(self.local_size) is not int or self.local_size <= 0:
            raise TypeError("local_size must be an exact positive int")
        if self.dispatch_param is not None:
            _require_text(self.dispatch_param, "dispatch parameter")
        binding_names = tuple(x.name for x in self.bindings)
        uniform_names = tuple(x.name for x in self.uniform_params)
        if len(binding_names) != len(set(binding_names)):
            raise ValueError("binding names must be unique")
        if tuple(x.binding for x in self.bindings) != tuple(range(len(self.bindings))):
            raise ValueError("binding indices must be unique, contiguous, and ordered")
        if len(uniform_names) != len(set(uniform_names)):
            raise ValueError("uniform names must be unique")
        if self.stage == "compute" and self.dispatch_param is None:
            raise ValueError("compute shaders require a dispatch parameter")
        if self.stage == "fragment" and self.dispatch_param is not None:
            raise ValueError("fragment shaders cannot carry a dispatch parameter")
        if self.dispatch_param is not None and self.dispatch_param not in uniform_names:
            raise ValueError("dispatch parameter must identify a uniform")


def _require_text(value: object, label: str) -> None:
    if type(value) is not str or not value or "\x00" in value:
        raise TypeError(f"{label} must be an exact nonempty NUL-free string")


def _type_name(value: M.IRType) -> str:
    try:
        return _TYPE[value.kind]
    except KeyError as exc:
        raise DirectGLSLError(f"unsupported direct GLSL type {value.kind.value}") from exc


def _struct_name(name: str) -> str:
    return name[0].upper() + name[1:]


def _fold_struct_name(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_")) + "Bits"


def _body_calls(body: tuple[M.Operation, ...]) -> tuple[M.FunctionId, ...]:
    result: list[M.FunctionId] = []

    def expression(value: M.Expression) -> None:
        if isinstance(value, M.Call):
            result.append(value.function)
        if isinstance(value, M.Unary):
            expression(value.operand)
        elif isinstance(value, M.Binary):
            expression(value.left); expression(value.right)
        elif isinstance(value, M.Cast):
            expression(value.value)
        elif isinstance(value, M.Construct):
            for child in value.values: expression(child)
        elif isinstance(value, M.Intrinsic):
            for child in value.arguments: expression(child)
        elif isinstance(value, M.Swizzle):
            expression(value.base)
        elif isinstance(value, M.Load):
            expression(value.index)
        elif isinstance(value, M.Sample):
            expression(value.coordinate)
        elif isinstance(value, M.Call):
            for child in value.arguments: expression(child)
        elif isinstance(value, M.AtomicAdd):
            expression(value.index); expression(value.value)

    def operations(items: tuple[M.Operation, ...]) -> None:
        for op in items:
            if isinstance(op, (M.Let, M.SetLocal, M.Evaluate, M.Return, M.LegacyFold)):
                expression(op.value)
            elif isinstance(op, M.Store):
                expression(op.value); expression(op.index)
            elif isinstance(op, M.If):
                expression(op.condition); operations(op.then_body); operations(op.else_body)
            elif isinstance(op, (M.SerialFor, M.ParallelFor)):
                expression(op.count); operations(op.body)
            elif isinstance(op, M.ReduceRegion):
                expression(op.count)
                for output in op.outputs:
                    expression(output.value)
    operations(body)
    return tuple(result)


def _body_uses_wrap_index(body: tuple[M.Operation, ...]) -> bool:
    """True if any expression in `body` calls the wrap_index intrinsic, so the
    backend emits its helper only where it is used (keeping other output byte
    for byte unchanged)."""
    found = False

    def expression(value: M.Expression) -> None:
        nonlocal found
        if isinstance(value, M.Intrinsic):
            if value.name == "wrap_index":
                found = True
            for child in value.arguments: expression(child)
        elif isinstance(value, M.Unary):
            expression(value.operand)
        elif isinstance(value, M.Binary):
            expression(value.left); expression(value.right)
        elif isinstance(value, M.Cast):
            expression(value.value)
        elif isinstance(value, M.Construct):
            for child in value.values: expression(child)
        elif isinstance(value, M.Swizzle):
            expression(value.base)
        elif isinstance(value, M.Load):
            expression(value.index)
        elif isinstance(value, M.Sample):
            expression(value.coordinate)
        elif isinstance(value, M.Call):
            for child in value.arguments: expression(child)
        elif isinstance(value, M.AtomicAdd):
            expression(value.index); expression(value.value)

    def operations(items: tuple[M.Operation, ...]) -> None:
        for op in items:
            if isinstance(op, (M.Let, M.SetLocal, M.Evaluate, M.Return, M.LegacyFold)):
                expression(op.value)
            elif isinstance(op, M.Store):
                expression(op.value); expression(op.index)
            elif isinstance(op, M.If):
                expression(op.condition); operations(op.then_body); operations(op.else_body)
            elif isinstance(op, (M.SerialFor, M.ParallelFor)):
                expression(op.count); operations(op.body)
            elif isinstance(op, M.ReduceRegion):
                expression(op.count)
                for output in op.outputs:
                    expression(output.value)

    operations(body)
    return found


def _reachable(entry: M.Entry, functions: dict[M.FunctionId, M.Function]) -> set[M.FunctionId]:
    reached: set[M.FunctionId] = set()

    def visit(fid: M.FunctionId) -> None:
        if fid in reached:
            return
        reached.add(fid)
        for target in _body_calls(functions[fid].body):
            visit(target)
    for target in _body_calls(entry.body):
        visit(target)
    return reached


def _dependency_order(module: M.IRModule, reachable: set[M.FunctionId],
                      inline_ids: set[M.FunctionId]) -> tuple[M.Function, ...]:
    """Order emitted helpers callee-first with declaration-order stable ties."""
    candidates = tuple(fn for fn in module.functions
                       if fn.id in reachable and fn.id not in inline_ids)
    candidate_ids = {fn.id for fn in candidates}
    dependencies = {
        fn.id: {target for target in _body_calls(fn.body) if target in candidate_ids}
        for fn in candidates
    }
    emitted: set[M.FunctionId] = set()
    result: list[M.Function] = []
    while len(result) != len(candidates):
        ready = next((fn for fn in candidates
                      if fn.id not in emitted and dependencies[fn.id] <= emitted), None)
        if ready is None:
            # Validation rejects cycles; retain a fail-closed backend boundary.
            raise DirectGLSLError("reachable helper dependency cycle")
        emitted.add(ready.id)
        result.append(ready)
    return tuple(result)


def _owned_symbols(function: M.Function) -> tuple[M.SymbolDecl, ...]:
    result = list(function.parameters)
    def walk(body):
        for op in body:
            if isinstance(op, M.Let): result.append(op.symbol)
            elif isinstance(op, (M.SerialFor, M.ParallelFor)):
                result.append(op.index); walk(op.body)
            elif isinstance(op, M.If):
                walk(op.then_body); walk(op.else_body)
    walk(function.body)
    return tuple(result)


def _body_symbols(body: tuple[M.Operation, ...]) -> tuple[M.SymbolDecl, ...]:
    result: list[M.SymbolDecl] = []
    def walk(items: tuple[M.Operation, ...]) -> None:
        for op in items:
            if isinstance(op, M.Let):
                result.append(op.symbol)
            elif isinstance(op, (M.SerialFor, M.ParallelFor)):
                result.append(op.index); walk(op.body)
            elif isinstance(op, M.If):
                walk(op.then_body); walk(op.else_body)
    walk(body)
    return tuple(result)


def _allocate_identifiers(module: M.IRModule, entry: M.Entry,
                          emitted_functions: tuple[M.Function, ...]) -> _IdentifierMap:
    """Allocate every user-derived declaration in deterministic source order."""
    identifiers = _IdentifierMap()
    resources = {resource.id: resource for resource in module.resources}
    for rid in entry.resource_order:
        resource = resources[rid]
        identifiers.allocate(("resource", rid), resource.display_name)
        block = (_struct_name(resource.display_name) if resource.kind is M.ResourceKind.FIELD
                 else _fold_struct_name(resource.display_name))
        identifiers.allocate(("block", rid), block)
        if resource.kind is M.ResourceKind.LEGACY_FOLD:
            identifiers.allocate(("fold_member", rid), resource.display_name + "_bits")
    for function in emitted_functions:
        identifiers.allocate(("function", function.id), function.display_name)
    for function in emitted_functions:
        for symbol in _owned_symbols(function):
            identifiers.allocate_scoped(("symbol", symbol.id), symbol.display_name,
                                        ("scope", symbol.scope))
    for parameter in entry.parameters:
        identifiers.allocate_scoped(("symbol", parameter.id), parameter.display_name,
                                    ("scope", parameter.scope))
    if isinstance(entry.protocol, M.FragmentProtocol):
        identifiers.allocate_scoped(("symbol", entry.protocol.frag_coord.id),
                                    entry.protocol.frag_coord.display_name,
                                    ("scope", entry.protocol.frag_coord.scope))
        identifiers.allocate_scoped(("symbol", entry.protocol.out_color.id),
                                    entry.protocol.out_color.display_name,
                                    ("scope", entry.protocol.out_color.scope))
    for symbol in _body_symbols(entry.body):
        identifiers.allocate_scoped(("symbol", symbol.id), symbol.display_name,
                                    ("scope", symbol.scope))
    generated_namespace = ("generated", entry.id)
    generated_used = identifiers.scoped_used.setdefault(generated_namespace, set(identifiers.used))
    entry_symbols = list(entry.parameters) + list(_body_symbols(entry.body))
    if isinstance(entry.protocol, M.FragmentProtocol):
        entry_symbols.extend((entry.protocol.frag_coord, entry.protocol.out_color))
    generated_used.update(identifiers.get(("symbol", symbol.id)) for symbol in entry_symbols)
    return identifiers


def _allocate_reduce_identifiers(module: M.IRModule, entry: M.Entry,
                                 region: M.ReduceRegion,
                                 emitted_functions: tuple[M.Function, ...]) -> _IdentifierMap:
    identifiers = _IdentifierMap()
    resources = {resource.id: resource for resource in module.resources}
    for rid in entry.resource_order:
        resource = resources[rid]
        identifiers.allocate(("resource", rid), resource.display_name)
        block = (_struct_name(resource.display_name) if resource.kind is M.ResourceKind.FIELD
                 else _fold_struct_name(resource.display_name))
        identifiers.allocate(("block", rid), block)
    for function in emitted_functions:
        identifiers.allocate(("function", function.id), function.display_name)
    for function in emitted_functions:
        for symbol in _owned_symbols(function):
            identifiers.allocate_scoped(("symbol", symbol.id), symbol.display_name,
                                        ("scope", symbol.scope))
    for parameter in entry.parameters:
        identifiers.allocate_scoped(("symbol", parameter.id), parameter.display_name,
                                    ("scope", parameter.scope))
    identifiers.allocate_scoped(("symbol", region.index.id), region.index.display_name,
                                ("scope", region.index.scope))
    generated_namespace = ("generated", entry.id)
    generated_used = identifiers.scoped_used.setdefault(generated_namespace, set(identifiers.used))
    generated_used.update(identifiers.get(("symbol", symbol.id))
                          for symbol in entry.parameters + (region.index,))
    return identifiers


def _operation_may_return(op: M.Operation) -> bool:
    if isinstance(op, M.Return):
        return True
    if isinstance(op, M.If):
        return any(_operation_may_return(x) for x in op.then_body + op.else_body)
    if isinstance(op, M.SerialFor):
        return any(_operation_may_return(x) for x in op.body)
    return False


def _has_nested_return(body: tuple[M.Operation, ...]) -> bool:
    return any(not isinstance(op, M.Return) and _operation_may_return(op) for op in body)


def _body_guarantees_return(body: tuple[M.Operation, ...]) -> bool:
    """Conservative structured fallthrough check for value helpers."""
    for op in body:
        if isinstance(op, M.Return):
            return True
        if (isinstance(op, M.If) and op.else_body and
                _body_guarantees_return(op.then_body) and
                _body_guarantees_return(op.else_body)):
            return True
        # A SerialFor can execute zero times, so it never guarantees a return.
    return False


def _validate_inline_shapes(functions: dict[M.FunctionId, M.Function],
                            inline_ids: set[M.FunctionId]) -> None:
    """Reject unsupported resource-helper control before constructing output."""
    def walk(body: tuple[M.Operation, ...]) -> None:
        for op in body:
            if isinstance(op, M.ParallelFor):
                raise DirectGLSLError("resource-dependent helper contains ParallelFor")
            if isinstance(op, M.If):
                walk(op.then_body); walk(op.else_body)
            elif isinstance(op, M.SerialFor):
                walk(op.body)
    for fid in inline_ids:
        function = functions[fid]
        walk(function.body)
        if not _body_guarantees_return(function.body):
            raise DirectGLSLError(
                f"resource-dependent helper {function.display_name!r} can fall through without a value")


class _Emitter:
    def __init__(self, module: M.IRModule, entry: M.Entry,
                 inline_ids: set[M.FunctionId], identifiers: _IdentifierMap,
                 *, entry_context: bool = True):
        self.module = module
        self.entry = entry
        self.resources = {x.id: x for x in module.resources}
        self.functions = {x.id: x for x in module.functions}
        self.symbols: dict[M.SymbolId, M.SymbolDecl] = {}
        for fn in module.functions:
            for symbol in _owned_symbols(fn): self.symbols[symbol.id] = symbol
        for candidate in module.entries:
            for symbol in candidate.parameters: self.symbols[symbol.id] = symbol
            if isinstance(candidate.protocol, M.FragmentProtocol):
                self.symbols[candidate.protocol.frag_coord.id] = candidate.protocol.frag_coord
                self.symbols[candidate.protocol.out_color.id] = candidate.protocol.out_color
            def collect(body):
                for op in body:
                    if isinstance(op, M.Let): self.symbols[op.symbol.id] = op.symbol
                    elif isinstance(op, (M.SerialFor, M.ParallelFor)):
                        self.symbols[op.index.id] = op.index; collect(op.body)
                    elif isinstance(op, M.If): collect(op.then_body); collect(op.else_body)
            collect(candidate.body)
        self.entry_params = {x.id for x in entry.parameters} if entry_context else set()
        self.inline_ids = inline_ids
        self.inline_counter = 0
        self.lines: list[str] = []
        self.names: dict[M.SymbolId, str] = {}
        self.identifiers = identifiers
        self.namespace = ("generated", entry.id)

    def fresh_name(self, base: str) -> str:
        return self.identifiers.fresh_generated(base, self.namespace)

    def symbol_name(self, symbol: M.SymbolId) -> str:
        if symbol in self.names:
            return self.names[symbol]
        return self.identifiers.get(("symbol", symbol))

    def resource_name(self, resource: M.ResourceId) -> str:
        return self.identifiers.get(("resource", resource))

    def function_name(self, function: M.FunctionId) -> str:
        return self.identifiers.get(("function", function))

    def expr(self, value: M.Expression, indent: str = "") -> str:
        if isinstance(value, M.Constant):
            if value.type.kind is M.TypeKind.U32: return value.literal + "u"
            if value.type.kind is M.TypeKind.F32:
                text = value.literal if "." in value.literal or "e" in value.literal else value.literal + ".0"
                return f"({text})" if text.startswith("-") else text
            if value.type.kind is M.TypeKind.I32 and value.literal.startswith("-"):
                return f"({value.literal})"
            return value.literal
        if isinstance(value, M.ValueRef):
            name = self.symbol_name(value.symbol)
            return f"ubo.{name}" if value.symbol in self.entry_params else name
        if isinstance(value, M.Unary):
            operator = "!" if value.operator == "not" else value.operator
            return f"({operator}{self.expr(value.operand, indent)})"
        if isinstance(value, M.Binary):
            operator = "&&" if value.operator == "and" else "||" if value.operator == "or" else value.operator
            left = self.expr(value.left, indent); right = self.expr(value.right, indent)
            return f"({left} {operator} {right})"
        if isinstance(value, M.Cast):
            return f"{_type_name(value.type)}({self.expr(value.value, indent)})"
        if isinstance(value, M.Construct):
            return f"{_type_name(value.type)}({', '.join(self.expr(x, indent) for x in value.values)})"
        if isinstance(value, M.Intrinsic):
            arguments = ', '.join(self.expr(x, indent) for x in value.arguments)
            if value.name == "wrap_index":
                return f"_relativity_wrap_index({arguments})"
            if value.name == "atan2":
                # GLSL's two-argument form is atan(y, x) -- same operand order.
                return f"atan({arguments})"
            return f"{value.name}({arguments})"
        if isinstance(value, M.Swizzle):
            return f"{self.expr(value.base, indent)}.{value.components}"
        if isinstance(value, M.Load):
            resource = self.resource_name(value.resource)
            if self.resources[value.resource].kind is M.ResourceKind.STORAGE_IMAGE:
                return f"imageLoad({resource}, {self.expr(value.index, indent)})"
            return f"{resource}[{self.expr(value.index, indent)}]"
        if isinstance(value, M.Sample):
            # A combined sampler2D read with hardware filtering at a normalized UV.
            return f"texture({self.resource_name(value.resource)}, {self.expr(value.coordinate, indent)})"
        if isinstance(value, M.Call):
            if value.function in self.inline_ids:
                return self.inline_call(value, indent)
            return f"{self.function_name(value.function)}({', '.join(self.expr(x, indent) for x in value.arguments)})"
        if isinstance(value, M.AtomicAdd):
            resource = self.resource_name(value.resource)
            return f"atomicAdd({resource}[{self.expr(value.index, indent)}], {self.expr(value.value, indent)})"
        raise DirectGLSLError(f"unsupported expression {type(value).__name__}")

    def inline_call(self, call: M.Call, indent: str) -> str:
        self.inline_counter += 1
        suffix = f"_inl{self.inline_counter}"
        function = self.functions[call.function]
        previous = self.names
        renamed = dict(previous)
        for symbol in _owned_symbols(function):
            renamed[symbol.id] = self.fresh_name(
                self.identifiers.preferred(symbol.display_name) + suffix)
        # Arguments are evaluated in the caller context before installing names.
        argument_text = [self.expr(x, indent) for x in call.arguments]
        self.names = renamed
        for parameter, text in zip(function.parameters, argument_text):
            self.lines.append(f"{indent}{_type_name(parameter.type)} {self.symbol_name(parameter.id)} = {text};")
        result_name = self.fresh_name(f"_relativity_inline_result{suffix}")
        if _has_nested_return(function.body):
            complete_name = self.fresh_name(f"_relativity_inline_complete{suffix}")
            self.lines.append(f"{indent}{_type_name(function.return_type)} {result_name};")
            self.lines.append(f"{indent}bool {complete_name} = false;")
            self.inline_body(function.body, indent, result_name, complete_name)
        else:
            for op in function.body:
                if isinstance(op, M.Return):
                    self.lines.append(f"{indent}{_type_name(function.return_type)} {result_name} = {self.expr(op.value, indent)};")
                    break
                self.op(op, indent)
        self.names = previous
        return result_name

    def inline_body(self, body: tuple[M.Operation, ...], indent: str,
                    result_name: str, complete_name: str) -> None:
        for index, op in enumerate(body):
            self.inline_op(op, indent, result_name, complete_name)
            if isinstance(op, M.Return):
                return
            if _operation_may_return(op) and index + 1 < len(body):
                self.lines.append(f"{indent}if (!{complete_name}) {{")
                self.inline_body(body[index + 1:], indent + "    ", result_name, complete_name)
                self.lines.append(f"{indent}}}")
                return

    def inline_op(self, op: M.Operation, indent: str,
                  result_name: str, complete_name: str) -> None:
        if isinstance(op, M.Return):
            value = self.expr(op.value, indent)
            self.lines.append(f"{indent}{result_name} = {value};")
            self.lines.append(f"{indent}{complete_name} = true;")
        elif isinstance(op, M.If):
            condition = self.expr(op.condition, indent)
            self.lines.append(f"{indent}if ({condition}) {{")
            self.inline_body(op.then_body, indent + "    ", result_name, complete_name)
            if op.else_body:
                self.lines.append(f"{indent}}} else {{")
                self.inline_body(op.else_body, indent + "    ", result_name, complete_name)
            self.lines.append(f"{indent}}}")
        elif isinstance(op, M.SerialFor):
            name = self.symbol_name(op.index.id)
            count = self.expr(op.count, indent)
            self.lines.append(
                f"{indent}for (int {name} = 0; {name} < int({count}) && !{complete_name}; {name}++) {{")
            self.inline_body(op.body, indent + "    ", result_name, complete_name)
            self.lines.append(f"{indent}}}")
        else:
            self.op(op, indent)

    def body(self, body: tuple[M.Operation, ...], indent: str) -> None:
        for op in body: self.op(op, indent)

    def op(self, op: M.Operation, indent: str) -> None:
        if isinstance(op, M.Let):
            self.lines.append(f"{indent}{_type_name(op.symbol.type)} {self.symbol_name(op.symbol.id)} = {self.expr(op.value, indent)};")
        elif isinstance(op, M.SetLocal):
            operator = f" {op.operator} " if op.operator else " = "
            self.lines.append(f"{indent}{self.symbol_name(op.symbol)}{operator}{self.expr(op.value, indent)};")
        elif isinstance(op, M.Store):
            resource = self.resource_name(op.resource)
            # Frozen legacy Assign semantics evaluate/materialize the RHS before
            # evaluating an indexed target.  expr() can emit inlined helper
            # declarations, so the call order here is observable.
            value = self.expr(op.value, indent)
            if self.resources[op.resource].kind is M.ResourceKind.STORAGE_IMAGE:
                # imageStore writes a whole texel; validation forbids a compound store.
                self.lines.append(f"{indent}imageStore({resource}, {self.expr(op.index, indent)}, {value});")
            else:
                target = f"{resource}[{self.expr(op.index, indent)}]"
                operator = f" {op.operator} " if op.operator else " = "
                self.lines.append(f"{indent}{target}{operator}{value};")
        elif isinstance(op, M.Evaluate):
            self.lines.append(f"{indent}{self.expr(op.value, indent)};")
        elif isinstance(op, M.If):
            self.lines.append(f"{indent}if ({self.expr(op.condition, indent)}) {{")
            self.body(op.then_body, indent + "    ")
            if op.else_body:
                self.lines.append(f"{indent}}} else {{")
                self.body(op.else_body, indent + "    ")
            self.lines.append(f"{indent}}}")
        elif isinstance(op, M.SerialFor):
            name = self.symbol_name(op.index.id)
            self.lines.append(f"{indent}for (int {name} = 0; {name} < int({self.expr(op.count, indent)}); {name}++) {{")
            self.body(op.body, indent + "    ")
            self.lines.append(f"{indent}}}")
        elif isinstance(op, M.Return):
            self.lines.append(f"{indent}return {self.expr(op.value, indent)};")
        elif isinstance(op, M.LegacyFold):
            self.fold(op, indent)
        elif isinstance(op, M.ParallelFor):
            raise DirectGLSLError("nested or non-protocol ParallelFor reached emission")
        else:
            raise DirectGLSLError(f"unsupported operation {type(op).__name__}")

    def fold(self, op: M.LegacyFold, indent: str) -> None:
        resource = self.resources[op.resource]
        value = self.expr(op.value, indent)
        resource_name = self.resource_name(op.resource)
        bits_name = self.identifiers.get(("fold_member", op.resource))
        count = resource.component_count or 1
        if count == 1:
            components = ((value, 0),)
        else:
            fold_value_name = self.fresh_name(f"_relativity_fold_val_{resource_name}")
            self.lines.append(f"{indent}{_type_name(resource.type.element)} {fold_value_name} = {value};")
            components = tuple((f"{fold_value_name}.{c}", i)
                               for i, c in enumerate("xyzw"[:count]))
        for component, slot in components:
            if resource.combine_operator in ("min", "max"):
                fn = "atomicMin" if resource.combine_operator == "min" else "atomicMax"
                self.lines.append(f"{indent}{fn}({bits_name}[{slot}], _relativity_float_flip({component}));")
            elif resource.combine_operator == "+":
                self.lines.extend((
                    f"{indent}{{", f"{indent}    uint _relativity_assumed, _relativity_old;",
                    f"{indent}    float _relativity_val = {component};", f"{indent}    do {{",
                    f"{indent}        _relativity_assumed = {bits_name}[{slot}];",
                    f"{indent}        _relativity_old = atomicCompSwap({bits_name}[{slot}], _relativity_assumed, floatBitsToUint(uintBitsToFloat(_relativity_assumed) + _relativity_val));",
                    f"{indent}    }} while (_relativity_assumed != _relativity_old);", f"{indent}}}",
                ))
            else:
                raise DirectGLSLError(f"unsupported LegacyFold combine operator {resource.combine_operator!r}")


def _select_entry(module: M.IRModule, entry: M.Entry | M.EntryId | str) -> M.Entry:
    if type(entry) is str:
        matches = [x for x in module.entries if x.display_name == entry]
    elif type(entry) is M.EntryId:
        matches = [x for x in module.entries if x.id == entry]
    elif type(entry) is M.Entry:
        matches = [x for x in module.entries if x is entry]
    else:
        raise TypeError("entry must be exact Entry, EntryId, or display-name string")
    if len(matches) != 1:
        raise DirectGLSLError("unknown, ambiguous, or stale TypedIR entry")
    return matches[0]


def compile_ir_kernel_direct(module: M.IRModule, entry: M.Entry | M.EntryId | str) -> DirectShader:
    """Validate and independently emit one POC0 entry without fallback."""
    if type(module) is not M.IRModule:
        raise TypeError("module must be exact IRModule")
    if module.capabilities not in (_SUPPORTED_CAPABILITIES, M.STORAGE_IMAGE_CAPABILITIES,
                                   M.SAMPLER2D_CAPABILITIES):
        raise DirectGLSLError("unsupported TypedIR capability profile")
    diagnostics = validate_module(module)
    if diagnostics:
        first = diagnostics[0]
        raise DirectGLSLError(f"invalid TypedIR: {first.code}: {first.message}")
    selected = _select_entry(module, entry)
    resources = {x.id: x for x in module.resources}
    functions = {x.id: x for x in module.functions}
    reachable = _reachable(selected, functions)
    inline_ids = {fid for fid in reachable if functions[fid].resource_order}
    _validate_inline_shapes(functions, inline_ids)
    emitted_functions = _dependency_order(module, reachable, inline_ids)
    identifiers = _allocate_identifiers(module, selected, emitted_functions)
    modes = {x.resource: x.mode for x in selected.effects}
    image_ids = [rid for rid in selected.resource_order
                 if resources[rid].kind is M.ResourceKind.STORAGE_IMAGE]
    image_bindings: tuple[DirectImageBinding, ...] = ()
    sampler_bindings: tuple[DirectSamplerBinding, ...] = ()
    if image_ids:
        # Storage-image kernels take a dedicated emission path so the std430
        # buffer path (the `else` below) stays byte-for-byte identical and its
        # golden output never moves. For now the resource set must be images
        # only; mixing images with std430 buffers in one kernel is a later brick.
        if selected.stage is not M.Stage.COMPUTE:
            raise DirectGLSLError("storage images are only supported in compute shaders")
        if len(image_ids) != len(selected.resource_order):
            raise DirectGLSLError("mixing storage images with std430 buffers is not yet supported")
        bindings = []
        local = selected.protocol.local_size
        local_size_decl = (f"layout(local_size_x = {local[0]}, local_size_y = {local[1]}) in;"
                           if local[1] != 1 else
                           f"layout(local_size_x = {local[0]}) in;")
        lines = ["#version 450", "", local_size_decl, ""]
        image_binding_list = []
        for rid in selected.resource_order:
            resource = resources[rid]
            resource_name = identifiers.get(("resource", rid))
            # Access splits the image across descriptor sets: read-only -> set 0,
            # read/write -> set 1 (the convention the Mac binder confirmed), each
            # at per-set binding 0.
            mode = "readonly" if modes[rid] is M.AccessMode.READ else "readwrite"
            descriptor_set = 0 if mode == "readonly" else 1
            qualifier = "readonly " if mode == "readonly" else ""
            lines.append(
                f"layout(set = {descriptor_set}, binding = 0, rgba32f) uniform {qualifier}image2D {resource_name};")
            image_binding_list.append(DirectImageBinding(
                resource.display_name, descriptor_set, 0, mode, "rgba32f", "vec4"))
        image_bindings = tuple(image_binding_list)
        lines.append("")
        uniforms = tuple(DirectUniformParam(x.display_name, x.type.kind.value) for x in selected.parameters)
        if uniforms:
            # The uniform block takes descriptor set 2 (the compute convention),
            # clear of the image sets 0/1.
            lines.append("layout(set = 2, binding = 0) uniform UBO {")
            for parameter in selected.parameters:
                lines.append(f"    {_type_name(parameter.type)} {identifiers.get(('symbol', parameter.id))};")
            lines.extend(("} ubo;", ""))
    else:
        # Sampled textures share this path with std430 buffers (a sampler kernel
        # reads a texture and writes a buffer). They are split out into their own
        # table so the buffer bindings stay the contiguous 0..M-1 space the std430
        # path and the P2c descriptor projection depend on; the samplers continue
        # the flat numbering after the buffers, keeping every buffer-only kernel's
        # GLSL byte-for-byte identical.
        buffer_rids = [rid for rid in selected.resource_order
                       if resources[rid].kind is not M.ResourceKind.SAMPLED_TEXTURE]
        sampler_rids = [rid for rid in selected.resource_order
                        if resources[rid].kind is M.ResourceKind.SAMPLED_TEXTURE]
        bindings = []
        for index, rid in enumerate(buffer_rids):
            resource = resources[rid]
            kind = "field" if resource.kind is M.ResourceKind.FIELD else "fold"
            mode = "readonly" if kind == "field" and modes[rid] is M.AccessMode.READ else "readwrite"
            identity = None
            if resource.identity is not None:
                values = tuple(float(x) for x in resource.identity)
                identity = values if len(values) > 1 else values[0]
            bindings.append(DirectBinding(
                resource.display_name, kind, index, mode, resource.type.element.kind.value,
                identifiers.get(("block", rid)),
                resource.combine_operator, identity,
            ))
        lines = ["#version 450", ""]
        if selected.stage is M.Stage.COMPUTE:
            lines.append(f"layout(local_size_x = {selected.protocol.local_size[0]}) in;")
        lines.append("")
        for binding, rid in zip(bindings, buffer_rids):
            resource = resources[rid]
            resource_name = identifiers.get(("resource", rid))
            if binding.kind == "field":
                qualifier = "readonly " if binding.mode == "readonly" else ""
                lines.append(f"layout(std430, binding = {binding.binding}) {qualifier}buffer {binding.struct_name} {{ {_type_name(resource.type.element)} {resource_name}[]; }};")
            else:
                fold_member = identifiers.get(("fold_member", rid))
                lines.append(f"layout(std430, binding = {binding.binding}) buffer {binding.struct_name} {{ uint {fold_member}[{resource.component_count}]; }};")
        sampler_binding_list = []
        for offset, rid in enumerate(sampler_rids):
            binding_index = len(bindings) + offset
            resource_name = identifiers.get(("resource", rid))
            lines.append(f"layout(binding = {binding_index}) uniform sampler2D {resource_name};")
            sampler_binding_list.append(DirectSamplerBinding(
                resources[rid].display_name, binding_index, "rgba32f", "vec4",
                resources[rid].sampler_wrap or "clamp_to_edge",
                resources[rid].sampler_filter or "nearest"))
        sampler_bindings = tuple(sampler_binding_list)
        lines.append("")
        uniforms = tuple(DirectUniformParam(x.display_name, x.type.kind.value) for x in selected.parameters)
        if uniforms:
            lines.append(f"layout(binding = {len(bindings) + len(sampler_bindings)}) uniform UBO {{")
            for parameter in selected.parameters:
                lines.append(f"    {_type_name(parameter.type)} {identifiers.get(('symbol', parameter.id))};")
            lines.extend(("} ubo;", ""))
    if any(resources[x].kind is M.ResourceKind.LEGACY_FOLD and resources[x].combine_operator in ("min", "max")
           for x in selected.resource_order):
        lines.append(_FLOAT_FLIP_HELPERS)
    if (_body_uses_wrap_index(selected.body) or
            any(_body_uses_wrap_index(fn.body) for fn in emitted_functions)):
        lines.append(_WRAP_INDEX_HELPER)
    for function in emitted_functions:
        emitter = _Emitter(module, selected, inline_ids, identifiers, entry_context=False)
        params = ", ".join(
            f"{_type_name(x.type)} {identifiers.get(('symbol', x.id))}"
            for x in function.parameters)
        emitter.body(function.body, "    ")
        lines.append(f"{_type_name(function.return_type)} {identifiers.get(('function', function.id))}({params}) {{")
        lines.extend(emitter.lines); lines.extend(("}", ""))

    emitter = _Emitter(module, selected, inline_ids, identifiers)
    if selected.stage is M.Stage.COMPUTE:
        outer = selected.body[0]
        if type(outer) is not M.ParallelFor:
            raise DirectGLSLError("compute protocol lacks leading ParallelFor")
        index_name = identifiers.get(("symbol", outer.index.id))
        if outer.index.kind is M.SymbolKind.GRID_INDEX:
            # 2D grid dispatch: the invocation coordinate is an ivec2, bounded
            # on each axis by its dispatch parameter.
            height = f"ubo.{identifiers.get(('symbol', selected.protocol.dispatch_symbol_y))}"
            lines.extend(("void main() {",
                          f"    ivec2 {index_name} = ivec2(gl_GlobalInvocationID.xy);",
                          f"    if ({index_name}.x >= {emitter.expr(outer.count)} || {index_name}.y >= {height}) return;"))
        else:
            lines.extend(("void main() {", f"    uint {index_name} = gl_GlobalInvocationID.x;",
                          f"    if ({index_name} >= uint({emitter.expr(outer.count)})) return;"))
        emitter.body(outer.body, "    ")
        for op in selected.body[1:]: emitter.op(op, "    ")
        lines.extend(emitter.lines); lines.append("}")
        dispatch = next((x.display_name for x in selected.parameters
                         if x.id == selected.protocol.dispatch_symbol), None)
    else:
        protocol = selected.protocol
        assert isinstance(protocol, M.FragmentProtocol)
        lines.extend(("layout(location = 0) out vec4 FragColor;", "", "void main() {",
                      f"    vec2 {identifiers.get(('symbol', protocol.frag_coord.id))} = gl_FragCoord.xy;",
                      f"    vec3 {identifiers.get(('symbol', protocol.out_color.id))} = vec3(0.0);"))
        emitter.body(selected.body, "    ")
        lines.extend(emitter.lines)
        lines.extend((f"    FragColor = vec4({identifiers.get(('symbol', protocol.out_color.id))}, 1.0);", "}"))
        dispatch = None
    return DirectShader(selected.display_name, selected.stage.value, "\n".join(lines), tuple(bindings),
                        uniforms, dispatch, selected.protocol.local_size[0] if isinstance(selected.protocol, M.ComputeProtocol) else LOCAL_SIZE,
                        image_bindings, sampler_bindings)


def compile_reduce_ir_kernel_direct(module: M.IRModule,
                                    entry: M.Entry | M.EntryId | str) -> DirectShader:
    """Validate and emit the bounded scalar/vector Reduce-v1 profile."""
    if type(module) is not M.IRModule:
        raise TypeError("module must be exact IRModule")
    if module.capabilities != _REDUCE_CAPABILITIES:
        raise DirectGLSLError("unsupported TypedIR capability profile")
    diagnostics = validate_module(module)
    if diagnostics:
        first = diagnostics[0]
        raise DirectGLSLError(f"invalid TypedIR: {first.code}: {first.message}")
    selected = _select_entry(module, entry)
    if (selected.stage is not M.Stage.COMPUTE or
            type(selected.protocol) is not M.ComputeProtocol or
            len(selected.body) != 1 or type(selected.body[0]) is not M.ReduceRegion):
        raise DirectGLSLError("unsupported Reduce entry shape")
    region = selected.body[0]
    resources = {resource.id: resource for resource in module.resources}
    output_ids = tuple(output.resource for output in region.outputs)
    input_ids = selected.resource_order[:-len(output_ids)]
    supported_types = (M.F32, M.VEC2, M.VEC3, M.VEC4)
    if (not 1 <= len(region.outputs) <= 4 or not input_ids or
            selected.resource_order[len(input_ids):] != output_ids or
            any(output.type not in supported_types or
                resources[output.resource].kind is not M.ResourceKind.REDUCTION_RESULT or
                resources[output.resource].type.element != output.type
                for output in region.outputs) or
            any(resources[rid].kind is not M.ResourceKind.FIELD or
                resources[rid].type.element not in supported_types for rid in input_ids)):
        raise DirectGLSLError("unsupported f32/vector Reduce resource profile")

    functions = {function.id: function for function in module.functions}
    reachable = _reachable(selected, functions)
    inline_ids = {fid for fid in reachable if functions[fid].resource_order}
    _validate_inline_shapes(functions, inline_ids)
    emitted_functions = _dependency_order(module, reachable, inline_ids)
    identifiers = _allocate_reduce_identifiers(module, selected, region, emitted_functions)
    bindings_list = [
        DirectBinding(resource.display_name, "field", index, "readonly",
                      resource.type.element.kind.value,
                      identifiers.get(("block", rid)))
        for index, rid in enumerate(input_ids)
        for resource in (resources[rid],)
    ]
    for output_index, output in enumerate(region.outputs, len(input_ids)):
        result_resource = resources[output.resource]
        logical_type = output.type.kind.value
        lane_count = {M.F32: 1, M.VEC2: 2, M.VEC3: 3, M.VEC4: 4}[output.type]
        operator = output.operator.value
        encoding = ("raw_f32_u32_lanes" if output.operator is M.ReductionOperator.ADD
                    else "float_flip_u32_lanes")
        word = {M.ReductionOperator.MIN: bytes.fromhex("000080ff"),
                M.ReductionOperator.MAX: bytes.fromhex("ffff7f00"),
                M.ReductionOperator.ADD: bytes.fromhex("00000000")}[output.operator]
        decode = DirectReductionDecode(
            encoding, logical_type, lane_count, lane_count * 4, "little", "f32_lanes"
        )
        metadata = DirectReductionMetadata(
            logical_type, operator, output.identity.lanes, "dispatch", "unordered",
            "host-per-dispatch", "readwrite", "atomic", encoding, lane_count,
            lane_count * 4, word * lane_count, output_index, None, decode,
        )
        bindings_list.append(DirectBinding(
            result_resource.display_name, "reduction", output_index, "readwrite",
            logical_type, identifiers.get(("block", output.resource)), operator,
            output.identity.lanes[0], metadata,
        ))
    bindings = tuple(bindings_list)
    uniforms = tuple(DirectUniformParam(parameter.display_name, parameter.type.kind.value)
                     for parameter in selected.parameters)

    lines = [
        "#version 450", "",
        f"layout(local_size_x = {selected.protocol.local_size[0]}) in;", "",
    ]
    for binding, rid in zip(bindings, selected.resource_order):
        resource_name = identifiers.get(("resource", rid))
        if binding.kind == "field":
            lines.append(
                f"layout(std430, binding = {binding.binding}) readonly buffer {binding.struct_name} "
                f"{{ {_type_name(resources[rid].type.element)} {resource_name}[]; }};"
            )
        else:
            metadata = binding.reduction
            assert metadata is not None
            member = f"_relativity_reduce_bits_{resource_name}"
            declaration = (f"uint {member};" if metadata.lane_count == 1
                           else f"uint {member}[{metadata.lane_count}];")
            lines.append(
                f"layout(std430, binding = {binding.binding}) buffer {binding.struct_name} "
                f"{{ {declaration} }};"
            )
    lines.extend(("", f"layout(binding = {len(bindings)}) uniform UBO {{"))
    for parameter in selected.parameters:
        lines.append(f"    {_type_name(parameter.type)} {identifiers.get(('symbol', parameter.id))};")
    lines.extend(("} ubo;", ""))
    if any(output.operator in (M.ReductionOperator.MIN, M.ReductionOperator.MAX)
           for output in region.outputs):
        lines.append(_FLOAT_FLIP_HELPERS)

    for function in emitted_functions:
        function_emitter = _Emitter(module, selected, inline_ids, identifiers,
                                    entry_context=False)
        params = ", ".join(
            f"{_type_name(parameter.type)} {identifiers.get(('symbol', parameter.id))}"
            for parameter in function.parameters
        )
        function_emitter.body(function.body, "    ")
        lines.append(
            f"{_type_name(function.return_type)} "
            f"{identifiers.get(('function', function.id))}({params}) {{"
        )
        lines.extend(function_emitter.lines)
        lines.extend(("}", ""))

    emitter = _Emitter(module, selected, inline_ids, identifiers)
    index_name = identifiers.get(("symbol", region.index.id))
    lines.extend((
        "void main() {",
        f"    uint {index_name} = gl_GlobalInvocationID.x;",
        f"    if ({index_name} >= uint({emitter.expr(region.count)})) return;",
    ))
    for output in region.outputs:
        resource_name = identifiers.get(("resource", output.resource))
        glsl_type = _type_name(output.type)
        lane_count = {M.F32: 1, M.VEC2: 2, M.VEC3: 3, M.VEC4: 4}[output.type]
        value_name = f"_relativity_reduce_value_{resource_name}"
        value = emitter.expr(output.value, "    ")
        emitter.lines.append(f"    {glsl_type} {value_name} = {value};")
        for lane_index, component in enumerate("xyzw"[:lane_count]):
            lane_value = value_name if lane_count == 1 else f"{value_name}.{component}"
            bits_base = f"_relativity_reduce_bits_{resource_name}"
            bits = bits_base if lane_count == 1 else f"{bits_base}[{lane_index}]"
            suffix = "" if lane_count == 1 else f"_{lane_index}"
            emitter.lines.append(f"    if (!isnan({lane_value})) {{")
            if output.operator in (M.ReductionOperator.MIN, M.ReductionOperator.MAX):
                atomic = ("atomicMin" if output.operator is M.ReductionOperator.MIN
                          else "atomicMax")
                emitter.lines.append(
                    f"        {atomic}({bits}, _relativity_float_flip({lane_value}));"
                )
            else:
                emitter.lines.extend((
                    f"        uint _relativity_reduce_assumed_{resource_name}{suffix};",
                    f"        uint _relativity_reduce_old_{resource_name}{suffix};",
                    "        do {",
                    f"            _relativity_reduce_assumed_{resource_name}{suffix} = {bits};",
                    f"            float _relativity_reduce_next_{resource_name}{suffix} = "
                    f"uintBitsToFloat(_relativity_reduce_assumed_{resource_name}{suffix}) + {lane_value};",
                    f"            uint _relativity_reduce_desired_{resource_name}{suffix} = "
                    f"isnan(_relativity_reduce_next_{resource_name}{suffix}) ? 0x7fc00000u : "
                    f"floatBitsToUint(_relativity_reduce_next_{resource_name}{suffix});",
                    f"            _relativity_reduce_old_{resource_name}{suffix} = atomicCompSwap("
                    f"{bits}, _relativity_reduce_assumed_{resource_name}{suffix}, "
                    f"_relativity_reduce_desired_{resource_name}{suffix});",
                    f"        }} while (_relativity_reduce_assumed_{resource_name}{suffix} != "
                    f"_relativity_reduce_old_{resource_name}{suffix});",
                ))
            emitter.lines.append("    }")
    lines.extend(emitter.lines)
    lines.append("}")
    dispatch = next((parameter.display_name for parameter in selected.parameters
                     if parameter.id == selected.protocol.dispatch_symbol), None)
    return DirectShader(selected.display_name, "compute", "\n".join(lines), bindings,
                        uniforms, dispatch, selected.protocol.local_size[0])


def compile_scan_ir_kernel_direct(module: M.IRModule,
                                  entry: M.Entry | M.EntryId | str) -> DirectShader:
    """Validate and emit the bounded exclusive/inclusive serial Scan-v1 profile."""
    if type(module) is not M.IRModule:
        raise TypeError("module must be exact IRModule")
    if module.capabilities != _SCAN_CAPABILITIES:
        raise DirectGLSLError("unsupported TypedIR capability profile")
    diagnostics = validate_module(module)
    if diagnostics:
        first = diagnostics[0]
        raise DirectGLSLError(f"invalid TypedIR: {first.code}: {first.message}")
    selected = _select_entry(module, entry)
    if (selected.stage is not M.Stage.COMPUTE or
            type(selected.protocol) is not M.ComputeProtocol or
            len(selected.body) != 1 or type(selected.body[0]) is not M.ScanRegion):
        raise DirectGLSLError("unsupported Scan entry shape")
    region = selected.body[0]
    resources = {resource.id: resource for resource in module.resources}
    input_resource = resources[region.input_resource]
    output_resource = resources[region.output_resource]
    input_name = input_resource.display_name
    output_name = output_resource.display_name
    count_name = selected.parameters[0].display_name
    bindings = (
        DirectBinding(input_name, "field", 0, "readonly", "u32", _struct_name(input_name)),
        DirectBinding(output_name, "field", 1, "readwrite", "u32", _struct_name(output_name)),
    )
    uniforms = (DirectUniformParam(count_name, "u32"),)
    recurrence = (
        (f"        {output_name}[i] = accumulator;", "        accumulator = accumulator + value;")
        if region.mode is M.ScanMode.EXCLUSIVE else
        ("        accumulator = accumulator + value;", f"        {output_name}[i] = accumulator;")
    )
    lines = (
        "#version 450",
        "",
        "layout(local_size_x = 64) in;",
        "",
        f"layout(std430, binding = 0) readonly buffer {bindings[0].struct_name} {{ uint {input_name}[]; }};",
        f"layout(std430, binding = 1) buffer {bindings[1].struct_name} {{ uint {output_name}[]; }};",
        "",
        "layout(binding = 2) uniform UBO {",
        f"    uint {count_name};",
        "} ubo;",
        "",
        "void main() {",
        "    if (gl_GlobalInvocationID.x != 0u) return;",
        "    uint accumulator = 0u;",
        f"    for (uint i = 0u; i < ubo.{count_name}; ++i) {{",
        f"        uint value = {input_name}[i];",
        *recurrence,
        "    }",
        "}",
    )
    return DirectShader(selected.display_name, "compute", "\n".join(lines), bindings,
                        uniforms, count_name, 64)


def compile_compact_ir_kernel_direct(module: M.IRModule,
                                     entry: M.Entry | M.EntryId | str) -> DirectShader:
    """Validate and emit the fixed invocation-zero serial Compact-v1 profile."""
    if type(module) is not M.IRModule:
        raise TypeError("module must be exact IRModule")
    diagnostics = validate_module(module)
    if diagnostics:
        first = diagnostics[0]
        raise DirectGLSLError(f"invalid TypedIR: {first.code}: {first.message}")
    if module.capabilities != _COMPACT_CAPABILITIES:
        raise DirectGLSLError("unsupported TypedIR capability profile")
    selected = _select_entry(module, entry)
    if (selected.stage is not M.Stage.COMPUTE or
            type(selected.protocol) is not M.ComputeProtocol or
            len(selected.body) != 1 or type(selected.body[0]) is not M.CompactRegion):
        raise DirectGLSLError("unsupported Compact entry shape")
    region = selected.body[0]
    resources = {resource.id: resource for resource in module.resources}
    role_ids = (region.input_resource, region.selector_resource, region.output_resource,
                region.result_count_resource)
    if role_ids != selected.resource_order:
        raise DirectGLSLError("unsupported Compact resource order")
    names = tuple(resources[rid].display_name for rid in role_ids)
    bindings = tuple(
        DirectBinding(name, "field", index, "readonly" if index < 2 else "readwrite",
                      "u32", _struct_name(name))
        for index, name in enumerate(names)
    )
    count_name = selected.parameters[0].display_name
    uniforms = (DirectUniformParam(count_name, "u32"),)
    input_name, selector_name, output_name, result_count_name = names
    lines = (
        "#version 450",
        "",
        "layout(local_size_x = 64) in;",
        "",
        f"layout(std430, binding = 0) readonly buffer {bindings[0].struct_name} {{ uint {input_name}[]; }};",
        f"layout(std430, binding = 1) readonly buffer {bindings[1].struct_name} {{ uint {selector_name}[]; }};",
        f"layout(std430, binding = 2) buffer {bindings[2].struct_name} {{ uint {output_name}[]; }};",
        f"layout(std430, binding = 3) buffer {bindings[3].struct_name} {{ uint {result_count_name}[]; }};",
        "",
        "layout(binding = 4) uniform UBO {",
        f"    uint {count_name};",
        "} ubo;",
        "",
        "void main() {",
        "    if (gl_GlobalInvocationID.x != 0u) return;",
        "    uint emitted = 0u;",
        f"    for (uint i = 0u; i < ubo.{count_name}; ++i) {{",
        f"        uint selector = {selector_name}[i];",
        "        if (selector != 0u) {",
        f"            {output_name}[emitted] = {input_name}[i];",
        "            ++emitted;",
        "        }",
        "    }",
        f"    {result_count_name}[0] = emitted;",
        "}",
    )
    return DirectShader(selected.display_name, "compute", "\n".join(lines), bindings,
                        uniforms, count_name, 64)


__all__ = ("DirectBinding", "DirectGLSLError", "DirectReductionDecode",
           "DirectReductionMetadata", "DirectShader", "DirectUniformParam",
           "compile_ir_kernel_direct", "compile_reduce_ir_kernel_direct",
           "compile_scan_ir_kernel_direct", "compile_compact_ir_kernel_direct")
