"""AST node definitions for the Relativity kernel DSL. Deliberately small -- see
compiler.py's module docstring for what this language is for and why it
exists; the grammar covers exactly what the BVH pipeline kernels need,
not general-purpose shading.
"""

from dataclasses import dataclass, field as dc_field


# ---- top-level declarations ----

@dataclass
class Param:
    name: str
    type: str  # "f32" | "i32" | "u32" | "vec3" | "vec4"


@dataclass
class FieldDecl:
    name: str
    elem_type: str  # element type of the array, e.g. "vec4", "u32"


@dataclass
class ImageDecl:
    """`image name: vec4` -- declares a 2D storage image (rgba32f texels),
    addressed by an ivec2 coordinate rather than a linear array index. Distinct
    from a FieldDecl both in GLSL (image2D + imageLoad/imageStore) and in how a
    binder lays it out (its own descriptor-set/texture table)."""
    name: str
    elem_type: str  # texel type; only "vec4" (rgba32f) is admitted for now


@dataclass
class SamplerDecl:
    """`sampler name: vec4` -- declares a 2D sampled texture (rgba32f texels),
    read through a sampler at a normalized vec2 UV with hardware filtering.
    Distinct from an ImageDecl: sampled (filtered), never written, and laid out
    in its own sampler/texture table by a binder."""
    name: str
    elem_type: str  # texel type; only "vec4" (rgba32f) is admitted for now
    wrap: str | None = None  # optional `wrap <mode>` clause; None = default clamp-to-edge
    filter: str | None = None  # optional `filter <mode>` clause; None = default nearest


@dataclass
class FuncDecl:
    name: str
    params: list[Param]
    return_type: str
    body: list  # list of statements


@dataclass
class KernelDecl:
    name: str
    params: list[Param]
    body: list
    stage: str = "compute"  # "compute" | "fragment"


@dataclass
class Module:
    fields: list[FieldDecl]
    funcs: list[FuncDecl]
    kernels: list[KernelDecl]
    images: list = dc_field(default_factory=list)  # list[ImageDecl]
    samplers: list = dc_field(default_factory=list)  # list[SamplerDecl]


# ---- statements ----

@dataclass
class FoldDecl:
    """`fold name: type = <identity expr>` -- declares a parallel-reduction
    accumulator. The combine op (min/max/+) is inferred from how `name` is
    reassigned inside the enclosing for-loop (see codegen_glsl.py)."""
    name: str
    type: str
    identity: object  # an expression node


@dataclass
class Assign:
    target: object  # Name | Index | Member
    value: object


@dataclass
class AugAssign:
    target: object
    op: str  # "+=" | "-="
    value: object


@dataclass
class If:
    cond: object
    then_body: list
    else_body: list


@dataclass
class ForRange:
    var: str
    count: object  # expression for the upper bound (exclusive), lower bound is always 0
    body: list


@dataclass
class ForRange2:
    # `for xy in range2(w, h):` — a 2D parallel grid dispatch. `var` binds the
    # invocation coordinate as an ivec2; width/height are the exclusive bounds
    # (lower bound always 0 on each axis).
    var: str
    width: object
    height: object
    body: list


@dataclass
class Return:
    value: object


@dataclass
class ExprStmt:
    value: object


# ---- expressions ----

@dataclass
class BinOp:
    op: str
    left: object
    right: object


@dataclass
class UnaryOp:
    op: str
    operand: object


@dataclass
class Call:
    func: str
    args: list


@dataclass
class Index:
    base: object
    index: object


@dataclass
class Member:
    base: object
    attr: str


@dataclass
class Name:
    id: str


@dataclass
class Literal:
    value: object  # int | float
    force_uint: bool = False  # True for 0x... or NNNu literals -- emitted with a GLSL 'u' suffix
