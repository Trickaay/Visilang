"""Additive descriptor-set layout derived from an emitted DirectShader (P2c).

This module computes a *descriptor-set view* of a shader that
``_ir_codegen_glsl`` has already emitted. It changes nothing about the GLSL
source: the flat ``binding = N`` numbering the codegen writes is preserved
unaltered. What it adds is the resource-set metadata a Vulkan descriptor-set
binder (and the SDL3-GPU / Metal argument-buffer layer behind it) needs to
group the flat bindings into sets.

The convention mirrors the Mac pipeline handoff:

    compute stage:  read resources  -> set 0
                    written resources -> set 1
                    uniform block    -> set 2
    fragment stage: read resources  -> set 2
                    uniform block    -> set 3

Within each descriptor set, bindings are renumbered from zero in their emitted
order (``set_binding``), which is how a Vulkan set lays its slots out; the
shader's original flat ``binding`` is carried through untouched so a binder may
use either view. A written resource in a fragment shader is out of profile and
is rejected rather than guessed at.

The function is pure and read-only: it neither executes the shader nor mutates
it. It is a metadata projection, not a second code path.
"""

from __future__ import annotations

from dataclasses import dataclass

from ._ir_codegen_glsl import DirectShader


class ResourceSetLayoutError(Exception):
    """A shader does not fit the descriptor-set profile."""


# Storage images live in their own descriptor table, apart from the std430
# buffers above, so a Metal/Vulkan binder can lay the texture table out
# independently (Mac handoff Finding 4: "separate sampler and image tables").
# The emitter maps readonly -> set 0 and read/write -> set 1 (compute).
_IMAGE_ACCESS: dict[str, str] = {"readonly": "read", "readwrite": "read_write"}

# Texture-creation usage flags by access, named as the Mac return recorded them.
# A read/write storage image needs the shader-read flag ALONGSIDE the
# simultaneous-read/write flag: the return logged Metal validation aborting with
# exit 134 when the simultaneous flag was set without COMPUTE_STORAGE_READ. A
# readonly image needs only the shader-read flag.
_IMAGE_USAGE_FLAGS: dict[str, tuple[str, ...]] = {
    "read": ("COMPUTE_STORAGE_READ",),
    "read_write": ("COMPUTE_STORAGE_READ", "SIMULTANEOUS_READ_WRITE"),
}


# Descriptor-set membership by stage and access role. Kept as literal tables so
# the convention is readable at a glance and so an out-of-profile combination
# (e.g. a written fragment resource) is an absent key, not a silent default.
_RESOURCE_SETS: dict[str, dict[str, int]] = {
    "compute": {"read": 0, "write": 1},
    "fragment": {"read": 2},
}
_UNIFORM_SET: dict[str, int] = {"compute": 2, "fragment": 3}


@dataclass(frozen=True, slots=True)
class ResourceSetAssignment:
    """One emitted resource binding, placed in a descriptor set."""

    name: str
    kind: str
    access: str
    flat_binding: int
    descriptor_set: int
    set_binding: int

    def __post_init__(self) -> None:
        if type(self) is not ResourceSetAssignment:
            raise TypeError("ResourceSetAssignment subclasses are unsupported")
        if type(self.name) is not str or not self.name:
            raise TypeError("assignment name must be an exact nonempty string")
        if type(self.kind) is not str or self.kind not in ("field", "fold", "reduction"):
            raise TypeError("assignment kind must be exact 'field', 'fold', or 'reduction'")
        if type(self.access) is not str or self.access not in ("read", "write"):
            raise TypeError("assignment access must be exact 'read' or 'write'")
        for label, value in (("flat binding", self.flat_binding),
                             ("descriptor set", self.descriptor_set),
                             ("set binding", self.set_binding)):
            if type(value) is not int or value < 0:
                raise TypeError(f"assignment {label} must be an exact nonnegative int")


@dataclass(frozen=True, slots=True)
class ResourceSetLayout:
    """The descriptor-set view of a whole shader."""

    stage: str
    resources: tuple[ResourceSetAssignment, ...]
    uniform_set: int | None
    uniform_flat_binding: int | None

    def __post_init__(self) -> None:
        if type(self) is not ResourceSetLayout:
            raise TypeError("ResourceSetLayout subclasses are unsupported")
        if type(self.stage) is not str or self.stage not in ("compute", "fragment"):
            raise TypeError("layout stage must be exact 'compute' or 'fragment'")
        if (type(self.resources) is not tuple or
                any(type(x) is not ResourceSetAssignment for x in self.resources)):
            raise TypeError("resources must be a tuple of exact ResourceSetAssignment records")
        # The flat bindings must still be the contiguous 0..N-1 space the codegen
        # emits, in order; the descriptor-set view reorganises nothing there.
        if tuple(x.flat_binding for x in self.resources) != tuple(range(len(self.resources))):
            raise ValueError("flat bindings must be the contiguous emitted 0..N-1 space, in order")
        # Within each descriptor set, set_binding must count from zero in order.
        counters: dict[int, int] = {}
        for item in self.resources:
            expected = counters.get(item.descriptor_set, 0)
            if item.set_binding != expected:
                raise ValueError("set bindings must count from zero within each descriptor set")
            counters[item.descriptor_set] = expected + 1
        if (self.uniform_set is None) != (self.uniform_flat_binding is None):
            raise ValueError("uniform set and uniform flat binding must be present together")
        if self.uniform_flat_binding is not None:
            if type(self.uniform_flat_binding) is not int or self.uniform_flat_binding < 0:
                raise TypeError("uniform flat binding must be an exact nonnegative int")
            # The emitted uniform block sits at binding = len(resources).
            if self.uniform_flat_binding != len(self.resources):
                raise ValueError("uniform flat binding must follow the resource bindings")
            if self.uniform_set != _UNIFORM_SET[self.stage]:
                raise ValueError("uniform set must match the stage convention")

    def sets(self) -> dict[int, tuple[str, ...]]:
        """Map each descriptor set to the resource names it holds, in order."""
        grouped: dict[int, list[str]] = {}
        for item in self.resources:
            grouped.setdefault(item.descriptor_set, []).append(item.name)
        return {index: tuple(names) for index, names in sorted(grouped.items())}


def plan_resource_sets(shader: DirectShader) -> ResourceSetLayout:
    """Derive the descriptor-set layout for an emitted DirectShader.

    Pure and additive: the shader and its GLSL source are read, never changed.
    """
    if type(shader) is not DirectShader:
        raise TypeError("shader must be an exact DirectShader")
    stage = shader.stage
    resource_sets = _RESOURCE_SETS[stage]
    assignments: list[ResourceSetAssignment] = []
    set_counters: dict[int, int] = {}
    for binding in shader.bindings:
        access = "read" if binding.mode == "readonly" else "write"
        if access not in resource_sets:
            raise ResourceSetLayoutError(
                f"{stage} resource '{binding.name}' is {access}-access, "
                f"which the {stage} descriptor-set profile does not admit")
        descriptor_set = resource_sets[access]
        slot = set_counters.get(descriptor_set, 0)
        set_counters[descriptor_set] = slot + 1
        assignments.append(ResourceSetAssignment(
            binding.name, binding.kind, access, binding.binding, descriptor_set, slot))
    if shader.uniform_params:
        uniform_set: int | None = _UNIFORM_SET[stage]
        uniform_flat_binding: int | None = len(shader.bindings)
    else:
        uniform_set = None
        uniform_flat_binding = None
    return ResourceSetLayout(stage, tuple(assignments), uniform_set, uniform_flat_binding)


@dataclass(frozen=True, slots=True)
class ImageDescriptor:
    """One storage image, placed in the image table with its physical slot."""

    name: str
    access: str                     # "read" | "read_write"
    descriptor_set: int             # 0 read-only, 1 read/write (compute convention)
    set_binding: int                # per-set slot
    physical_index: int             # global texture-table slot, independent of buffers
    usage_flags: tuple[str, ...]    # texture-creation flags the binder must set

    def __post_init__(self) -> None:
        if type(self) is not ImageDescriptor:
            raise TypeError("ImageDescriptor subclasses are unsupported")
        if type(self.name) is not str or not self.name:
            raise TypeError("image name must be an exact nonempty string")
        if type(self.access) is not str or self.access not in ("read", "read_write"):
            raise TypeError("image access must be exact 'read' or 'read_write'")
        for label, value in (("descriptor set", self.descriptor_set),
                             ("set binding", self.set_binding),
                             ("physical index", self.physical_index)):
            if type(value) is not int or value < 0:
                raise TypeError(f"image {label} must be an exact nonnegative int")
        # The flags are derived from access, never supplied freely, so a record can
        # never carry the simultaneous flag without the shader-read flag beside it.
        if self.usage_flags != _IMAGE_USAGE_FLAGS.get(self.access):
            raise ValueError("image usage flags must match the access convention")


@dataclass(frozen=True, slots=True)
class ImageTableLayout:
    """The storage-image table of a whole shader, kept apart from the buffers."""

    stage: str
    images: tuple[ImageDescriptor, ...]

    def __post_init__(self) -> None:
        if type(self) is not ImageTableLayout:
            raise TypeError("ImageTableLayout subclasses are unsupported")
        if type(self.stage) is not str or self.stage not in ("compute", "fragment"):
            raise TypeError("layout stage must be exact 'compute' or 'fragment'")
        if (type(self.images) is not tuple or
                any(type(x) is not ImageDescriptor for x in self.images)):
            raise TypeError("images must be a tuple of exact ImageDescriptor records")
        # Physical slots are the contiguous 0..N-1 texture table, in order.
        if tuple(x.physical_index for x in self.images) != tuple(range(len(self.images))):
            raise ValueError("physical indices must be the contiguous 0..N-1 table, in order")
        # Each (set, binding) pair identifies one image: a collision would make the
        # physical ordering ambiguous and the GLSL bindings clash.
        seen: set[tuple[int, int]] = set()
        for image in self.images:
            key = (image.descriptor_set, image.set_binding)
            if key in seen:
                raise ValueError("two images share a (descriptor set, binding) slot")
            seen.add(key)

    def by_physical_slot(self) -> tuple[str, ...]:
        """Image names in physical texture-slot order (slot 0 first)."""
        return tuple(image.name for image in self.images)


def plan_image_table(shader: DirectShader) -> ImageTableLayout:
    """Derive the storage-image table for an emitted DirectShader.

    Pure and additive, like ``plan_resource_sets``: a separate table so the
    image descriptors never commingle with the buffer bindings. The physical
    texture slot is assigned by ascending ``(descriptor_set, set_binding)`` --
    read-only images before read/write ones -- which reproduces the explicit
    SPIRV-Cross mapping the Mac return verified (readonly ``source_field`` at
    texture 0, read/write ``updated_field`` at texture 1), rather than the
    shader's resource-declaration order.
    """
    if type(shader) is not DirectShader:
        raise TypeError("shader must be an exact DirectShader")
    if shader.image_bindings and shader.stage != "compute":
        raise ResourceSetLayoutError(
            f"{shader.stage} shader carries storage images, "
            "which only the compute profile admits")
    ordered = sorted(shader.image_bindings, key=lambda b: (b.descriptor_set, b.binding))
    images: list[ImageDescriptor] = []
    for physical_index, binding in enumerate(ordered):
        access = _IMAGE_ACCESS[binding.mode]
        images.append(ImageDescriptor(
            binding.name, access, binding.descriptor_set, binding.binding,
            physical_index, _IMAGE_USAGE_FLAGS[access]))
    return ImageTableLayout(shader.stage, tuple(images))


# A sampled texture is created with the sampler (shader-read) usage only; it is
# never a storage image, so it carries none of the storage flags above. The name
# follows the SDL3-GPU / Metal convention (SDL_GPU_TEXTUREUSAGE_SAMPLER); unlike
# the storage flags, no Mac return has qualified a sampled texture, so this is a
# documented convention, not a hardware-verified datapoint.
_SAMPLER_USAGE_FLAGS: tuple[str, ...] = ("SAMPLER",)

# The sampler state the binder must build, named to match the S-exec oracle. Both
# axes are selectable: the state is chosen by the sampler's (filter, wrap) pair. The
# table records it so a binder is never left to guess it. A sampled texture with no
# clause defaults to (NEAREST, CLAMP_TO_EDGE), exactly as the oracle treats absent
# modes.
_SAMPLER_STATE_BY_FILTER_WRAP: dict[tuple[str, str], str] = {
    ("nearest", "clamp_to_edge"): "nearest_clamp_to_edge_v1",
    ("nearest", "repeat"): "nearest_repeat_v1",
    ("linear", "clamp_to_edge"): "linear_clamp_to_edge_v1",
    ("linear", "repeat"): "linear_repeat_v1",
}
_ADMITTED_SAMPLER_STATES = frozenset(_SAMPLER_STATE_BY_FILTER_WRAP.values())


@dataclass(frozen=True, slots=True)
class SamplerDescriptor:
    """One sampled texture, placed in BOTH the texture table and the sampler table.

    A combined ``sampler2D`` at a Vulkan binding is split by SPIRV-Cross into a
    Metal texture and a Metal sampler in two separate argument tables, so one
    descriptor carries a slot in each. The two slots are paired (the Nth sampled
    texture takes texture slot N and sampler slot N) but the tables are distinct,
    exactly as the Mac return asked ("separate sampler and image tables")."""

    name: str
    flat_binding: int               # flat GLSL binding, carried through untouched
    sampler_physical_index: int     # slot in the sampler table
    texture_physical_index: int     # slot in the (separate) texture table
    usage_flags: tuple[str, ...]    # texture-creation flags the binder must set
    sampler_state: str              # assumed sampler state (filter/wrap selection is later)

    def __post_init__(self) -> None:
        if type(self) is not SamplerDescriptor:
            raise TypeError("SamplerDescriptor subclasses are unsupported")
        if type(self.name) is not str or not self.name:
            raise TypeError("sampler name must be an exact nonempty string")
        for label, value in (("flat binding", self.flat_binding),
                             ("sampler physical index", self.sampler_physical_index),
                             ("texture physical index", self.texture_physical_index)):
            if type(value) is not int or value < 0:
                raise TypeError(f"sampler {label} must be an exact nonnegative int")
        # Flags and state are fixed conventions, never supplied freely, so a record
        # can never carry a storage flag or an unrecognised sampler state.
        if self.usage_flags != _SAMPLER_USAGE_FLAGS:
            raise ValueError("sampler usage flags must match the sampled-texture convention")
        if self.sampler_state not in _ADMITTED_SAMPLER_STATES:
            raise ValueError("sampler state must be an admitted nearest-filter state")


@dataclass(frozen=True, slots=True)
class SamplerTableLayout:
    """The sampled-texture tables of a whole shader: a sampler table and a texture
    table, kept apart from the std430 buffers and the storage-image table."""

    stage: str
    samplers: tuple[SamplerDescriptor, ...]

    def __post_init__(self) -> None:
        if type(self) is not SamplerTableLayout:
            raise TypeError("SamplerTableLayout subclasses are unsupported")
        if type(self.stage) is not str or self.stage not in ("compute", "fragment"):
            raise TypeError("layout stage must be exact 'compute' or 'fragment'")
        if (type(self.samplers) is not tuple or
                any(type(x) is not SamplerDescriptor for x in self.samplers)):
            raise TypeError("samplers must be a tuple of exact SamplerDescriptor records")
        # Each table is the contiguous 0..N-1 slot space, in order.
        if tuple(x.sampler_physical_index for x in self.samplers) != tuple(range(len(self.samplers))):
            raise ValueError("sampler physical indices must be the contiguous 0..N-1 table, in order")
        if tuple(x.texture_physical_index for x in self.samplers) != tuple(range(len(self.samplers))):
            raise ValueError("texture physical indices must be the contiguous 0..N-1 table, in order")
        # Each flat binding identifies one sampled texture: a collision would make
        # the physical ordering ambiguous and the GLSL bindings clash.
        seen: set[int] = set()
        for descriptor in self.samplers:
            if descriptor.flat_binding in seen:
                raise ValueError("two sampled textures share a flat binding")
            seen.add(descriptor.flat_binding)

    def by_sampler_slot(self) -> tuple[str, ...]:
        """Sampled-texture names in sampler-table slot order (slot 0 first)."""
        return tuple(descriptor.name for descriptor in self.samplers)

    def by_texture_slot(self) -> tuple[str, ...]:
        """Sampled-texture names in texture-table slot order (slot 0 first)."""
        # The two tables are populated in the same binding order, so a sampled
        # texture's sampler slot and texture slot share an index; the method pair
        # keeps the two tables addressable as the distinct tables they are.
        return tuple(
            descriptor.name
            for descriptor in sorted(self.samplers, key=lambda d: d.texture_physical_index))


def plan_sampler_table(shader: DirectShader) -> SamplerTableLayout:
    """Derive the sampled-texture tables for an emitted DirectShader.

    Pure and additive, like ``plan_image_table``: separate sampler and texture
    tables so the sampled-texture descriptors never commingle with the buffer
    bindings or the storage-image table. A sampled texture has no access mode and
    no descriptor set of its own, so the physical slot is assigned by ascending
    flat ``binding`` -- the order the codegen emitted the samplers in, after the
    std430 buffers and the UBO.
    """
    if type(shader) is not DirectShader:
        raise TypeError("shader must be an exact DirectShader")
    if shader.sampler_bindings and shader.stage != "compute":
        raise ResourceSetLayoutError(
            f"{shader.stage} shader carries sampled textures, "
            "which only the compute profile admits")
    ordered = sorted(shader.sampler_bindings, key=lambda b: b.binding)
    samplers: list[SamplerDescriptor] = []
    for physical_index, binding in enumerate(ordered):
        samplers.append(SamplerDescriptor(
            binding.name, binding.binding, physical_index, physical_index,
            _SAMPLER_USAGE_FLAGS, _SAMPLER_STATE_BY_FILTER_WRAP[(binding.filter, binding.wrap)]))
    return SamplerTableLayout(shader.stage, tuple(samplers))
