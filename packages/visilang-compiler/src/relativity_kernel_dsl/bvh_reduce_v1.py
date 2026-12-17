"""Private deterministic C2.2 hybrid compiler for the versioned BVH Reduce path."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from ._ir_codegen_glsl import DirectBinding, DirectUniformParam
from .compiler import BindingInfo, CompiledShader, compile_module
from .reduce_v1 import ReduceV1Artifact, compile_reduce_v1
from .reduce_runtime import ReduceArtifactIntegrity, seal_reduce_v1_artifact

_SCHEMA = "relativity.bvh-reduce-v1.hybrid-manifest/v1"
_DOWNSTREAM = (
    "morton_encode", "radix_sort_pass", "karras_build", "init_leaves",
    "bounds_build_iter", "escape_index_iter", "raytrace",
)
_EXPECTED_STAGES = {
    "morton_encode": "compute", "radix_sort_pass": "compute",
    "karras_build": "compute", "init_leaves": "compute",
    "bounds_build_iter": "compute", "escape_index_iter": "compute",
    "raytrace": "fragment",
}
_EXPECTED_DISPATCH = {
    "morton_encode": "n", "radix_sort_pass": "one", "karras_build": "n_internal",
    "init_leaves": "n", "bounds_build_iter": "n2", "escape_index_iter": "n2",
    "raytrace": None,
}
_EXPECTED_BINDING_NAMES = {
    "morton_encode": ("positions", "morton", "prim_index"),
    "radix_sort_pass": ("hist", "morton", "prefix", "morton_tmp", "prim_index_tmp", "prim_index"),
    "karras_build": ("morton", "bvh_left", "bvh_right"),
    "init_leaves": ("bvh_left", "bvh_right"),
    "bounds_build_iter": ("bvh_left", "prim_index", "positions", "bvh_bmin", "bvh_bmax", "bvh_right"),
    "escape_index_iter": ("bvh_left", "bvh_right", "bvh_escape"),
    "raytrace": ("bvh_bmin", "bvh_bmax", "bvh_left", "prim_index", "positions", "bvh_escape"),
}
_TRUST = {
    "direct_reduce_no_fallback": True,
    "gpu_runtime_verified": False,
    "headless_glsl_spirv_msl_verified": True,
    "legacy_downstream_byte_snapshot": False,
    "native_metal_runtime_verified": False,
    "public_cutover": False,
    "versioned_downstream_corrected": True,
}
_PACKAGE = Path(__file__).resolve().parent
_ROOT = _PACKAGE.parents[1]
_REDUCE_SOURCE = _PACKAGE / "kernels/bvh_pipeline_reduce_v1.rfrk"
_CORRECTED_DOWNSTREAM_SOURCE = _PACKAGE / "kernels/bvh_pipeline_reduce_v1_downstream.rfrk"
_LEGACY_SOURCE = _PACKAGE / "kernels/bvh_pipeline.rfrk"
_COMPILER_SOURCE = _PACKAGE / "compiler.py"
_LEGACY_HOST = _PACKAGE / "gpu_bvh_pipeline.py"
_ACCEPTED_PROTECTED = {
    _LEGACY_SOURCE: "fe636e42075e2612760525b16575a254cbbe150f8e7acff3c4d9fb0374bcfa51",
    _COMPILER_SOURCE: "70fb358bd53e1664c9c7830f6bdda8c1dea21ae54a33d1029d5c0652ee5cfe56",
    _LEGACY_HOST: "a09a2179eb6a076942663edcdcf0e4ae760b9334db5b30a9892d2a721faa3c32",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _text(value: object, label: str, *, allow_empty: bool = False) -> str:
    if type(value) is not str or (not value and not allow_empty) or "\x00" in value:
        raise TypeError(f"{label} must be an exact NUL-free string")
    return value


@dataclass(frozen=True, slots=True)
class UniformSnapshot:
    name: str
    type: str

    def __post_init__(self) -> None:
        if type(self) is not UniformSnapshot:
            raise TypeError("UniformSnapshot subclasses are unsupported")
        _text(self.name, "uniform name")
        _text(self.type, "uniform type")


@dataclass(frozen=True, slots=True)
class BindingSnapshot:
    name: str
    kind: str
    binding: int
    mode: str
    elem_type: str
    struct_name: str
    combine_op: str | None
    identity: float | tuple[float, ...] | None

    def __post_init__(self) -> None:
        if type(self) is not BindingSnapshot:
            raise TypeError("BindingSnapshot subclasses are unsupported")
        for value, label in ((self.name, "binding name"), (self.kind, "binding kind"),
                             (self.mode, "binding mode"), (self.elem_type, "binding element type"),
                             (self.struct_name, "binding struct name")):
            _text(value, label)
        if type(self.binding) is not int or self.binding < 0:
            raise TypeError("binding index must be an exact nonnegative int")
        if self.combine_op is not None:
            _text(self.combine_op, "combine operator")
        identity = self.identity
        if identity is not None:
            values = (identity,) if type(identity) is float else identity
            if type(values) is not tuple or not values or any(type(x) is not float or not math.isfinite(x) for x in values):
                raise TypeError("identity must be None, an exact finite float, or a tuple of exact finite floats")

    @classmethod
    def from_legacy(cls, binding: BindingInfo) -> "BindingSnapshot":
        if type(binding) is not BindingInfo:
            raise TypeError("binding must be exact legacy BindingInfo")
        identity = binding.identity
        if type(identity) is list:
            identity = tuple(identity)
        return cls(
            binding.name, binding.kind, binding.binding, binding.mode, binding.elem_type,
            binding.struct_name, binding.combine_op, identity,
        )


@dataclass(frozen=True, slots=True)
class DownstreamShaderSnapshot:
    name: str
    stage: str
    glsl_source: str
    spirv: bytes
    msl_source: str
    bindings: tuple[BindingSnapshot, ...]
    uniform_params: tuple[UniformSnapshot, ...]
    dispatch_param: str | None
    local_size: int

    def __post_init__(self) -> None:
        if type(self) is not DownstreamShaderSnapshot:
            raise TypeError("DownstreamShaderSnapshot subclasses are unsupported")
        _text(self.name, "shader name")
        if type(self.stage) is not str or self.stage not in ("compute", "fragment"):
            raise TypeError("stage must be exact compute or fragment")
        _text(self.glsl_source, "GLSL source")
        if type(self.spirv) is not bytes or not self.spirv:
            raise TypeError("SPIR-V must be exact nonempty bytes")
        _text(self.msl_source, "MSL source")
        if type(self.bindings) is not tuple or any(type(x) is not BindingSnapshot for x in self.bindings):
            raise TypeError("bindings must be a tuple of exact BindingSnapshot records")
        if type(self.uniform_params) is not tuple or any(type(x) is not UniformSnapshot for x in self.uniform_params):
            raise TypeError("uniform_params must be a tuple of exact UniformSnapshot records")
        if self.dispatch_param is not None:
            _text(self.dispatch_param, "dispatch parameter")
        if type(self.local_size) is not int or self.local_size <= 0:
            raise TypeError("local size must be an exact positive int")

    @classmethod
    def from_legacy(cls, shader: CompiledShader, *, spirv: bytes) -> "DownstreamShaderSnapshot":
        if type(shader) is not CompiledShader:
            raise TypeError("shader must be exact legacy CompiledShader")
        return cls(
            name=shader.name,
            stage=shader.stage,
            glsl_source=shader.glsl_source,
            spirv=spirv,
            msl_source=shader.msl_source,
            bindings=tuple(BindingSnapshot.from_legacy(binding) for binding in shader.bindings),
            uniform_params=tuple(UniformSnapshot(param.name, param.type) for param in shader.uniform_params),
            dispatch_param=shader.dispatch_param,
            local_size=shader.local_size,
        )


def _pairs_no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _strict_json_tree(value: object, path: str = "$") -> None:
    value_type = type(value)
    if value_type is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise TypeError(f"non-string JSON key at {path}")
            _strict_json_tree(child, f"{path}.{key}")
    elif value_type is list:
        for index, child in enumerate(value):
            _strict_json_tree(child, f"{path}[{index}]")
    elif value_type is float:
        if not math.isfinite(value):
            raise ValueError(f"nonfinite JSON number at {path}")
    elif value_type not in (str, int, bool, type(None)):
        raise TypeError(f"non-JSON exact type at {path}: {value_type.__name__}")


def _canonical_json(value: object) -> str:
    _strict_json_tree(value)
    return json.dumps(
        value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ) + "\n"


def _load_manifest_json(data: str) -> dict:
    _text(data, "manifest JSON")
    value = json.loads(
        data,
        object_pairs_hook=_pairs_no_duplicates,
        parse_constant=lambda token: (_ for _ in ()).throw(
            ValueError(f"nonfinite JSON constant: {token}")
        ),
    )
    if type(value) is not dict:
        raise TypeError("manifest root must be an exact JSON object")
    _strict_json_tree(value)
    if _canonical_json(value) != data:
        raise ValueError("manifest JSON must use the canonical dump")
    return value


def _binding_record(binding: BindingSnapshot) -> dict:
    identity = list(binding.identity) if type(binding.identity) is tuple else binding.identity
    return {
        "binding": binding.binding, "combine_operator": binding.combine_op,
        "element_type": binding.elem_type, "identity": identity, "kind": binding.kind,
        "mode": binding.mode, "name": binding.name, "struct_name": binding.struct_name,
    }


def _uniform_records(params: tuple[UniformSnapshot, ...]) -> list[dict]:
    return [{"name": param.name, "type": param.type} for param in params]


def _source_record(path: Path, *, role: str | None = None) -> dict:
    data = path.read_bytes()
    record = {
        "bytes": len(data), "path": path.relative_to(_ROOT).as_posix(), "sha256": _sha(data),
    }
    if role is not None:
        record["role"] = role
    return record


def _integrity_record(integrity: ReduceArtifactIntegrity) -> dict:
    return {
        "compiler_route": integrity.compiler_route,
        "glsl_sha256": integrity.glsl_sha256,
        "metadata_sha256": integrity.metadata_sha256,
        "msl_sha256": integrity.msl_sha256,
        "portable_artifacts_authenticated": integrity.portable_artifacts_authenticated,
        "provenance_authenticated": integrity.provenance_authenticated,
        "shader_glsl_sha256": integrity.shader_glsl_sha256,
        "source_sha256": integrity.source_sha256,
        "spirv_sha256": integrity.spirv_sha256,
        "typed_ir_sha256": integrity.typed_ir_sha256,
    }


def _scene_record(artifact: ReduceV1Artifact, integrity: ReduceArtifactIntegrity) -> dict:
    shader = artifact.shader
    bindings = []
    for binding in shader.bindings:
        if type(binding) is not DirectBinding:
            raise TypeError("Reduce shader binding is not an exact DirectBinding")
        bindings.append({
            "binding": binding.binding, "combine_operator": binding.combine_op,
            "element_type": binding.elem_type, "identity": binding.identity,
            "kind": binding.kind, "mode": binding.mode, "name": binding.name,
            "struct_name": binding.struct_name,
        })
    if any(type(param) is not DirectUniformParam for param in shader.uniform_params):
        raise TypeError("Reduce shader uniforms are not exact DirectUniformParam records")
    return {
        "bindings": bindings,
        "compiler_route": "reduce-v1-direct",
        "dispatch_parameter": shader.dispatch_param,
        "emitted_name": shader.name,
        "glsl_sha256": _sha(artifact.glsl_source.encode("utf-8")),
        "glsl_source": artifact.glsl_source,
        "integrity": _integrity_record(integrity),
        "local_size": shader.local_size,
        "logical_name": "scene_bounds",
        "metadata_json": artifact.metadata_json,
        "metadata_sha256": _sha(artifact.metadata_json.encode("utf-8")),
        "msl_sha256": _sha(artifact.msl_source.encode("utf-8")),
        "msl_source": artifact.msl_source,
        "source": artifact.source,
        "source_sha256": _sha(artifact.source.encode("utf-8")),
        "spirv_hex": artifact.spirv.hex(),
        "spirv_sha256": _sha(artifact.spirv),
        "stage": shader.stage,
        "typed_ir_dump": artifact.typed_ir_dump,
        "typed_ir_sha256": _sha(artifact.typed_ir_dump.encode("utf-8")),
        "uniform_parameters": [{"name": p.name, "type": p.type} for p in shader.uniform_params],
    }


def _downstream_record(shader: DownstreamShaderSnapshot) -> dict:
    return {
        "bindings": [_binding_record(binding) for binding in shader.bindings],
        "compiler_route": "c2-versioned-corrected",
        "dispatch_parameter": shader.dispatch_param,
        "emitted_name": shader.name,
        "glsl_sha256": _sha(shader.glsl_source.encode("utf-8")),
        "glsl_source": shader.glsl_source,
        "local_size": shader.local_size,
        "logical_name": shader.name,
        "msl_sha256": _sha(shader.msl_source.encode("utf-8")),
        "msl_source": shader.msl_source,
        "spirv_hex": shader.spirv.hex(),
        "spirv_sha256": _sha(shader.spirv),
        "stage": shader.stage,
        "uniform_parameters": _uniform_records(shader.uniform_params),
    }


def _manifest(artifact: ReduceV1Artifact, integrity: ReduceArtifactIntegrity,
              downstream: tuple[DownstreamShaderSnapshot, ...]) -> dict:
    return {
        "schema": _SCHEMA,
        "shaders": [_scene_record(artifact, integrity), *(_downstream_record(shader) for shader in downstream)],
        "sources": {
            "corrected_downstream": _source_record(_CORRECTED_DOWNSTREAM_SOURCE),
            "legacy_bvh": _source_record(_LEGACY_SOURCE, role="historical-protected-reference"),
            "legacy_compiler": _source_record(_COMPILER_SOURCE),
            "legacy_host": _source_record(_LEGACY_HOST),
            "reduce_bvh": _source_record(_REDUCE_SOURCE),
        },
        "trust_boundary": dict(_TRUST),
    }


@dataclass(frozen=True, slots=True)
class BVHReduceV1Program:
    scene_bounds: ReduceV1Artifact
    scene_integrity: ReduceArtifactIntegrity
    downstream: tuple[DownstreamShaderSnapshot, ...]
    manifest_json: str

    def __post_init__(self) -> None:
        if type(self) is not BVHReduceV1Program:
            raise TypeError("BVHReduceV1Program subclasses are unsupported")
        if type(self.scene_bounds) is not ReduceV1Artifact:
            raise TypeError("scene_bounds must be an exact ReduceV1Artifact")
        if type(self.scene_integrity) is not ReduceArtifactIntegrity:
            raise TypeError("scene_integrity must be an exact ReduceArtifactIntegrity")
        if self.scene_integrity != seal_reduce_v1_artifact(self.scene_bounds):
            raise ValueError("scene_bounds differs from its separately supplied integrity record")
        if type(self.downstream) is not tuple or any(type(x) is not DownstreamShaderSnapshot for x in self.downstream):
            raise TypeError("downstream must be a tuple of exact DownstreamShaderSnapshot records")
        if self.scene_bounds.shader.name != "scene_bounds" or self.scene_bounds.shader.stage != "compute":
            raise ValueError("Reduce scene-bounds identity or stage mismatch")
        if self.scene_bounds.shader.dispatch_param != "n" or self.scene_bounds.shader.local_size != 64:
            raise ValueError("Reduce scene-bounds dispatch contract mismatch")
        names = tuple(shader.name for shader in self.downstream)
        if names != _DOWNSTREAM:
            raise ValueError("legacy downstream shaders are missing, added, duplicated, or reordered")
        for shader in self.downstream:
            if shader.stage != _EXPECTED_STAGES[shader.name]:
                raise ValueError(f"downstream shader stage mismatch: {shader.name}")
            if shader.dispatch_param != _EXPECTED_DISPATCH[shader.name] or shader.local_size != 64:
                raise ValueError(f"downstream shader dispatch contract mismatch: {shader.name}")
            if tuple(binding.binding for binding in shader.bindings) != tuple(range(len(shader.bindings))):
                raise ValueError(f"downstream binding order mismatch: {shader.name}")
            if tuple(binding.name for binding in shader.bindings) != _EXPECTED_BINDING_NAMES[shader.name]:
                raise ValueError(f"downstream binding identity mismatch: {shader.name}")
        candidate = _load_manifest_json(self.manifest_json)
        if candidate.get("schema") != _SCHEMA:
            raise ValueError("unsupported hybrid BVH manifest schema")
        if candidate.get("trust_boundary") != _TRUST:
            raise ValueError("hybrid BVH trust boundary mismatch")
        if self.manifest_json != _canonical_json(
            _manifest(self.scene_bounds, self.scene_integrity, self.downstream)
        ):
            raise ValueError("hybrid BVH manifest differs from immutable program records")


def _verify_protected() -> None:
    for path, expected in _ACCEPTED_PROTECTED.items():
        if not path.is_file() or _sha(path.read_bytes()) != expected:
            raise ValueError(f"protected legacy input mismatch: {path.relative_to(_ROOT).as_posix()}")


def compile_bvh_reduce_v1(workdir: str | Path) -> BVHReduceV1Program:
    """Compile direct Reduce scene bounds and the corrected C2-only successors."""
    if type(workdir) is not str and not isinstance(workdir, Path):
        raise TypeError("workdir must be str or Path")
    _verify_protected()
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=False)
    reduce_source = _REDUCE_SOURCE.read_text(encoding="utf-8")
    downstream_source = _CORRECTED_DOWNSTREAM_SOURCE.read_text(encoding="utf-8")
    scene = compile_reduce_v1(
        reduce_source,
        source_id="kernels/bvh_pipeline_reduce_v1.rfrk",
        workdir=root / "reduce-scene-bounds",
    )
    downstream_dir = root / "c2-versioned-corrected-downstream"
    compiled_downstream = compile_module(downstream_source, workdir=str(downstream_dir))
    downstream_names = tuple(compiled_downstream.shaders)
    if downstream_names != _DOWNSTREAM:
        raise ValueError("corrected C2 downstream shader identities or order mismatch")
    downstream = tuple(
        DownstreamShaderSnapshot.from_legacy(
            compiled_downstream[name], spirv=(downstream_dir / f"{name}.spv").read_bytes()
        )
        for name in _DOWNSTREAM
    )
    scene_integrity = seal_reduce_v1_artifact(scene)
    manifest_json = _canonical_json(_manifest(scene, scene_integrity, downstream))
    return BVHReduceV1Program(scene, scene_integrity, downstream, manifest_json)


__all__ = (
    "BVHReduceV1Program", "BindingSnapshot", "DownstreamShaderSnapshot",
    "UniformSnapshot", "compile_bvh_reduce_v1",
)
