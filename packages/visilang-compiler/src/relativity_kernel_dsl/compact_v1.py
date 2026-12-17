"""Private headless compiler facade and artifact boundary for Compact-v1."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from ._ir_codegen_glsl import (
    DirectBinding,
    DirectShader,
    DirectUniformParam,
    compile_compact_ir_kernel_direct,
)
from ._ir_dump import dump_module
from ._ir_validation import validate_module
from .compact_frontend import parse_compact_v1
from .compact_lowering import lower_compact_module


class CompactV1CompileError(ValueError):
    pass


class CompactV1ArtifactError(ValueError):
    """A Compact-v1 artifact, metadata document, or integrity record failed closed."""


_METADATA_SCHEMA = "relativity.compact-v1.metadata/v1"
_COMPILER_ROUTE = "compact-v1-direct"
_PROFILE = ("poc0", "compact_region_u32_nonzero_v1")
_BUFFER_PATTERN = re.compile(
    r"\b(constant|device)\s+([A-Za-z_][A-Za-z0-9_]*)\s*&[^,\n]*?"
    r"\[\[buffer\((\d+)\)\]\]"
)


@dataclass(frozen=True, slots=True)
class CompactV1Artifact:
    source: str
    typed_ir_dump: str
    shader: DirectShader
    metadata_json: str
    glsl_source: str
    spirv: bytes
    msl_source: str
    dispatch_workgroups: tuple[int, int, int]

    def __post_init__(self) -> None:
        if type(self) is not CompactV1Artifact:
            raise TypeError("CompactV1Artifact subclasses are unsupported")
        if type(self.source) is not str or not self.source:
            raise TypeError("source must be an exact non-empty str")
        if (type(self.typed_ir_dump) is not str or type(self.metadata_json) is not str
                or type(self.glsl_source) is not str):
            raise TypeError("compiler text artifacts must be exact str")
        if type(self.shader) is not DirectShader or self.shader.glsl_source != self.glsl_source:
            raise ValueError("shader and facade GLSL disagree")
        if (type(self.spirv) is not bytes or not self.spirv
                or type(self.msl_source) is not str or not self.msl_source):
            raise TypeError("headless artifacts must be exact non-empty values")
        if (type(self.dispatch_workgroups) is not tuple
                or any(type(value) is not int for value in self.dispatch_workgroups)
                or self.dispatch_workgroups != (1, 1, 1)):
            raise ValueError("Compact-v1 requires exactly one workgroup")


@dataclass(frozen=True, slots=True)
class CompactArtifactIntegrity:
    """Unkeyed hashes providing substitution integrity only.

    The hashes must be supplied by a separately trusted caller. They do not
    authenticate provenance or portable compiler artifacts.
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
        if type(self) is not CompactArtifactIntegrity:
            raise TypeError("CompactArtifactIntegrity subclasses are unsupported")
        if type(self.compiler_route) is not str or self.compiler_route != _COMPILER_ROUTE:
            raise TypeError("integrity compiler route must be exact compact-v1-direct")
        for name in (
            "source_sha256", "typed_ir_sha256", "metadata_sha256",
            "shader_glsl_sha256", "glsl_sha256", "spirv_sha256", "msl_sha256",
        ):
            value = getattr(self, name)
            if type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise TypeError(
                    f"integrity {name} must be an exact lowercase SHA-256 hex digest"
                )
        if (type(self.provenance_authenticated) is not bool
                or self.provenance_authenticated is not False):
            raise TypeError("provenance authentication claim must be exact false")
        if (type(self.portable_artifacts_authenticated) is not bool
                or self.portable_artifacts_authenticated is not False):
            raise TypeError("portable-artifact authentication claim must be exact false")


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=True, allow_nan=False, sort_keys=True,
        separators=(",", ":"),
    ) + "\n"


def _json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise CompactV1ArtifactError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(token: str):
    raise CompactV1ArtifactError(f"nonfinite JSON constant: {token}")


def _same_json_types(value: object, expected: object) -> bool:
    if type(value) is not type(expected):
        return False
    if type(expected) is dict:
        return (
            value.keys() == expected.keys()
            and all(_same_json_types(value[key], expected[key]) for key in expected)
        )
    if type(expected) is list:
        return len(value) == len(expected) and all(
            _same_json_types(item, wanted) for item, wanted in zip(value, expected)
        )
    return value == expected


def _revalidate_shader(shader: object) -> DirectShader:
    if type(shader) is not DirectShader:
        raise CompactV1ArtifactError("artifact shader must be exact immutable DirectShader")
    try:
        bindings = tuple(
            DirectBinding(
                binding.name, binding.kind, binding.binding, binding.mode,
                binding.elem_type, binding.struct_name, binding.combine_op,
                binding.identity, binding.reduction,
            )
            for binding in shader.bindings
            if type(binding) is DirectBinding
        )
        if len(bindings) != len(shader.bindings):
            raise TypeError("non-exact binding")
        uniforms = tuple(
            DirectUniformParam(param.name, param.type)
            for param in shader.uniform_params
            if type(param) is DirectUniformParam
        )
        if len(uniforms) != len(shader.uniform_params):
            raise TypeError("non-exact uniform")
        rebuilt = DirectShader(
            shader.name, shader.stage, shader.glsl_source, bindings, uniforms,
            shader.dispatch_param, shader.local_size,
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise CompactV1ArtifactError(f"malformed or mutable shader metadata: {exc}") from exc
    if rebuilt != shader:
        raise CompactV1ArtifactError("shader metadata does not round-trip exactly")
    return shader


def _observe_msl_slots(msl_source: str) -> dict:
    observed = [
        (qualifier, struct_name, int(slot))
        for qualifier, struct_name, slot in _BUFFER_PATTERN.findall(msl_source)
    ]
    slots = [slot for _, _, slot in observed]
    if len(observed) != 5:
        raise CompactV1ArtifactError("MSL must expose exactly five buffer slots")
    if len(slots) != len(set(slots)):
        raise CompactV1ArtifactError("MSL buffer slots are duplicate")
    if sorted(slots) != [0, 1, 2, 3, 4]:
        raise CompactV1ArtifactError("MSL buffer slots are noncontiguous or missing")
    expected = [
        ("constant", "UBO", 0),
        ("device", "Occupancy", 1),
        ("device", "Active_cell_ids", 2),
        ("device", "Candidate_cell_ids", 3),
        ("device", "Active_count", 4),
    ]
    if sorted(observed, key=lambda item: item[2]) != expected:
        raise CompactV1ArtifactError(
            "MSL slot qualifiers or struct names disagree with Compact-v1"
        )
    return {
        "observation_scope": "local/nonportable",
        "portable_semantic_requirement": False,
        "uniforms": [{"name": "count", "struct_name": "UBO", "slot": 0}],
        "bindings": [
            {"name": "occupancy", "struct_name": "Occupancy", "slot": 1},
            {"name": "active_cell_ids", "struct_name": "Active_cell_ids", "slot": 2},
            {"name": "candidate_cell_ids", "struct_name": "Candidate_cell_ids", "slot": 3},
            {"name": "active_count", "struct_name": "Active_count", "slot": 4},
        ],
    }


def _metadata_document(shader: DirectShader, msl_source: str) -> dict:
    return {
        "schema": _METADATA_SCHEMA,
        "compiler_route": _COMPILER_ROUTE,
        "profile": list(_PROFILE),
        "name": shader.name,
        "stage": shader.stage,
        "logical_type": "u32",
        "predicate": "nonzero_u32",
        "order": "source",
        "implementation": "serial-single-invocation",
        "local_size": shader.local_size,
        "dispatch_policy": "one-workgroup",
        "scratch_bytes": 0,
        "host_prefill": False,
        "result_count_write": "shader",
        "dispatch_parameter": shader.dispatch_param,
        "uniform_parameters": [
            {"name": param.name, "type": param.type} for param in shader.uniform_params
        ],
        "bindings": [
            {
                "name": binding.name,
                "kind": binding.kind,
                "binding": binding.binding,
                "access": binding.mode,
                "element_type": binding.elem_type,
                "struct_name": binding.struct_name,
            }
            for binding in shader.bindings
        ],
        "externally_observed_msl_slots": _observe_msl_slots(msl_source),
    }


def _validate_artifact(artifact: object) -> CompactV1Artifact:
    if type(artifact) is not CompactV1Artifact:
        raise CompactV1ArtifactError("artifact must be an exact immutable CompactV1Artifact")
    if (type(artifact.source) is not str or not artifact.source
            or type(artifact.typed_ir_dump) is not str
            or type(artifact.metadata_json) is not str
            or type(artifact.glsl_source) is not str
            or type(artifact.spirv) is not bytes or not artifact.spirv
            or type(artifact.msl_source) is not str or not artifact.msl_source):
        raise CompactV1ArtifactError("artifact fields must retain exact immutable types")
    if (type(artifact.dispatch_workgroups) is not tuple
            or len(artifact.dispatch_workgroups) != 3
            or any(type(value) is not int for value in artifact.dispatch_workgroups)
            or artifact.dispatch_workgroups != (1, 1, 1)):
        raise CompactV1ArtifactError("artifact dispatch must be exact one-workgroup tuple")
    shader = _revalidate_shader(artifact.shader)
    if (shader.name != "fmm_leaf_active_cells_compact_v1"
            or shader.stage != "compute"
            or type(shader.local_size) is not int or shader.local_size != 64
            or shader.dispatch_param != "count"
            or shader.uniform_params != (DirectUniformParam("count", "u32"),)
            or shader.bindings != (
                DirectBinding("candidate_cell_ids", "field", 0, "readonly", "u32", "Candidate_cell_ids"),
                DirectBinding("occupancy", "field", 1, "readonly", "u32", "Occupancy"),
                DirectBinding("active_cell_ids", "field", 2, "readwrite", "u32", "Active_cell_ids"),
                DirectBinding("active_count", "field", 3, "readwrite", "u32", "Active_count"),
            )):
        raise CompactV1ArtifactError("artifact shader differs from the exact Compact-v1 profile")
    if type(shader.glsl_source) is not str or shader.glsl_source != artifact.glsl_source:
        raise CompactV1ArtifactError("artifact shader and facade GLSL disagree")
    try:
        parse_compact_v1(artifact.source, source_id="compact/artifact-validation.rfrk")
    except (TypeError, ValueError) as exc:
        raise CompactV1ArtifactError(f"artifact source is not valid Compact-v1: {exc}") from exc
    expected = _metadata_document(shader, artifact.msl_source)
    try:
        document = json.loads(
            artifact.metadata_json,
            object_pairs_hook=_json_pairs,
            parse_constant=_reject_constant,
        )
    except CompactV1ArtifactError:
        raise
    except (TypeError, ValueError, UnicodeError) as exc:
        raise CompactV1ArtifactError(f"malformed Compact metadata JSON: {exc}") from exc
    if type(document) is not dict or not _same_json_types(document, expected):
        raise CompactV1ArtifactError(
            "artifact metadata differs from the exact Compact-v1 contract"
        )
    if artifact.metadata_json != _canonical_json(document):
        raise CompactV1ArtifactError("artifact metadata JSON is not canonical")
    return artifact


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _artifact_integrity(artifact: object) -> CompactArtifactIntegrity:
    checked = _validate_artifact(artifact)
    return CompactArtifactIntegrity(
        compiler_route=_COMPILER_ROUTE,
        source_sha256=_sha256(checked.source.encode("utf-8")),
        typed_ir_sha256=_sha256(checked.typed_ir_dump.encode("utf-8")),
        metadata_sha256=_sha256(checked.metadata_json.encode("utf-8")),
        shader_glsl_sha256=_sha256(checked.shader.glsl_source.encode("utf-8")),
        glsl_sha256=_sha256(checked.glsl_source.encode("utf-8")),
        spirv_sha256=_sha256(checked.spirv),
        msl_sha256=_sha256(checked.msl_source.encode("utf-8")),
        provenance_authenticated=False,
        portable_artifacts_authenticated=False,
    )


def seal_compact_v1_artifact(artifact: CompactV1Artifact) -> CompactArtifactIntegrity:
    """Create substitution integrity only; unkeyed hashes do not authenticate provenance or portable artifacts."""
    return _artifact_integrity(artifact)


def validate_compact_v1_artifact(
    artifact: CompactV1Artifact, integrity: CompactArtifactIntegrity,
) -> None:
    """Validate an artifact against a mandatory separately supplied record."""
    if type(integrity) is not CompactArtifactIntegrity:
        raise CompactV1ArtifactError(
            "integrity must be an exact CompactArtifactIntegrity record"
        )
    try:
        rebuilt = CompactArtifactIntegrity(
            integrity.compiler_route, integrity.source_sha256,
            integrity.typed_ir_sha256, integrity.metadata_sha256,
            integrity.shader_glsl_sha256, integrity.glsl_sha256,
            integrity.spirv_sha256, integrity.msl_sha256,
            integrity.provenance_authenticated,
            integrity.portable_artifacts_authenticated,
        )
        observed = _artifact_integrity(artifact)
    except (AttributeError, TypeError, ValueError) as exc:
        raise CompactV1ArtifactError(f"invalid artifact or integrity record: {exc}") from exc
    if rebuilt != integrity or observed != integrity:
        raise CompactV1ArtifactError("artifact integrity mismatch")


def _tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise CompactV1CompileError(f"required headless tool unavailable: {name}")
    return path


def _run(command: list[str], context: str) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise CompactV1CompileError(
            f"{context} failed ({result.returncode}):\n{result.stdout}\n{result.stderr}"
        )


def compile_compact_v1(source: str, *, source_id: str,
                       workdir: str | Path) -> CompactV1Artifact:
    """Compile canonical Compact-v1 through real GLSL→SPIR-V→MSL tools."""
    if type(source) is not str or not source:
        raise TypeError("source must be an exact non-empty str")
    if type(workdir) is not str and not isinstance(workdir, Path):
        raise TypeError("workdir must be str or Path")
    module = lower_compact_module(parse_compact_v1(source, source_id=source_id))
    diagnostics = validate_module(module)
    if diagnostics:
        first = diagnostics[0]
        raise CompactV1CompileError(f"invalid Compact TypedIR: {first.code}: {first.message}")
    typed_ir_dump = dump_module(module)
    shader = compile_compact_ir_kernel_direct(module, module.entries[0])
    output = Path(workdir)
    output.mkdir(parents=True, exist_ok=False)
    glsl_path = output / f"{shader.name}.comp"
    spirv_path = output / f"{shader.name}.spv"
    msl_path = output / f"{shader.name}.msl"
    glsl_path.write_bytes(shader.glsl_source.encode("utf-8"))
    _run([_tool("glslangValidator"), "-V", "--target-env", "vulkan1.1",
          str(glsl_path), "-o", str(spirv_path)], "glslangValidator")
    _run([_tool("spirv-cross"), "--msl", str(spirv_path), "--output", str(msl_path)],
         "spirv-cross")
    msl_source = msl_path.read_text(encoding="utf-8")
    return CompactV1Artifact(
        source=source,
        typed_ir_dump=typed_ir_dump,
        shader=shader,
        metadata_json=_canonical_json(_metadata_document(shader, msl_source)),
        glsl_source=shader.glsl_source,
        spirv=spirv_path.read_bytes(),
        msl_source=msl_source,
        dispatch_workgroups=(1, 1, 1),
    )


__all__ = (
    "CompactArtifactIntegrity", "CompactV1Artifact", "CompactV1ArtifactError",
    "CompactV1CompileError", "compile_compact_v1", "seal_compact_v1_artifact",
    "validate_compact_v1_artifact",
)
