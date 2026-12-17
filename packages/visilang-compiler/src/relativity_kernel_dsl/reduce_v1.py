"""Private, direct-only Reduce-v1 compilation facade.

This module is intentionally absent from the package facade.  It selects only
the versioned Reduce frontend and private direct backend; no compatibility
adapter or legacy compiler route is imported or available as a fallback.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from ._ir_codegen_glsl import DirectShader, compile_reduce_ir_kernel_direct
from ._ir_dump import dump_module
from ._ir_validation import validate_module
from .reduce_frontend import parse_reduce_v1
from .reduce_lowering import lower_reduce_module

_METADATA_SCHEMA = "relativity.reduce-v1.metadata/v1"


class ReduceV1CompileError(ValueError):
    """A direct Reduce-v1 headless compilation step failed."""


@dataclass(frozen=True, slots=True)
class ReduceV1Artifact:
    source: str
    typed_ir_dump: str
    shader: DirectShader
    metadata_json: str
    glsl_source: str
    spirv: bytes
    msl_source: str

    def __post_init__(self) -> None:
        if type(self) is not ReduceV1Artifact:
            raise TypeError("ReduceV1Artifact subclasses are unsupported")
        if type(self.source) is not str or not self.source:
            raise TypeError("source must be exact non-empty str")
        for name in ("typed_ir_dump", "metadata_json", "glsl_source", "msl_source"):
            if type(getattr(self, name)) is not str:
                raise TypeError(f"{name} must be exact str")
        if type(self.shader) is not DirectShader:
            raise TypeError("shader must be exact DirectShader")
        if type(self.spirv) is not bytes or not self.spirv:
            raise TypeError("spirv must be exact non-empty bytes")
        if self.shader.glsl_source != self.glsl_source:
            raise ValueError("shader and facade GLSL disagree")


def _canonical_json(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=True, allow_nan=False, sort_keys=True,
        separators=(",", ":"),
    ) + "\n"


def _metadata(shader: DirectShader) -> str:
    bindings = []
    for binding in shader.bindings:
        reduction = None
        if binding.reduction is not None:
            reduction = asdict(binding.reduction)
            reduction["identity_lanes"] = list(binding.reduction.identity_lanes)
            reduction["initial_bytes"] = binding.reduction.initial_bytes.hex()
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
            "reduction": reduction,
        })
    return _canonical_json({
        "schema": _METADATA_SCHEMA,
        "name": shader.name,
        "stage": shader.stage,
        "dispatch_parameter": shader.dispatch_param,
        "local_size": shader.local_size,
        "uniform_parameters": [asdict(param) for param in shader.uniform_params],
        "bindings": bindings,
    })


def _required_tool(name: str) -> Path:
    resolved = shutil.which(name)
    if resolved is None:
        raise ReduceV1CompileError(f"required headless tool unavailable: {name}")
    path = Path(resolved)
    if not path.is_file():
        raise ReduceV1CompileError(f"required headless tool is not a file: {name}")
    return path


def _run(command: list[str], context: str) -> None:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise ReduceV1CompileError(
            f"{context} failed ({result.returncode}):\n{result.stdout}\n{result.stderr}"
        )


def _tool_observations() -> tuple[dict, ...]:
    records = []
    for name in ("glslangValidator", "spirv-cross"):
        executable = _required_tool(name)
        if name == "glslangValidator":
            result = subprocess.run(
                [str(executable), "--version"], capture_output=True, text=True, check=True
            )
            version = next(line.strip() for line in result.stdout.splitlines() if line.strip())
        else:
            version = "no-simple-version-flag"
        records.append({
            "name": name,
            "version_observation": version,
            "executable_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
            "observation_scope": "local/nonportable",
            "portable_semantic_requirement": False,
        })
    return tuple(records)


def compile_reduce_v1(source: str, *, source_id: str, workdir: str | Path) -> ReduceV1Artifact:
    """Compile one explicit Reduce-v1 source through the direct route only."""
    if type(source) is not str or not source:
        raise TypeError("source must be exact non-empty str")
    if type(source_id) is not str or not source_id:
        raise TypeError("source_id must be exact non-empty str")
    if type(workdir) is not str and not isinstance(workdir, Path):
        raise TypeError("workdir must be str or Path")

    syntax = parse_reduce_v1(source, source_id=source_id)
    module = lower_reduce_module(syntax)
    diagnostics = validate_module(module)
    if diagnostics:
        first = diagnostics[0]
        raise ReduceV1CompileError(f"invalid Reduce TypedIR: {first.code}: {first.message}")
    typed_ir_dump = dump_module(module)
    shader = compile_reduce_ir_kernel_direct(module, module.entries[0])

    output = Path(workdir)
    output.mkdir(parents=True, exist_ok=False)
    extension = ".comp" if shader.stage == "compute" else ".frag"
    glsl_path = output / f"{shader.name}{extension}"
    spirv_path = output / f"{shader.name}.spv"
    msl_path = output / f"{shader.name}.msl"
    glsl_path.write_bytes(shader.glsl_source.encode("utf-8"))
    _run([
        str(_required_tool("glslangValidator")), "-V", "--target-env", "vulkan1.1",
        str(glsl_path), "-o", str(spirv_path),
    ], f"glslangValidator ({shader.name})")
    _run([
        str(_required_tool("spirv-cross")), "--msl", str(spirv_path), "--output", str(msl_path),
    ], f"spirv-cross ({shader.name})")

    return ReduceV1Artifact(
        source=source,
        typed_ir_dump=typed_ir_dump,
        shader=shader,
        metadata_json=_metadata(shader),
        glsl_source=shader.glsl_source,
        spirv=spirv_path.read_bytes(),
        msl_source=msl_path.read_text(encoding="utf-8"),
    )


# Test/evidence seam kept on the private callable rather than package exports.
compile_reduce_v1.tool_observations = _tool_observations

__all__ = ("ReduceV1Artifact", "ReduceV1CompileError", "compile_reduce_v1")
