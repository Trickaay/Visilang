"""Private deterministic Slice-7 hybrid compiler for the sibling BVH Scan path."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path

from .bvh_reduce_v1 import (
    DownstreamShaderSnapshot,
    _canonical_json,
    _downstream_record,
    _load_manifest_json,
    _scene_record,
    _source_record,
)
from .compiler import compile_module
from .reduce_v1 import ReduceV1Artifact, compile_reduce_v1
from .reduce_runtime import ReduceArtifactIntegrity, seal_reduce_v1_artifact
from .scan_v1 import ScanArtifactIntegrity, ScanV1Artifact, compile_scan_v1, seal_scan_v1_artifact

_SCHEMA = "relativity.bvh-scan-v1.hybrid-manifest/v1"
_ROUTE = "c2-scan-v1-corrected-sibling"
_DOWNSTREAM = (
    "morton_encode", "radix_histogram_pass", "radix_scatter_pass", "karras_build",
    "init_leaves", "bounds_build_iter", "escape_index_iter", "raytrace",
)
_EXPECTED_STAGES = {
    "morton_encode": "compute", "radix_histogram_pass": "compute",
    "radix_scatter_pass": "compute", "karras_build": "compute",
    "init_leaves": "compute", "bounds_build_iter": "compute",
    "escape_index_iter": "compute", "raytrace": "fragment",
}
_EXPECTED_DISPATCH = {
    "morton_encode": "n", "radix_histogram_pass": "one",
    "radix_scatter_pass": "one", "karras_build": "n_internal",
    "init_leaves": "n", "bounds_build_iter": "n2",
    "escape_index_iter": "n2", "raytrace": None,
}
_EXPECTED_BINDINGS = {
    "morton_encode": ("positions", "morton", "prim_index"),
    "radix_histogram_pass": ("hist", "morton"),
    "radix_scatter_pass": ("morton", "prefix", "morton_tmp", "prim_index_tmp", "prim_index"),
    "karras_build": ("morton", "bvh_left", "bvh_right"),
    "init_leaves": ("bvh_left", "bvh_right"),
    "bounds_build_iter": ("bvh_left", "prim_index", "positions", "bvh_bmin", "bvh_bmax", "bvh_right"),
    "escape_index_iter": ("bvh_left", "bvh_right", "bvh_escape"),
    "raytrace": ("bvh_bmin", "bvh_bmax", "bvh_left", "prim_index", "positions", "bvh_escape"),
}
_TRUST = {
    "direct_reduce_no_fallback": True,
    "direct_scan_no_fallback": True,
    "gpu_runtime_verified": False,
    "headless_glsl_spirv_msl_verified": True,
    "native_metal_runtime_verified": False,
    "portable_artifacts_authenticated": False,
    "provenance_authenticated": False,
    "public_cutover": False,
    "stable_scatter_semantics_verified": False,
    "versioned_downstream_corrected": True,
}
_PACKAGE = Path(__file__).resolve().parent
_ROOT = _PACKAGE.parents[1]
_REDUCE_SOURCE = _PACKAGE / "kernels/bvh_pipeline_reduce_v1.rfrk"
_SCAN_SOURCE = _PACKAGE / "kernels/bvh_pipeline_scan_v1.rfrk"
_DOWNSTREAM_SOURCE = _PACKAGE / "kernels/bvh_pipeline_scan_v1_downstream.rfrk"
_C2_SOURCE = _PACKAGE / "kernels/bvh_pipeline_reduce_v1_downstream.rfrk"
_C2_COMPILER = _PACKAGE / "bvh_reduce_v1.py"
_C2_HOST = _PACKAGE / "gpu_bvh_pipeline_reduce_v1.py"
_ACCEPTED_C2 = {
    _C2_SOURCE: "36ba7904f979b2da6ade90071c68ebfad7a21d29bad12a150468fd8c07cef76e",
    _C2_COMPILER: "2d0907b6ac15d0480ba2fa5612c861f65ff3bfb5ff0a5ec6b77975d77b4f560d",
    _C2_HOST: "447bdcc2d782ce1bb79f13271a50eb5a2ef85485663466e8b3df33fa1f74a133",
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _integrity_record(value: object) -> dict:
    names = (
        "compiler_route", "source_sha256", "typed_ir_sha256", "metadata_sha256",
        "shader_glsl_sha256", "glsl_sha256", "spirv_sha256", "msl_sha256",
        "provenance_authenticated", "portable_artifacts_authenticated",
    )
    return {name: getattr(value, name) for name in names}


def _scan_record(artifact: ScanV1Artifact, integrity: ScanArtifactIntegrity) -> dict:
    shader = artifact.shader
    return {
        "bindings": [{
            "binding": b.binding, "combine_operator": b.combine_op,
            "element_type": b.elem_type, "identity": b.identity, "kind": b.kind,
            "mode": b.mode, "name": b.name, "struct_name": b.struct_name,
        } for b in shader.bindings],
        "compiler_route": "scan-v1-direct",
        "dispatch_parameter": shader.dispatch_param,
        "emitted_name": shader.name,
        "glsl_sha256": _sha(artifact.glsl_source.encode("utf-8")),
        "glsl_source": artifact.glsl_source,
        "integrity": _integrity_record(integrity),
        "local_size": shader.local_size,
        "logical_name": shader.name,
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


def _sibling_record(shader: DownstreamShaderSnapshot) -> dict:
    record = _downstream_record(shader)
    record["compiler_route"] = _ROUTE
    return record


def _manifest(scene, scene_integrity, scan, scan_integrity, downstream) -> dict:
    return {
        "schema": _SCHEMA,
        "shaders": [
            _scene_record(scene, scene_integrity), _scan_record(scan, scan_integrity),
            *(_sibling_record(shader) for shader in downstream),
        ],
        "sources": {
            "accepted_c2_compiler": _source_record(_C2_COMPILER, role="accepted-c2-protected-reference"),
            "accepted_c2_downstream": _source_record(_C2_SOURCE, role="accepted-c2-protected-reference"),
            "accepted_c2_host": _source_record(_C2_HOST, role="accepted-c2-protected-reference"),
            "corrected_downstream": _source_record(_DOWNSTREAM_SOURCE),
            "reduce_bvh": _source_record(_REDUCE_SOURCE),
            "scan": _source_record(_SCAN_SOURCE),
        },
        "trust_boundary": dict(_TRUST),
    }


@dataclass(frozen=True, slots=True)
class BVHScanV1Program:
    scene_bounds: ReduceV1Artifact
    scene_integrity: ReduceArtifactIntegrity
    scan: ScanV1Artifact
    scan_integrity: ScanArtifactIntegrity
    downstream: tuple[DownstreamShaderSnapshot, ...]
    manifest_json: str

    def __post_init__(self) -> None:
        if type(self) is not BVHScanV1Program:
            raise TypeError("BVHScanV1Program subclasses are unsupported")
        if type(self.scene_bounds) is not ReduceV1Artifact or type(self.scene_integrity) is not ReduceArtifactIntegrity:
            raise TypeError("scene artifact and integrity must be exact Reduce-v1 records")
        if type(self.scan) is not ScanV1Artifact or type(self.scan_integrity) is not ScanArtifactIntegrity:
            raise TypeError("scan artifact and integrity must be exact Scan-v1 records")
        if self.scene_integrity != seal_reduce_v1_artifact(self.scene_bounds):
            raise ValueError("scene artifact integrity mismatch")
        if self.scan_integrity != seal_scan_v1_artifact(self.scan):
            raise ValueError("scan artifact integrity mismatch")
        if self.scene_bounds.shader.name != "scene_bounds":
            raise ValueError("scene shader identity mismatch")
        if self.scan.shader.name != "radix_bucket_offsets_scan_v1":
            raise ValueError("scan shader identity mismatch")
        if type(self.downstream) is not tuple or any(type(x) is not DownstreamShaderSnapshot for x in self.downstream):
            raise TypeError("downstream must contain exact immutable snapshots")
        if tuple(shader.name for shader in self.downstream) != _DOWNSTREAM:
            raise ValueError("sibling downstream identities or order mismatch")
        for shader in self.downstream:
            if (shader.stage != _EXPECTED_STAGES[shader.name]
                    or shader.dispatch_param != _EXPECTED_DISPATCH[shader.name]
                    or shader.local_size != 64):
                raise ValueError(f"sibling downstream stage/dispatch mismatch: {shader.name}")
            if tuple(b.binding for b in shader.bindings) != tuple(range(len(shader.bindings))):
                raise ValueError(f"sibling downstream binding order mismatch: {shader.name}")
            if tuple(b.name for b in shader.bindings) != _EXPECTED_BINDINGS[shader.name]:
                raise ValueError(f"sibling downstream binding identity mismatch: {shader.name}")
        candidate = _load_manifest_json(self.manifest_json)
        if candidate.get("schema") != _SCHEMA or candidate.get("trust_boundary") != _TRUST:
            raise ValueError("BVH Scan-v1 manifest schema or trust mismatch")
        expected = _canonical_json(_manifest(
            self.scene_bounds, self.scene_integrity, self.scan,
            self.scan_integrity, self.downstream,
        ))
        if self.manifest_json != expected:
            raise ValueError("BVH Scan-v1 manifest differs from immutable records")


def _verify_accepted_c2() -> None:
    for path, expected in _ACCEPTED_C2.items():
        if not path.is_file() or _sha(path.read_bytes()) != expected:
            raise ValueError(f"accepted C2 input mismatch: {path.relative_to(_ROOT).as_posix()}")


def compile_bvh_scan_v1(workdir: str | Path) -> BVHScanV1Program:
    """Compile direct Reduce + exclusive Scan and corrected sibling successors."""
    if type(workdir) is not str and not isinstance(workdir, Path):
        raise TypeError("workdir must be str or Path")
    _verify_accepted_c2()
    root = Path(workdir)
    root.mkdir(parents=True, exist_ok=False)
    scene = compile_reduce_v1(
        _REDUCE_SOURCE.read_text(encoding="utf-8"),
        source_id="kernels/bvh_pipeline_reduce_v1.rfrk",
        workdir=root / "reduce-scene-bounds",
    )
    scan = compile_scan_v1(
        _SCAN_SOURCE.read_text(encoding="utf-8"),
        source_id="kernels/bvh_pipeline_scan_v1.rfrk",
        workdir=root / "scan-bucket-offsets",
    )
    output = root / "c2-scan-v1-corrected-sibling"
    compiled = compile_module(_DOWNSTREAM_SOURCE.read_text(encoding="utf-8"), workdir=str(output))
    if tuple(compiled.shaders) != _DOWNSTREAM:
        raise ValueError("sibling downstream shader identities or order mismatch")
    downstream = tuple(
        DownstreamShaderSnapshot.from_legacy(
            compiled[name], spirv=(output / f"{name}.spv").read_bytes(),
        ) for name in _DOWNSTREAM
    )
    scene_integrity = seal_reduce_v1_artifact(scene)
    scan_integrity = seal_scan_v1_artifact(scan)
    manifest_json = _canonical_json(_manifest(
        scene, scene_integrity, scan, scan_integrity, downstream,
    ))
    return BVHScanV1Program(
        scene, scene_integrity, scan, scan_integrity, downstream, manifest_json,
    )


__all__ = ("BVHScanV1Program", "compile_bvh_scan_v1")
