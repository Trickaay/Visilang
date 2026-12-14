"""Slice 8: reviewed Reduce-v1 goldens and the direct-only boundary.

Checked-in evidence is never generated or updated by tests.  Every test rebuilds
fresh observations in temporary directories and compares exact bytes.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

import pytest

from relativity_kernel_dsl._ir_codegen_glsl import (
    DirectGLSLError,
    compile_ir_kernel_direct,
)
from relativity_kernel_dsl._ir_poc0_adapter import IRAdapterError, compile_ir_kernel
from relativity_kernel_dsl.reduce_frontend import parse_reduce_v1
from relativity_kernel_dsl.reduce_lowering import lower_reduce_module
from relativity_kernel_dsl.reduce_v1 import ReduceV1Artifact, compile_reduce_v1

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/reduce-v1"
CANONICAL = GOLDEN / "canonical"
LOCAL = GOLDEN / "local"
SOURCE_PATH = CANONICAL / "scene_bounds.rfrk"
IR_PATH = CANONICAL / "scene_bounds.typed-ir.json"
GLSL_PATH = CANONICAL / "scene_bounds.glsl"
METADATA_PATH = CANONICAL / "scene_bounds.metadata.json"
MSL_PATH = LOCAL / "scene_bounds.msl"
MATRIX_PATH = LOCAL / "headless-matrix-v1.json"
MATRIX_SCHEMA = "relativity.reduce-v1.headless-matrix/v1"
MATRIX_ORDER = tuple(
    (operator, logical_type)
    for operator in ("min", "max", "add")
    for logical_type in ("f32", "vec2", "vec3", "vec4")
)
REQUIRED_PATHS = (SOURCE_PATH, IR_PATH, GLSL_PATH, METADATA_PATH, MSL_PATH, MATRIX_PATH)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2) + "\n").encode("utf-8")


def _pairs_without_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json_bytes(data: bytes):
    return json.loads(
        data.decode("utf-8"), object_pairs_hook=_pairs_without_duplicates,
        parse_constant=lambda token: (_ for _ in ()).throw(
            ValueError(f"nonfinite JSON constant: {token}")
        ),
    )


def _identity(operator: str, logical_type: str) -> str:
    lane = {"min": "+inf", "max": "-inf", "add": "+0.0"}[operator]
    if logical_type == "f32":
        return {"min": "+inf", "max": "-inf", "add": "0.0"}[operator]
    return f"{logical_type}({', '.join((lane,) * int(logical_type[-1]))})"


def _matrix_source(operator: str, logical_type: str) -> str:
    return f"""\
field values: {logical_type}[]
kernel reduce_{operator}_{logical_type}(n: i32):
    reduce i in range(n) ordering=unordered:
        result: {logical_type} = {operator}(identity={_identity(operator, logical_type)}) of values[i]
"""


def _binding_records(artifact: ReduceV1Artifact) -> list[dict]:
    metadata = _load_json_bytes(artifact.metadata_json.encode("utf-8"))
    return metadata["bindings"]


def _translated_slots(msl: str) -> list[int]:
    return [int(slot) for slot in re.findall(r"\[\[buffer\((\d+)\)\]\]", msl)]


def _build_matrix(workdir: Path) -> dict:
    cases = []
    for order, (operator, logical_type) in enumerate(MATRIX_ORDER):
        source = _matrix_source(operator, logical_type)
        source_id = f"matrix/{order:02d}-{operator}-{logical_type}.rfrk"
        artifact = compile_reduce_v1(source, source_id=source_id, workdir=workdir / f"case-{order:02d}")
        bindings = _binding_records(artifact)
        cases.append({
            "order": order,
            "source_id": source_id,
            "source": source,
            "operator": operator,
            "logical_type": logical_type,
            "shader_name": artifact.shader.name,
            "shader_sha256": _sha256(
                artifact.typed_ir_dump.encode("utf-8")
                + artifact.glsl_source.encode("utf-8")
                + artifact.metadata_json.encode("utf-8")
            ),
            "glsl_sha256": _sha256(artifact.glsl_source.encode("utf-8")),
            "spirv_sha256": _sha256(artifact.spirv),
            "msl_sha256": _sha256(artifact.msl_source.encode("utf-8")),
            "logical_bindings": [record["name"] for record in bindings],
            "source_bindings": [record["binding"] for record in bindings],
            "externally_observed_translated_slots": _translated_slots(artifact.msl_source),
        })
    return {
        "schema": MATRIX_SCHEMA,
        "cases": cases,
        "local_observations": {
            "tools": list(compile_reduce_v1.tool_observations()),
            "raw_shader_hashes_are_portable_semantics": False,
            "translated_slots_are_portable_semantics": False,
            "observation_scope": "local/nonportable",
        },
        "trust_boundary": {
            "headless_glsl_spirv_msl_verified": True,
            "native_metal_runtime_verified": False,
            "gpu_runtime_verified": False,
            "unordered_add_bit_reproducible": False,
            "performance_claim": False,
        },
    }


def _validate_matrix(candidate: dict, rebuilt: dict) -> None:
    if type(candidate) is not dict or candidate.get("schema") != MATRIX_SCHEMA:
        raise ValueError("wrong Reduce-v1 headless matrix schema")
    if candidate.get("local_observations", {}).get("observation_scope") != "local/nonportable":
        raise ValueError("tool observations must be marked local/nonportable")
    expected_trust = {
        "headless_glsl_spirv_msl_verified": True,
        "native_metal_runtime_verified": False,
        "gpu_runtime_verified": False,
        "unordered_add_bit_reproducible": False,
        "performance_claim": False,
    }
    if candidate.get("trust_boundary") != expected_trust:
        raise ValueError("wrong Reduce-v1 trust flags")
    cases = candidate.get("cases")
    if type(cases) is not list or len(cases) != 12:
        raise ValueError("matrix must contain exactly 12 cases")
    observed_order = [(case.get("operator"), case.get("logical_type")) for case in cases]
    if tuple(observed_order) != MATRIX_ORDER or [case.get("order") for case in cases] != list(range(12)):
        raise ValueError("matrix cases are missing, added, or reordered")
    if _canonical_json(candidate) != _canonical_json(rebuilt):
        raise ValueError("matrix differs from independently rebuilt headless evidence")


def test_reviewed_canonical_artifacts_exist_rebuild_twice_and_match_exact_bytes(tmp_path: Path):
    assert [str(path.relative_to(ROOT)) for path in REQUIRED_PATHS if not path.is_file()] == []
    before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in REQUIRED_PATHS}
    source = SOURCE_PATH.read_text(encoding="utf-8")
    first = compile_reduce_v1(source, source_id="canonical/scene-bounds.rfrk", workdir=tmp_path / "first")
    second = compile_reduce_v1(source, source_id="canonical/scene-bounds.rfrk", workdir=tmp_path / "second")
    assert first == second
    assert first == ReduceV1Artifact(
        source=SOURCE_PATH.read_text(encoding="utf-8"),
        typed_ir_dump=IR_PATH.read_text(encoding="utf-8"),
        shader=first.shader,
        metadata_json=METADATA_PATH.read_text(encoding="utf-8"),
        glsl_source=GLSL_PATH.read_text(encoding="utf-8"),
        spirv=first.spirv,
        msl_source=MSL_PATH.read_text(encoding="utf-8"),
    )
    assert first.shader.glsl_source == first.glsl_source
    assert first.spirv
    assert _load_json_bytes(first.metadata_json.encode("utf-8"))["schema"] == "relativity.reduce-v1.metadata/v1"
    after = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in REQUIRED_PATHS}
    assert after == before


def test_reviewed_headless_matrix_is_exact_independently_rebuilt_and_read_only(tmp_path: Path):
    before = (MATRIX_PATH.read_bytes(), MATRIX_PATH.stat().st_mtime_ns)
    candidate = _load_json_bytes(before[0])
    rebuilt = _build_matrix(tmp_path / "matrix")
    _validate_matrix(candidate, rebuilt)
    assert MATRIX_PATH.read_bytes() == before[0]
    assert MATRIX_PATH.stat().st_mtime_ns == before[1]


@pytest.mark.parametrize("attack", ("missing", "added", "reordered", "modified", "schema", "trust"))
def test_matrix_validation_rejects_record_and_trust_attacks(tmp_path: Path, attack: str):
    rebuilt = _build_matrix(tmp_path / attack)
    candidate = copy.deepcopy(rebuilt)
    if attack == "missing":
        candidate["cases"].pop()
    elif attack == "added":
        candidate["cases"].append(copy.deepcopy(candidate["cases"][-1]))
    elif attack == "reordered":
        candidate["cases"][0], candidate["cases"][1] = candidate["cases"][1], candidate["cases"][0]
    elif attack == "modified":
        candidate["cases"][0]["glsl_sha256"] = "0" * 64
    elif attack == "schema":
        candidate["schema"] = "relativity.reduce-v1.headless-matrix/v2"
    else:
        candidate["trust_boundary"]["unordered_add_bit_reproducible"] = True
    with pytest.raises(ValueError):
        _validate_matrix(candidate, rebuilt)


def test_json_loader_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="duplicate JSON key"):
        _load_json_bytes(b'{"schema":"one","schema":"two"}')


def test_adapter_rejects_reduce_immediately_before_validation_ast_or_legacy(monkeypatch):
    source = SOURCE_PATH.read_text(encoding="utf-8")
    module = lower_reduce_module(parse_reduce_v1(source, source_id="adapter-attack.rfrk"))
    import relativity_kernel_dsl._ir_poc0_adapter as adapter
    monkeypatch.setattr(adapter, "validate_module", lambda *_: (_ for _ in ()).throw(AssertionError("validation reached")))
    monkeypatch.setattr(adapter._Adapter, "ast_module", lambda *_: (_ for _ in ()).throw(AssertionError("AST reached")))
    monkeypatch.setattr(adapter, "compile_kernel", lambda *_: (_ for _ in ()).throw(AssertionError("legacy reached")))
    with pytest.raises(IRAdapterError, match=r"^RDXB001: POC0 adapter rejects Reduce-v1 capability$"):
        compile_ir_kernel(module, module.entries[0])


def test_private_facade_has_no_fallback_and_standard_c0_entry_still_rejects(monkeypatch, tmp_path: Path):
    source = SOURCE_PATH.read_text(encoding="utf-8")
    module = lower_reduce_module(parse_reduce_v1(source, source_id="direct-boundary.rfrk"))
    with pytest.raises(DirectGLSLError, match="unsupported TypedIR capability profile"):
        compile_ir_kernel_direct(module, module.entries[0])
    import relativity_kernel_dsl._ir_poc0_adapter as adapter
    import relativity_kernel_dsl.codegen_glsl as legacy_codegen
    import relativity_kernel_dsl.compiler as legacy_compiler
    monkeypatch.setattr(adapter, "compile_ir_kernel", lambda *_: (_ for _ in ()).throw(AssertionError("adapter fallback")))
    monkeypatch.setattr(legacy_codegen, "compile_kernel", lambda *_: (_ for _ in ()).throw(AssertionError("legacy codegen fallback")))
    monkeypatch.setattr(legacy_compiler, "compile_module", lambda *_: (_ for _ in ()).throw(AssertionError("legacy compiler fallback")))
    artifact = compile_reduce_v1(source, source_id="direct-boundary.rfrk", workdir=tmp_path / "direct")
    assert artifact.shader.name == "scene_bounds_reduce_v1"


def test_direct_backend_static_import_graph_is_ast_legacy_and_adapter_free():
    backend = (ROOT / "src/relativity_kernel_dsl/_ir_codegen_glsl.py").read_text(encoding="utf-8")
    forbidden = ("ast_nodes", "parser", "codegen_glsl", "compiler", "_ir_poc0_adapter", "reduce_frontend")
    assert all(f"import {name}" not in backend and f"from .{name}" not in backend for name in forbidden)
    assert "__import__(" not in backend and "importlib" not in backend
