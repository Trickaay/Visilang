"""Slice 9: immutable final Reduce-core evidence and candidate gate.

The tests only read checked-in evidence.  They never create, update, or bless it.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_PATH = ROOT / "docs/worklog/logs/REDUCE-REGION-CORE-001_EVIDENCE.json"
REPORT_PATH = ROOT / "docs/worklog/REDUCE-REGION-CORE-001_FINAL_REPORT.md"
GATE_PATH = ROOT / "docs/worklog/gates/REDUCE-REGION-CORE-001_GATE.md"
TDD_LOG_PATH = ROOT / "docs/worklog/logs/REDUCE-REGION-CORE-001_TDD_LOG.md"
POC0_MANIFEST_PATH = ROOT / "tests/golden/poc0/manifest-v1.json"
MATRIX_PATH = ROOT / "tests/golden/reduce-v1/local/headless-matrix-v1.json"
PASS_SNAPSHOT_ROOT = ROOT / "docs/worklog/evidence/reduce-region-core-001-pass-snapshot"

SCHEMA = "relativity.reduce-region-core.evidence/v1"
STATUS = "PASS"
SOURCE_PATHS = (
    "src/relativity_kernel_dsl/reduce_frontend.py",
    "src/relativity_kernel_dsl/reduce_lowering.py",
    "src/relativity_kernel_dsl/reduce_oracle.py",
    "src/relativity_kernel_dsl/reduce_v1.py",
    "src/relativity_kernel_dsl/_ir_model.py",
    "src/relativity_kernel_dsl/_ir_validation.py",
    "src/relativity_kernel_dsl/_ir_dump.py",
    "src/relativity_kernel_dsl/_ir_codegen_glsl.py",
    "src/relativity_kernel_dsl/_ir_poc0_adapter.py",
)
TEST_PATHS = (
    "tests/test_reduce_frontend_v1.py",
    "tests/test_reduce_ir_v1.py",
    "tests/test_reduce_backend_v1.py",
    "tests/test_reduce_oracle_v1.py",
    "tests/test_reduce_goldens_v1.py",
    "tests/test_reduce_core_gate_v1.py",
)
GOLDEN_PATHS = (
    "tests/golden/reduce-v1/canonical/scene_bounds.rfrk",
    "tests/golden/reduce-v1/canonical/scene_bounds.typed-ir.json",
    "tests/golden/reduce-v1/canonical/scene_bounds.glsl",
    "tests/golden/reduce-v1/canonical/scene_bounds.metadata.json",
    "tests/golden/reduce-v1/local/scene_bounds.msl",
    "tests/golden/reduce-v1/local/headless-matrix-v1.json",
)
C0_GOLDEN_PATHS = (
    "tests/golden/typedir-direct/parallel_for.json",
    "tests/golden/typedir-direct/nested_serial.json",
    "tests/golden/typedir-direct/folds.json",
    "tests/golden/typedir-direct/helper_binding.json",
    "tests/golden/typedir-direct/fragment.json",
    "tests/golden/typedir-direct/canonical_bvh.json",
)
MATRIX_ORDER = tuple(
    (operator, logical_type)
    for operator in ("min", "max", "add")
    for logical_type in ("f32", "vec2", "vec3", "vec4")
)
TEST_RESULT_NAMES = (
    "reduce_focused",
    "typed_ir",
    "direct_c0",
    "poc0",
    "dsl",
    "pre_gate_full",
    "compileall",
    "diff_check",
    "gate_focused",
    "final_full",
)
TRUST_FLAGS = {
    "c2_real_bvh": False,
    "gpu_metal_runtime": False,
    "public_cutover": False,
    "performance": False,
    "deterministic_unordered_add": False,
    "provenance_authentication": False,
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _pairs_without_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if type(key) is not str or key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _load_json_bytes(data: bytes):
    return json.loads(
        data.decode("utf-8"),
        object_pairs_hook=_pairs_without_duplicates,
        parse_constant=lambda token: (_ for _ in ()).throw(
            ValueError(f"nonfinite JSON constant: {token}")
        ),
    )


def _exact_dict(value, keys, label: str):
    if type(value) is not dict or tuple(value) != tuple(keys):
        raise ValueError(f"{label} has wrong JSON type, fields, or field order")
    return value


def _exact_str(value, label: str, *, expected: str | None = None):
    if type(value) is not str or not value or (expected is not None and value != expected):
        raise ValueError(f"{label} must be an exact nonempty string")


def _exact_int(value, label: str, *, expected: int | None = None):
    if type(value) is not int or (expected is not None and value != expected):
        raise ValueError(f"{label} must be an exact integer")


def _validate_file_records(records, expected_paths, label: str, *, physical_root: Path = ROOT):
    if type(records) is not list or len(records) != len(expected_paths):
        raise ValueError(f"{label} records missing or added")
    if tuple(record.get("path") for record in records if type(record) is dict) != expected_paths:
        raise ValueError(f"{label} records missing, added, or reordered")
    for index, (record, expected_path) in enumerate(zip(records, expected_paths)):
        _exact_dict(record, ("path", "bytes", "sha256"), f"{label}[{index}]")
        _exact_str(record["path"], f"{label}[{index}].path", expected=expected_path)
        _exact_int(record["bytes"], f"{label}[{index}].bytes")
        _exact_str(record["sha256"], f"{label}[{index}].sha256")
        path = physical_root / expected_path
        raw = path.read_bytes()
        if record["bytes"] != len(raw) or record["sha256"] != _sha256(raw):
            raise ValueError(f"{label}[{index}] hash or byte count drift")


def _validate_evidence(candidate):
    top_keys = (
        "schema", "task", "status", "candidate_status", "date",
        "implementation_chain", "slices", "artifacts", "matrix_cases",
        "poc0", "c0", "stopped_history", "test_results", "trust_flags",
    )
    _exact_dict(candidate, top_keys, "evidence")
    _exact_str(candidate["schema"], "schema", expected=SCHEMA)
    _exact_str(candidate["task"], "task", expected="REDUCE-REGION-CORE-001")
    _exact_str(candidate["status"], "status", expected=STATUS)
    _exact_str(candidate["candidate_status"], "candidate_status", expected="CORE_GATE_PASS_C2_PENDING")
    _exact_str(candidate["date"], "date")

    chain = _exact_dict(candidate["implementation_chain"], ("initial_attempt", "revert", "current"), "implementation_chain")
    _exact_str(chain["initial_attempt"], "initial_attempt", expected="STOPPED_NEGATIVE")
    _exact_str(chain["revert"], "revert", expected="PASS_REVERTED_FOR_STRICT_TDD_REIMPLEMENTATION")
    _exact_str(chain["current"], "current", expected="CLEAN_STRICT_TDD_SLICES_1_THROUGH_9")

    slices = candidate["slices"]
    if type(slices) is not list or len(slices) != 9:
        raise ValueError("exactly nine slice records required")
    for index, record in enumerate(slices, 1):
        _exact_dict(record, ("number", "name", "red", "green"), f"slice[{index}]")
        _exact_int(record["number"], f"slice[{index}].number", expected=index)
        _exact_str(record["name"], f"slice[{index}].name")
        for phase in ("red", "green"):
            observation = _exact_dict(record[phase], ("command", "status", "result_ref"), f"slice[{index}].{phase}")
            _exact_str(observation["command"], f"slice[{index}].{phase}.command")
            _exact_int(observation["status"], f"slice[{index}].{phase}.status")
            _exact_str(observation["result_ref"], f"slice[{index}].{phase}.result_ref")
        if record["red"]["status"] == 0 or record["green"]["status"] != 0:
            raise ValueError("slice RED must fail and GREEN must pass")

    artifacts = _exact_dict(candidate["artifacts"], ("sources", "tests", "goldens"), "artifacts")
    # The core gate is historical evidence. Later add-only TypedIR capability
    # profiles may extend shared compiler files, so bind the recorded PASS
    # hashes to the immutable checked-in snapshot rather than mutable HEAD.
    _validate_file_records(
        artifacts["sources"], SOURCE_PATHS, "sources", physical_root=PASS_SNAPSHOT_ROOT,
    )
    _validate_file_records(
        artifacts["tests"], TEST_PATHS, "tests", physical_root=PASS_SNAPSHOT_ROOT,
    )
    _validate_file_records(artifacts["goldens"], GOLDEN_PATHS, "goldens")

    matrix = candidate["matrix_cases"]
    if type(matrix) is not list or len(matrix) != 12:
        raise ValueError("exactly 12 matrix cases required")
    matrix_golden = _load_json_bytes(MATRIX_PATH.read_bytes())["cases"]
    for order, (record, golden, expected_pair) in enumerate(zip(matrix, matrix_golden, MATRIX_ORDER)):
        _exact_dict(record, ("order", "operator", "logical_type", "source_id", "shader_sha256"), f"matrix[{order}]")
        _exact_int(record["order"], f"matrix[{order}].order", expected=order)
        if (record["operator"], record["logical_type"]) != expected_pair:
            raise ValueError("matrix cases reordered")
        for field in ("operator", "logical_type", "source_id", "shader_sha256"):
            _exact_str(record[field], f"matrix[{order}].{field}", expected=golden[field])

    poc0 = _exact_dict(candidate["poc0"], ("manifest", "protected"), "poc0")
    _validate_file_records([poc0["manifest"]], ("tests/golden/poc0/manifest-v1.json",), "poc0.manifest")
    manifest = _load_json_bytes(POC0_MANIFEST_PATH.read_bytes())
    expected_protected = tuple(item["path"] for item in manifest["compiler_sources"] + manifest["protected_sources"])
    _validate_file_records(poc0["protected"], expected_protected, "poc0.protected")
    _validate_file_records(_exact_dict(candidate["c0"], ("goldens",), "c0")["goldens"], C0_GOLDEN_PATHS, "c0.goldens")

    stopped = _exact_dict(candidate["stopped_history"], ("status", "archive", "manifest", "report"), "stopped_history")
    _exact_str(stopped["status"], "stopped_history.status", expected="HISTORICAL_ONLY_NOT_CURRENT")
    _validate_file_records(
        [stopped[name] for name in ("archive", "manifest", "report")],
        (
            "docs/worklog/evidence/reduce-region-core-001-stopped-negative/candidate-files.zip",
            "docs/worklog/evidence/reduce-region-core-001-stopped-negative/manifest.json",
            "docs/worklog/REDUCE-REGION-CORE-001_REPORT.md",
        ),
        "stopped_history.files",
    )

    results = candidate["test_results"]
    if type(results) is not list or len(results) != len(TEST_RESULT_NAMES):
        raise ValueError("test result records missing or added")
    if tuple(record.get("name") for record in results if type(record) is dict) != TEST_RESULT_NAMES:
        raise ValueError("test result records missing, added, or reordered")
    for index, record in enumerate(results):
        _exact_dict(record, ("name", "command", "status", "result", "warning_as_error"), f"test_results[{index}]")
        _exact_str(record["name"], f"test_results[{index}].name", expected=TEST_RESULT_NAMES[index])
        _exact_str(record["command"], f"test_results[{index}].command")
        _exact_int(record["status"], f"test_results[{index}].status", expected=0)
        _exact_str(record["result"], f"test_results[{index}].result")
        if type(record["warning_as_error"]) is not bool:
            raise ValueError("warning_as_error must be an exact boolean")

    if candidate["trust_flags"] != TRUST_FLAGS or tuple(candidate["trust_flags"]) != tuple(TRUST_FLAGS):
        raise ValueError("trust flags must be exact false claims in canonical order")


def _snapshot(paths):
    return {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}


def test_final_reduce_core_evidence_report_gate_and_log_are_exact_and_read_only():
    required = (EVIDENCE_PATH, REPORT_PATH, GATE_PATH, TDD_LOG_PATH)
    assert [str(path.relative_to(ROOT)) for path in required if not path.is_file()] == []
    before = _snapshot(required)
    evidence = _load_json_bytes(before[EVIDENCE_PATH][0])
    _validate_evidence(evidence)
    report = before[REPORT_PATH][0].decode("utf-8")
    gate = before[GATE_PATH][0].decode("utf-8")
    log = before[TDD_LOG_PATH][0].decode("utf-8")
    assert "# REDUCE-REGION-CORE-001 — Core Gate PASS" in report
    assert "**Status:** PASS — C2 real-BVH migration pending" in report
    assert "STOPPED_NEGATIVE" in report and "C2" in report
    assert "- Status: PASS" in gate
    assert "- [x] PASS" in gate and "- [ ] C2 real BVH" in gate
    assert "## Slice 9 RED" in log and "## Slice 9 GREEN" in log
    assert _snapshot(required) == before


@pytest.mark.parametrize("attack", ("type", "missing", "added", "reordered", "trust", "hash"))
def test_evidence_validator_rejects_bounded_schema_record_and_type_attacks(attack: str):
    required = (EVIDENCE_PATH, REPORT_PATH, GATE_PATH)
    before = _snapshot(required)
    candidate = _load_json_bytes(before[EVIDENCE_PATH][0])
    forged = copy.deepcopy(candidate)
    if attack == "type":
        forged["slices"][0]["red"]["status"] = True
    elif attack == "missing":
        forged["artifacts"]["goldens"].pop()
    elif attack == "added":
        forged["test_results"].append(copy.deepcopy(forged["test_results"][-1]))
    elif attack == "reordered":
        forged["matrix_cases"][0], forged["matrix_cases"][1] = forged["matrix_cases"][1], forged["matrix_cases"][0]
    elif attack == "trust":
        forged["trust_flags"]["c2_real_bvh"] = True
    else:
        forged["artifacts"]["sources"][0]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        _validate_evidence(forged)
    assert _snapshot(required) == before


def test_evidence_json_loader_rejects_duplicate_keys_and_nonfinite_constants():
    for payload in (
        b'{"schema":"one","schema":"two"}',
        b'{"value":NaN}', b'{"value":Infinity}', b'{"value":-Infinity}',
    ):
        with pytest.raises(ValueError):
            _load_json_bytes(payload)
