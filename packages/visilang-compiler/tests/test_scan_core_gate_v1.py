"""Slice 9: immutable Scan-core evidence and candidate verification gate.

The gate only reads checked-in evidence.  It never creates, updates, or blesses it.
PASS_HEADLESS means candidate-ready, never native Metal or final independent PASS.
"""
from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tempfile

import pytest

from relativity_kernel_dsl.scan_v1 import compile_scan_v1

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE_PATH = ROOT / "docs/worklog/logs/SCAN-REGION-CORE-001_EVIDENCE.json"
REPORT_PATH = ROOT / "docs/worklog/SCAN-REGION-CORE-001_FINAL_REPORT.md"
GATE_PATH = ROOT / "docs/worklog/gates/SCAN-REGION-CORE-001_GATE.md"
TDD_LOG_PATH = ROOT / "docs/worklog/logs/SCAN-REGION-CORE-001_TDD_LOG.md"
POC0_MANIFEST_PATH = ROOT / "tests/golden/poc0/manifest-v1.json"
PASS_SNAPSHOT_ROOT = ROOT / "docs/worklog/evidence/scan-region-core-001-pass-snapshot"

SCHEMA = "relativity.scan-region-core.evidence/v1"
SOURCE_PATHS = (
    "src/relativity_kernel_dsl/scan_frontend.py",
    "src/relativity_kernel_dsl/scan_lowering.py",
    "src/relativity_kernel_dsl/scan_v1.py",
    "src/relativity_kernel_dsl/scan_runtime.py",
    "src/relativity_kernel_dsl/_ir_model.py",
    "src/relativity_kernel_dsl/_ir_validation.py",
    "src/relativity_kernel_dsl/_ir_dump.py",
    "src/relativity_kernel_dsl/_ir_codegen_glsl.py",
    "src/relativity_kernel_dsl/_ir_poc0_adapter.py",
)
WORKLOAD_PATHS = (
    "src/relativity_kernel_dsl/kernels/bvh_pipeline_scan_v1.rfrk",
    "src/relativity_kernel_dsl/kernels/bvh_pipeline_scan_v1_downstream.rfrk",
    "src/relativity_kernel_dsl/bvh_scan_v1.py",
    "src/relativity_kernel_dsl/gpu_bvh_pipeline_scan_v1.py",
)
TEST_PATHS = (
    "tests/test_scan_v1.py",
    "tests/test_scan_source_diagnostics_v1.py",
    "tests/test_scan_ir_validation_v1.py",
    "tests/test_scan_bypass_immutability_v1.py",
    "tests/test_scan_artifact_integrity_v1.py",
    "tests/test_scan_runtime_v1.py",
    "tests/test_scan_runtime_hardening_v1.py",
    "tests/test_scan_inclusive_v1.py",
    "tests/test_bvh_scan_v1_host.py",
    "tests/test_bvh_scan_v1_semantics.py",
    "tests/test_gpu_bvh_scan_v1.py",
    "tests/test_scan_core_gate_v1.py",
)
REDUCE_PROTECTED_PATHS = (
    "docs/worklog/logs/REDUCE-REGION-CORE-001_EVIDENCE.json",
    "docs/worklog/REDUCE-REGION-CORE-001_FINAL_REPORT.md",
    "docs/worklog/gates/REDUCE-REGION-CORE-001_GATE.md",
    "docs/worklog/logs/REDUCE-REGION-CORE-001_TDD_LOG.md",
)
C2_PROTECTED_PATHS = (
    "src/relativity_kernel_dsl/kernels/bvh_pipeline_reduce_v1_downstream.rfrk",
    "src/relativity_kernel_dsl/bvh_reduce_v1.py",
    "src/relativity_kernel_dsl/gpu_bvh_pipeline_reduce_v1.py",
)
TEST_RESULT_NAMES = (
    "scan_focused",
    "native_acceptance_artifact",
    "historical_reduce",
    "historical_typedir_poc0_dsl",
    "historical_c2",
    "pre_gate_full",
    "compileall",
    "diff_check",
    "poc0_protected",
    "gate_focused",
    "final_full",
)
TRUST_FLAGS = {
    "native_metal_verified": False,
    "parallel_scan_verified": False,
    "performance_verified": False,
    "stable_scatter_is_scan_capability": False,
    "public_cutover": False,
    "provenance_authenticated": False,
    "portable_artifacts_authenticated": False,
}
EXCLUSIVE_SOURCE = """\
field hist: u32[]
field prefix: u32[]

kernel radix_bucket_offsets_scan_v1(count: u32):
    scan exclusive input=hist output=prefix count=count operator=add type=u32 identity=0u scope=dispatch order=forward initialization=identity
"""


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


def _exact_list(value, length: int, label: str):
    if type(value) is not list or len(value) != length:
        raise ValueError(f"{label} records missing or added")
    return value


def _exact_str(value, label: str, *, expected: str | None = None):
    if type(value) is not str or not value or (expected is not None and value != expected):
        raise ValueError(f"{label} must be an exact nonempty string")


def _exact_int(value, label: str, *, expected: int | None = None):
    if type(value) is not int or (expected is not None and value != expected):
        raise ValueError(f"{label} must be an exact integer")


def _validate_file_records(records, expected_paths, label: str, *, physical_root: Path = ROOT):
    _exact_list(records, len(expected_paths), label)
    if tuple(record.get("path") for record in records if type(record) is dict) != expected_paths:
        raise ValueError(f"{label} records missing, added, or reordered")
    for index, (record, expected_path) in enumerate(zip(records, expected_paths)):
        _exact_dict(record, ("path", "bytes", "sha256"), f"{label}[{index}]")
        _exact_str(record["path"], f"{label}[{index}].path", expected=expected_path)
        _exact_int(record["bytes"], f"{label}[{index}].bytes")
        _exact_str(record["sha256"], f"{label}[{index}].sha256")
        raw = (physical_root / expected_path).read_bytes()
        if record["bytes"] != len(raw) or record["sha256"] != _sha256(raw):
            raise ValueError(f"{label}[{index}] hash or byte count drift")


def _identity_record(data: bytes):
    return {"bytes": len(data), "sha256": _sha256(data)}


@lru_cache(maxsize=1)
def _current_compiler_identities():
    identities = {}
    with tempfile.TemporaryDirectory(prefix="scan-core-gate-") as directory:
        root = Path(directory)
        for mode in ("exclusive", "inclusive"):
            source = EXCLUSIVE_SOURCE.replace("scan exclusive", f"scan {mode}")
            artifact = compile_scan_v1(
                source,
                source_id="scan/canonical.rfrk",
                workdir=root / mode,
            )
            identities[mode] = {
                "typed_ir": _identity_record(artifact.typed_ir_dump.encode("utf-8")),
                "glsl": _identity_record(artifact.glsl_source.encode("utf-8")),
                "metadata": _identity_record(artifact.metadata_json.encode("utf-8")),
            }
    return identities


def _validate_identity(candidate, expected, label: str):
    _exact_dict(candidate, ("bytes", "sha256"), label)
    _exact_int(candidate["bytes"], f"{label}.bytes", expected=expected["bytes"])
    _exact_str(candidate["sha256"], f"{label}.sha256", expected=expected["sha256"])


def _validate_evidence(candidate):
    top_keys = (
        "schema", "task", "status", "candidate_statuses", "date",
        "slices_1_8", "slice_9", "artifacts", "compiler_identities",
        "protected", "test_results", "trust_flags",
    )
    _exact_dict(candidate, top_keys, "evidence")
    _exact_str(candidate["schema"], "schema", expected=SCHEMA)
    _exact_str(candidate["task"], "task", expected="SCAN-REGION-CORE-001")
    _exact_str(candidate["status"], "status", expected="PASS_HEADLESS")
    statuses = candidate["candidate_statuses"]
    if statuses != ["READY_FOR_INDEPENDENT_VERIFICATION", "READY_FOR_REAL_GPU_VERIFICATION"]:
        raise ValueError("candidate statuses must be exact and ordered")
    _exact_str(candidate["date"], "date", expected="2026-08-26")

    slices = _exact_list(candidate["slices_1_8"], 8, "slices_1_8")
    for index, record in enumerate(slices, 1):
        _exact_dict(record, ("number", "name", "red", "green"), f"slice[{index}]")
        _exact_int(record["number"], f"slice[{index}].number", expected=index)
        _exact_str(record["name"], f"slice[{index}].name")
        for phase in ("red", "green"):
            observation = _exact_dict(
                record[phase], ("command", "status", "result_ref"),
                f"slice[{index}].{phase}",
            )
            _exact_str(observation["command"], f"slice[{index}].{phase}.command")
            _exact_int(observation["status"], f"slice[{index}].{phase}.status")
            _exact_str(observation["result_ref"], f"slice[{index}].{phase}.result_ref")
            expected_anchor = f"#slice-{index}-"
            if expected_anchor not in observation["result_ref"]:
                raise ValueError("slice references must be ordered and slice-specific")
        if record["red"]["status"] == 0 or record["green"]["status"] != 0:
            raise ValueError("slice RED must fail and GREEN must pass")

    slice9 = _exact_dict(candidate["slice_9"], ("name", "red", "green"), "slice_9")
    _exact_str(slice9["name"], "slice_9.name", expected="native acceptance artifact and immutable candidate gate")
    for phase, wanted_status in (("red", 1), ("green", 0)):
        observation = _exact_dict(slice9[phase], ("command", "status", "result_ref"), f"slice_9.{phase}")
        _exact_str(observation["command"], f"slice_9.{phase}.command")
        _exact_int(observation["status"], f"slice_9.{phase}.status", expected=wanted_status)
        _exact_str(observation["result_ref"], f"slice_9.{phase}.result_ref")
        if f"#slice-9-{phase}" not in observation["result_ref"]:
            raise ValueError("Slice 9 evidence reference is not exact")

    artifacts = _exact_dict(candidate["artifacts"], ("sources", "tests", "workloads"), "artifacts")
    # Preserve the independently verified Scan gate as historical evidence;
    # later add-only TypedIR profiles may extend shared compiler files.
    _validate_file_records(
        artifacts["sources"], SOURCE_PATHS, "sources", physical_root=PASS_SNAPSHOT_ROOT,
    )
    _validate_file_records(
        artifacts["tests"], TEST_PATHS, "tests", physical_root=PASS_SNAPSHOT_ROOT,
    )
    _validate_file_records(artifacts["workloads"], WORKLOAD_PATHS, "workloads")

    identities = _exact_dict(candidate["compiler_identities"], ("exclusive", "inclusive"), "compiler_identities")
    expected_identities = _current_compiler_identities()
    for mode in ("exclusive", "inclusive"):
        mode_record = _exact_dict(identities[mode], ("typed_ir", "glsl", "metadata"), f"compiler_identities.{mode}")
        for artifact_name in ("typed_ir", "glsl", "metadata"):
            _validate_identity(
                mode_record[artifact_name], expected_identities[mode][artifact_name],
                f"compiler_identities.{mode}.{artifact_name}",
            )

    protected = _exact_dict(candidate["protected"], ("poc0", "reduce", "c2"), "protected")
    manifest = _load_json_bytes(POC0_MANIFEST_PATH.read_bytes())
    poc0_paths = ("tests/golden/poc0/manifest-v1.json",) + tuple(
        item["path"] for item in manifest["compiler_sources"] + manifest["protected_sources"]
    )
    _validate_file_records(protected["poc0"], poc0_paths, "protected.poc0")
    _validate_file_records(protected["reduce"], REDUCE_PROTECTED_PATHS, "protected.reduce")
    _validate_file_records(protected["c2"], C2_PROTECTED_PATHS, "protected.c2")

    results = _exact_list(candidate["test_results"], len(TEST_RESULT_NAMES), "test_results")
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
    native = results[1]
    if "skipped" not in native["result"] or "UNVERIFIED" not in native["result"]:
        raise ValueError("native artifact must remain an explicit UNVERIFIED skip record")

    if candidate["trust_flags"] != TRUST_FLAGS or tuple(candidate["trust_flags"]) != tuple(TRUST_FLAGS):
        raise ValueError("trust flags must be exact false claims in canonical order")


def _snapshot(paths):
    return {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in paths}


def test_final_scan_core_evidence_report_gate_and_log_are_exact_and_read_only():
    required = (EVIDENCE_PATH, REPORT_PATH, GATE_PATH, TDD_LOG_PATH)
    assert [str(path.relative_to(ROOT)) for path in required if not path.is_file()] == []
    before = _snapshot(required)
    _validate_evidence(_load_json_bytes(before[EVIDENCE_PATH][0]))
    report = before[REPORT_PATH][0].decode("utf-8")
    gate = before[GATE_PATH][0].decode("utf-8")
    log = before[TDD_LOG_PATH][0].decode("utf-8")
    assert "# SCAN-REGION-CORE-001 — Independently Verified Headless Gate" in report
    assert "**Status:** PASS_HEADLESS — independently verified" in report
    assert "sa-0-07549a32" in report and "sa-1-b2ba738d" in report
    assert "READY_FOR_REAL_GPU_VERIFICATION" in report
    assert "Native Metal: UNVERIFIED" in report
    assert "- Status: PASS_HEADLESS / READY_FOR_REAL_GPU_VERIFICATION" in gate
    assert "sa-0-07549a32" in gate and "sa-1-b2ba738d" in gate
    assert "- [x] PASS_HEADLESS" in gate and "- [ ] PASS" in gate and "- [ ] PASS_RUNTIME" in gate
    assert "## Slice 9 RED" in log and "## Slice 9 GREEN" in log and "## Slice 9 hashes" in log
    assert _snapshot(required) == before


@pytest.mark.parametrize(
    "attack", ("type", "bool", "missing", "added", "reordered", "trust", "hash", "identity"),
)
def test_evidence_validator_rejects_schema_order_hash_trust_and_type_attacks(attack: str):
    required = (EVIDENCE_PATH, REPORT_PATH, GATE_PATH, TDD_LOG_PATH)
    before = _snapshot(required)
    forged = copy.deepcopy(_load_json_bytes(before[EVIDENCE_PATH][0]))
    if attack == "type":
        forged["test_results"][0]["warning_as_error"] = 1
    elif attack == "bool":
        forged["slices_1_8"][0]["red"]["status"] = True
    elif attack == "missing":
        forged["artifacts"]["tests"].pop()
    elif attack == "added":
        forged["test_results"].append(copy.deepcopy(forged["test_results"][-1]))
    elif attack == "reordered":
        forged["slices_1_8"][0], forged["slices_1_8"][1] = forged["slices_1_8"][1], forged["slices_1_8"][0]
    elif attack == "trust":
        forged["trust_flags"]["native_metal_verified"] = True
    elif attack == "hash":
        forged["protected"]["c2"][0]["sha256"] = "0" * 64
    else:
        forged["compiler_identities"]["inclusive"]["glsl"]["bytes"] += 1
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
