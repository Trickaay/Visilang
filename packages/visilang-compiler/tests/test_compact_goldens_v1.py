"""Slice 6: immutable reviewed Compact-v1 goldens and semantic matrix.

Checked-in evidence is read-only. Tests rebuild compiler observations only in
pytest temporary directories and never generate, update, or bless goldens.
"""
from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

from relativity_kernel_dsl.compact_runtime import CompactBuffer, execute_compact_v1
from relativity_kernel_dsl.compact_v1 import (
    CompactV1Artifact,
    compile_compact_v1,
    seal_compact_v1_artifact,
)

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/compact-v1"
CANONICAL = GOLDEN / "canonical"
LOCAL = GOLDEN / "local"
SEMANTIC = GOLDEN / "semantic"
SOURCE_PATH = CANONICAL / "fmm_leaf_active_cells.rfrk"
IR_PATH = CANONICAL / "fmm_leaf_active_cells.typed-ir.json"
GLSL_PATH = CANONICAL / "fmm_leaf_active_cells.glsl"
METADATA_PATH = CANONICAL / "fmm_leaf_active_cells.metadata.json"
MSL_PATH = LOCAL / "fmm_leaf_active_cells.msl"
MANIFEST_PATH = LOCAL / "headless-manifest-v1.json"
VECTORS_PATH = SEMANTIC / "semantic-vectors-v1.json"
VECTOR_BYTES_PATH = SEMANTIC / "semantic-vectors-v1.bin"
REQUIRED_RELATIVE_PATHS = (
    "canonical/fmm_leaf_active_cells.rfrk",
    "canonical/fmm_leaf_active_cells.typed-ir.json",
    "canonical/fmm_leaf_active_cells.glsl",
    "canonical/fmm_leaf_active_cells.metadata.json",
    "local/fmm_leaf_active_cells.msl",
    "local/headless-manifest-v1.json",
    "semantic/semantic-vectors-v1.json",
    "semantic/semantic-vectors-v1.bin",
)
REQUIRED_PATHS = tuple(GOLDEN / relative for relative in REQUIRED_RELATIVE_PATHS)
MANIFEST_SCHEMA = "relativity.compact-v1.headless-manifest/v1"
VECTORS_SCHEMA = "relativity.compact-v1.semantic-vectors/v1"
SOURCE_ID = "canonical/fmm-leaf-active-cells.rfrk"
TRUST_BOUNDARY = {
    "headless_glsl_spirv_msl_verified": True,
    "native_metal_runtime_verified": False,
    "gpu_runtime_verified": False,
    "portable_artifacts_authenticated": False,
    "provenance_authenticated": False,
    "performance_claim": False,
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2) + "\n").encode("utf-8")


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


def _tool_observation(command: str) -> dict:
    executable = Path(shutil.which(command) or "")
    if not executable.is_file():
        raise ValueError(f"required local tool unavailable: {command}")
    if command == "glslangValidator":
        result = subprocess.run(
            [str(executable), "--version"], capture_output=True, text=True, check=True
        )
        version = next(line.strip() for line in result.stdout.splitlines() if line.strip())
    else:
        version = "no-simple-version-flag"
    return {
        "name": command,
        "version_observation": version,
        "executable_sha256": _sha256(executable.read_bytes()),
        "observation_scope": "local/nonportable",
        "portable_semantic_requirement": False,
    }


def _file_record(relative: str, data: bytes) -> dict:
    return {"path": relative, "bytes": len(data), "sha256": _sha256(data)}


def _artifact_bytes(artifact: CompactV1Artifact, vectors_json: bytes, vectors_bin: bytes):
    return (
        (REQUIRED_RELATIVE_PATHS[0], artifact.source.encode("utf-8")),
        (REQUIRED_RELATIVE_PATHS[1], artifact.typed_ir_dump.encode("utf-8")),
        (REQUIRED_RELATIVE_PATHS[2], artifact.glsl_source.encode("utf-8")),
        (REQUIRED_RELATIVE_PATHS[3], artifact.metadata_json.encode("utf-8")),
        (REQUIRED_RELATIVE_PATHS[4], artifact.msl_source.encode("utf-8")),
        (REQUIRED_RELATIVE_PATHS[6], vectors_json),
        (REQUIRED_RELATIVE_PATHS[7], vectors_bin),
    )


def _build_manifest(artifact: CompactV1Artifact, vectors_json: bytes, vectors_bin: bytes) -> dict:
    return {
        "schema": MANIFEST_SCHEMA,
        "source_id": SOURCE_ID,
        "compiler_route": "compact-v1-direct",
        "capability": ["poc0", "compact_region_u32_nonzero_v1"],
        "artifacts": [
            _file_record(relative, data)
            for relative, data in _artifact_bytes(artifact, vectors_json, vectors_bin)
        ],
        "compiler_products": {
            "spirv": {
                "bytes": len(artifact.spirv),
                "sha256": _sha256(artifact.spirv),
                "observation_scope": "local/nonportable",
                "portable_semantic_requirement": False,
            },
            "msl": {
                "bytes": len(artifact.msl_source.encode("utf-8")),
                "sha256": _sha256(artifact.msl_source.encode("utf-8")),
                "observation_scope": "local/nonportable",
                "portable_semantic_requirement": False,
            },
        },
        "local_observations": {
            "observation_scope": "local/nonportable",
            "tools": [
                _tool_observation("glslangValidator"),
                _tool_observation("spirv-cross"),
            ],
            "raw_shader_hashes_are_portable_semantics": False,
            "translated_slots_are_portable_semantics": False,
        },
        "semantic_contract": {
            "predicate": "nonzero_u32",
            "order": "source",
            "ids_copied_without_arithmetic": True,
            "result_count_stores": 1,
            "result_count_reads": 1,
            "input_bytes_preserved": True,
            "output_suffix_preserved": True,
        },
        "trust_boundary": TRUST_BOUNDARY,
    }


def _validate_manifest(candidate: object, rebuilt: dict) -> None:
    if type(candidate) is not dict or tuple(candidate) != tuple(rebuilt):
        raise ValueError("manifest has wrong JSON type, fields, or field order")
    if candidate.get("schema") != MANIFEST_SCHEMA:
        raise ValueError("wrong Compact-v1 headless manifest schema")
    if candidate.get("trust_boundary") != TRUST_BOUNDARY:
        raise ValueError("wrong Compact-v1 trust boundary")
    local = candidate.get("local_observations")
    products = candidate.get("compiler_products")
    if (type(local) is not dict or local.get("observation_scope") != "local/nonportable"
            or type(products) is not dict
            or any(record.get("observation_scope") != "local/nonportable"
                   or record.get("portable_semantic_requirement") is not False
                   for record in products.values())):
        raise ValueError("SPIR-V, MSL, and tool observations must be local/nonportable")
    records = candidate.get("artifacts")
    expected_records = rebuilt["artifacts"]
    if (type(records) is not list or len(records) != len(expected_records)
            or [record.get("path") for record in records if type(record) is dict]
            != [record["path"] for record in expected_records]):
        raise ValueError("artifact records are missing, added, or reordered")
    for record, expected in zip(records, expected_records):
        if (type(record) is not dict or tuple(record) != ("path", "bytes", "sha256")
                or type(record["path"]) is not str or type(record["bytes"]) is not int
                or type(record["sha256"]) is not str):
            raise ValueError("artifact record has schema or type confusion")
        if record != expected:
            raise ValueError("artifact hash or byte count drift")
    if _canonical_json(candidate) != _canonical_json(rebuilt):
        raise ValueError("manifest differs from independently rebuilt headless evidence")


def _stable_filter(candidates: list[int], selectors: list[int]) -> list[int]:
    if type(candidates) is not list or type(selectors) is not list or len(candidates) != len(selectors):
        raise ValueError("semantic vector inputs must be equal-length exact lists")
    result = []
    for candidate, selector in zip(candidates, selectors):
        if type(candidate) is not int or not 0 <= candidate <= 0xFFFFFFFF:
            raise ValueError("candidate ID must be an exact u32")
        if type(selector) is not int or not 0 <= selector <= 0xFFFFFFFF:
            raise ValueError("selector must be an exact u32")
        if selector != 0:
            result.append(candidate)
    return result


def _validate_vectors(candidate: object) -> list[dict]:
    if type(candidate) is not dict or tuple(candidate) != ("schema", "cases"):
        raise ValueError("semantic vectors have wrong schema or field order")
    if candidate["schema"] != VECTORS_SCHEMA or type(candidate["cases"]) is not list:
        raise ValueError("wrong Compact-v1 semantic-vector schema")
    expected_names = (
        "n0", "none", "all", "mixed", "arbitrary-nonzero", "duplicates",
        "boundary-63", "boundary-64", "boundary-65", "wrap-like-ids",
    )
    cases = candidate["cases"]
    if len(cases) != len(expected_names) or tuple(case.get("name") for case in cases if type(case) is dict) != expected_names:
        raise ValueError("semantic cases are missing, added, or reordered")
    for case in cases:
        if type(case) is not dict or tuple(case) != (
            "name", "candidates", "selectors", "expected_ids", "expected_count"
        ):
            raise ValueError("semantic case has wrong fields or field order")
        candidates, selectors, expected = case["candidates"], case["selectors"], case["expected_ids"]
        if (type(candidates) is not list or type(selectors) is not list
                or type(expected) is not list or type(case["expected_count"]) is not int):
            raise ValueError("semantic case has JSON type confusion")
        rebuilt = _stable_filter(candidates, selectors)
        if expected != rebuilt or case["expected_count"] != len(rebuilt):
            raise ValueError("semantic case disagrees with clean-room stable filter")
    return cases


def _encode_vectors(cases: list[dict]) -> bytes:
    result = bytearray(b"CMPVEC1\0" + struct.pack("<I", len(cases)))
    for case in cases:
        name = case["name"].encode("ascii")
        candidates = case["candidates"]
        selectors = case["selectors"]
        expected = case["expected_ids"]
        result.extend(struct.pack("<H", len(name)))
        result.extend(name)
        result.extend(struct.pack("<I", len(candidates)))
        result.extend(struct.pack(f"<{len(candidates)}I", *candidates) if candidates else b"")
        result.extend(struct.pack(f"<{len(selectors)}I", *selectors) if selectors else b"")
        result.extend(struct.pack("<I", len(expected)))
        result.extend(struct.pack(f"<{len(expected)}I", *expected) if expected else b"")
    return bytes(result)


def _tree_snapshot():
    paths = tuple(sorted(path for path in GOLDEN.rglob("*") if path.is_file()))
    return tuple((path.relative_to(GOLDEN).as_posix(), path.read_bytes(), path.stat().st_mtime_ns) for path in paths)


@pytest.fixture(scope="session")
def reviewed_vectors():
    return _validate_vectors(_load_json_bytes(VECTORS_PATH.read_bytes()))


@pytest.fixture(scope="session")
def artifact(tmp_path_factory):
    return compile_compact_v1(
        SOURCE_PATH.read_text(encoding="utf-8"), source_id=SOURCE_ID,
        workdir=tmp_path_factory.mktemp("compact-golden-runtime") / "compile",
    )


@pytest.fixture(scope="session")
def rebuilt_manifest(tmp_path_factory, reviewed_vectors):
    vectors_json = VECTORS_PATH.read_bytes()
    vectors_bin = _encode_vectors(reviewed_vectors)
    root = tmp_path_factory.mktemp("compact-golden-manifest")
    first_artifact = compile_compact_v1(
        SOURCE_PATH.read_text(encoding="utf-8"), source_id=SOURCE_ID,
        workdir=root / "first",
    )
    second_artifact = compile_compact_v1(
        SOURCE_PATH.read_text(encoding="utf-8"), source_id=SOURCE_ID,
        workdir=root / "second",
    )
    first = _build_manifest(first_artifact, vectors_json, vectors_bin)
    second = _build_manifest(second_artifact, vectors_json, vectors_bin)
    assert first_artifact == second_artifact and first == second
    return first


def test_reviewed_files_exist_as_exact_closed_ordered_set_before_any_rebuild() -> None:
    observed = tuple(path.relative_to(GOLDEN).as_posix() for path in sorted(GOLDEN.rglob("*")) if path.is_file())
    assert observed == tuple(sorted(REQUIRED_RELATIVE_PATHS))


def test_reviewed_compiler_artifacts_rebuild_twice_match_exact_bytes_and_never_write_goldens(tmp_path: Path) -> None:
    before = _tree_snapshot()
    source = SOURCE_PATH.read_text(encoding="utf-8")
    first = compile_compact_v1(source, source_id=SOURCE_ID, workdir=tmp_path / "first")
    second = compile_compact_v1(source, source_id=SOURCE_ID, workdir=tmp_path / "second")
    assert first == second
    assert first.source.encode() == SOURCE_PATH.read_bytes()
    assert first.typed_ir_dump.encode() == IR_PATH.read_bytes()
    assert first.glsl_source.encode() == GLSL_PATH.read_bytes()
    assert first.metadata_json.encode() == METADATA_PATH.read_bytes()
    assert first.msl_source.encode() == MSL_PATH.read_bytes()
    assert _tree_snapshot() == before


def test_reviewed_manifest_is_independently_rebuilt_exact_and_read_only(rebuilt_manifest) -> None:
    before = _tree_snapshot()
    candidate = _load_json_bytes(MANIFEST_PATH.read_bytes())
    _validate_manifest(candidate, rebuilt_manifest)
    assert _tree_snapshot() == before


@pytest.mark.parametrize("attack", ("missing", "added", "reordered", "hash", "schema", "trust", "type"))
def test_manifest_rejects_missing_added_reordered_hash_schema_trust_and_type_attacks(rebuilt_manifest, attack: str) -> None:
    candidate = copy.deepcopy(rebuilt_manifest)
    if attack == "missing":
        candidate["artifacts"].pop()
    elif attack == "added":
        candidate["artifacts"].append(copy.deepcopy(candidate["artifacts"][-1]))
    elif attack == "reordered":
        candidate["artifacts"][0], candidate["artifacts"][1] = candidate["artifacts"][1], candidate["artifacts"][0]
    elif attack == "hash":
        candidate["artifacts"][0]["sha256"] = "0" * 64
    elif attack == "schema":
        candidate["schema"] = MANIFEST_SCHEMA + ".attack"
    elif attack == "trust":
        candidate["trust_boundary"]["native_metal_runtime_verified"] = True
    else:
        candidate["artifacts"][0]["bytes"] = True
    with pytest.raises(ValueError):
        _validate_manifest(candidate, rebuilt_manifest)


def test_strict_json_rejects_duplicate_nonfinite_and_non_utf8_documents() -> None:
    attacks = (b'{"schema":"one","schema":"two"}', b'{"value":NaN}', b"\xff")
    for attack in attacks:
        with pytest.raises((ValueError, UnicodeError)):
            _load_json_bytes(attack)


@pytest.mark.parametrize("attack", ("missing", "added", "reordered", "schema", "bool-id", "wrong-result"))
def test_semantic_vectors_reject_record_schema_type_and_oracle_attacks(reviewed_vectors, attack: str) -> None:
    candidate = {"schema": VECTORS_SCHEMA, "cases": copy.deepcopy(reviewed_vectors)}
    if attack == "missing": candidate["cases"].pop()
    elif attack == "added": candidate["cases"].append(copy.deepcopy(candidate["cases"][-1]))
    elif attack == "reordered": candidate["cases"][0], candidate["cases"][1] = candidate["cases"][1], candidate["cases"][0]
    elif attack == "schema": candidate["schema"] += ".attack"
    elif attack == "bool-id": candidate["cases"][1]["candidates"][0] = True
    else: candidate["cases"][2]["expected_ids"].reverse()
    with pytest.raises(ValueError):
        _validate_vectors(candidate)


def test_semantic_vector_bytes_are_canonical_exact_and_read_only(reviewed_vectors) -> None:
    before = _tree_snapshot()
    first = _validate_vectors(_load_json_bytes(VECTORS_PATH.read_bytes()))
    second = _validate_vectors(_load_json_bytes(VECTORS_PATH.read_bytes()))
    assert first == second == reviewed_vectors
    assert VECTOR_BYTES_PATH.read_bytes() == _encode_vectors(first) == _encode_vectors(second)
    assert _tree_snapshot() == before


class CPUBuffer:
    def __init__(self, words: list[int], suffix: bytes = b"") -> None:
        self.data = bytearray(struct.pack(f"<{len(words)}I", *words) + suffix)
        self.stores = 0

    def store_count(self, value: int) -> None:
        self.stores += 1
        struct.pack_into("<I", self.data, 0, value)


class CleanRoomAdapter:
    def __init__(self) -> None:
        self.dispatches = 0
        self.reads = 0

    def dispatch(self, buffers, uniform_bytes, groups) -> None:
        self.dispatches += 1
        assert tuple(groups) == (1, 1, 1)
        count = struct.unpack("<I", bytes(uniform_bytes))[0]
        selector, output, candidates, count_buffer = tuple(buffers)
        selected = []
        for index in range(count):
            if struct.unpack_from("<I", selector.data, index * 4)[0] != 0:
                selected.append(struct.unpack_from("<I", candidates.data, index * 4)[0])
        for index, candidate_id in enumerate(selected):
            struct.pack_into("<I", output.data, index * 4, candidate_id)
        count_buffer.store_count(len(selected))

    def read_u32(self, count_buffer) -> int:
        self.reads += 1
        return struct.unpack_from("<I", count_buffer.data, 0)[0]


def _run_vector(artifact: CompactV1Artifact, case: dict):
    candidates = case["candidates"]
    selectors = case["selectors"]
    count = len(candidates)
    suffix = b"-preserved-suffix-"
    candidate = CPUBuffer(candidates, b"candidate" + suffix)
    selector = CPUBuffer(selectors, b"selector" + suffix)
    output = CPUBuffer([0xA5A5A5A5] * count, b"output" + suffix)
    result_count = CPUBuffer([0xDEADBEEF])
    before_candidate = bytes(candidate.data)
    before_selector = bytes(selector.data)
    before_output_suffix = bytes(output.data[case["expected_count"] * 4:])
    adapter = CleanRoomAdapter()
    execution = execute_compact_v1(
        artifact, count,
        CompactBuffer(candidate, len(candidate.data), "candidate"),
        CompactBuffer(selector, len(selector.data), "selector"),
        CompactBuffer(output, len(output.data), "output"),
        CompactBuffer(result_count, 4, "count"),
        adapter, integrity=seal_compact_v1_artifact(artifact),
    )
    observed = list(struct.unpack_from(f"<{execution.result_count}I", output.data)) if execution.result_count else []
    assert observed == case["expected_ids"]
    assert execution.result_count == case["expected_count"]
    assert bytes(candidate.data) == before_candidate
    assert bytes(selector.data) == before_selector
    assert bytes(output.data[execution.result_count * 4:]) == before_output_suffix
    assert result_count.stores == adapter.dispatches == adapter.reads == 1
    return observed, execution.result_count, execution.plan


def test_runtime_semantic_matrix_is_stable_exact_and_preserves_inputs_suffix_count_store_read(artifact, reviewed_vectors) -> None:
    assert [_run_vector(artifact, case)[:2] for case in reviewed_vectors] == [
        (case["expected_ids"], case["expected_count"]) for case in reviewed_vectors
    ]


def test_concurrent_separate_runtime_matrix_calls_are_deterministic(artifact, reviewed_vectors) -> None:
    expected = [(case["expected_ids"], case["expected_count"]) for case in reviewed_vectors]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(_run_vector, artifact, reviewed_vectors[index % len(reviewed_vectors)]) for index in range(32)]
    observed = [(ids, count) for ids, count, _ in (future.result() for future in futures)]
    assert observed == [expected[index % len(expected)] for index in range(32)]
