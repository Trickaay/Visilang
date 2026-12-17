"""Contract Slice 5: immutable reviewed SegmentedReduce-v1 evidence.

Checked-in evidence is read-only. Tests rebuild observations only in memory and
never generate, update, bless, or normalize the reviewed files.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from types import MappingProxyType
from typing import Mapping

import numpy as np
import pytest

from relativity_kernel_dsl.fmm_compact_v1 import seal_fmm_tree_integrity
from relativity_kernel_dsl.fmm_segmented_reduce_contract_v1 import (
    FMMReductionStageEvidence,
    FMMSegmentedReduceTrace,
    trace_fmm_p2m_m2m_segmented_reduce,
)
from relativity_kernel_dsl.segmented_reduce_contract_ir import (
    dump_segmented_reduce_module_v1,
    lower_segmented_reduce_module_v1,
)
from relativity_kernel_dsl.segmented_reduce_frontend import parse_segmented_reduce_v1
from relativity_kernel_dsl.segmented_reduce_oracle import (
    SegmentedReduceOracleInput,
    segmented_reduce_binary64_oracle,
)
from relativity_lpb import NBodyState
from relativity_lpb.fmm import build_fmm_tree, multi_indices


ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/segmented-reduce-contract-v1"
REQUIRED_RELATIVE_PATHS = (
    "canonical/segmented_reduce_v1.private-ir.json",
    "canonical/segmented_reduce_v1.rfrk",
    "fmm/p2m-m2m-extraction-v1.json",
    "manifest-v1.json",
    "semantic/oracle-vectors-v1.bin",
    "semantic/oracle-vectors-v1.json",
)
ARTIFACT_PATHS = tuple(path for path in REQUIRED_RELATIVE_PATHS if path != "manifest-v1.json")
MANIFEST_SHA256 = "b0b829108f38fb82f21434dc2d3144f4e98690a07599af3dbf363529ce9e533f"
SOURCE_ID = "segmented-reduce/canonical-v1.rfrk"
SOURCE = """\
field contributions: f64[]
field segment_offsets: u32[]
field segment_sums: f64[]

kernel fmm_segmented_sum_v1(value_count: u32, segment_count: u32):
    segmented_reduce input=contributions offsets=segment_offsets output=segment_sums value_count=value_count segment_count=segment_count type=f64 operator=add identity=0.0 layout=csr_offsets scope=dispatch order=source empty=identity
"""
PROTECTED_PATHS = (
    "src/relativity_kernel_dsl/__init__.py",
    "src/relativity_kernel_dsl/_ir_model.py",
    "src/relativity_kernel_dsl/_ir_validation.py",
    "src/relativity_kernel_dsl/_ir_dump.py",
    "src/relativity_kernel_dsl/_ir_codegen_glsl.py",
    "src/relativity_kernel_dsl/_ir_poc0_adapter.py",
    "tests/test_poc0_golden.py",
    "tests/test_reduce_core_gate_v1.py",
    "tests/test_scan_core_gate_v1.py",
    "tests/test_compact_core_gate_v1.py",
)
NO_CLAIMS = {
    "backend": False,
    "runtime": False,
    "native": False,
    "metal_f64": False,
    "f32_substitution": False,
    "public_api": False,
    "production_fmm_migration": False,
    "performance": False,
}
TRUST = {
    "reviewed_canonical_evidence": True,
    "closed_ordered_artifact_set": True,
    "tool_independent_semantic_contract": True,
    "test_time_regeneration": False,
    "mutable_evidence_accepted": False,
    "unkeyed_sha256_authentication_claim": False,
    "external_review_required": True,
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2, separators=(",", ": ")) + "\n").encode("ascii")


def _no_duplicate_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if type(key) is not str or key in result:
            raise ValueError("duplicate or non-string JSON object key")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON constant forbidden: {value}")


def _exact_json_node(value: object) -> None:
    if value is None or type(value) in (str, bool, int, float):
        if type(value) is float and not np.isfinite(value):
            raise ValueError("non-finite JSON number forbidden")
        return
    if type(value) is list:
        for item in value:
            _exact_json_node(item)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str:
                raise TypeError("JSON keys must be exact strings")
            _exact_json_node(item)
        return
    raise TypeError("JSON evidence contains a non-exact or mutable custom node")


def _strict_json(data: bytes) -> dict[str, object]:
    if type(data) is not bytes:
        raise TypeError("reviewed artifact bytes must be exact immutable bytes")
    try:
        value = json.loads(
            data.decode("ascii"),
            object_pairs_hook=_no_duplicate_object,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid canonical JSON evidence") from exc
    if type(value) is not dict:
        raise TypeError("JSON evidence root must be an exact object")
    _exact_json_node(value)
    if _canonical_json(value) != data:
        raise ValueError("JSON evidence is not exact canonical bytes")
    return value


def _read_reviewed_bundle() -> Mapping[str, bytes]:
    return MappingProxyType({path: (GOLDEN / path).read_bytes() for path in REQUIRED_RELATIVE_PATHS})


def _validate_reviewed_bundle(bundle: object) -> None:
    if type(bundle) is not MappingProxyType:
        raise TypeError("reviewed evidence bundle must be a read-only mapping proxy")
    keys = tuple(bundle.keys())
    if keys != REQUIRED_RELATIVE_PATHS:
        raise ValueError("reviewed evidence requires the exact closed ordered file set")
    if any(type(key) is not str or type(value) is not bytes for key, value in bundle.items()):
        raise TypeError("reviewed evidence paths and bytes require exact immutable types")
    manifest_bytes = bundle["manifest-v1.json"]
    manifest = _strict_json(manifest_bytes)
    if manifest.get("schema") != "relativity.segmented-reduce-reviewed-evidence-manifest/v1":
        raise ValueError("manifest schema mismatch")
    expected_artifacts = list(ARTIFACT_PATHS)
    artifacts = manifest.get("artifacts")
    if type(artifacts) is not list or [item.get("path") for item in artifacts if type(item) is dict] != expected_artifacts:
        raise ValueError("manifest artifact set/order mismatch")
    for item, path in zip(artifacts, expected_artifacts, strict=True):
        if type(item) is not dict or type(item.get("size")) is not int or type(item.get("sha256")) is not str:
            raise TypeError("manifest artifact fields require exact types")
        if item["size"] != len(bundle[path]) or item["sha256"] != _sha256(bundle[path]):
            raise ValueError("artifact size/hash mismatch")
    protected = manifest.get("protected_sources")
    if type(protected) is not list or [item.get("path") for item in protected if type(item) is dict] != list(PROTECTED_PATHS):
        raise ValueError("protected source set/order mismatch")
    for item, path in zip(protected, PROTECTED_PATHS, strict=True):
        if type(item) is not dict or type(item.get("sha256")) is not str:
            raise TypeError("protected hashes require exact strings")
        if item["sha256"] != _sha256((ROOT / path).read_bytes()):
            raise ValueError("protected POC0/Reduce/Scan/Compact/shared compiler hash mismatch")
    if manifest.get("trust") != TRUST or manifest.get("claims") != NO_CLAIMS:
        raise ValueError("manifest trust/nonclaim contract mismatch")
    if manifest.get("status") != "PASS_HEADLESS_CONTRACT-candidate":
        raise ValueError("only the candidate status is admissible before independent review")
    if manifest.get("review_state") != "awaiting-independent-review-final-gate":
        raise ValueError("independent final review must remain explicit")
    if _sha256(manifest_bytes) != MANIFEST_SHA256:
        raise ValueError("reviewed manifest hash mismatch")
    for path in ARTIFACT_PATHS:
        if path.endswith(".json"):
            _strict_json(bundle[path])


def _f64_bits(value: float) -> str:
    return f"{struct.unpack('<Q', struct.pack('<d', value))[0]:016x}"


def _independent_binary64(contributions: tuple[float, ...], offsets: tuple[int, ...]) -> bytes:
    results = []
    for start, stop in zip(offsets, offsets[1:]):
        accumulator = struct.unpack("<d", b"\x00" * 8)[0]
        for index in range(start, stop):
            accumulator = struct.unpack("<d", struct.pack("<d", accumulator + contributions[index]))[0]
        results.append(accumulator)
    return b"".join(struct.pack("<d", value) for value in results)


def _oracle_observations() -> tuple[bytes, bytes]:
    smallest = struct.unpack("<d", struct.pack("<Q", 1))[0]
    vectors = (
        ("ordinary", (1.25, 2.5, -0.75, 8.0), (0, 2, 2, 3, 4, 4)),
        ("empty", (), (0, 0, 0)),
        ("signed-zero", (-0.0, -0.0, +0.0, -0.0), (0, 1, 2, 3, 4)),
        ("nonassociation", (1.0e16, 1.0, -1.0e16, 1.0e16, -1.0e16, 1.0), (0, 3, 6)),
        ("subnormal", (smallest, smallest, -smallest), (0, 2, 3)),
    )
    binary = b""
    documents = []
    for name, contributions, offsets in vectors:
        evidence = segmented_reduce_binary64_oracle(
            SegmentedReduceOracleInput(len(contributions), len(offsets) - 1, contributions, offsets)
        )
        independent = _independent_binary64(contributions, offsets)
        assert evidence.segment_sums_le == independent
        start = len(binary)
        binary += independent
        documents.append({
            "name": name,
            "value_count": len(contributions),
            "segment_count": len(offsets) - 1,
            "contribution_bits_le": [_f64_bits(value) for value in contributions],
            "segment_offsets": list(offsets),
            "result_bits_le": [_f64_bits(value) for value in evidence.segment_sums],
            "binary_offset": start,
            "binary_length": len(independent),
        })
    document = {
        "schema": "relativity.segmented-reduce-oracle-vectors/v1",
        "encoding": "ieee754-binary64-little-endian",
        "reduction": "sequential-source-order-from-positive-zero",
        "vectors": documents,
        "binary_sha256": _sha256(binary),
    }
    return _canonical_json(document), binary


def _tree(positions: list[list[float]], masses: list[float], capacity: int, depth: int):
    points = np.asarray(positions, dtype=np.float64)
    return build_fmm_tree(
        NBodyState(points, np.zeros_like(points), np.asarray(masses, dtype=np.float64)),
        bucket_capacity=capacity,
        max_depth=depth,
    )[0]


def _source_id(value: object) -> object:
    return value if type(value) is int else list(value)  # cell keys are exact tuples


def _stage_document(stage: FMMReductionStageEvidence) -> dict[str, object]:
    return {
        "stage": stage.stage,
        "level": stage.level,
        "output_keys": [list(value) for value in stage.output_keys],
        "source_order": [_source_id(value) for value in stage.source_order],
        "source_count": stage.source_count,
        "segment_count": stage.segment_count,
        "scalar_contribution_count": stage.scalar_contribution_count,
        "segment_offsets": list(stage.segment_offsets),
        "output_shape": list(stage.output_shape),
        "output_le_hex": stage.output_le.hex(),
        "output_sha256": _sha256(stage.output_le),
        "lanes": [{
            "coefficient_index": lane.coefficient_index,
            "coefficient": list(lane.coefficient),
            "contribution_count": lane.contribution_count,
            "segment_offsets": list(lane.segment_offsets),
            "contributions_le_hex": lane.contributions_le.hex(),
            "segment_sums_le_hex": lane.segment_sums_le.hex(),
        } for lane in stage.lanes],
    }


def _trace_document(trace: FMMSegmentedReduceTrace) -> dict[str, object]:
    return {
        "order": trace.order,
        "coefficient_abi": [list(value) for value in trace.coefficient_abi],
        "particle_count": trace.particle_count,
        "cell_count": trace.cell_count,
        "p2m_contribution_count": trace.p2m_contribution_count,
        "m2m_contribution_count": trace.m2m_contribution_count,
        "p2m_segment_count": trace.p2m_segment_count,
        "m2m_segment_count": trace.m2m_segment_count,
        "p2m_stage_output_le_hex": trace.p2m_stage_output_le.hex(),
        "m2m_stage_output_le_hex": trace.m2m_stage_output_le.hex(),
        "p2m": _stage_document(trace.p2m),
        "m2m_levels": [_stage_document(stage) for stage in trace.m2m_levels],
        "claims": {
            "production_fmm_migration": trace.production_fmm_migration,
            "full_solve": trace.full_solve,
            "backend_execution": trace.backend_execution,
            "performance_claim": trace.performance_claim,
        },
    }


def _fmm_observation() -> bytes:
    fixture_inputs = (
        ("depth-zero", [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [2.0, 3.0], 8, 0),
        ("branching", [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], [-0.35, -0.3, -0.25], [0.3, 0.35, 0.25], [0.31, 0.32, 0.28]], [1.0, 2.0, 3.0, 4.0, 5.0], 1, 3),
    )
    fixtures = []
    for name, positions, masses, capacity, max_depth in fixture_inputs:
        tree = _tree(positions, masses, capacity, max_depth)
        orders = []
        for order in (1, 2, 3):
            trace = trace_fmm_p2m_m2m_segmented_reduce(
                tree,
                tree_integrity=seal_fmm_tree_integrity(tree),
                order=order,
                coefficient_abi=multi_indices(order),
            )
            orders.append(_trace_document(trace))
        fixtures.append({
            "name": name,
            "input": {"positions": positions, "masses": masses, "bucket_capacity": capacity, "max_depth": max_depth},
            "orders": orders,
        })
    return _canonical_json({
        "schema": "relativity.segmented-reduce-fmm-extraction/v1",
        "purpose": "deterministic bounded P2M/M2M extraction evidence only",
        "bounds": {"fixtures": 2, "orders": [1, 2, 3], "max_particles": 5, "max_depth": 3},
        "fixtures": fixtures,
        "trust": {
            "independent_scalar_stream_materialization": True,
            "historical_fmm_stage_byte_parity": True,
            "unkeyed_hashes_are_integrity_not_authentication": True,
        },
        "claims": NO_CLAIMS,
    })


def _artifact_observations() -> dict[str, bytes]:
    oracle_json, oracle_binary = _oracle_observations()
    module = lower_segmented_reduce_module_v1(parse_segmented_reduce_v1(SOURCE, source_id=SOURCE_ID))
    return {
        "canonical/segmented_reduce_v1.private-ir.json": dump_segmented_reduce_module_v1(module).encode("ascii"),
        "canonical/segmented_reduce_v1.rfrk": SOURCE.encode("ascii"),
        "fmm/p2m-m2m-extraction-v1.json": _fmm_observation(),
        "semantic/oracle-vectors-v1.bin": oracle_binary,
        "semantic/oracle-vectors-v1.json": oracle_json,
    }


def test_reviewed_files_exist_as_exact_closed_ordered_set_before_any_rebuild() -> None:
    observed = tuple(
        path.relative_to(GOLDEN).as_posix()
        for path in sorted(GOLDEN.rglob("*"))
        if path.is_file()
    )
    assert observed == tuple(sorted(REQUIRED_RELATIVE_PATHS))


def test_manifest_is_exact_hash_bound_typed_tool_independent_candidate_with_explicit_nonclaims() -> None:
    bundle = _read_reviewed_bundle()
    _validate_reviewed_bundle(bundle)
    manifest = _strict_json(bundle["manifest-v1.json"])
    assert manifest["trust"] == TRUST
    assert manifest["claims"] == NO_CLAIMS
    assert manifest["status"] == "PASS_HEADLESS_CONTRACT-candidate"
    assert manifest["review_state"] == "awaiting-independent-review-final-gate"


def test_every_observation_rebuilds_independently_twice_without_regeneration_or_file_change() -> None:
    before = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns) for path in REQUIRED_RELATIVE_PATHS}
    first = _artifact_observations()
    second = _artifact_observations()
    reviewed = _read_reviewed_bundle()
    assert tuple(first) == ARTIFACT_PATHS
    assert first == second
    assert all(first[path] == reviewed[path] for path in ARTIFACT_PATHS)
    after = {path: ((GOLDEN / path).read_bytes(), (GOLDEN / path).stat().st_mtime_ns) for path in REQUIRED_RELATIVE_PATHS}
    assert after == before


def _mutated_bundle(path: str, data: bytes, *, keys: tuple[str, ...] = REQUIRED_RELATIVE_PATHS) -> Mapping[str, bytes]:
    original = _read_reviewed_bundle()
    return MappingProxyType({key: (data if key == path else original[key]) for key in keys})


@pytest.mark.parametrize("attack", ("missing", "added", "reordered", "artifact-hash", "manifest-hash"))
def test_closed_bundle_rejects_inventory_order_and_hash_attacks(attack: str) -> None:
    original = _read_reviewed_bundle()
    if attack == "missing":
        keys = REQUIRED_RELATIVE_PATHS[:-1]
        candidate = MappingProxyType({key: original[key] for key in keys})
    elif attack == "added":
        candidate = MappingProxyType({**dict(original), "unexpected.json": b"{}\n"})
    elif attack == "reordered":
        keys = tuple(reversed(REQUIRED_RELATIVE_PATHS))
        candidate = MappingProxyType({key: original[key] for key in keys})
    elif attack == "artifact-hash":
        path = "semantic/oracle-vectors-v1.bin"
        candidate = _mutated_bundle(path, original[path] + b"\x00")
    else:
        candidate = _mutated_bundle("manifest-v1.json", original["manifest-v1.json"] + b" ")
    with pytest.raises((TypeError, ValueError)):
        _validate_reviewed_bundle(candidate)


@pytest.mark.parametrize("attack", ("schema", "trust", "bool-for-int", "float-for-int", "duplicate", "nonfinite"))
def test_manifest_rejects_schema_trust_duplicate_nonfinite_bool_and_exact_type_attacks(attack: str) -> None:
    original = _read_reviewed_bundle()
    manifest = _strict_json(original["manifest-v1.json"])
    if attack == "schema":
        manifest["schema"] = "relativity.segmented-reduce-reviewed-evidence-manifest/v2"
        data = _canonical_json(manifest)
    elif attack == "trust":
        manifest["trust"]["test_time_regeneration"] = True
        data = _canonical_json(manifest)
    elif attack == "bool-for-int":
        manifest["artifacts"][0]["size"] = True
        data = _canonical_json(manifest)
    elif attack == "float-for-int":
        manifest["artifacts"][0]["size"] = float(manifest["artifacts"][0]["size"])
        data = _canonical_json(manifest)
    elif attack == "duplicate":
        data = original["manifest-v1.json"].replace(b'  "schema":', b'  "schema": "duplicate",\n  "schema":', 1)
    else:
        data = original["manifest-v1.json"].replace(b'  "status":', b'  "poison": NaN,\n  "status":', 1)
    with pytest.raises((TypeError, ValueError)):
        _validate_reviewed_bundle(_mutated_bundle("manifest-v1.json", data))


def test_mutable_bundle_or_mutable_bytes_are_rejected_without_observation_aliasing() -> None:
    original = _read_reviewed_bundle()
    with pytest.raises(TypeError, match="read-only mapping"):
        _validate_reviewed_bundle(dict(original))
    mutable = dict(original)
    mutable["semantic/oracle-vectors-v1.bin"] = bytearray(mutable["semantic/oracle-vectors-v1.bin"])
    with pytest.raises(TypeError, match="immutable types"):
        _validate_reviewed_bundle(MappingProxyType(mutable))


def test_oracle_vectors_cover_exact_required_semantics_and_binary_slices() -> None:
    bundle = _read_reviewed_bundle()
    document = _strict_json(bundle["semantic/oracle-vectors-v1.json"])
    assert [item["name"] for item in document["vectors"]] == [
        "ordinary", "empty", "signed-zero", "nonassociation", "subnormal"
    ]
    binary = bundle["semantic/oracle-vectors-v1.bin"]
    assert document["binary_sha256"] == _sha256(binary)
    assert document["vectors"][1]["result_bits_le"] == ["0000000000000000", "0000000000000000"]
    assert document["vectors"][2]["result_bits_le"] == ["0000000000000000"] * 4
    assert document["vectors"][3]["result_bits_le"] == ["0000000000000000", "3ff0000000000000"]
    assert document["vectors"][4]["result_bits_le"] == ["0000000000000002", "8000000000000001"]
    for vector in document["vectors"]:
        start = vector["binary_offset"]
        stop = start + vector["binary_length"]
        assert binary[start:stop] == b"".join(struct.pack("<Q", int(bits, 16)) for bits in vector["result_bits_le"])
