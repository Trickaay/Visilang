"""NativeMSL-v1 closed source-evidence packet and unexecuted Mac templates.

Packet validation is intentionally input-only: it performs no generation, tool
lookup, subprocess invocation, native claim inference, or filesystem mutation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, is_dataclass
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import struct
from types import MappingProxyType
from typing import Mapping

from . import _ir_model as M
from ._ir_dump import dump_module
from .native_msl_v1 import (
    check_native_msl_eligibility_v1,
    compile_native_msl_v1,
    dump_native_msl_abi_v1,
    plan_native_msl_abi_v1,
)
from .native_msl_inspection_v1 import inspect_native_msl_v1
from .native_msl_integrity_v1 import (
    NativeMSLIntegrityV1,
    dump_native_msl_inspection_json_v1,
    dump_native_msl_metadata_json_v1,
    native_msl_source_identities_v1,
)
from .parser import parse
from .typed_ir import lower_module
from .typed_ir_interpreter_v1 import execute_typed_ir_entry_v1


MAC_PHASES_V1 = (
    "PASS_METAL_COMPILE", "PASS_METALLIB_LINK", "PASS_SDL_PIPELINE_COMPATIBILITY",
    "PASS_RUNTIME", "PASS_ORACLE_PARITY",
)
FIXTURE_NAMES_V1 = ("scalar", "vector", "evaluation", "helper", "serial-for")
_FIXTURE_FILES = ("source.rfrk", "typed-ir-v1.json", "direct-v1.msl", "metadata-v1.json", "inspection-v1.json", "integrity-v1.json")
REQUIRED_RELATIVE_PATHS_V1 = (
    "eligibility/diagnostics-inventory-v1.json",
    *(f"fixtures/{name}/{leaf}" for name in FIXTURE_NAMES_V1 for leaf in _FIXTURE_FILES),
    "routing/route-matrix-v1.json",
    "routing/fallback-matrix-v1.json",
    "canonical/morton/source.rfrk",
    "canonical/morton/typed-ir-v1.json",
    "canonical/morton/direct-v1.msl",
    "canonical/morton/direct-metadata-v1.json",
    "canonical/morton/abi-v1.json",
    "canonical/morton/inspection-v1.json",
    "canonical/morton/integrity-v1.json",
    "canonical/morton/interpreter-vectors-v1.json",
    "canonical/morton/interpreter-vectors-v1.bin",
    "canonical/morton/oracle-vectors-v1.json",
    "canonical/morton/oracle-vectors-v1.bin",
    "canonical/morton/translated-semantic-manifest-v1.json",
    "tools/windows-tool-identities-v1.json",
    "mac/mac-packet-schema-v1.json",
    *(f"mac/templates/{phase}.json" for phase in MAC_PHASES_V1),
    "manifest-v1.json",
)
ARTIFACT_PATHS_V1 = tuple(path for path in REQUIRED_RELATIVE_PATHS_V1 if path != "manifest-v1.json")

PROTECTED_PATHS_V1 = (
    "src/relativity_kernel_dsl/_ir_model.py",
    "src/relativity_kernel_dsl/typed_ir.py",
    "src/relativity_kernel_dsl/typed_ir_interpreter_v1.py",
    "src/relativity_kernel_dsl/compiler.py",
    "src/relativity_kernel_dsl/_ir_codegen_glsl.py",
    "src/relativity_kernel_dsl/native_msl_v1.py",
    "src/relativity_kernel_dsl/native_msl_inspection_v1.py",
    "src/relativity_kernel_dsl/native_msl_integrity_v1.py",
    "src/relativity_kernel_dsl/native_msl_router_v1.py",
    "src/relativity_kernel_dsl/resource_model_v1.py",
    "src/relativity_kernel_dsl/channel_v1.py",
    "src/relativity_kernel_dsl/synchronization_contract_ir_v1.py",
    "docs/worklog/gates/S4-PRIMITIVES-HEADLESS-CONTRACT-001_GATE.md",
)

CLAIMS_V1 = {
    "apple_compile": False, "metallib_link": False, "sdl_pipeline_compatibility": False,
    "native_execution": False, "oracle_parity": False, "performance": False,
    "full_bvh": False, "full_nbody": False, "synchronization": False, "uma": False,
    "residency": False, "zero_copy": False, "authentication": False,
    "provenance": False, "production_cutover": False,
}
TRUST_V1 = {
    "reviewed_windows_source_evidence": True,
    "closed_ordered_artifact_set": True,
    "direct_artifacts_rebuildable": True,
    "inspection_independent_from_emitter": True,
    "interpreter_independent_from_emitter": True,
    "external_review_required": True,
    "validation_invokes_tools": False,
    "test_time_regeneration": False,
    "mutable_evidence_accepted": False,
    "unkeyed_sha256_authentication": False,
    "provenance_established": False,
}

_FIXTURES = {
    "scalar": (
        "native-msl/evidence-scalar.rfrk",
        "field src: f32[]\nfield dst: f32[]\nkernel copy(n: i32):\n    for i in range(n):\n        dst[i] = src[i]\n",
    ),
    "vector": (
        "native-msl/evidence-vector.rfrk",
        "field src: vec3[]\nfield dst: vec4[]\nkernel vector(n: i32, offset: vec3):\n    for i in range(n):\n        dst[i] = vec4(src[i] + offset, 1.0)\n",
    ),
    "evaluation": (
        "native-msl/evidence-evaluation.rfrk",
        "field rhs: i32[]\nfield indices: i32[]\nfield out: i32[]\nkernel ordered(n: i32):\n    for i in range(n):\n        out[indices[i]] += rhs[i]\n",
    ),
    "helper": (
        "native-msl/evidence-helper.rfrk",
        "field src: u32[]\nfield dst: u32[]\nfunc read_at(i: u32) -> u32:\n    return src[i]\nfunc write_at(i: u32, value: u32) -> u32:\n    dst[i] = value\n    return value\nkernel helper(n: i32):\n    for i in range(n):\n        x = read_at(i)\n        y = write_at(i, x)\n",
    ),
    "serial-for": (
        "native-msl/evidence-serial-for.rfrk",
        "field counts: i32[]\nfield out: i32[]\nkernel serial(n: i32):\n    for i in range(n):\n        for j in range(counts[i]):\n            out[i] += j\n",
    ),
}
_DIAGNOSTICS = {
    "NMSL001": "invalid TypedIR module", "NMSL002": "invalid entry selection",
    "NMSL100": "unsupported capability profile", "NMSL101": "unsupported type",
    "NMSL102": "unsupported node", "NMSL103": "unsupported entry shape",
    "NMSL104": "unsupported operation semantics", "NMSL105": "unsupported resource shape",
    "NMSL106": "stale effects/resource order", "NMSL107": "invalid helper closure",
    "NMSL108": "source emission failure", "NMSL109": "ABI failure",
    "NMSL110": "source/trace reconstruction failure", "NMSL200": "inspection failure",
    "NMSL201": "integrity failure", "NMSL202": "translated adapter failure",
    "NMSL900": "unexpected router failure",
}
_MAC_EVIDENCE_KEYS = (
    "environment", "tool", "input", "command", "stdout", "stderr", "status", "predecessor",
    "binding", "fresh", "readonly", "canary", "output", "interpreter", "cleanup",
)
_REVIEWED_DIRECT_MSL_V1 = {"path": "canonical/morton/direct-v1.msl", "sha256": "53119264b21b1cdac94e31bac1788d1daf0390d0c3b237a293da799856e51747", "size": 3167}
_REVIEWED_TRANSLATED_MANIFEST_V1 = {"path": "canonical/morton/translated-semantic-manifest-v1.json", "sha256": "baae735584c835bc0b48e0bb1773668c691026dcc8767c6308f7185d65f50053", "size": 998}
_REVIEWED_ORACLE_PACKET_V1 = {"path": "canonical/morton/interpreter-vectors-v1.bin", "sha256": "0f489ebb4bc3a931f3677f1c5702d3237bd54939ea2ab4cb8d1f5ffd7c1bcd58", "size": 528}
_MAC_HARNESS_ID_V1 = "relativity-native-msl-mac-harness"
_MAC_HARNESS_VERSION_V1 = "v1"
_MAC_RUNNER_AVAILABLE_V1 = False
_MAC_PHASE_CONTRACTS_V1 = {
    "PASS_METAL_COMPILE": {
        "tool": "xcrun", "tool_path": "/usr/bin/xcrun", "input": [_REVIEWED_DIRECT_MSL_V1],
        "argv": ["xcrun", "-sdk", "macosx", "metal", "-std=metal2.4", "-Wall", "-Werror", "-c", "canonical/morton/direct-v1.msl", "-o", "mac/outputs/morton.air"],
        "output_id": "mac/outputs/morton.air", "predecessor": None,
    },
    "PASS_METALLIB_LINK": {
        "tool": "xcrun", "tool_path": "/usr/bin/xcrun",
        "input_schema": [{"path": "mac/outputs/morton.air", "sha256": "<PASS_METAL_COMPILE.output.sha256>", "size": ">0"}],
        "argv": ["xcrun", "-sdk", "macosx", "metallib", "mac/outputs/morton.air", "-o", "mac/outputs/morton.metallib"],
        "output_id": "mac/outputs/morton.metallib", "predecessor": "PASS_METAL_COMPILE",
    },
    "PASS_SDL_PIPELINE_COMPATIBILITY": {
        "tool": _MAC_HARNESS_ID_V1, "version": _MAC_HARNESS_VERSION_V1,
        "inputs": [_REVIEWED_DIRECT_MSL_V1, _REVIEWED_TRANSLATED_MANIFEST_V1],
        "argv": ["relativity-native-msl-mac-harness", "sdl-pipeline", "--manifest", "manifest-v1.json", "--direct", _REVIEWED_DIRECT_MSL_V1["path"], "--translated", _REVIEWED_TRANSLATED_MANIFEST_V1["path"], "--packet", "mac/evidence/PASS_SDL_PIPELINE_COMPATIBILITY.json"],
        "predecessor": "PASS_METALLIB_LINK",
    },
    "PASS_RUNTIME": {
        "tool": _MAC_HARNESS_ID_V1, "version": _MAC_HARNESS_VERSION_V1,
        "inputs": [_REVIEWED_DIRECT_MSL_V1, _REVIEWED_TRANSLATED_MANIFEST_V1],
        "argv": ["relativity-native-msl-mac-harness", "runtime", "--manifest", "manifest-v1.json", "--direct", _REVIEWED_DIRECT_MSL_V1["path"], "--translated", _REVIEWED_TRANSLATED_MANIFEST_V1["path"], "--packet", "mac/evidence/PASS_RUNTIME.json"],
        "predecessor": "PASS_SDL_PIPELINE_COMPATIBILITY",
    },
    "PASS_ORACLE_PARITY": {
        "tool": _MAC_HARNESS_ID_V1, "version": _MAC_HARNESS_VERSION_V1,
        "inputs": [_REVIEWED_DIRECT_MSL_V1, _REVIEWED_TRANSLATED_MANIFEST_V1, _REVIEWED_ORACLE_PACKET_V1],
        "argv": ["relativity-native-msl-mac-harness", "oracle-parity", "--manifest", "manifest-v1.json", "--direct", _REVIEWED_DIRECT_MSL_V1["path"], "--translated", _REVIEWED_TRANSLATED_MANIFEST_V1["path"], "--oracle", _REVIEWED_ORACLE_PACKET_V1["path"], "--packet", "mac/evidence/PASS_ORACLE_PARITY.json"],
        "predecessor": "PASS_RUNTIME",
    },
}


class NativeMSLEvidenceErrorV1(ValueError):
    pass


@dataclass(frozen=True)
class MacPhaseTrustBundleV1:
    """Separately reviewed immutable Mac phase trust bytes.

    The packet never creates this value.  SHA-256 below provides substitution
    integrity relative to these reviewer/runtime supplied bytes, not
    authentication or provenance.
    """

    canonical_bytes: bytes

    def __post_init__(self):
        if type(self.canonical_bytes) is not bytes:
            raise TypeError("Mac phase trust bundle must contain exact immutable bytes")
        _strict_json(self.canonical_bytes)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes_v1(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2, separators=(",", ": ")) + "\n").encode("ascii")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if type(key) is not str or key in result:
            raise NativeMSLEvidenceErrorV1("duplicate/non-string JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise NativeMSLEvidenceErrorV1(f"non-finite JSON constant: {value}")


def _exact_node(value):
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise NativeMSLEvidenceErrorV1("non-finite number")
        return
    if type(value) is list:
        for item in value: _exact_node(item)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str: raise TypeError("JSON keys must be exact strings")
            _exact_node(item)
        return
    raise TypeError("non-exact JSON node")


def _strict_json(data: bytes, *, canonical: bool = True):
    if type(data) is not bytes:
        raise TypeError("evidence bytes must be exact immutable bytes")
    try:
        value = json.loads(data.decode("ascii"), object_pairs_hook=_pairs, parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise NativeMSLEvidenceErrorV1("invalid evidence JSON") from exc
    _exact_node(value)
    if type(value) is not dict or (canonical and canonical_json_bytes_v1(value) != data):
        raise NativeMSLEvidenceErrorV1("JSON must be an exact canonical object")
    return value


def _plain(value):
    if value is None or type(value) in (str, int, bool): return value
    if type(value) is float:
        if not math.isfinite(value): raise ValueError("nonfinite")
        return value
    if type(value) is bytes: return {"length": len(value), "sha256": _sha(value)}
    if type(value) is tuple: return [_plain(item) for item in value]
    if isinstance(value, Enum): return value.value
    if is_dataclass(value): return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    raise TypeError(f"noncanonical evidence value: {type(value)!r}")


def _integrity(artifact, inspection, baseline_id):
    emitter_id, emitter_sha, inspector_id, inspector_sha = native_msl_source_identities_v1()
    return NativeMSLIntegrityV1(
        "relativity.native-msl-integrity/v1", baseline_id,
        _sha(artifact.typed_ir_dump.encode()), _sha(artifact.msl_utf8),
        _sha(dump_native_msl_metadata_json_v1(artifact).encode()),
        _sha(dump_native_msl_inspection_json_v1(inspection).encode()),
        emitter_id, emitter_sha, inspector_id, inspector_sha, False, False,
    )


def _fixture_observations(name):
    source_id, source = _FIXTURES[name]
    module = lower_module(parse(source), source_id=source_id)
    artifact = compile_native_msl_v1(module, M.EntryId("e0"))
    eligibility = check_native_msl_eligibility_v1(module, M.EntryId("e0"))
    inspection = inspect_native_msl_v1(artifact, eligibility)
    integrity = _integrity(artifact, inspection, f"native-msl-v1-{name}")
    prefix = f"fixtures/{name}"
    return {
        f"{prefix}/source.rfrk": source.encode("ascii"),
        f"{prefix}/typed-ir-v1.json": artifact.typed_ir_dump.encode("ascii"),
        f"{prefix}/direct-v1.msl": artifact.msl_utf8,
        f"{prefix}/metadata-v1.json": canonical_json_bytes_v1(_plain(artifact)),
        f"{prefix}/inspection-v1.json": canonical_json_bytes_v1(_plain(inspection)),
        f"{prefix}/integrity-v1.json": canonical_json_bytes_v1(_plain(integrity)),
    }


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _case(n):
    rows = [tuple(_f32(v) for v in (((i * 17) % 53) * .375 - 9.125, ((i * 29) % 61) * -.1875 + 7.75,
                                    ((i * 11) % 47) * .28125 - 3.5, (i % 9) * .0625)) for i in range(n)]
    if n:
        rows[0] = tuple(map(_f32, (-20.25, 12.5, -7.75, .5)))
        rows[-1] = tuple(map(_f32, (31.75, -19., 22.125, .25)))
    if n > 11: rows[11] = rows[0]
    scene_min = tuple(map(_f32, (-20.75, -19.25, -8.0)))
    scene_max = tuple(map(_f32, (32.0, 13.0, 22.375)))
    scale = _f32(_f32(1023.) / max(_f32(scene_max[k] - scene_min[k]) for k in range(3)))
    return tuple(rows), scene_min, scale


def _expand(value):
    word = (value * 65537) & 0xffffffff; word &= 0xff0000ff
    word = ((word * 257) & 0xffffffff) & 0x0f00f00f
    word = ((word * 17) & 0xffffffff) & 0xc30c30c3
    return ((word * 5) & 0xffffffff) & 0x49249249


def _oracle(rows, scene_min, scale):
    keys = []
    for row in rows:
        lanes = tuple(_f32(_f32(_f32(row[k]) - _f32(scene_min[k])) * _f32(scale)) for k in range(3))
        xyz = tuple(int(min(max(lane, _f32(0.)), _f32(1023.))) for lane in lanes)
        keys.append(((_expand(xyz[0]) << 2) | (_expand(xyz[1]) << 1) | _expand(xyz[2])) & 0xffffffff)
    return struct.pack(f"<{len(keys)}I", *keys), struct.pack(f"<{len(keys)}i", *range(len(keys)))


def _morton_observations(root):
    source = (root / "src/relativity_kernel_dsl/kernels/bvh_pipeline.rfrk").read_text(encoding="utf-8")
    module = lower_module(parse(source), source_id="canonical_bvh.rfrk")
    artifact = compile_native_msl_v1(module, M.EntryId("e1"))
    eligibility = check_native_msl_eligibility_v1(module, M.EntryId("e1"))
    inspection = inspect_native_msl_v1(artifact, eligibility)
    integrity = _integrity(artifact, inspection, "native-msl-v1-canonical-morton")
    plan = plan_native_msl_abi_v1(module, M.EntryId("e1"))
    interpreter_binary = b""; oracle_binary = b""; ivectors = []; ovectors = []
    for n in (0, 1, 65):
        rows, scene_min, scale = _case(n)
        positions = b"".join(struct.pack("<4f", *row) for row in rows) + struct.pack("<4f", 999., -999., 7., 1.)
        canary = bytes.fromhex("efbeadde") * (n + 3)
        result = execute_typed_ir_entry_v1(module, M.EntryId("e1"), (n, scene_min, scale),
            ((M.ResourceId("r0"), positions), (M.ResourceId("r1"), canary), (M.ResourceId("r3"), canary)))
        output = dict(result.resources)
        expected_morton, expected_prim = _oracle(rows, scene_min, scale)
        actual = output["r1"][:4*n] + output["r3"][:4*n]
        expected = expected_morton + expected_prim
        io = len(interpreter_binary); oo = len(oracle_binary)
        interpreter_binary += actual; oracle_binary += expected
        common = {"n": n, "length": len(expected), "morton_sha256": _sha(expected_morton), "primitive_sha256": _sha(expected_prim)}
        ivectors.append({**common, "binary_offset": io, "binary_sha256": _sha(actual), "matches_oracle": actual == expected,
                         "readonly_unchanged": output["r0"] == positions,
                         "canaries_unchanged": output["r1"][4*n:] == canary[4*n:] and output["r3"][4*n:] == canary[4*n:]})
        ovectors.append({**common, "binary_offset": oo, "binary_sha256": _sha(expected)})
    direct_semantic = {
        "entry": artifact.entry_id, "ubo_bytes": artifact.uniform_total_size,
        "resources": [[r.resource_id, r.semantic_mode, r.element_stride, r.metal_category, r.sdl_category, r.sdl_slot]
                      for r in sorted(artifact.resources, key=lambda x: x.resource_id)],
        "dispatch": [artifact.dispatch.count_parameter_id, list(artifact.dispatch.local_size), artifact.dispatch.zero_count_policy,
                     artifact.dispatch.padded_lane_guard],
    }
    translated = {**direct_semantic, "schema": "relativity.native-msl-translated-semantic-manifest/v1",
        "comparison_basis": "TypedIR ResourceId/category/stride/UBO-size/dispatch; translated source bytes and indices excluded",
        "ambiguities": [
            "SPIRV-Cross source buffer indices are not semantic identities",
            "translated storage buffers are physically bound through one mutable SDL category",
            "translated artifact does not independently expose physical UBO byte size",
        ], "translated_source_compiled": False, "translated_source_executed": False}
    return {
        "canonical/morton/source.rfrk": source.encode("utf-8"),
        "canonical/morton/typed-ir-v1.json": artifact.typed_ir_dump.encode("ascii"),
        "canonical/morton/direct-v1.msl": artifact.msl_utf8,
        "canonical/morton/direct-metadata-v1.json": canonical_json_bytes_v1(_plain(artifact)),
        "canonical/morton/abi-v1.json": canonical_json_bytes_v1(json.loads(dump_native_msl_abi_v1(plan))),
        "canonical/morton/inspection-v1.json": canonical_json_bytes_v1(_plain(inspection)),
        "canonical/morton/integrity-v1.json": canonical_json_bytes_v1(_plain(integrity)),
        "canonical/morton/interpreter-vectors-v1.json": canonical_json_bytes_v1({"schema": "relativity.native-msl-interpreter-vectors/v1", "vectors": ivectors, "binary_sha256": _sha(interpreter_binary)}),
        "canonical/morton/interpreter-vectors-v1.bin": interpreter_binary,
        "canonical/morton/oracle-vectors-v1.json": canonical_json_bytes_v1({"schema": "relativity.native-msl-clean-room-oracle-vectors/v1", "vectors": ovectors, "binary_sha256": _sha(oracle_binary)}),
        "canonical/morton/oracle-vectors-v1.bin": oracle_binary,
        "canonical/morton/translated-semantic-manifest-v1.json": canonical_json_bytes_v1(translated),
    }


def _tool_document():
    return {"schema": "relativity.native-msl-windows-tool-identities/v1", "host": "windows-source-evidence",
            "tools": [{"name": name, "available": False, "path": None, "version": None, "executable_sha256": None,
                       "observation": "unavailable-on-windows-evidence-host"}
                      for name in ("glslangValidator", "SPIRV-Cross", "xcrun")]}


def _mac_schema():
    return {"schema": "relativity.native-msl-mac-packet-schema/v1", "phases": list(MAC_PHASES_V1),
            "status_values": ["NOT_RUN", "PASS", "FAIL"], "required_evidence": list(_MAC_EVIDENCE_KEYS),
            "runner": {"available": _MAC_RUNNER_AVAILABLE_V1, "harness_id": _MAC_HARNESS_ID_V1,
                       "harness_version": _MAC_HARNESS_VERSION_V1},
            "phase_contracts": _MAC_PHASE_CONTRACTS_V1,
            "trust_bundle_schema": {
                "schema": "relativity.native-msl-mac-phase-trust-bundle/v1",
                "source": "reviewer/runtime supplied; never packet-derived",
                "required_phase_fields": ["phase", "environment", "tools", "command", "reviewed_inputs", "output_paths", "harness", "predecessor", "predicates"],
                "exact_bindings": [
                    "environment", "tool-name-path-version-executable-sha256", "command-cwd-and-every-argv-token",
                    "reviewed-input-path-sha256-size", "output-path-and-byte-sha256", "harness-id-version-and-runner-availability",
                    "phase-and-predecessor-phase-order-packet-bytes-output-path-sha256", "reviewed-abi-resource-and-interpreter-predicates",
                ],
            },
            "pass_validation": {
                "api": "validate_mac_packet_chain_v1",
                "chain": "exact immutable canonical packet bytes in complete MAC_PHASES_V1 order",
                "trust": "separately supplied immutable relativity.native-msl-mac-phase-trust-bundle/v1 bytes; never derived from packets",
                "predecessor": "SHA-256 of exact canonical predecessor packet bytes plus exact predecessor output path/hash",
                "standalone_non_root_pass": "rejected",
                "missing_extra_reordered_duplicate_cross_phase": "rejected",
                "unkeyed_sha256_authentication": False,
            },
            "requirements": {
                "environment": "exact OS/hardware/SDK identity", "tool": "exact xcrun/metal/metallib/SDL identities and hashes",
                "input": "exact reviewed input hashes", "command": "exact argv and working directory", "stdout": "exact captured bytes/hash",
                "stderr": "exact captured bytes/hash", "status": "successful process and required outputs",
                "predecessor": "exact prior phase packet and output hash, or exact null compile root",
                "binding": "nonempty exact reviewed Morton ABI category/index/slot/stride/resource plan",
                "fresh": "fresh exact reviewed resource identities per run", "readonly": "unchanged readonly before/after bytes",
                "canary": "unchanged output canary before/after bytes", "output": "all reviewed output resource bytes and hashes",
                "interpreter": "equal expected/native hashes for parity", "cleanup": "complete leak-free resource cleanup"}}


def _mac_template(phase):
    return {"schema": "relativity.native-msl-mac-packet/v1", "phase": phase, "status": "NOT_RUN",
            "claim_satisfied": False, "route": None, "evidence": {key: None for key in _MAC_EVIDENCE_KEYS}}


def build_native_msl_observations_v1(root: Path, workdir: Path):
    """Rebuild reviewed non-manifest observations; workdir is an unused isolation token."""
    if not isinstance(root, Path) or not isinstance(workdir, Path):
        raise TypeError("root/workdir must be Path values")
    observations = {
        "eligibility/diagnostics-inventory-v1.json": canonical_json_bytes_v1({
            "schema": "relativity.native-msl-diagnostics-inventory/v1",
            "capability_profiles": ["poc0", "legacy_fold"], "codes": list(_DIAGNOSTICS),
            "diagnostics": [{"code": code, "meaning": meaning} for code, meaning in _DIAGNOSTICS.items()],
            "closed": True,
        })
    }
    for name in FIXTURE_NAMES_V1: observations.update(_fixture_observations(name))
    observations.update({
        "routing/route-matrix-v1.json": canonical_json_bytes_v1({"schema": "relativity.native-msl-route-matrix/v1", "rows": [
            {"policy": "DIRECT_REQUIRED", "eligible": "DIRECT", "NMSL100": "UNSUPPORTED", "other_failure": "FAIL_CLOSED"},
            {"policy": "TRANSLATED_REQUIRED", "eligible": "TRANSLATED", "NMSL100": "TRANSLATED", "other_failure": "TRANSLATED_OR_FAIL_CLOSED"},
            {"policy": "DIRECT_THEN_TRANSLATED", "eligible": "DIRECT", "NMSL100": "FALLBACK_TRANSLATED", "other_failure": "FAIL_CLOSED"},
        ]}),
        "routing/fallback-matrix-v1.json": canonical_json_bytes_v1({"schema": "relativity.native-msl-fallback-matrix/v1", "allowed": [{"code": "NMSL100", "policy": "DIRECT_THEN_TRANSLATED", "decision": "FALLBACK"}], "forbidden_codes": ["NMSL001", "NMSL002", *[f"NMSL{i}" for i in range(101, 111)], "NMSL200", "NMSL201", "NMSL202", "NMSL900"], "fallback_used_in_windows_packet": False}),
    })
    observations.update(_morton_observations(root))
    observations["tools/windows-tool-identities-v1.json"] = canonical_json_bytes_v1(_tool_document())
    observations["mac/mac-packet-schema-v1.json"] = canonical_json_bytes_v1(_mac_schema())
    for phase in MAC_PHASES_V1: observations[f"mac/templates/{phase}.json"] = canonical_json_bytes_v1(_mac_template(phase))
    if tuple(observations) != ARTIFACT_PATHS_V1:
        raise NativeMSLEvidenceErrorV1("builder inventory/order drift")
    return MappingProxyType(observations)


def build_native_msl_manifest_v1(observations: Mapping[str, bytes], root: Path):
    if type(observations) is not MappingProxyType or tuple(observations) != ARTIFACT_PATHS_V1:
        raise TypeError("manifest input must be exact ordered immutable observation mapping")
    return canonical_json_bytes_v1({
        "schema": "relativity.native-msl-reviewed-evidence-manifest/v1",
        "status": "READY_FOR_REVERIFICATION", "review_state": "READY_FOR_REVERIFICATION",
        "artifacts": [{"path": path, "sha256": _sha(observations[path]), "size": len(observations[path]),
                       "media_type": "application/octet-stream" if path.endswith(".bin") else ("text/x-metal" if path.endswith(".msl") else "application/json" if path.endswith(".json") else "text/plain")}
                      for path in ARTIFACT_PATHS_V1],
        "protected_sources": [{"path": path, "sha256": _sha((root / path).read_bytes())} for path in PROTECTED_PATHS_V1],
        "tools": _tool_document()["tools"], "trust": TRUST_V1, "claims": CLAIMS_V1,
    })


def read_native_msl_bundle_v1(golden: Path):
    if not isinstance(golden, Path): raise TypeError("golden must be a Path")
    return MappingProxyType({path: (golden / path).read_bytes() for path in REQUIRED_RELATIVE_PATHS_V1})


def validate_native_msl_bundle_v1(bundle, root: Path):
    """Validate exact checked-in bytes only. Never rebuild or invoke tools."""
    if type(bundle) is not MappingProxyType: raise TypeError("bundle must be a read-only mapping proxy")
    if tuple(bundle) != REQUIRED_RELATIVE_PATHS_V1: raise NativeMSLEvidenceErrorV1("closed ordered inventory mismatch")
    if any(type(k) is not str or type(v) is not bytes for k, v in bundle.items()): raise TypeError("paths/values require exact immutable types")
    manifest = _strict_json(bundle["manifest-v1.json"])
    expected_top = {"schema", "status", "review_state", "artifacts", "protected_sources", "tools", "trust", "claims"}
    if set(manifest) != expected_top or manifest["schema"] != "relativity.native-msl-reviewed-evidence-manifest/v1": raise NativeMSLEvidenceErrorV1("manifest schema mismatch")
    if manifest["status"] != "READY_FOR_REVERIFICATION" or manifest["review_state"] != "READY_FOR_REVERIFICATION": raise NativeMSLEvidenceErrorV1("reverification stop mismatch")
    if manifest["trust"] != TRUST_V1 or manifest["claims"] != CLAIMS_V1 or any(manifest["claims"].values()): raise NativeMSLEvidenceErrorV1("trust/nonclaims mismatch")
    artifacts = manifest["artifacts"]
    if type(artifacts) is not list or [x.get("path") for x in artifacts if type(x) is dict] != list(ARTIFACT_PATHS_V1): raise NativeMSLEvidenceErrorV1("artifact order mismatch")
    for item, path in zip(artifacts, ARTIFACT_PATHS_V1, strict=True):
        if type(item) is not dict or set(item) != {"path", "sha256", "size", "media_type"}: raise NativeMSLEvidenceErrorV1("artifact schema mismatch")
        if type(item["size"]) is not int or type(item["sha256"]) is not str or type(item["media_type"]) is not str: raise TypeError("artifact exact types required")
        if item["size"] != len(bundle[path]) or item["sha256"] != _sha(bundle[path]): raise NativeMSLEvidenceErrorV1("artifact hash/size mismatch")
    protected = manifest["protected_sources"]
    if type(protected) is not list or [x.get("path") for x in protected if type(x) is dict] != list(PROTECTED_PATHS_V1): raise NativeMSLEvidenceErrorV1("protected inventory mismatch")
    for item, path in zip(protected, PROTECTED_PATHS_V1, strict=True):
        if type(item) is not dict or set(item) != {"path", "sha256"} or type(item["sha256"]) is not str or item["sha256"] != _sha((root / path).read_bytes()): raise NativeMSLEvidenceErrorV1("protected identity mismatch")
    tools = _tool_document()["tools"]
    if manifest["tools"] != tools or _strict_json(bundle["tools/windows-tool-identities-v1.json"])["tools"] != tools: raise NativeMSLEvidenceErrorV1("tool identity mismatch")
    for path in ARTIFACT_PATHS_V1:
        if path.endswith(".json"): _strict_json(bundle[path], canonical=not path.endswith("typed-ir-v1.json"))
    inventory = _strict_json(bundle["eligibility/diagnostics-inventory-v1.json"])
    if inventory["codes"] != list(_DIAGNOSTICS) or inventory["capability_profiles"] != ["poc0", "legacy_fold"]: raise NativeMSLEvidenceErrorV1("diagnostic inventory mismatch")
    direct = _strict_json(bundle["canonical/morton/direct-metadata-v1.json"]); abi = _strict_json(bundle["canonical/morton/abi-v1.json"])
    inspection = _strict_json(bundle["canonical/morton/inspection-v1.json"]); translated = _strict_json(bundle["canonical/morton/translated-semantic-manifest-v1.json"])
    if direct["route"] != "typed-ir-direct-native-msl-v1" or abi["uniform_total_size"] != 32 or inspection["dispatch_guard_before_first_access"] is not True: raise NativeMSLEvidenceErrorV1("Morton route/ABI/guard mismatch")
    if len(translated["ambiguities"]) != 3 or translated["translated_source_compiled"] is not False or translated["translated_source_executed"] is not False: raise NativeMSLEvidenceErrorV1("translated ambiguity/nonclaim mismatch")
    for family in ("interpreter", "oracle"):
        doc = _strict_json(bundle[f"canonical/morton/{family}-vectors-v1.json"]); data = bundle[f"canonical/morton/{family}-vectors-v1.bin"]
        if doc["binary_sha256"] != _sha(data): raise NativeMSLEvidenceErrorV1(f"{family} byte identity mismatch")
    if bundle["canonical/morton/interpreter-vectors-v1.bin"] != bundle["canonical/morton/oracle-vectors-v1.bin"]: raise NativeMSLEvidenceErrorV1("interpreter/oracle bounded bytes mismatch")
    fallback = _strict_json(bundle["routing/fallback-matrix-v1.json"])
    if fallback["fallback_used_in_windows_packet"] is not False or fallback["allowed"] != [{"code": "NMSL100", "policy": "DIRECT_THEN_TRANSLATED", "decision": "FALLBACK"}]: raise NativeMSLEvidenceErrorV1("fallback closure mismatch")
    for phase in MAC_PHASES_V1:
        if validate_mac_packet_v1(MappingProxyType(_strict_json(bundle[f"mac/templates/{phase}.json"]))) is not False: raise NativeMSLEvidenceErrorV1("unrun Mac template promoted")


def _exact_trust_object(value, keys, label):
    if type(value) is not dict or tuple(value) != keys:
        raise NativeMSLEvidenceErrorV1(f"exact reviewed Mac {label} required")
    return value


def _parse_mac_trust_bundle_v1(bundle):
    if type(bundle) is not MacPhaseTrustBundleV1:
        raise NativeMSLEvidenceErrorV1("separately reviewed Mac phase trust bundle required")
    document = _strict_json(bundle.canonical_bytes)
    _exact_trust_object(document, ("schema", "runner", "phases", "unkeyed_sha256_authentication"), "trust bundle")
    if document["schema"] != "relativity.native-msl-mac-phase-trust-bundle/v1" or document["unkeyed_sha256_authentication"] is not False:
        raise NativeMSLEvidenceErrorV1("Mac trust boundary mismatch")
    runner = _exact_trust_object(document["runner"], ("available", "harness_id", "harness_version"), "runner")
    if type(runner["available"]) is not bool or type(runner["harness_id"]) is not str or type(runner["harness_version"]) is not str:
        raise NativeMSLEvidenceErrorV1("exact reviewed Mac runner identity required")
    phases = document["phases"]
    if type(phases) is not list or len(phases) != len(MAC_PHASES_V1):
        raise NativeMSLEvidenceErrorV1("complete reviewed Mac phase trust order required")
    expected_phase_keys = ("phase", "environment", "tools", "command", "reviewed_inputs", "output_paths", "harness", "predecessor", "predicates")
    for index, (phase, expected_phase) in enumerate(zip(phases, MAC_PHASES_V1, strict=True)):
        _exact_trust_object(phase, expected_phase_keys, "phase contract")
        if phase["phase"] != expected_phase:
            raise NativeMSLEvidenceErrorV1("reviewed Mac phase trust order mismatch")
        harness = _exact_trust_object(phase["harness"], ("id", "version"), "harness identity")
        if harness != {"id": runner["harness_id"], "version": runner["harness_version"]}:
            raise NativeMSLEvidenceErrorV1("reviewed Mac harness identity mismatch")
        if type(phase["environment"]) is not dict or phase["environment"].get("runner_id") != runner["harness_id"]:
            raise NativeMSLEvidenceErrorV1("reviewed Mac environment must bind harness runner identity")
        if index >= 2 and (type(phase["tools"]) is not list or len(phase["tools"]) != 1 or
                           phase["tools"][0].get("name") != runner["harness_id"] or
                           phase["tools"][0].get("version") != runner["harness_version"]):
            raise NativeMSLEvidenceErrorV1("reviewed Mac harness tool identity mismatch")
        predecessor = _exact_trust_object(phase["predecessor"], ("phase", "order", "output_path", "output_source"), "predecessor contract")
        expected_predecessor = None if index == 0 else MAC_PHASES_V1[index - 1]
        if (predecessor["phase"] != expected_predecessor or predecessor["order"] != index or
                predecessor["output_source"] not in ({None} if index == 0 else {"output", "packet"}) or
                (predecessor["output_path"] is None) is not (index == 0)):
            raise NativeMSLEvidenceErrorV1("reviewed Mac predecessor phase/order mismatch")
    return document


def _validate_mac_phase_identity_v1(packet, evidence, trust_phase, previous_packet_bytes, previous_packet):
    phase = packet["phase"]
    phase_index = MAC_PHASES_V1.index(phase)
    if (evidence["environment"] != trust_phase["environment"] or evidence["tool"] != trust_phase["tools"] or
            evidence["command"] != trust_phase["command"] or packet["route"] != trust_phase["predicates"]["route"] or
            evidence["binding"] != trust_phase["predicates"]["binding"]):
        raise NativeMSLEvidenceErrorV1("Mac PASS identity differs from separately reviewed phase trust")
    predecessor_contract = trust_phase["predecessor"]
    if previous_packet_bytes is None:
        expected_inputs = trust_phase["reviewed_inputs"]
    else:
        source = predecessor_contract["output_source"]
        if source == "packet":
            predecessor_payload = previous_packet_bytes
        else:
            matches = [row for row in previous_packet["evidence"]["output"] if row["resource_id"] == predecessor_contract["output_path"]]
            if len(matches) != 1:
                raise NativeMSLEvidenceErrorV1("exact predecessor output path required")
            predecessor_payload = bytes.fromhex(matches[0]["bytes_hex"])
        dynamic_input = {"path": predecessor_contract["output_path"], "sha256": _sha(predecessor_payload), "size": len(predecessor_payload)}
        expected_inputs = trust_phase["reviewed_inputs"] + [dynamic_input]
        expected_predecessor = {
            "phase": previous_packet["phase"], "packet_sha256": _sha(previous_packet_bytes),
            "output_path": predecessor_contract["output_path"], "output_sha256": _sha(predecessor_payload),
        }
        if evidence["predecessor"] != expected_predecessor:
            raise NativeMSLEvidenceErrorV1("predecessor must bind exact canonical packet bytes and output")
    if evidence["input"] != expected_inputs:
        raise NativeMSLEvidenceErrorV1("Mac PASS inputs differ from reviewed/predecessor identities")
    outputs = evidence["output"]
    expected_output_ids = trust_phase["output_paths"]
    if [row["resource_id"] for row in outputs] != expected_output_ids or any(not row["bytes_hex"] for row in outputs):
        raise NativeMSLEvidenceErrorV1("Mac PASS requires exact reviewed output paths and nonempty bytes")
    predicates = trust_phase["predicates"]
    expected_predicate_keys = ("route", "binding", "fresh_resource_ids", "readonly_resource_ids", "canary_resource_ids", "output_resource_ids", "interpreter_expected_sha256", "require_unchanged_readonly", "require_unchanged_canaries", "require_interpreter_parity", "require_cleanup")
    _exact_trust_object(predicates, expected_predicate_keys, "phase predicates")
    expected_boolean_predicates = {
        "require_unchanged_readonly": phase_index >= 3,
        "require_unchanged_canaries": phase_index >= 3,
        "require_interpreter_parity": phase_index == 4,
        "require_cleanup": True,
    }
    if any(predicates[key] is not value for key, value in expected_boolean_predicates.items()):
        raise NativeMSLEvidenceErrorV1("reviewed Mac phase predicate identity mismatch")
    if (predicates["binding"] != evidence["binding"] or predicates["output_resource_ids"] != expected_output_ids or
            evidence["fresh"] != {"resource_ids": predicates["fresh_resource_ids"], "reused": False} or
            [row["resource_id"] for row in evidence["readonly"]] != predicates["readonly_resource_ids"] or
            [row["resource_id"] for row in evidence["canary"]] != predicates["canary_resource_ids"] or
            [row["resource_id"] for row in outputs] != predicates["output_resource_ids"]):
        raise NativeMSLEvidenceErrorV1("Mac PASS resource predicates differ from reviewed trust")
    if predicates["require_unchanged_readonly"] is not False and any(row["unchanged"] is not True for row in evidence["readonly"]):
        raise NativeMSLEvidenceErrorV1("reviewed readonly predicate rejected")
    if predicates["require_unchanged_canaries"] is not False and any(row["unchanged"] is not True for row in evidence["canary"]):
        raise NativeMSLEvidenceErrorV1("reviewed canary predicate rejected")
    if predicates["require_interpreter_parity"] is not False and evidence["interpreter"]["equal"] is not True:
        raise NativeMSLEvidenceErrorV1("reviewed parity predicate rejected")
    output_payload = b"".join(bytes.fromhex(row["bytes_hex"]) for row in outputs)
    if (evidence["interpreter"]["expected_sha256"] != predicates["interpreter_expected_sha256"] or
            evidence["interpreter"]["native_sha256"] != _sha(output_payload)):
        raise NativeMSLEvidenceErrorV1("interpreter/native hashes must bind reviewed expectation and exact output bytes")
    if predicates["require_cleanup"] is not True or evidence["cleanup"] != {"completed": True, "leaked_resource_ids": []}:
        raise NativeMSLEvidenceErrorV1("reviewed cleanup predicate rejected")


def validate_mac_packet_v1(packet, *, _phase_trust=None, _previous_packet_bytes=None, _previous_packet=None):
    if type(packet) is not MappingProxyType: raise TypeError("Mac packet must be exact immutable mapping proxy")
    if set(packet) != {"schema", "phase", "status", "claim_satisfied", "route", "evidence"}: raise NativeMSLEvidenceErrorV1("Mac packet schema mismatch")
    if packet["schema"] != "relativity.native-msl-mac-packet/v1" or packet["phase"] not in MAC_PHASES_V1: raise NativeMSLEvidenceErrorV1("Mac packet identity mismatch")
    evidence = packet["evidence"]
    if type(evidence) is not dict or tuple(evidence) != _MAC_EVIDENCE_KEYS: raise NativeMSLEvidenceErrorV1("Mac evidence inventory/order mismatch")
    if packet["status"] == "NOT_RUN":
        if packet["claim_satisfied"] is not False or packet["route"] is not None or any(value is not None for value in evidence.values()): raise NativeMSLEvidenceErrorV1("NOT_RUN packet must remain empty and false")
        return False
    if packet["status"] == "PASS" and _phase_trust is None:
        raise NativeMSLEvidenceErrorV1("PASS requires an exact ordered Mac PASS chain; no reviewed NativeMSL Mac runner is available to standalone validation")
    if packet["status"] not in {"PASS", "FAIL"} or type(packet["claim_satisfied"]) is not bool: raise NativeMSLEvidenceErrorV1("Mac status mismatch")
    if type(packet["route"]) is not str or packet["route"] not in {"DIRECT", "TRANSLATED"}: raise NativeMSLEvidenceErrorV1("route-specific binding plan required")
    if any(value is None for value in evidence.values()): raise NativeMSLEvidenceErrorV1("complete Mac evidence required")

    def exact(value, keys, label):
        if type(value) is not dict or tuple(value) != keys:
            raise NativeMSLEvidenceErrorV1(f"exact {label} evidence required")
        return value

    def text(value, label):
        if type(value) is not str or not value or not value.isascii():
            raise NativeMSLEvidenceErrorV1(f"exact nonempty ASCII {label} required")

    def digest(value, label):
        if type(value) is not str or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise NativeMSLEvidenceErrorV1(f"exact lowercase SHA-256 {label} required")

    environment = exact(evidence["environment"], ("os_version", "hardware_model", "architecture", "sdk_version", "runner_id"), "environment")
    for key, value in environment.items(): text(value, key)
    tools = evidence["tool"]
    if type(tools) is not list or not tools: raise NativeMSLEvidenceErrorV1("nonempty exact tool identity list required")
    for item in tools:
        item = exact(item, ("name", "path", "version", "executable_sha256"), "tool identity")
        for key in ("name", "path", "version"): text(item[key], key)
        digest(item["executable_sha256"], "tool executable")
    inputs = evidence["input"]
    if type(inputs) is not list or not inputs: raise NativeMSLEvidenceErrorV1("nonempty exact input identity list required")
    for item in inputs:
        item = exact(item, ("path", "sha256", "size"), "input identity")
        text(item["path"], "input path"); digest(item["sha256"], "input")
        if type(item["size"]) is not int or item["size"] < 0: raise NativeMSLEvidenceErrorV1("exact input size required")
    command = exact(evidence["command"], ("argv", "cwd"), "command")
    if type(command["argv"]) is not list or not command["argv"]: raise NativeMSLEvidenceErrorV1("nonempty exact argv required")
    for value in command["argv"]: text(value, "argv")
    text(command["cwd"], "working directory")
    for stream_name in ("stdout", "stderr"):
        stream = exact(evidence[stream_name], ("bytes_hex", "sha256", "size"), stream_name)
        if type(stream["bytes_hex"]) is not str:
            raise NativeMSLEvidenceErrorV1(f"exact {stream_name} bytes required")
        try: payload = bytes.fromhex(stream["bytes_hex"])
        except ValueError as exc: raise NativeMSLEvidenceErrorV1(f"invalid {stream_name} bytes") from exc
        digest(stream["sha256"], stream_name)
        if type(stream["size"]) is not int or stream["size"] != len(payload) or stream["sha256"] != _sha(payload):
            raise NativeMSLEvidenceErrorV1(f"{stream_name} byte identity mismatch")
    status = exact(evidence["status"], ("exit_code", "signal", "phase_status"), "process status")
    if type(status["exit_code"]) is not int or (status["signal"] is not None and type(status["signal"]) is not str) or status["phase_status"] not in {"PASS", "FAIL"}:
        raise NativeMSLEvidenceErrorV1("exact process status required")
    if packet["status"] == "PASS" and status != {"exit_code": 0, "signal": None, "phase_status": "PASS"}:
        raise NativeMSLEvidenceErrorV1("PASS requires exact successful process status")
    predecessor = exact(evidence["predecessor"], ("phase", "packet_sha256", "output_path", "output_sha256"), "phase predecessor")
    if packet["phase"] == "PASS_METAL_COMPILE":
        if any(value is not None for value in predecessor.values()):
            raise NativeMSLEvidenceErrorV1("Metal compile must be the exact predecessor root")
    else:
        if predecessor["phase"] != _MAC_PHASE_CONTRACTS_V1[packet["phase"]]["predecessor"]:
            raise NativeMSLEvidenceErrorV1("phase predecessor identity mismatch")
        text(predecessor["output_path"], "predecessor output path")
        digest(predecessor["packet_sha256"], "predecessor packet")
        digest(predecessor["output_sha256"], "predecessor output")
    binding = exact(evidence["binding"], ("route", "uniform", "readonly", "readwrite"), "binding plan")
    if binding["route"] != packet["route"] or any(type(binding[key]) is not list for key in ("uniform", "readonly", "readwrite")):
        raise NativeMSLEvidenceErrorV1("route-specific binding plan required")
    expected_binding = {
        "uniform": [{"resource_id": "ubo", "category": "uniform", "metal_index": 0, "sdl_slot": 0, "stride": 32}],
        "readonly": [{"resource_id": "r0", "category": "readonly", "metal_index": 1, "sdl_slot": 0, "stride": 16}],
        "readwrite": [
            {"resource_id": "r1", "category": "readwrite", "metal_index": 2, "sdl_slot": 0, "stride": 4},
            {"resource_id": "r3", "category": "readwrite", "metal_index": 3, "sdl_slot": 1, "stride": 4},
        ],
    }
    for category in ("uniform", "readonly", "readwrite"):
        rows = binding[category]
        for row in rows:
            exact(row, ("resource_id", "category", "metal_index", "sdl_slot", "stride"), "binding row")
        if rows != expected_binding[category]:
            raise NativeMSLEvidenceErrorV1("binding plan must exactly match reviewed Morton ABI")
    fresh = exact(evidence["fresh"], ("resource_ids", "reused"), "fresh resource")
    if type(fresh["resource_ids"]) is not list or not fresh["resource_ids"] or len(fresh["resource_ids"]) != len(set(fresh["resource_ids"])) or fresh["reused"] is not False:
        raise NativeMSLEvidenceErrorV1("fresh unique resource identities required")
    for key in ("readonly", "canary"):
        rows = evidence[key]
        if type(rows) is not list or not rows: raise NativeMSLEvidenceErrorV1(f"{key} byte evidence required")
        for row in rows:
            row = exact(row, ("resource_id", "before_hex", "after_hex", "unchanged"), f"{key} bytes")
            text(row["resource_id"], "resource identity")
            if type(row["before_hex"]) is not str or type(row["after_hex"]) is not str or row["unchanged"] is not (row["before_hex"] == row["after_hex"]):
                raise NativeMSLEvidenceErrorV1(f"exact {key} before/after bytes required")
            try: bytes.fromhex(row["before_hex"]); bytes.fromhex(row["after_hex"])
            except ValueError as exc: raise NativeMSLEvidenceErrorV1(f"invalid {key} bytes") from exc
    outputs = evidence["output"]
    if type(outputs) is not list or not outputs: raise NativeMSLEvidenceErrorV1("output byte evidence required")
    for row in outputs:
        row = exact(row, ("resource_id", "bytes_hex", "sha256"), "output bytes")
        text(row["resource_id"], "output resource")
        try: payload = bytes.fromhex(row["bytes_hex"])
        except (TypeError, ValueError) as exc: raise NativeMSLEvidenceErrorV1("invalid output bytes") from exc
        digest(row["sha256"], "output")
        if row["sha256"] != _sha(payload): raise NativeMSLEvidenceErrorV1("output byte identity mismatch")
    comparison = exact(evidence["interpreter"], ("expected_sha256", "native_sha256", "equal"), "interpreter comparison")
    digest(comparison["expected_sha256"], "interpreter expected"); digest(comparison["native_sha256"], "native output")
    if type(comparison["equal"]) is not bool or comparison["equal"] is not (comparison["expected_sha256"] == comparison["native_sha256"]):
        raise NativeMSLEvidenceErrorV1("exact interpreter comparison required")
    cleanup = exact(evidence["cleanup"], ("completed", "leaked_resource_ids"), "cleanup")
    if type(cleanup["completed"]) is not bool or type(cleanup["leaked_resource_ids"]) is not list:
        raise NativeMSLEvidenceErrorV1("exact cleanup result required")
    if packet["status"] == "PASS" and (status["exit_code"] != 0 or status["phase_status"] != "PASS" or cleanup["completed"] is not True or cleanup["leaked_resource_ids"]):
        raise NativeMSLEvidenceErrorV1("PASS requires successful status and complete cleanup")
    if packet["status"] == "PASS" and packet["phase"] in {"PASS_SDL_PIPELINE_COMPATIBILITY", "PASS_RUNTIME", "PASS_ORACLE_PARITY"}:
        storage_ids = {"r0", "r1", "r3"}
        readonly_ids = [row["resource_id"] for row in evidence["readonly"]]
        canary_ids = [row["resource_id"] for row in evidence["canary"]]
        output_ids = [row["resource_id"] for row in outputs]
        if (set(fresh["resource_ids"]) != storage_ids or len(readonly_ids) != len(set(readonly_ids)) or
                len(canary_ids) != len(set(canary_ids)) or len(output_ids) != len(set(output_ids)) or
                set(readonly_ids) != {"r0"} or set(canary_ids) != {"r1", "r3"} or
                set(output_ids) != {"r1", "r3"} or
                any(item not in storage_ids for item in cleanup["leaked_resource_ids"])):
            raise NativeMSLEvidenceErrorV1("Mac resource identities must cross-correlate with reviewed ABI")
        if packet["phase"] in {"PASS_RUNTIME", "PASS_ORACLE_PARITY"}:
            if (any(row["unchanged"] is not True for row in evidence["readonly"]) or
                    any(row["unchanged"] is not True for row in evidence["canary"])):
                raise NativeMSLEvidenceErrorV1("runtime PASS requires unchanged readonly bytes and canaries")
        if packet["phase"] == "PASS_ORACLE_PARITY" and comparison["equal"] is not True:
            raise NativeMSLEvidenceErrorV1("oracle parity PASS requires equal interpreter and native hashes")
    if packet["status"] == "PASS":
        _validate_mac_phase_identity_v1(packet, evidence, _phase_trust, _previous_packet_bytes, _previous_packet)
    if packet["status"] == "PASS" and packet["claim_satisfied"] is not True: raise NativeMSLEvidenceErrorV1("PASS must explicitly satisfy claim")
    if packet["status"] == "FAIL" and packet["claim_satisfied"] is not False: raise NativeMSLEvidenceErrorV1("FAIL cannot satisfy claim")
    return packet["claim_satisfied"]


def validate_mac_packet_chain_v1(chain, trust_bundle):
    """Validate one complete canonical PASS chain against separate immutable trust."""
    if type(chain) is not tuple or any(type(item) is not bytes for item in chain):
        raise TypeError("ordered Mac PASS chain must be an exact tuple of immutable canonical bytes")
    if len(chain) != len(MAC_PHASES_V1):
        raise NativeMSLEvidenceErrorV1("complete exact ordered Mac PASS chain required")
    trust = _parse_mac_trust_bundle_v1(trust_bundle)
    if trust["runner"]["available"] is not True:
        raise NativeMSLEvidenceErrorV1("reviewed NativeMSL Mac runner is unavailable")
    packets = tuple(_strict_json(item) for item in chain)
    if tuple(packet.get("phase") for packet in packets) != MAC_PHASES_V1 or len({packet.get("phase") for packet in packets}) != len(MAC_PHASES_V1):
        raise NativeMSLEvidenceErrorV1("cross-phase/reordered/duplicate Mac PASS chain rejected")
    for index, packet in enumerate(packets):
        previous_packet_bytes = None if index == 0 else chain[index - 1]
        previous_packet = None if index == 0 else packets[index - 1]
        if validate_mac_packet_v1(MappingProxyType(packet), _phase_trust=trust["phases"][index],
                                  _previous_packet_bytes=previous_packet_bytes,
                                  _previous_packet=previous_packet) is not True:
            raise NativeMSLEvidenceErrorV1("every packet in Mac PASS chain must satisfy its claim")
    return True


__all__ = ("MAC_PHASES_V1", "REQUIRED_RELATIVE_PATHS_V1", "MacPhaseTrustBundleV1", "NativeMSLEvidenceErrorV1",
           "canonical_json_bytes_v1", "build_native_msl_observations_v1", "build_native_msl_manifest_v1",
           "read_native_msl_bundle_v1", "validate_native_msl_bundle_v1", "validate_mac_packet_v1",
           "validate_mac_packet_chain_v1")
