from __future__ import annotations

import copy
import hashlib
import itertools
import json
from pathlib import Path
from types import MappingProxyType

import pytest

from relativity_kernel_dsl.native_msl_evidence_v1 import (
    MAC_PHASES_V1,
    MacPhaseTrustBundleV1,
    NativeMSLEvidenceErrorV1,
    canonical_json_bytes_v1,
    validate_mac_packet_chain_v1,
    validate_mac_packet_v1,
)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


_EMPTY = _sha(b"")
_REVIEWED = {
    "direct": {"path": "canonical/morton/direct-v1.msl", "sha256": "1" * 64, "size": 101},
    "translated": {"path": "canonical/morton/translated-semantic-manifest-v1.json", "sha256": "2" * 64, "size": 202},
    "oracle": {"path": "canonical/morton/interpreter-vectors-v1.bin", "sha256": "3" * 64, "size": 303},
}
_OUTPUT_PATHS = {
    "PASS_METAL_COMPILE": ["mac/outputs/morton.air"],
    "PASS_METALLIB_LINK": ["mac/outputs/morton.metallib"],
    "PASS_SDL_PIPELINE_COMPATIBILITY": ["r1", "r3"],
    "PASS_RUNTIME": ["r1", "r3"],
    "PASS_ORACLE_PARITY": ["r1", "r3"],
}
_PREDECESSOR_PATHS = {
    "PASS_METAL_COMPILE": None,
    "PASS_METALLIB_LINK": "mac/outputs/morton.air",
    "PASS_SDL_PIPELINE_COMPATIBILITY": "mac/outputs/morton.metallib",
    "PASS_RUNTIME": "mac/evidence/PASS_SDL_PIPELINE_COMPATIBILITY.json",
    "PASS_ORACLE_PARITY": "mac/evidence/PASS_RUNTIME.json",
}
_COMMANDS = {
    "PASS_METAL_COMPILE": ["xcrun", "-sdk", "macosx", "metal", "-std=metal2.4", "-Wall", "-Werror", "-c", _REVIEWED["direct"]["path"], "-o", "mac/outputs/morton.air"],
    "PASS_METALLIB_LINK": ["xcrun", "-sdk", "macosx", "metallib", "mac/outputs/morton.air", "-o", "mac/outputs/morton.metallib"],
    "PASS_SDL_PIPELINE_COMPATIBILITY": ["reviewed-harness", "sdl-pipeline", "--manifest", "manifest-v1.json", "--direct", _REVIEWED["direct"]["path"], "--translated", _REVIEWED["translated"]["path"], "--packet", "mac/evidence/PASS_SDL_PIPELINE_COMPATIBILITY.json"],
    "PASS_RUNTIME": ["reviewed-harness", "runtime", "--manifest", "manifest-v1.json", "--direct", _REVIEWED["direct"]["path"], "--translated", _REVIEWED["translated"]["path"], "--packet", "mac/evidence/PASS_RUNTIME.json"],
    "PASS_ORACLE_PARITY": ["reviewed-harness", "oracle-parity", "--manifest", "manifest-v1.json", "--direct", _REVIEWED["direct"]["path"], "--translated", _REVIEWED["translated"]["path"], "--oracle", _REVIEWED["oracle"]["path"], "--packet", "mac/evidence/PASS_ORACLE_PARITY.json"],
}
_BINDING = {
    "route": "DIRECT",
    "uniform": [{"resource_id": "ubo", "category": "uniform", "metal_index": 0, "sdl_slot": 0, "stride": 32}],
    "readonly": [{"resource_id": "r0", "category": "readonly", "metal_index": 1, "sdl_slot": 0, "stride": 16}],
    "readwrite": [
        {"resource_id": "r1", "category": "readwrite", "metal_index": 2, "sdl_slot": 0, "stride": 4},
        {"resource_id": "r3", "category": "readwrite", "metal_index": 3, "sdl_slot": 1, "stride": 4},
    ],
}


def _trust_document(*, available: bool = True):
    phases = []
    for index, phase in enumerate(MAC_PHASES_V1):
        harness_tool = index >= 2
        reviewed_inputs = [_REVIEWED["direct"]]
        if harness_tool:
            reviewed_inputs.append(_REVIEWED["translated"])
        if phase == "PASS_ORACLE_PARITY":
            reviewed_inputs.append(_REVIEWED["oracle"])
        phases.append({
            "phase": phase,
            "environment": {"os_version": "macOS 15.6", "hardware_model": "Mac15,7", "architecture": "arm64", "sdk_version": "15.6", "runner_id": "reviewed-harness"},
            "tools": [{
                "name": "reviewed-harness" if harness_tool else "xcrun",
                "path": "/opt/reviewed/harness" if harness_tool else "/usr/bin/xcrun",
                "version": "harness-1.2.3" if harness_tool else "xcrun version 70",
                "executable_sha256": ("b" if harness_tool else "a") * 64,
            }],
            "command": {"argv": _COMMANDS[phase], "cwd": "/reviewed/native-msl-v1"},
            "reviewed_inputs": copy.deepcopy(reviewed_inputs),
            "output_paths": _OUTPUT_PATHS[phase],
            "harness": {"id": "reviewed-harness", "version": "harness-1.2.3"},
            "predecessor": {
                "phase": None if index == 0 else MAC_PHASES_V1[index - 1],
                "order": index,
                "output_path": _PREDECESSOR_PATHS[phase],
                "output_source": None if index == 0 else ("packet" if index >= 3 else "output"),
            },
            "predicates": {
                "route": "DIRECT",
                "binding": copy.deepcopy(_BINDING),
                "fresh_resource_ids": ["r0", "r1", "r3"],
                "readonly_resource_ids": ["r0"],
                "canary_resource_ids": ["r1", "r3"],
                "output_resource_ids": _OUTPUT_PATHS[phase],
                "interpreter_expected_sha256": _sha(b"".join((phase + ":" + path).encode("ascii") for path in _OUTPUT_PATHS[phase])),
                "require_unchanged_readonly": index >= 3,
                "require_unchanged_canaries": index >= 3,
                "require_interpreter_parity": index == 4,
                "require_cleanup": True,
            },
        })
    return {
        "schema": "relativity.native-msl-mac-phase-trust-bundle/v1",
        "runner": {"available": available, "harness_id": "reviewed-harness", "harness_version": "harness-1.2.3"},
        "phases": phases,
        "unkeyed_sha256_authentication": False,
    }


def _trust(*, available: bool = True) -> MacPhaseTrustBundleV1:
    return MacPhaseTrustBundleV1(canonical_json_bytes_v1(_trust_document(available=available)))


def _stream(data=b""):
    return {"bytes_hex": data.hex(), "sha256": _sha(data), "size": len(data)}


def _output(resource_id: str, data: bytes):
    return {"resource_id": resource_id, "bytes_hex": data.hex(), "sha256": _sha(data)}


def _packet(phase: str, previous_bytes: bytes | None, previous_output: tuple[str, bytes] | None):
    index = MAC_PHASES_V1.index(phase)
    trust_phase = _trust_document()["phases"][index]
    payloads = {path: (phase + ":" + path).encode("ascii") for path in _OUTPUT_PATHS[phase]}
    inputs = copy.deepcopy(trust_phase["reviewed_inputs"])
    if previous_bytes is not None and previous_output is not None:
        predecessor_path = _PREDECESSOR_PATHS[phase]
        predecessor_payload = previous_bytes if trust_phase["predecessor"]["output_source"] == "packet" else previous_output[1]
        inputs.append({"path": predecessor_path, "sha256": _sha(predecessor_payload), "size": len(predecessor_payload)})
    native = b"".join(payloads[path] for path in _OUTPUT_PATHS[phase])
    native_sha = _sha(native)
    return {
        "schema": "relativity.native-msl-mac-packet/v1",
        "phase": phase,
        "status": "PASS",
        "claim_satisfied": True,
        "route": "DIRECT",
        "evidence": {
            "environment": copy.deepcopy(trust_phase["environment"]),
            "tool": copy.deepcopy(trust_phase["tools"]),
            "input": inputs,
            "command": copy.deepcopy(trust_phase["command"]),
            "stdout": _stream(),
            "stderr": _stream(),
            "status": {"exit_code": 0, "signal": None, "phase_status": "PASS"},
            "predecessor": ({"phase": None, "packet_sha256": None, "output_path": None, "output_sha256": None} if previous_bytes is None else {
                "phase": MAC_PHASES_V1[index - 1],
                "packet_sha256": _sha(previous_bytes),
                "output_path": _PREDECESSOR_PATHS[phase],
                "output_sha256": _sha(previous_bytes if trust_phase["predecessor"]["output_source"] == "packet" else previous_output[1]),
            }),
            "binding": copy.deepcopy(_BINDING),
            "fresh": {"resource_ids": ["r0", "r1", "r3"], "reused": False},
            "readonly": [{"resource_id": "r0", "before_hex": "0102", "after_hex": "0102", "unchanged": True}],
            "canary": [
                {"resource_id": "r1", "before_hex": "aa", "after_hex": "aa", "unchanged": True},
                {"resource_id": "r3", "before_hex": "bb", "after_hex": "bb", "unchanged": True},
            ],
            "output": [_output(path, payloads[path]) for path in _OUTPUT_PATHS[phase]],
            "interpreter": {"expected_sha256": native_sha, "native_sha256": native_sha, "equal": True},
            "cleanup": {"completed": True, "leaked_resource_ids": []},
        },
    }


def _chain():
    result = []
    previous_bytes = None
    previous_output = None
    for phase in MAC_PHASES_V1:
        packet = _packet(phase, previous_bytes, previous_output)
        packet_bytes = canonical_json_bytes_v1(packet)
        result.append(packet_bytes)
        last = packet["evidence"]["output"][-1]
        previous_output = (last["resource_id"], bytes.fromhex(last["bytes_hex"]))
        previous_bytes = packet_bytes
    return tuple(result)


def _decode(data: bytes):
    return json.loads(data.decode("ascii"))


def _leaf_paths(value, prefix=()):
    if type(value) is dict:
        for key, item in value.items():
            yield from _leaf_paths(item, prefix + (key,))
    elif type(value) is list:
        for index, item in enumerate(value):
            yield from _leaf_paths(item, prefix + (index,))
    else:
        yield prefix


def _mutate_leaf(value, path):
    target = value
    for component in path[:-1]:
        target = target[component]
    key = path[-1]
    old = target[key]
    if old is None:
        target[key] = "mutated"
    elif type(old) is bool:
        target[key] = not old
    elif type(old) is int:
        target[key] = old + 1
    elif type(old) is str:
        target[key] = old + "x"
    else:
        raise AssertionError(type(old))


def test_j4_exact_ordered_chain_and_separately_supplied_available_trust_are_required():
    chain = _chain()
    assert validate_mac_packet_chain_v1(chain, _trust()) is True
    for packet_bytes in chain[1:]:
        with pytest.raises(NativeMSLEvidenceErrorV1, match="ordered Mac PASS chain"):
            validate_mac_packet_v1(MappingProxyType(_decode(packet_bytes)))
    with pytest.raises(NativeMSLEvidenceErrorV1, match="reviewed Mac phase trust bundle"):
        validate_mac_packet_chain_v1(chain, None)
    with pytest.raises(NativeMSLEvidenceErrorV1, match="reviewed NativeMSL Mac runner is unavailable"):
        validate_mac_packet_chain_v1(chain, _trust(available=False))


def test_j4_checked_in_mac_schema_describes_the_separate_exact_trust_contract():
    root = Path(__file__).resolve().parents[1]
    schema = _decode((root / "tests/golden/native-msl-v1/mac/mac-packet-schema-v1.json").read_bytes())
    trust_schema = schema["trust_bundle_schema"]
    assert trust_schema["schema"] == "relativity.native-msl-mac-phase-trust-bundle/v1"
    assert trust_schema["source"] == "reviewer/runtime supplied; never packet-derived"
    assert trust_schema["required_phase_fields"] == [
        "phase", "environment", "tools", "command", "reviewed_inputs", "output_paths",
        "harness", "predecessor", "predicates",
    ]
    assert trust_schema["exact_bindings"] == [
        "environment", "tool-name-path-version-executable-sha256", "command-cwd-and-every-argv-token",
        "reviewed-input-path-sha256-size", "output-path-and-byte-sha256", "harness-id-version-and-runner-availability",
        "phase-and-predecessor-phase-order-packet-bytes-output-path-sha256", "reviewed-abi-resource-and-interpreter-predicates",
    ]


def test_j4_trust_harness_identity_and_interpreter_hash_are_semantically_bound():
    chain = _chain()
    for path, replacement in (
        (("phases", 0, "environment", "runner_id"), "other-runner"),
        (("phases", 2, "tools", 0, "name"), "other-harness"),
        (("phases", 2, "tools", 0, "version"), "other-version"),
        (("phases", 4, "predicates", "interpreter_expected_sha256"), "f" * 64),
    ):
        document = _trust_document()
        target = document
        for component in path[:-1]:
            target = target[component]
        target[path[-1]] = replacement
        with pytest.raises(NativeMSLEvidenceErrorV1):
            validate_mac_packet_chain_v1(chain, MacPhaseTrustBundleV1(canonical_json_bytes_v1(document)))


def test_j4_programmatic_matrix_rejects_every_exact_trust_leaf():
    chain = _chain()
    document = _trust_document()
    paths = tuple(_leaf_paths(document))
    assert len(paths) > 150
    for path in paths:
        candidate = copy.deepcopy(document)
        _mutate_leaf(candidate, path)
        with pytest.raises(NativeMSLEvidenceErrorV1):
            validate_mac_packet_chain_v1(chain, MacPhaseTrustBundleV1(canonical_json_bytes_v1(candidate)))


def test_j4_programmatic_matrix_rejects_every_exact_packet_leaf_and_every_argv_token():
    trust = _trust()
    chain = _chain()
    checked = 0
    argv_checked = 0
    for packet_index, packet_bytes in enumerate(chain):
        packet = _decode(packet_bytes)
        for path in _leaf_paths(packet):
            candidate_packet = copy.deepcopy(packet)
            _mutate_leaf(candidate_packet, path)
            candidate_chain = list(chain)
            candidate_chain[packet_index] = canonical_json_bytes_v1(candidate_packet)
            with pytest.raises(NativeMSLEvidenceErrorV1):
                validate_mac_packet_chain_v1(tuple(candidate_chain), trust)
            checked += 1
            if path[:3] == ("evidence", "command", "argv"):
                argv_checked += 1
    assert checked > 300
    assert argv_checked == sum(len(tokens) for tokens in _COMMANDS.values()) == 50


def test_j4_rejects_all_predecessor_byte_hash_attacks_and_chain_permutations():
    trust = _trust()
    chain = _chain()
    for index in range(1, len(chain)):
        corrupted = list(chain)
        predecessor = bytearray(corrupted[index - 1])
        predecessor[len(predecessor) // 2] ^= 1
        corrupted[index - 1] = bytes(predecessor)
        with pytest.raises(NativeMSLEvidenceErrorV1):
            validate_mac_packet_chain_v1(tuple(corrupted), trust)
        packet = _decode(chain[index])
        packet["evidence"]["predecessor"]["packet_sha256"] = "f" * 64
        corrupted = list(chain)
        corrupted[index] = canonical_json_bytes_v1(packet)
        with pytest.raises(NativeMSLEvidenceErrorV1):
            validate_mac_packet_chain_v1(tuple(corrupted), trust)
    for permutation in itertools.permutations(chain):
        if permutation != chain:
            with pytest.raises(NativeMSLEvidenceErrorV1):
                validate_mac_packet_chain_v1(permutation, trust)
    for index in range(len(chain)):
        with pytest.raises(NativeMSLEvidenceErrorV1):
            validate_mac_packet_chain_v1(chain[:index] + chain[index + 1 :], trust)
        with pytest.raises(NativeMSLEvidenceErrorV1):
            validate_mac_packet_chain_v1(chain[:index] + (chain[index],) + chain[index:], trust)
    with pytest.raises(NativeMSLEvidenceErrorV1):
        validate_mac_packet_chain_v1(chain + (chain[-1],), trust)
