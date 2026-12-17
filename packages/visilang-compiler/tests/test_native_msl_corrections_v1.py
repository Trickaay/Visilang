from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import struct
from types import MappingProxyType
from types import SimpleNamespace

import pytest

from relativity_kernel_dsl import _ir_model as M
from relativity_kernel_dsl import _ir_validation as IRV
from relativity_kernel_dsl import native_msl_v1 as NMSL
from relativity_kernel_dsl import native_msl_evidence_v1 as MAC_EVIDENCE
from relativity_kernel_dsl import typed_ir_interpreter_v1 as INTERP
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.native_msl_evidence_v1 import (
    MAC_PHASES_V1,
    NativeMSLEvidenceErrorV1,
    validate_mac_packet_v1,
)
from relativity_kernel_dsl.native_msl_v1 import compile_native_msl_v1
from relativity_kernel_dsl.typed_ir import lower_module
from relativity_kernel_dsl.typed_ir_interpreter_v1 import (
    TypedIRInterpreterErrorV1,
    execute_typed_ir_entry_v1,
)

ROOT = Path(__file__).resolve().parents[1]


def _lower(source: str, source_id: str = "native-msl/corrections-v1.rfrk") -> M.IRModule:
    return lower_module(parse(source), source_id=source_id)


def _execute_single_output(source: str, output_bytes: bytes):
    module = _lower(source)
    entry = module.entries[0]
    rid = entry.resource_order[0]
    result = execute_typed_ir_entry_v1(module, entry.id, (1,), ((rid, output_bytes),))
    return module, dict(result.resources)[rid.value]


def test_h3_canonical_vector_fixture_flattens_vec3_plus_scalar_and_rounds_lanes():
    path = ROOT / "tests/golden/native-msl-v1/fixtures/vector/source.rfrk"
    module = _lower(path.read_text(encoding="utf-8"), "native-msl/vector-fixture.rfrk")
    entry = module.entries[0]
    src, dst = {resource.display_name: resource.id for resource in module.resources}.values()
    src_bytes = struct.pack("<3f", 0.1, 0.2, 0.3) + b"\x00" * 4
    result = execute_typed_ir_entry_v1(
        module, entry.id, (1, (0.25, 0.5, 0.75)),
        ((src, src_bytes), (dst, b"\x00" * 16)),
    )
    assert dict(result.resources)[dst.value] == struct.pack("<4f", 0.35, 0.7, 1.05, 1.0)


@pytest.mark.parametrize(("vector_type", "expression", "expected"), (
    ("vec4", "vec4(vec2(0.1, 0.2), 0.3, 0.4)", (0.1, 0.2, 0.3, 0.4)),
    ("vec3", "vec3(vec2(0.1, 0.2), 0.3)", (0.1, 0.2, 0.3)),
    ("vec4", "vec4(vec2(0.1, 0.2), vec2(0.3, 0.4))", (0.1, 0.2, 0.3, 0.4)),
    ("vec4", "vec4(vec3(0.1, 0.2, 0.3), 0.4)", (0.1, 0.2, 0.3, 0.4)),
))
def test_h3_vector_constructor_flattens_scalar_and_vector_arguments(vector_type, expression, expected):
    _, output = _execute_single_output(
        f"field out: {vector_type}[]\nkernel k(n: i32):\n"
        f"    for i in range(n):\n        out[i] = {expression}\n",
        b"\x00" * (8 if vector_type == "vec2" else 16),
    )
    assert output[:4 * len(expected)] == struct.pack(f"<{len(expected)}f", *expected)


@pytest.mark.parametrize("expression", ("vec3(vec2(1.0, 2.0))", "vec2(vec3(1.0, 2.0, 3.0))"))
def test_h3_invalid_constructor_widths_fail_closed(expression):
    source = f"field out: vec3[]\nkernel k(n: i32):\n    for i in range(n):\n        out[i] = {expression}\n"
    module = _lower(source)
    entry = module.entries[0]
    rid = entry.resource_order[0]
    with pytest.raises(TypedIRInterpreterErrorV1):
        execute_typed_ir_entry_v1(module, entry.id, (1,), ((rid, b"\x00" * 16),))


def _run_h4(expression: str, output_type: str, *, a=(1.0, 4.0, 9.0), b=(2.0, 3.0, 4.0), s=2.0):
    source = (
        f"field out: {output_type}[]\n"
        "kernel k(n: i32, a: vec3, b: vec3, s: f32):\n"
        f"    for i in range(n):\n        out[i] = {expression}\n"
    )
    module = _lower(source)
    entry = module.entries[0]
    rid = entry.resource_order[0]
    stride = 4 if output_type == "f32" else 16
    result = execute_typed_ir_entry_v1(module, entry.id, (1, a, b, s), ((rid, b"\x00" * stride),))
    data = dict(result.resources)[rid.value]
    return struct.unpack("<f", data[:4])[0] if output_type == "f32" else struct.unpack("<3f", data[:12])


@pytest.mark.parametrize(("expression", "expected"), (
    ("min(a, b)", (1.0, 3.0, 4.0)),
    ("max(a, b)", (2.0, 4.0, 9.0)),
    ("clamp(a, vec3(2.0, 2.0, 2.0), vec3(5.0, 5.0, 5.0))", (2.0, 4.0, 5.0)),

    ("normalize(vec3(3.0, 0.0, 4.0))", (0.6, 0.0, 0.8)),
    ("cross(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0))", (0.0, 0.0, 1.0)),
))
def test_h4_vector_intrinsics_are_componentwise_and_numeric(expression, expected):
    assert _run_h4(expression, "vec3") == pytest.approx(expected, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize(("expression", "expected"), (
    ("dot(vec3(1.0, 2.0, 3.0), vec3(4.0, 5.0, 6.0))", 32.0),
    ("length(vec3(3.0, 0.0, 4.0))", 5.0),
    ("sqrt(9.0)", 3.0),
))
def test_h4_scalar_intrinsics_have_independent_numeric_vectors(expression, expected):
    assert _run_h4(expression, "f32") == pytest.approx(expected, rel=1e-6, abs=1e-6)


@pytest.mark.parametrize(("expression", "expected"), (
    ("-a", (-1.0, -4.0, -9.0)),
    ("a + s", (3.0, 6.0, 11.0)),
    ("s + a", (3.0, 6.0, 11.0)),
    ("a - s", (-1.0, 2.0, 7.0)),
    ("s - a", (1.0, -2.0, -7.0)),
    ("a * s", (2.0, 8.0, 18.0)),
    ("s * a", (2.0, 8.0, 18.0)),
    ("a / s", (0.5, 2.0, 4.5)),
    ("s / a", (2.0, 0.5, 0.2222222222222222)),
))
def test_h4_vector_unary_and_both_vector_scalar_orders(expression, expected):
    assert _run_h4(expression, "vec3") == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_h4_zero_normalize_policy_is_exact_zero_vector():
    assert _run_h4("normalize(vec3(0.0, 0.0, 0.0))", "vec3") == (0.0, 0.0, 0.0)
    module = _lower(
        "field out: vec3[]\nkernel k(n: i32):\n"
        "    for i in range(n):\n        out[i] = normalize(vec3(0.0, 0.0, 0.0))\n"
    )
    source = compile_native_msl_v1(module, module.entries[0].id).msl_source
    assert "length(" in source and "? float3(0.0) : normalize(" in source


def test_j1_eligible_i32_min_executes_with_exact_integer_result():
    _, output = _execute_single_output(
        "field out: i32[]\nkernel k(n: i32):\n"
        "    for i in range(n):\n        out[i] = min(-2147483648, 2147483647)\n",
        b"\x00" * 4,
    )
    assert struct.unpack("<i", output)[0] == -2147483648


def test_j1_eligible_vec4_sqrt_executes_componentwise():
    module = _lower(
        "field out: vec4[]\nkernel k(n: i32):\n"
        "    for i in range(n):\n        out[i] = sqrt(vec4(1.0, 4.0, 9.0, 16.0))\n",
    )
    entry = module.entries[0]
    loop = entry.body[0]
    store = loop.body[0]
    store = replace(store, value=replace(store.value, type=M.VEC4))
    loop = replace(loop, body=(store,))
    entry = replace(entry, body=(loop,))
    module = replace(module, entries=(entry,))
    result = execute_typed_ir_entry_v1(
        module, entry.id, (1,), ((entry.resource_order[0], b"\x00" * 16),),
    )
    output = dict(result.resources)[entry.resource_order[0].value]
    assert struct.unpack("<4f", output) == (1.0, 2.0, 3.0, 4.0)


def _j1_admitted_intrinsic_signatures():
    types = (M.BOOL, M.I32, M.U32, M.F32, M.VEC2, M.VEC3, M.VEC4)
    signatures = []
    for name in sorted(NMSL._INTRINSICS):
        for arity in (1, 2, 3):
            import itertools
            for argument_types in itertools.product(types, repeat=arity):
                arguments = tuple(SimpleNamespace(type=item) for item in argument_types)
                result_type = IRV._intrinsic_result(name, arguments)
                if result_type is not None:
                    signatures.append((name, argument_types, result_type))
    return tuple(signatures)


def _j1_value(ir_type):
    if ir_type is M.I32:
        return -2147483648
    if ir_type is M.U32:
        return 4294967295
    if ir_type is M.F32:
        return 4.0
    widths = {M.VEC2: 2, M.VEC3: 3, M.VEC4: 4}
    return tuple(float((lane + 1) ** 2) for lane in range(widths[ir_type]))


def test_j1_every_validator_and_native_admitted_intrinsic_signature_executes():
    signatures = _j1_admitted_intrinsic_signatures()
    assert len(signatures) == 41
    for name, argument_types, result_type in signatures:
        arguments = tuple(_j1_value(item) for item in argument_types)
        value = INTERP._Machine._intrinsic(name, arguments, result_type)
        normal = INTERP._normal(value, result_type)
        if result_type in (M.I32, M.U32):
            assert type(normal) is int
        elif result_type is M.F32:
            assert type(normal) is float
        else:
            assert type(normal) is tuple
            assert len(normal) == {M.VEC2: 2, M.VEC3: 3, M.VEC4: 4}[result_type]


def test_j1_intrinsics_preserve_integer_boundaries_float_rounding_widths_and_poison_differential():
    intrinsic = INTERP._Machine._intrinsic
    assert intrinsic("min", (-2147483648, 2147483647), M.I32) == -2147483648
    assert intrinsic("max", (0, 4294967295), M.U32) == 4294967295
    assert intrinsic("clamp", (4294967295, 1, 4294967294), M.U32) == 4294967294
    rounded = struct.unpack("<f", struct.pack("<f", 0.1))[0]
    assert intrinsic("min", (0.1, 0.2), M.F32) == rounded
    for width, ir_type in ((2, M.VEC2), (3, M.VEC3), (4, M.VEC4)):
        vector = tuple(float((lane + 1) ** 2) for lane in range(width))
        assert intrinsic("sqrt", (vector,), ir_type) == tuple(float(lane + 1) for lane in range(width))
        assert len(intrinsic("normalize", (vector,), ir_type)) == width
        assert intrinsic("normalize", ((0.0,) * width,), ir_type) == (0.0,) * width
    assert type(intrinsic("dot", ((1.0, 2.0), (3.0, 4.0)), M.F32)) is float
    assert type(intrinsic("length", ((3.0, 4.0),), M.F32)) is float
    assert intrinsic("cross", ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), M.VEC3) == (0.0, 0.0, 1.0)
    correct = struct.pack("<i", intrinsic("min", (-2147483648, 2147483647), M.I32))
    poison = struct.pack("<i", 2147483647)
    assert correct != poison


def test_j2_eligible_unary_plus_vec4_is_identity_not_negation():
    module = _lower(
        "field out: vec4[]\nkernel k(n: i32):\n"
        "    for i in range(n):\n        out[i] = -vec4(1.0, 2.0, 3.0, 4.0)\n"
    )
    entry = module.entries[0]
    loop = entry.body[0]
    store = loop.body[0]
    store = replace(store, value=replace(store.value, operator="+"))
    entry = replace(entry, body=(replace(loop, body=(store,)),))
    module = replace(module, entries=(entry,))
    result = execute_typed_ir_entry_v1(
        module, entry.id, (1,), ((entry.resource_order[0], b"\x00" * 16),),
    )
    output = dict(result.resources)[entry.resource_order[0].value]
    assert struct.unpack("<4f", output) == (1.0, 2.0, 3.0, 4.0)


def test_j2_every_validator_admitted_unary_signature_executes_with_exact_type():
    types = (M.BOOL, M.I32, M.U32, M.F32, M.VEC2, M.VEC3, M.VEC4)
    signatures = tuple(
        (operator, operand_type, result_type)
        for operator in ("+", "-", "~", "not", "unknown")
        for operand_type in types
        if (result_type := IRV._unary_result(operator, operand_type)) is not None
    )
    assert len(signatures) == 15
    values = {
        M.BOOL: True, M.I32: -2147483648, M.U32: 1, M.F32: 3.4028235e38,
        M.VEC2: (1.0, -2.0), M.VEC3: (1.0, -2.0, 3.0),
        M.VEC4: (1.0, -2.0, 3.0, -4.0),
    }
    for operator, operand_type, result_type in signatures:
        result = INTERP._Machine._unary(operator, values[operand_type], result_type)
        if result_type is M.BOOL:
            assert type(result) is bool
        elif result_type in (M.I32, M.U32):
            assert type(result) is int
        elif result_type is M.F32:
            assert type(result) is float
        else:
            assert len(result) == {M.VEC2: 2, M.VEC3: 3, M.VEC4: 4}[result_type]


def test_j2_unary_exact_boundaries_widths_bitwise_logical_and_unknown_rejection():
    unary = INTERP._Machine._unary
    assert unary("+", -2147483648, M.I32) == -2147483648
    assert unary("-", -2147483648, M.I32) == -2147483648
    assert unary("-", 1, M.U32) == 4294967295
    assert unary("~", 0, M.I32) == -1
    assert unary("~", 0, M.U32) == 4294967295
    assert unary("not", True, M.BOOL) is False
    for width, ir_type in ((2, M.VEC2), (3, M.VEC3), (4, M.VEC4)):
        vector = tuple(float(lane + 1) for lane in range(width))
        assert unary("+", vector, ir_type) == vector
        assert unary("-", vector, ir_type) == tuple(-lane for lane in vector)
    assert unary("-", 3.4028235e38, M.F32) == struct.unpack("<f", struct.pack("<f", -3.4028235e38))[0]
    with pytest.raises(TypedIRInterpreterErrorV1, match="unsupported unary operation"):
        unary("unknown", 1, M.I32)


def _execute_u32_source(source: str, parameters: tuple, initial: dict[str, tuple[int, ...]]):
    module = _lower(source)
    entry = module.entries[0]
    declarations = {resource.display_name: resource.id for resource in module.resources}
    supplied = tuple((declarations[name], struct.pack(f"<{len(values)}I", *values))
                     for name, values in initial.items())
    result = execute_typed_ir_entry_v1(module, entry.id, parameters, supplied)
    return {name: struct.unpack(f"<{len(initial[name])}I", dict(result.resources)[rid.value])
            for name, rid in declarations.items()}


def test_h5_helper_provenance_executes_read_write_and_readwrite_differential():
    source = (
        "field src: u32[]\nfield dst: u32[]\n"
        "func read_at(i: u32) -> u32:\n    return src[i]\n"
        "func update(i: u32, value: u32) -> u32:\n"
        "    dst[i] = dst[i] + value\n    return dst[i]\n"
        "kernel k(n: i32):\n    for i in range(n):\n        x = update(i, read_at(i))\n"
    )
    output = _execute_u32_source(source, (3,), {"src": (10, 20, 30), "dst": (1, 2, 3)})
    assert output == {"src": (10, 20, 30), "dst": (11, 22, 33)}


def test_h5_transitive_diamond_helper_provenance_remains_invocation_indexed():
    source = (
        "field src: u32[]\nfield out: u32[]\n"
        "func leaf(i: u32) -> u32:\n    return src[i]\n"
        "func left(i: u32) -> u32:\n    return leaf(i)\n"
        "func right(i: u32) -> u32:\n    return leaf(i)\n"
        "func top(i: u32) -> u32:\n    return left(i) + right(i)\n"
        "kernel k(n: i32):\n    for i in range(n):\n        out[i] = top(i)\n"
    )
    output = _execute_u32_source(source, (2,), {"src": (7, 11), "out": (0, 0)})
    assert output == {"src": (7, 11), "out": (14, 22)}


@pytest.mark.parametrize(("index_expression", "call"), (("i & 0u", "bad(i)"), ("i", "bad(foreign)")))
def test_h5_noninjective_or_foreign_helper_indices_fail_race_proof(index_expression, call):
    # P2b permits non-invocation reads of read-only resources, so to keep exercising the
    # provenance rejection the read here targets `out`, which is also written -- a
    # non-injective (i & 0u) or foreign-parameter index into a written resource is still
    # a read-after-write race and is still refused.
    source = (
        "field out: u32[]\n"
        f"func bad(i: u32) -> u32:\n    return out[{index_expression}]\n"
        "kernel k(n: i32, foreign: u32):\n"
        f"    for i in range(n):\n        out[i] = {call}\n"
    )
    module = _lower(source)
    entry = module.entries[0]
    by_name = {resource.display_name: resource.id for resource in module.resources}
    with pytest.raises(TypedIRInterpreterErrorV1, match="non-invocation read of a written resource"):
        execute_typed_ir_entry_v1(module, entry.id, (1, 0),
                                  ((by_name["out"], struct.pack("<I", 0)),))


def test_h5_conditional_noninjective_reassignment_cannot_retain_invocation_provenance():
    # As above (P2b): the read targets `out`, which is written, so the conditional
    # reassignment that may set j = 0u loses invocation provenance and the read of a
    # written resource at that non-invocation index is still refused.
    module = _lower(
        "field out: u32[]\n"
        "func read_at(i: u32) -> u32:\n    return out[i]\n"
        "kernel k(n: i32, choose_zero: bool):\n    for i in range(n):\n"
        "        j = i\n        if choose_zero:\n            j = 0u\n"
        "        out[i] = read_at(j)\n"
    )
    entry = module.entries[0]
    by_name = {resource.display_name: resource.id for resource in module.resources}
    with pytest.raises(TypedIRInterpreterErrorV1, match="non-invocation read of a written resource"):
        execute_typed_ir_entry_v1(module, entry.id, (1, False),
                                  ((by_name["out"], struct.pack("<I", 0)),))


def test_h5_invocation_and_serial_budgets_fail_before_materialization_or_looping():
    invocation_count = 65537
    module = _lower("field out: u32[]\nkernel k(n: i32):\n    for i in range(n):\n        out[i] = i\n")
    entry = module.entries[0]
    rid = entry.resource_order[0]
    with pytest.raises(TypedIRInterpreterErrorV1, match="invocation budget exhausted"):
        execute_typed_ir_entry_v1(module, entry.id, (invocation_count,),
                                  ((rid, b"\x00" * (4 * invocation_count)),))

    serial = _lower(
        "field out: i32[]\nkernel k(n: i32, repeats: i32):\n"
        "    for i in range(n):\n        for j in range(repeats):\n            out[i] = out[i] + 1\n"
    )
    serial_entry = serial.entries[0]
    serial_rid = serial_entry.resource_order[0]
    with pytest.raises(TypedIRInterpreterErrorV1, match="serial budget exhausted"):
        execute_typed_ir_entry_v1(serial, serial_entry.id, (1, 65537),
                                  ((serial_rid, struct.pack("<i", 0)),))


def test_h5_execution_step_budget_exhaustion_fails_instead_of_hanging():
    evaluations = "".join("        sqrt(4.0)\n" for _ in range(20))
    module = _lower(
        "field out: u32[]\nkernel k(n: i32):\n    for i in range(n):\n" +
        evaluations + "        out[i] = i\n"
    )
    entry = module.entries[0]
    rid = entry.resource_order[0]
    count = 30000
    with pytest.raises(TypedIRInterpreterErrorV1, match="execution step budget exhausted"):
        execute_typed_ir_entry_v1(module, entry.id, (count,), ((rid, b"\x00" * (4 * count)),))


def _h7_digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _h7_pass_packet(phase: str):
    empty = _h7_digest(b"")
    payload = b"native-output"
    output_digest = _h7_digest(payload)
    def row(rid, data):
        return {"resource_id": rid, "bytes_hex": data.hex(), "sha256": _h7_digest(data)}
    return {
        "schema": "relativity.native-msl-mac-packet/v1", "phase": phase,
        "status": "PASS", "claim_satisfied": True, "route": "DIRECT",
        "evidence": {
            "environment": {"os_version": "macOS", "hardware_model": "Mac", "architecture": "arm64", "sdk_version": "1", "runner_id": "fresh-run"},
            "tool": [{"name": "xcrun", "path": "/usr/bin/xcrun", "version": "1", "executable_sha256": empty}],
            "input": [{"path": "direct-v1.msl", "sha256": empty, "size": 0}],
            "command": {"argv": ["xcrun", "metal"], "cwd": "/tmp/fresh-run"},
            "stdout": {"bytes_hex": "", "sha256": empty, "size": 0},
            "stderr": {"bytes_hex": "", "sha256": empty, "size": 0},
            "status": {"exit_code": 0, "signal": None, "phase_status": "PASS"},
            "predecessor": ({"phase": None, "packet_sha256": None, "output_path": None, "output_sha256": None}
                            if phase == "PASS_METAL_COMPILE" else {
                                "phase": MAC_EVIDENCE._MAC_PHASE_CONTRACTS_V1[phase]["predecessor"],
                                "packet_sha256": empty, "output_path": "predecessor.bin", "output_sha256": empty,
                            }),
            "binding": {
                "route": "DIRECT",
                "uniform": [{"resource_id": "ubo", "category": "uniform", "metal_index": 0, "sdl_slot": 0, "stride": 32}],
                "readonly": [{"resource_id": "r0", "category": "readonly", "metal_index": 1, "sdl_slot": 0, "stride": 16}],
                "readwrite": [
                    {"resource_id": "r1", "category": "readwrite", "metal_index": 2, "sdl_slot": 0, "stride": 4},
                    {"resource_id": "r3", "category": "readwrite", "metal_index": 3, "sdl_slot": 1, "stride": 4},
                ],
            },
            "fresh": {"resource_ids": ["r0", "r1", "r3"], "reused": False},
            "readonly": [{"resource_id": "r0", "before_hex": "0102", "after_hex": "0102", "unchanged": True}],
            "canary": [
                {"resource_id": "r1", "before_hex": "aa", "after_hex": "aa", "unchanged": True},
                {"resource_id": "r3", "before_hex": "bb", "after_hex": "bb", "unchanged": True},
            ],
            "output": [row("r1", payload), row("r3", payload)],
            "interpreter": {"expected_sha256": output_digest, "native_sha256": output_digest, "equal": True},
            "cleanup": {"completed": True, "leaked_resource_ids": []},
        },
    }


@pytest.mark.parametrize("phase", MAC_PHASES_V1)
def test_h7_no_phase_can_pass_until_a_reviewed_mac_runner_exists(phase):
    with pytest.raises(NativeMSLEvidenceErrorV1):
        validate_mac_packet_v1(MappingProxyType(_h7_pass_packet(phase)))


@pytest.mark.parametrize("phase", MAC_PHASES_V1)
def test_j3_arbitrary_tool_input_and_argv_can_never_satisfy_a_named_phase(phase):
    packet = _h7_pass_packet(phase)
    packet["evidence"]["tool"][0].update(name="not-the-required-phase-tool", path="/tmp/fake")
    packet["evidence"]["input"][0].update(path="unreviewed.bin")
    packet["evidence"]["command"]["argv"] = ["not-the-required-phase-command"]
    with pytest.raises(NativeMSLEvidenceErrorV1):
        validate_mac_packet_v1(MappingProxyType(packet))


def _j3_contract_packet(phase):
    packet = _h7_pass_packet(phase)
    contract = MAC_EVIDENCE._MAC_PHASE_CONTRACTS_V1[phase]
    if phase == "PASS_METAL_COMPILE":
        packet["evidence"]["tool"][0].update(name=contract["tool"], path=contract["tool_path"])
        packet["evidence"]["input"] = [dict(contract["input"][0])]
        packet["evidence"]["command"]["argv"] = list(contract["argv"])
        packet["evidence"]["output"] = [{"resource_id": contract["output_id"], "bytes_hex": "01", "sha256": _h7_digest(b"\x01")}]
    elif phase == "PASS_METALLIB_LINK":
        air = b"air"
        packet["evidence"]["tool"][0].update(name=contract["tool"], path=contract["tool_path"])
        packet["evidence"]["input"] = [{"path": "mac/outputs/morton.air", "sha256": _h7_digest(air), "size": len(air)}]
        packet["evidence"]["predecessor"].update(output_path="mac/outputs/morton.air", output_sha256=_h7_digest(air))
        packet["evidence"]["interpreter"].update(expected_sha256=_h7_digest(air), equal=False)
        packet["evidence"]["command"]["argv"] = list(contract["argv"])
        packet["evidence"]["output"] = [{"resource_id": contract["output_id"], "bytes_hex": "02", "sha256": _h7_digest(b"\x02")}]
    else:
        predecessor_paths = {
            "PASS_SDL_PIPELINE_COMPATIBILITY": "mac/outputs/morton.metallib",
            "PASS_RUNTIME": "mac/evidence/PASS_SDL_PIPELINE_COMPATIBILITY.json",
            "PASS_ORACLE_PARITY": "mac/evidence/PASS_RUNTIME.json",
        }
        predecessor_bytes = b"predecessor"
        predecessor_path = predecessor_paths[phase]
        predecessor_sha = _h7_digest(predecessor_bytes)
        packet["evidence"]["tool"][0].update(name=contract["tool"], version=contract["version"])
        packet["evidence"]["input"] = [dict(item) for item in contract["inputs"]] + [
            {"path": predecessor_path, "sha256": predecessor_sha, "size": len(predecessor_bytes)}
        ]
        packet["evidence"]["predecessor"].update(output_path=predecessor_path, output_sha256=predecessor_sha)
        packet["evidence"]["command"]["argv"] = list(contract["argv"])
    return packet


@pytest.mark.parametrize("phase", MAC_PHASES_V1)
def test_j3_each_phase_contract_rejects_single_token_path_hash_tool_and_cross_phase_mutations(phase):
    import copy
    base = _j3_contract_packet(phase)
    with pytest.raises(NativeMSLEvidenceErrorV1, match="no reviewed NativeMSL Mac runner"):
        validate_mac_packet_v1(MappingProxyType(base))
    mutations = []
    for field in ("token", "path", "hash", "tool"):
        candidate = copy.deepcopy(base)
        if field == "token":
            candidate["evidence"]["command"]["argv"][0] += "-changed"
        elif field == "path":
            candidate["evidence"]["input"][0]["path"] += ".changed"
        elif field == "hash":
            candidate["evidence"]["input"][0]["sha256"] = "f" * 64
        else:
            candidate["evidence"]["tool"][0]["name"] += "-changed"
        mutations.append(candidate)
    other = MAC_PHASES_V1[(MAC_PHASES_V1.index(phase) + 1) % len(MAC_PHASES_V1)]
    cross_phase = _j3_contract_packet(other)
    cross_phase["phase"] = phase
    mutations.append(cross_phase)
    for candidate in mutations:
        with pytest.raises(NativeMSLEvidenceErrorV1):
            validate_mac_packet_v1(MappingProxyType(candidate))


@pytest.mark.parametrize(("phase", "mutate"), (
    ("PASS_METAL_COMPILE", lambda p: p["evidence"]["output"].clear()),
    ("PASS_METALLIB_LINK", lambda p: p["evidence"]["status"].update(exit_code=1)),
    ("PASS_SDL_PIPELINE_COMPATIBILITY", lambda p: p["evidence"]["binding"]["readonly"].clear()),
    ("PASS_SDL_PIPELINE_COMPATIBILITY", lambda p: p["evidence"]["binding"]["readwrite"][0].update(sdl_slot=1)),
    ("PASS_RUNTIME", lambda p: p["evidence"]["readonly"][0].update(after_hex="ff", unchanged=False)),
    ("PASS_RUNTIME", lambda p: p["evidence"]["canary"][0].update(after_hex="ff", unchanged=False)),
    ("PASS_RUNTIME", lambda p: p["evidence"]["fresh"].update(resource_ids=["r0", "r1", "foreign"])),
    ("PASS_ORACLE_PARITY", lambda p: p["evidence"]["interpreter"].update(native_sha256="f" * 64, equal=False)),
    ("PASS_ORACLE_PARITY", lambda p: p["evidence"]["output"][0].update(resource_id="foreign")),
))
def test_h7_false_phase_success_predicates_and_cross_resource_ids_are_rejected(phase, mutate):
    packet = _h7_pass_packet(phase)
    mutate(packet)
    with pytest.raises(NativeMSLEvidenceErrorV1):
        validate_mac_packet_v1(MappingProxyType(packet))
