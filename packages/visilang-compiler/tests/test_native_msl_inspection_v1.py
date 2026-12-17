from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl import _ir_model as M
from relativity_kernel_dsl.native_msl_v1 import (
    check_native_msl_eligibility_v1,
    compile_native_msl_v1,
)
from relativity_kernel_dsl.native_msl_inspection_v1 import (
    NativeMSLInspectionErrorV1,
    NativeMSLInspectionV1,
    inspect_native_msl_v1,
    lex_native_msl_v1,
)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module


ROOT = Path(__file__).resolve().parents[1]


def artifact_for(source: str):
    module = lower_module(parse(source), source_id="native-msl/inspection-v1.rfrk")
    artifact = compile_native_msl_v1(module, M.EntryId("e0"))
    eligibility = check_native_msl_eligibility_v1(module, M.EntryId("e0"))
    assert eligibility.status == "ELIGIBLE"
    return module, artifact, eligibility


def inspect_for(source: str) -> NativeMSLInspectionV1:
    _, artifact, eligibility = artifact_for(source)
    return inspect_native_msl_v1(artifact, eligibility)


def fail(artifact, eligibility) -> NativeMSLInspectionErrorV1:
    with pytest.raises(NativeMSLInspectionErrorV1) as caught:
        inspect_native_msl_v1(artifact, eligibility)
    assert tuple((d.code, d.message, d.node_id) for d in caught.value.diagnostics) == (
        ("NMSL200", "NativeMSL-v1 source inspection failed", None),
    )
    assert not hasattr(caught.value, "inspection")
    return caught.value


def mutate_source(artifact, old: str, new: str):
    assert old in artifact.msl_source
    source = artifact.msl_source.replace(old, new, 1)
    return replace(artifact, msl_source=source, msl_utf8=source.encode("utf-8"))


def test_slice7_scalar_lexer_parser_reconstructs_complete_source_contract():
    _, artifact, eligibility = artifact_for(
        "field src: f32[]\nfield dst: f32[]\n"
        "kernel copy(n: i32):\n    for i in range(n):\n        dst[i] = src[i]\n"
    )
    inspection = inspect_native_msl_v1(artifact, eligibility)
    assert type(inspection) is NativeMSLInspectionV1
    assert inspection.schema == "relativity.native-msl-inspection/v1"
    assert inspection.entrypoint_count == 1
    assert inspection.dispatch_guard_before_first_access is True
    assert inspection.uniform_total_size == 16
    assert tuple((x.parameter_id, x.msl_type, x.offset, x.size) for x in inspection.uniform_members) == (
        ("s0", "int", 0, 4),
    )
    assert tuple((x.name, x.offset, x.size) for x in inspection.uniform_pads) == (("_pad0", 4, 12),)
    assert tuple((x.resource_id, x.element_type, x.element_stride) for x in inspection.buffer_structs) == (
        ("r0", "float", 4), ("r1", "float", 4),
    )
    assert tuple((x.resource_id, x.category, x.metal_index, x.is_const) for x in inspection.logical_arguments) == (
        ("r0", "readonly", 1, True), ("r1", "readwrite", 2, False),
    )
    assert tuple((x.resource_id, x.mode) for x in inspection.access_sites) == (("r0", "read"), ("r1", "write"))
    assert inspection.helper_graph == () and inspection.unsupported_features == ()
    with pytest.raises(FrozenInstanceError):
        inspection.entrypoint_count = 2


def test_slice7_lexer_accounts_for_every_ascii_byte_and_comments_hide_fake_tokens():
    _, artifact, eligibility = artifact_for(
        "field src: i32[]\nfield dst: i32[]\n"
        "kernel k(n: i32):\n    for i in range(n):\n        dst[i] = src[i]\n"
    )
    injected = artifact.msl_source.replace(
        "using namespace metal;",
        "/* kernel void main0(texture2d<float> x [[buffer(99)]]) {} \"atomic_uint\" */\nusing namespace metal; // sampler fake",
    )
    attacked = replace(artifact, msl_source=injected, msl_utf8=injected.encode("utf-8"))
    tokens = lex_native_msl_v1(injected)
    assert tokens[0].start == 0 and tokens[-1].end == len(injected)
    assert all(left.end == right.start for left, right in zip(tokens, tokens[1:]))
    assert "".join(token.text for token in tokens) == injected
    inspection = inspect_native_msl_v1(attacked, eligibility)
    assert inspection.entrypoint_count == 1 and inspection.unsupported_features == ()


def test_slice7_vector_ubo_padding_buffer_strides_and_category_order_are_independent():
    inspection = inspect_for(
        "field a: vec3[]\nfield out: vec4[]\n"
        "kernel k(n: i32, origin: vec3, scale: f32, color: vec4):\n"
        "    for i in range(n):\n"
        "        out[i] = vec4(a[i] - origin, scale) + color\n"
    )
    assert tuple((x.parameter_id, x.msl_type, x.offset, x.size, x.alignment) for x in inspection.uniform_members) == (
        ("s0", "int", 0, 4, 4), ("s1", "packed_float3", 16, 12, 16),
        ("s2", "float", 28, 4, 4), ("s3", "float4", 32, 16, 16),
    )
    assert tuple((x.name, x.offset, x.size) for x in inspection.uniform_pads) == (("_pad0", 4, 12),)
    assert inspection.uniform_total_size == 48
    assert tuple((x.element_type, x.element_stride) for x in inspection.buffer_structs) == (("float3", 16), ("float4", 16))
    assert tuple(x.category for x in inspection.logical_arguments) == ("readonly", "readwrite")


def test_slice7_helper_graph_hidden_resources_accesses_and_trace_order_are_reconstructed():
    _, artifact, eligibility = artifact_for(
        "field src: i32[]\nfield out: i32[]\n"
        "func read_at(i: i32) -> i32:\n    return src[i]\n"
        "func sum_to(i: i32) -> i32:\n"
        "    total = read_at(i)\n"
        "    for j in range(i):\n        total += j\n"
        "    return total\n"
        "kernel k(n: i32):\n    for i in range(n):\n        out[i] = sum_to(i32(i))\n"
    )
    inspection = inspect_native_msl_v1(artifact, eligibility)
    assert tuple(x.name for x in inspection.helper_signatures) == ("fn_f0", "fn_f1")
    assert inspection.helper_graph == (("fn_f0", ()), ("fn_f1", ("fn_f0",)))
    assert inspection.helper_signatures[0].hidden_resources == (("r0", True),)
    assert inspection.helper_signatures[1].hidden_resources == (("r0", True),)
    assert tuple((x.resource_id, x.mode) for x in inspection.access_sites) == (("r0", "read"), ("r1", "write"))
    assert inspection.emitted_temp_order == tuple(x.temporary for x in artifact.emitted_operations if x.temporary)
    assert inspection.operation_order == tuple(x.operation for x in artifact.emitted_operations)
    assert "serial_for:count" in inspection.operation_order and "serial_for:index" in inspection.operation_order


@pytest.mark.parametrize("attack", (
    lambda a: mutate_source(a, "kernel void main0", "kernel void main0() {}\nkernel void main0"),
    lambda a: mutate_source(a, "[[buffer(1)]]", "[[buffer(0)]]"),
    lambda a: mutate_source(a, "[[buffer(2)]]", "[[buffer(true)]]"),
    lambda a: mutate_source(mutate_source(a, "buf_r0 [[buffer(1)]]", "buf_r0 [[buffer(2)]]"), "buf_r1 [[buffer(2)]]", "buf_r1 [[buffer(1)]]"),
    lambda a: mutate_source(a, "const device B_r0", "device B_r0"),
    lambda a: mutate_source(a, "float data[1]", "float data[2]"),
    lambda a: mutate_source(a, "struct B_r0", "struct B_wrong"),
    lambda a: mutate_source(a, "return;", "buf_r0.data[0] = 1.0; return;"),
    lambda a: mutate_source(a, "return;", "/* return; */"),
    lambda a: mutate_source(a, "[[thread_position_in_grid]]", "/* [[thread_position_in_grid]] */"),
    lambda a: mutate_source(a, "\n}\n", "\n}\ntrailing\n"),
))
def test_slice7_fail_closed_resource_entry_guard_attribute_struct_and_trailing_mutations(attack):
    _, artifact, eligibility = artifact_for(
        "field src: f32[]\nfield dst: f32[]\n"
        "kernel copy(n: i32):\n    for i in range(n):\n        dst[i] = src[i]\n"
    )
    fail(attack(artifact), eligibility)


@pytest.mark.parametrize("word", ("texture2d", "sampler", "threadgroup", "atomic_uint"))
def test_slice7_rejects_unsupported_features_and_unknown_directives(word):
    _, artifact, eligibility = artifact_for(
        "field src: i32[]\nfield dst: i32[]\n"
        "kernel k(n: i32):\n    for i in range(n):\n        dst[i] = src[i]\n"
    )
    fail(mutate_source(artifact, "using namespace metal;", f"using namespace metal;\n{word} hostile;"), eligibility)
    fail(mutate_source(artifact, "#include <metal_stdlib>", "#pragma hostile\n#include <metal_stdlib>"), eligibility)


@pytest.mark.parametrize("suffix", ("\x00", "é"))
def test_slice7_rejects_nul_and_unicode_without_partial_inspection(suffix):
    _, artifact, eligibility = artifact_for(
        "field out: i32[]\nkernel k(n: i32):\n    for i in range(n):\n        out[i] = n\n"
    )
    source = artifact.msl_source + suffix
    attacked = replace(artifact, msl_source=source, msl_utf8=source.encode("utf-8"))
    fail(attacked, eligibility)


def test_slice7_rejects_readonly_write_hidden_resource_and_trace_mutations():
    _, artifact, eligibility = artifact_for(
        "field src: i32[]\nfield out: i32[]\n"
        "func read_at(i: u32) -> i32:\n    return src[i]\n"
        "kernel k(n: i32):\n    for i in range(n):\n        out[i] = read_at(i)\n"
    )
    attacks = (
        mutate_source(artifact, "return t_", "buf_r0.data[0] = 1; return t_"),
        mutate_source(artifact, ", const device B_r0& buf_r0", ""),
        replace(artifact, emitted_operations=tuple(reversed(artifact.emitted_operations))),
    )
    for attack in attacks:
        fail(attack, eligibility)


def test_slice7_rejects_ubo_type_pad_and_total_mutations_against_artifact_metadata():
    _, artifact, eligibility = artifact_for(
        "field out: vec3[]\n"
        "kernel k(n: i32, origin: vec3):\n    for i in range(n):\n        out[i] = origin\n"
    )
    def forge(record, **changes):
        result = object.__new__(type(record))
        for name in record.__dataclass_fields__:
            object.__setattr__(result, name, changes.get(name, getattr(record, name)))
        return result
    for attack in (
        mutate_source(artifact, "packed_float3", "float3"),
        mutate_source(artifact, "uchar _pad0[12];", "uchar _pad0[8];"),
        replace(artifact, uniform_total_size=48),
        replace(artifact, resources=(forge(artifact.resources[0], element_stride=12),)),
    ):
        fail(attack, eligibility)


def test_slice7_rejects_malformed_string_unknown_byte_and_fake_attribute():
    _, artifact, eligibility = artifact_for(
        "field out: i32[]\nkernel k(n: i32):\n    for i in range(n):\n        out[i] = n\n"
    )
    for text in ('"unterminated', "@", '"[[buffer(99)]]"'):
        source = artifact.msl_source + text
        fail(replace(artifact, msl_source=source, msl_utf8=source.encode()), eligibility)


def test_slice7_deterministic_concurrent_and_fresh_process():
    _, artifact, eligibility = artifact_for(
        "field counts: i32[]\nfield out: i32[]\n"
        "kernel k(n: i32):\n    for i in range(n):\n"
        "        for j in range(counts[i]):\n            out[i] += j\n"
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(lambda _: inspect_native_msl_v1(artifact, eligibility), range(64)))
    assert all(item == results[0] for item in results)
    code = r'''
import json
from relativity_kernel_dsl import _ir_model as M
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module
from relativity_kernel_dsl.native_msl_v1 import compile_native_msl_v1, check_native_msl_eligibility_v1
from relativity_kernel_dsl.native_msl_inspection_v1 import inspect_native_msl_v1
s="field a: i32[]\nfield out: i32[]\nkernel k(n: i32):\n    for i in range(n):\n        out[i] = a[i]\n"
m=lower_module(parse(s), source_id="fresh")
a=compile_native_msl_v1(m, M.EntryId("e0")); e=check_native_msl_eligibility_v1(m, M.EntryId("e0")); r=inspect_native_msl_v1(a,e)
print(json.dumps([r.source_sha256,r.operation_order,r.helper_graph], sort_keys=True))
'''
    outputs = [subprocess.check_output([sys.executable, "-c", code], cwd=ROOT, text=True).strip() for _ in range(3)]
    assert len(set(outputs)) == 1 and len(json.loads(outputs[0])[0]) == 64


def test_slice7_inspector_does_not_import_emitter_private_helpers():
    source = (ROOT / "src/relativity_kernel_dsl/native_msl_inspection_v1.py").read_text(encoding="utf-8")
    forbidden = ("_plan_layout_v1", "_expected_emitted_operations_v1", "_temp,", "_resource,", "_ANFEmitterV1", "_render_")
    assert not any(name in source for name in forbidden)
    assert "re.fullmatch" not in source and "re.match" not in source


@pytest.mark.parametrize("injection", (
    "return;",
    "if (false) { return; }",
    ";",
    "hostile();",
    "i_s1 = 0;",
    "if (true) { i_s1 = 0; }",
    "for (int v_hostile = 0; v_hostile < 1; ++v_hostile) { i_s1 = 0; }",
))
def test_h6_closed_kernel_grammar_rejects_every_untraced_executable_injection(injection):
    _, artifact, eligibility = artifact_for(
        "field src: f32[]\nfield dst: f32[]\n"
        "kernel copy(n: i32):\n    for i in range(n):\n        dst[i] = src[i]\n"
    )
    grid_line = next(line for line in artifact.msl_source.splitlines() if "int(gid.x)" in line)
    attacked = mutate_source(artifact, grid_line, grid_line + " " + injection)
    fail(attacked, eligibility)


def test_h6_closed_kernel_grammar_rejects_late_return_but_ignores_comment_text():
    _, artifact, eligibility = artifact_for(
        "field src: f32[]\nfield dst: f32[]\n"
        "kernel copy(n: i32):\n    for i in range(n):\n        dst[i] = src[i]\n"
    )
    closing = artifact.msl_source.rfind("}\n")
    source = artifact.msl_source[:closing] + "    return;\n" + artifact.msl_source[closing:]
    fail(replace(artifact, msl_source=source, msl_utf8=source.encode()), eligibility)
    commented = mutate_source(artifact, "using namespace metal;", "using namespace metal; /* return; hostile(); */")
    assert inspect_native_msl_v1(commented, eligibility).entrypoint_count == 1
