"""Selectable sampler wrap mode (sampler2D wrap increment).

A sampler declaration may carry an optional trailing `wrap <mode>` clause --
`sampler albedo: vec4 wrap repeat`. `wrap` is a local clause name, not a global
keyword. The admitted modes are clamp (the default, also when the clause is
omitted) and repeat. The wrap is carried on the sampled-texture ResourceDecl, is
omitted from the canonical dump when it is the default (so existing dumps stay
byte-identical), changes the oracle's out-of-range texel, and selects the
descriptor's sampler state. It never changes the GLSL (wrap is a sampler-object
property). Filter (NEAREST/LINEAR) is a separate later increment, so these cases
are kept apart from any filtering test, as the Mac return asked.
"""

from __future__ import annotations

import dataclasses
import math
import struct

import pytest

from relativity_kernel_dsl import _ir_model as M
from relativity_kernel_dsl.parser import parse, ParseError
from relativity_kernel_dsl.typed_ir import lower_module
from relativity_kernel_dsl._ir_dump import dump_module
from relativity_kernel_dsl._ir_codegen_glsl import DirectSamplerBinding, compile_ir_kernel_direct
from relativity_kernel_dsl._ir_validation import validate_module
from relativity_kernel_dsl.resource_set_layout_v1 import plan_sampler_table
from relativity_kernel_dsl.typed_ir_interpreter_v1 import execute_typed_ir_entry_v1


def _kernel(wrap_clause: str, uv: str = "vec2(f32(i) * 0.5 - 0.5, 0.0)") -> str:
    return (
        f"sampler albedo: vec4{wrap_clause}\n"
        "field out_values: vec4[]\n\n"
        "kernel shade(n: i32):\n"
        "    for i in range(n):\n"
        f"        out_values[i] = sample(albedo, {uv})\n"
    )


def _albedo(module):
    return next(r for r in module.resources if r.display_name == "albedo")


# ---- surface syntax + lowering ------------------------------------------------

@pytest.mark.parametrize("clause,expected", [
    ("", None),
    (" wrap clamp", "clamp_to_edge"),
    (" wrap repeat", "repeat"),
])
def test_wrap_clause_lowers_to_the_resource(clause, expected) -> None:
    module = lower_module(parse(_kernel(clause)), source_id="s.rfrk")
    assert _albedo(module).sampler_wrap == expected


def test_unsupported_wrap_mode_is_rejected_at_parse() -> None:
    with pytest.raises(ParseError, match="wrap mode"):
        parse(_kernel(" wrap mirror"))


def test_a_duplicate_wrap_clause_is_rejected_at_parse() -> None:
    with pytest.raises(ParseError, match="duplicate"):
        parse(_kernel(" wrap repeat wrap clamp"))


def test_trailing_garbage_after_a_clause_is_rejected() -> None:
    with pytest.raises(ParseError, match="unexpected"):
        parse(_kernel(" wrap repeat bogustoken"))


def test_wrap_and_filter_are_not_global_keywords() -> None:
    # `wrap` (and the later `filter`) are local clause names matched by spelling in
    # the sampler-declaration position only; they are not reserved words, so each
    # still lexes as an ordinary identifier elsewhere.
    from relativity_kernel_dsl import lexer
    assert "wrap" not in lexer.KEYWORDS
    assert "filter" not in lexer.KEYWORDS
    kinds = {t.value: t.kind for t in lexer.tokenize("x = wrap + filter\n")}
    assert kinds["wrap"] == "IDENT"
    assert kinds["filter"] == "IDENT"


# ---- canonical dump byte-identity --------------------------------------------

def test_default_wrap_is_omitted_from_the_dump() -> None:
    # A default sampler carries sampler_wrap=None, which the dumper omits, so the
    # dump is byte-identical to one produced before the field existed.
    dump = dump_module(lower_module(parse(_kernel("")), source_id="s.rfrk"))
    assert "sampler_wrap" not in dump


def test_default_and_explicit_clamp_dump_identically() -> None:
    # Omitted and `wrap clamp` mean the same thing to the oracle, but only the
    # explicit form records the field; the default stays byte-clean.
    default = dump_module(lower_module(parse(_kernel("")), source_id="s.rfrk"))
    explicit = dump_module(lower_module(parse(_kernel(" wrap clamp")), source_id="s.rfrk"))
    assert "sampler_wrap" not in default
    assert '"sampler_wrap":"clamp_to_edge"' in explicit


def test_repeat_is_recorded_in_the_dump() -> None:
    dump = dump_module(lower_module(parse(_kernel(" wrap repeat")), source_id="s.rfrk"))
    assert '"sampler_wrap":"repeat"' in dump


# ---- oracle behaviour ---------------------------------------------------------

def _texel(coordinate, size, wrap):
    """Independent reference for one NEAREST axis under a wrap mode."""
    texel = math.floor(coordinate * size)
    if wrap == "repeat":
        return texel % size
    return min(max(texel, 0), size - 1)


def _run(clause, width, height, n, texels, uv="vec2(f32(i) * 0.5 - 0.5, 0.0)"):
    module = lower_module(parse(_kernel(clause, uv)), source_id="s.rfrk")
    rid = {r.display_name: r.id for r in module.resources}
    blob = b"".join(struct.pack("<4f", *t) for t in texels)
    resources = ((rid["albedo"], blob), (rid["out_values"], bytes(16 * n)))
    result = execute_typed_ir_entry_v1(
        module, "shade", (n,), resources, texture_dimensions={rid["albedo"]: (width, height)})
    out = dict(result.resources)[rid["out_values"].value]
    return [struct.unpack_from("<4f", out, 16 * i) for i in range(n)]


def test_repeat_and_clamp_disagree_out_of_range() -> None:
    # u = i/2 - 1/2 over i in 0..3 -> {-0.5, 0.0, 0.5, 1.0}; u*4 -> {-2, 0, 2, 4}.
    # Only the in-range lanes (0, 2) agree; the edges (-2, 4) separate the modes.
    width, height, n = 4, 1, 4
    texels = [(float(i), 0.0, 0.0, 0.0) for i in range(width)]
    clamp = _run("", width, height, n, texels)
    repeat = _run(" wrap repeat", width, height, n, texels)
    assert clamp == [texels[_texel(i * 0.5 - 0.5, width, "clamp_to_edge")] for i in range(n)]
    assert repeat == [texels[_texel(i * 0.5 - 0.5, width, "repeat")] for i in range(n)]
    assert clamp != repeat
    # Spelled out: clamp pins -2->0 and 4->3; repeat takes -2%4=2 and 4%4=0.
    assert [c[0] for c in clamp] == [0.0, 0.0, 2.0, 3.0]
    assert [r[0] for r in repeat] == [2.0, 0.0, 2.0, 0.0]


def test_explicit_clamp_matches_the_default() -> None:
    width, height, n = 4, 1, 4
    texels = [(float(i), 0.0, 0.0, 0.0) for i in range(width)]
    assert _run("", width, height, n, texels) == _run(" wrap clamp", width, height, n, texels)


# ---- descriptor state + validation -------------------------------------------

@pytest.mark.parametrize("clause,state", [
    ("", "nearest_clamp_to_edge_v1"),
    (" wrap clamp", "nearest_clamp_to_edge_v1"),
    (" wrap repeat", "nearest_repeat_v1"),
])
def test_descriptor_state_follows_wrap(clause, state) -> None:
    module = lower_module(parse(_kernel(clause)), source_id="s.rfrk")
    shader = compile_ir_kernel_direct(module, module.entries[0])
    assert plan_sampler_table(shader).samplers[0].sampler_state == state


def test_direct_sampler_binding_rejects_a_bad_wrap() -> None:
    with pytest.raises(ValueError, match="wrap"):
        DirectSamplerBinding("albedo", 1, "rgba32f", "vec4", "mirror")


def test_non_sampler_resource_carrying_a_wrap_is_rejected() -> None:
    # A wrap mode belongs only to a sampled texture; IR097 rejects any other
    # resource that carries one. Build a valid buffer module and plant a wrap.
    src = (
        "field out_values: f32[]\n\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        out_values[i] = f32(i)\n"
    )
    module = lower_module(parse(src), source_id="s.rfrk")
    tampered = dataclasses.replace(module.resources[0], sampler_wrap="repeat")
    module = dataclasses.replace(module, resources=(tampered,))
    codes = [d.code for d in validate_module(module)]
    assert "IR097" in codes
