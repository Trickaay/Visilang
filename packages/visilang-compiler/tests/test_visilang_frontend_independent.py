"""Independent adversarial checks derived from the frozen frontend contract.

These cases exercise the public seam and the unchanged exact runtime, rather
than mirroring parser internals. Original experiment source is never imported.
"""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl import structured_runtime as runtime
from relativity_kernel_dsl import visilang_frontend as v


def binding(source=1, value=7, eligible=True, identity=None):
    return runtime.SourceBinding(source, identity or f"fixture:{source}", "r1", "a" * 64, eligible, value)


def context(*entries, revision="r1", destination=7):
    return v.Context("test-context", revision, destination, tuple(entries))


def symbol(base="memory", sources=(1,), suffix=None, modifier=None):
    return v.SymbolBinding(v.Declaration(base, suffix, modifier), sources)


def source(*edges, revision="r1", destination=7):
    return v.SourceProgram(destination, "test-context", revision, tuple(edges)).to_json()


def rejects(call):
    with pytest.raises(v.FrontendError) as caught:
        call()
    assert isinstance(caught.value.diagnostic.code, str)
    assert caught.value.diagnostic.code
    return caught.value


@pytest.mark.parametrize("surface", [
    "", "_{}", "^{x}", "memory_{}", "memory^{}", "memory_{x", "memory_{x}}",
    "memory_{x}_{y}", "memory^{x}^{y}", "memory^{x}_{y}", "memoryₓ_{y}",
    "memory_{x}ʸ", "memory²₃", "memoryₓtail", "H₂O", "Aᵀ", "memory x",
    "memory\n", "memory\t", "memory\x00", "memory\u200b", "memory\u202e",
    '""', '"a\\u0000b"', '"a\\u200bb"', '"a\\u2028b"', '"a\\ud800b"',
    "memoryₖₙₒwₗₑd₉ₑ", "𝟠", "ｍｅｍｏｒｙ",
])
def test_invalid_surfaces_never_produce_partial_declarations(surface):
    rejects(lambda: v.parse_declaration(surface))


@pytest.mark.parametrize("declaration", [
    v.Declaration('a"b', 'c\\d', 'e_{f}'),
    v.Declaration("H₂O", "Γ", "ᵀ"),
    v.Declaration("source name", "context name", "not a permission"),
    v.Declaration("x", "é", "e\u0301"),
])
def test_safe_render_roundtrips_delimiters_and_literal_unicode_without_normalization(declaration):
    rendered = v.render_declaration(declaration, mode="safe")
    parsed = v.parse_declaration(rendered)
    assert parsed.declaration == declaration
    assert parsed.surface == rendered
    assert v.Declaration.from_json(declaration.to_json()) == declaration


def test_visual_aliases_share_ast_but_retain_distinct_source_spelling():
    forms = ("agentₒₙʸᵉˢ", "agent_{on}^{yes}")
    parsed = tuple(v.parse_declaration(x) for x in forms)
    assert parsed[0].declaration == parsed[1].declaration == v.Declaration("agent", "on", "yes")
    assert parsed[0].surface != parsed[1].surface
    assert parsed[0].mode != parsed[1].mode
    assert v.render_declaration(parsed[0].declaration, mode="unicode") == forms[0]
    rejects(lambda: v.render_declaration(v.Declaration("H₂O"), mode="unicode"))


def test_context_is_explicit_and_ambiguity_is_never_resolved_by_order():
    declaration = v.Declaration("2", None, "3")
    parsed = v.parse_declaration("2³")
    assert parsed.declaration == declaration
    assert v.resolve(declaration, context=context()).status == "UNRESOLVED"
    assert v.resolve(declaration, context=context(v.SymbolBinding(declaration, ()))).status == "UNRESOLVED"
    for ids in ((1, 2), (2, 1)):
        selected = context(v.SymbolBinding(declaration, ids))
        resolution = v.resolve(declaration, context=selected)
        assert resolution.status == "AMBIGUOUS"
        assert set(resolution.candidates) == {1, 2}
        error = rejects(lambda: v.compile_source(source(v.SourceEdge(9, "2³", True, 0)),
                                                 context=selected, bindings=(binding(1), binding(2))))
        assert set(error.candidates) == {1, 2}
        assert error.diagnostic.edge_id == 9


def test_identical_surface_resolves_under_exact_selected_context():
    text = source(v.SourceEdge(0, "2³", True, 1))
    one = v.compile_source(text, context=context(symbol("2", (1,), modifier="3")), bindings=(binding(1, 11),))
    two = v.compile_source(text, context=context(symbol("2", (2,), modifier="3")), bindings=(binding(2, 13),))
    assert one.plan.program.edges[0].value == 11
    assert two.plan.program.edges[0].value == 13
    assert one.plan.program.edges[0].source == 1
    assert two.plan.program.edges[0].source == 2
    assert one.receipt != two.receipt


def test_compilation_does_not_evaluate_or_enter_transport(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("compile crossed the runtime execution boundary")
    monkeypatch.setattr(runtime, "evaluate", forbidden)
    from relativity_kernel_dsl._experimental_v1 import tva_visilang
    monkeypatch.setattr(tva_visilang, "aggregate", forbidden)
    compiled = v.compile_source(source(v.SourceEdge(0, "memory", True, 1)),
                                context=context(symbol()), bindings=(binding(),))
    assert type(compiled.plan) is runtime.StructuredPlan
    assert type(compiled.plan.program) is runtime.Program
    assert type(compiled.plan.program.edges[0]) is runtime.Edge
    assert compiled.plan.program.edges[0].value == 7


def test_lowering_retains_exact_unbounded_summary_and_source_multiplicity():
    maximum = 2**63 - 1
    original = binding(value=maximum)
    text = source(v.SourceEdge(13, "memory", True, 1), v.SourceEdge(2, "memory", True, 1),
                  v.SourceEdge(3, "memory", True, 0), v.SourceEdge(4, "memory", False, -1))
    compiled = v.compile_source(text, context=context(symbol()), bindings=(original,))
    assert [e.id for e in compiled.plan.program.edges] == [13, 2, 3, 4]
    assert len(compiled.plan.program.edges) == 4
    hand = runtime.StructuredPlan(runtime.Program(7, (
        runtime.Edge(13, 1, True, 1, maximum), runtime.Edge(2, 1, True, 1, maximum),
        runtime.Edge(3, 1, True, 0, maximum), runtime.Edge(4, 1, False, -1, maximum))))
    assert compiled.plan.to_json() == hand.to_json()
    assert compiled.plan.to_tokens() == hand.to_tokens()
    assert compiled.bindings == (original,)
    assert compiled.bindings[0] is not original
    object.__setattr__(original, "value", 0)
    result = runtime.evaluate(compiled.plan, backend="exact-reference", bindings=compiled.bindings)
    assert (result.total, result.count, result.denominator, result.valid) == (18446744073709551614, 2, 2, True)


def test_unknown_polarity_still_requires_resolved_and_bound_source():
    text = source(v.SourceEdge(3, "missing", False, 0))
    rejects(lambda: v.compile_source(text, context=context(), bindings=()))
    rejects(lambda: v.compile_source(text, context=context(symbol("missing")), bindings=()))


@pytest.mark.parametrize("host_bindings", [
    (), (binding(2),), (binding(), binding(2)), (binding(), binding()),
    (binding(1, identity="same"), binding(2, identity="same")),
])
def test_lowering_requires_exact_independent_binding_set(host_bindings):
    rejects(lambda: v.compile_source(source(v.SourceEdge(0, "memory", True, 1)),
                                     context=context(symbol()), bindings=host_bindings))


def test_eligibility_and_context_identity_cannot_be_increased_or_guessed():
    text = source(v.SourceEdge(0, "memory_{ctx}^{verified}", True, 1))
    selected = context(symbol(suffix="ctx", modifier="verified"))
    rejects(lambda: v.compile_source(text, context=selected, bindings=(binding(eligible=False),)))
    rejects(lambda: v.compile_source(text, context=replace(selected, revision="r2"), bindings=(binding(),)))
    rejects(lambda: v.compile_source(text, context=replace(selected, destination=8), bindings=(binding(),)))
    reduced = source(v.SourceEdge(0, "memory_{ctx}^{verified}", False, 1))
    compiled = v.compile_source(reduced, context=selected, bindings=(binding(eligible=True),))
    result = runtime.evaluate(compiled.plan, backend="exact-reference", bindings=compiled.bindings)
    assert (result.total, result.count, result.valid) == (0, 0, False)


def test_source_json_cannot_smuggle_values_or_bindings_and_rejects_alias_glyphs():
    canonical = json.loads(source(v.SourceEdge(0, "memory", True, 1)))
    for field, value in (("value", 123), ("bindings", [{"eligible": True}]), ("source_id", "trusted")):
        candidate = json.loads(json.dumps(canonical))
        candidate["edges"][0][field] = value
        rejects(lambda: v.SourceProgram.from_json(json.dumps(candidate)))
    for field, value in (("id", True), ("id", 1.0), ("eligibility", True), ("polarity", "+"), ("polarity", 1)):
        candidate = json.loads(json.dumps(canonical))
        candidate["edges"][0][field] = value
        rejects(lambda: v.SourceProgram.from_json(json.dumps(candidate)))
    duplicate = '{"destination":7,' + json.dumps(canonical)[1:]
    rejects(lambda: v.SourceProgram.from_json(duplicate))


def test_standard_library_import_and_compile_smoke_in_fresh_interpreter():
    code = '''
import sys
from relativity_kernel_dsl import visilang_frontend as v
from relativity_kernel_dsl.structured_runtime import SourceBinding
assert not any(x in sys.modules for x in ('cryptography', 'numpy', 'dspy', 'pygame', 'sdl3'))
c = v.Context('c', 'r', 7, (v.SymbolBinding(v.Declaration('x'), (1,)),))
s = v.SourceProgram(7, 'c', 'r', (v.SourceEdge(0, 'x', True, 1),))
v.compile_source(s.to_json(), context=c, bindings=(SourceBinding(1, 'x', 'r', 'a'*64, True, 1),))
assert not any(x in sys.modules for x in ('cryptography', 'numpy', 'dspy', 'pygame', 'sdl3'))
'''
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(Path(__file__).parents[1] / "src")}
    completed = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr


def test_frontend_limits_fail_without_coercing_or_truncating():
    rejects(lambda: v.parse_declaration('"' + 'x' * 513 + '"'))
    rejects(lambda: v.parse_declaration('x' * 4097))
    rejects(lambda: v.SourceProgram.from_json(' ' * (1024 * 1024 + 1)))
    rejects(lambda: v.SymbolBinding(v.Declaration("x"), tuple(range(9))))
    rejects(lambda: v.SymbolBinding(v.Declaration("x"), (1, 1)))
    rejects(lambda: v.SymbolBinding(v.Declaration("x"), (True,)))
    rejects(lambda: context(symbol(), symbol()))
    rejects(lambda: v.Declaration("x", "", None))
    rejects(lambda: v.Declaration("x", None, ""))


def test_empty_program_remains_an_explicit_valid_no_evidence_candidate():
    compiled = v.compile_source(source(), context=context(), bindings=())
    assert type(compiled.plan) is runtime.StructuredPlan
    assert compiled.plan.program.edges == ()
    result = runtime.evaluate(compiled.plan, backend="exact-reference", bindings=compiled.bindings)
    assert (result.total, result.count, result.denominator, result.valid) == (0, 0, 1, False)
