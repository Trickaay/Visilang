"""Capability prose/data consistency and existing-contract conformance."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl import visilang_capabilities as caps
from relativity_kernel_dsl import visilang_frontend as front
from relativity_kernel_dsl import structured_runtime as runtime
from relativity_kernel_dsl.visilang_proposal import ProposalRequest
from relativity_kernel_dsl._workbench_io import WorkbenchError, digest, dumps


def rules():
    return {rule['id']: rule for rule in caps.describe_capabilities()['rules']}


def test_owned_description_cannot_mutate_future_rules_or_digest():
    before = caps.capability_digest()
    first = caps.describe_capabilities()
    first['rules'][0]['facts']['catalog_contains_program_edges'] = True
    first['rules'][0]['statement'] = 'arbitrary replacement'
    first['profiles'][0]['schema'] = 'other'
    first['bounds']['frontend']['max_edges'] = 999
    assert caps.capability_digest() == before
    assert caps.describe_capabilities()['rules'][0]['facts']['catalog_contains_program_edges'] is False
    assert before == digest(dumps(caps.describe_capabilities()).encode())
    assert json.loads(dumps(caps.describe_capabilities())) == caps.describe_capabilities()


def test_guidance_and_help_project_every_single_source_rule():
    doc = caps.describe_capabilities()
    assert doc['schema'] == 'relativity.visilang-capabilities/v1'
    assert len({r['id'] for r in doc['rules']}) == len(doc['rules'])
    for rule in doc['rules']:
        assert caps.render_guidance().count(rule['statement']) == 1
        assert caps.render_help().count(rule['statement']) == 1
    assert dumps(doc['bounds']) in caps.render_help()
    assert doc['execution'] == 'NOT_RUN'


def test_capability_limits_match_existing_profiles():
    bounds = caps.describe_capabilities()['bounds']
    expected = {'max_surface_bytes': front.MAX_SURFACE_BYTES,
                'max_component_bytes': front.MAX_COMPONENT_BYTES,
                'max_json_bytes': front.MAX_JSON_BYTES,
                'max_edges': front.MAX_EDGES, 'max_context_symbols': front.MAX_SYMBOLS,
                'max_candidates_per_symbol': front.MAX_CANDIDATES,
                'identifier_min': 0, 'identifier_max': front.MAX_IDENTIFIER}
    assert bounds['frontend'] == expected
    assert bounds['exact_runtime']['max_edges'] == runtime.MAX_BINDINGS
    assert bounds['exact_runtime']['max_json_bytes'] == runtime.MAX_JSON_BYTES
    request = ProposalRequest('bounded', ())
    assert request.max_edges == bounds['proposal_request']['default_max_edges']
    assert request.allow_empty == bounds['proposal_request']['default_allow_empty']
    for kwargs in ({'max_edges': 257}, {'task': 'x' * 8193}):
        with pytest.raises(WorkbenchError):
            ProposalRequest(**({'task': 'bounded', 'allowed_symbols': ()} | kwargs))


def test_opt_in_guidance_keeps_original_and_host_bounds():
    request = ProposalRequest('Use two repeated source references.',
                              (front.Declaration('oak', '16', '3'),),
                              max_edges=2, allow_empty=True)
    with pytest.raises(WorkbenchError):
        caps.guide_request({'task': 'not a host request'})
    before = request.to_json()
    guided = caps.guide_request(request)
    assert request.to_json() == before
    assert guided.task == request.task + '\n\n' + caps.render_guidance()
    assert guided.allowed_symbols == request.allowed_symbols
    assert guided.max_edges == request.max_edges and guided.allow_empty is True
    with pytest.raises(WorkbenchError):
        caps.guide_request(ProposalRequest('x' * 8192, ()))


def test_catalog_is_source_not_preexisting_edges_and_repetition_is_exact():
    facts = rules()['program_edges']['facts']
    assert facts['repeated_sources_allowed'] is True
    assert rules()['source_catalog']['facts']['catalog_contains_program_edges'] is False
    symbol = front.Declaration('oak', '16', '3')
    context = front.Context('c', 'r1', 7, (front.SymbolBinding(symbol, (3,)),))
    binding = runtime.SourceBinding(3, 'fixture:oak', 'r1', '0' * 64, True, -(2**63))
    source = front.SourceProgram(7, 'c', 'r1', (
        front.SourceEdge(32, 'oak_{16}^{3}', True, -1),
        front.SourceEdge(11, 'oak₁₆³', True, -1)))
    compiled = front.compile_source(source.to_json(), context=context, bindings=(binding,))
    result = runtime.evaluate(compiled.plan, backend='exact-reference', bindings=compiled.bindings)
    assert (result.total, result.count, result.valid) == (2**64, 2, True)
    assert [e.id for e in compiled.plan.program.edges] == [32, 11]


@pytest.mark.parametrize(('value', 'eligible', 'polarity', 'expected'), [
    (0, True, 1, (0, 1, True)),
    (12, True, 0, (0, 0, False)),
    (12, False, -1, (0, 0, False)),
    (-7, True, -1, (7, 1, True)),
])
def test_polarity_count_and_validity_statements_match_exact_runtime(value, eligible, polarity, expected):
    assert rules()['polarity']['facts']['unknown_contributes_to_count'] is False
    binding = runtime.SourceBinding(1, 'fixture:source', 'r1', '0' * 64, eligible, value)
    plan = runtime.StructuredPlan(runtime.Program(9, (runtime.Edge(20, 1, eligible, polarity, value),)))
    result = runtime.evaluate(plan, backend='exact-reference', bindings=(binding,))
    assert (result.total, result.count, result.valid) == expected


def test_eligibility_capability_does_not_weaken_host_authority():
    assert rules()['eligibility']['facts']['explicit_ineligible_edge_allowed'] is True
    symbol = front.Declaration('rock')
    context = front.Context('c', 'r', 7, (front.SymbolBinding(symbol, (3,)),))
    binding = runtime.SourceBinding(3, 'fixture:rock', 'r1', '0' * 64, False, 12)
    allowed = front.SourceProgram(7, 'c', 'r', (front.SourceEdge(5, 'rock', False, -1),))
    assert front.compile_source(allowed.to_json(), context=context, bindings=(binding,)).plan.program.edges[0].eligible is False
    denied = front.SourceProgram(7, 'c', 'r', (front.SourceEdge(5, 'rock', True, -1),))
    with pytest.raises(front.FrontendError):
        front.compile_source(denied.to_json(), context=context, bindings=(binding,))


def test_qualifiers_are_lexical_not_arithmetic():
    assert rules()['lexical_identity']['facts']['implicit_arithmetic'] is False
    parsed = front.parse_declaration('2³')
    assert parsed.declaration == front.Declaration('2', None, '3')
    assert front.render_declaration(parsed.declaration) == '2^{3}'
    with pytest.raises(front.FrontendError):
        front.parse_declaration('H₂O')


def test_description_and_rendering_are_inert_without_optional_imports_or_network():
    code = r'''
import builtins, socket, sys
from relativity_kernel_dsl import visilang_capabilities as c

def blocked(*args, **kwargs): raise AssertionError('unexpected side effect')
socket.socket.connect = blocked
socket.getaddrinfo = blocked
builtins.open = blocked
for _ in range(2):
    c.describe_capabilities(); c.capability_digest(); c.render_help(); c.render_guidance()
assert not {'dspy', 'numpy', 'cryptography', 'pygame', 'sdl3'} & set(sys.modules)
assert 'relativity_kernel_dsl.structured_runtime' not in sys.modules
'''
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable, '-B', '-c', code], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
