"""Offline comparison to an independently host-confirmed structured request.

No natural-language interpretation, explanation judge, execution or provider.
A parsed intent and its self-reported digest are never host confirmation.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import source_registry as sources
from . import visilang_frontend as frontend
from . import visilang_proposal as proposals
from .visilang_capabilities import capability_digest
from ._workbench_io import WorkbenchError, check_digest, digest, dumps, fields, loads, require

INTENT_SCHEMA = 'relativity.visilang-intent/v1'
RESULT_SCHEMA = 'relativity.visilang-intent-check/v1'
MAX_INTENT_BYTES = 65536
MAX_INTENT_EDGES = 256


def _program(value):
    require(type(value) is frontend.SourceProgram, 'INVALID_INTENT', 'expected a source program')
    owned = frontend.SourceProgram.from_json(value.to_json())
    require(len(owned.edges) <= MAX_INTENT_EDGES, 'INTENT_LIMIT', 'intent exceeds 256 edges')
    for edge in owned.edges:
        frontend.parse_declaration(edge.source)
    return owned


@dataclass(frozen=True)
class IntentSpec:
    """Bounded requirement data, not a registry, gold result or confirmation."""
    request_sha256: str
    registry_sha256: str
    capability_sha256: str
    program: frontend.SourceProgram

    def __post_init__(self):
        for pin in (self.request_sha256, self.registry_sha256, self.capability_sha256):
            check_digest(pin)
        object.__setattr__(self, 'program', _program(self.program))
        require(len(self.to_json().encode('utf-8')) <= MAX_INTENT_BYTES,
                'INTENT_LIMIT', 'intent exceeds byte bound')

    def to_json(self):
        return dumps({'schema': INTENT_SCHEMA, 'request_sha256': self.request_sha256,
                      'registry_sha256': self.registry_sha256,
                      'capability_sha256': self.capability_sha256,
                      'program': self.program.to_dict()})

    @property
    def sha256(self):
        """Canonical data identity, not evidence that anyone has confirmed it."""
        return digest(self.to_json().encode('utf-8'))

    @classmethod
    def from_json(cls, data):
        doc = loads(data, MAX_INTENT_BYTES)
        fields(doc, ('schema', 'request_sha256', 'registry_sha256', 'capability_sha256', 'program'))
        require(doc['schema'] == INTENT_SCHEMA, 'INVALID_INTENT', 'unsupported intent schema')
        return cls(doc['request_sha256'], doc['registry_sha256'], doc['capability_sha256'],
                   frontend.SourceProgram.from_json(dumps(doc['program'])))


def draft_intent(program, request, *, registry):
    """Create an unconfirmed draft; no source-file read, model or evaluation."""
    request, registry, _ = proposals._prepare(request, registry)
    return IntentSpec(digest(request.to_json().encode('utf-8')), registry.sha256,
                      capability_digest(), _program(program))


def _semantic(program):
    # Compare lexical identity, preserving every edge, order and multiplicity.
    return {'context': {'id': program.context_id, 'revision': program.context_revision},
            'destination': program.destination, 'edges': [
                {'id': e.id, 'declaration': frontend.parse_declaration(e.source).declaration.to_dict(),
                 'eligible': e.eligible, 'polarity': e.polarity} for e in program.edges]}


def _blockers(program, request, registry):
    context = registry.context
    mapping = {s.declaration.to_json(): s.sources for s in context.symbols}
    allowed = {s.to_json() for s in request.allowed_symbols}
    ceilings = {e.source: e.eligible for e in registry.entries}
    reasons = []
    def add(code, edge_id=None):
        reasons.append({'code': code, 'edge_id': edge_id})
    if (program.context_id, program.context_revision) != (context.context_id, context.revision):
        add('CONTEXT_MISMATCH')
    if program.destination != context.destination:
        add('DESTINATION_MISMATCH')
    if len(program.edges) > request.max_edges:
        add('EDGE_BUDGET')
    if not program.edges and not request.allow_empty:
        add('EMPTY_PROGRAM_NOT_ALLOWED')
    selected = set()
    for edge in program.edges:
        key = frontend.parse_declaration(edge.source).declaration.to_json()
        if key not in allowed:
            add('SYMBOL_NOT_SELECTED', edge.id)
            continue
        candidates = mapping.get(key, ())
        if not candidates:
            add('SOURCE_UNRESOLVED', edge.id)
        elif len(candidates) != 1:
            add('SOURCE_AMBIGUOUS', edge.id)
        else:
            selected.add(candidates[0])
            if edge.eligible and not ceilings[candidates[0]]:
                add('ELIGIBILITY_CEILING', edge.id)
    return reasons, selected


def _differences(expected, actual):
    left, right = _semantic(expected), _semantic(actual)
    result = []
    for field in ('context', 'destination'):
        if left[field] != right[field]:
            result.append({'code': 'REQUIREMENT_MISMATCH', 'field': field})
    if len(left['edges']) != len(right['edges']):
        result.append({'code': 'REQUIREMENT_MISMATCH', 'field': 'edge_count'})
    for index, (a, b) in enumerate(zip(left['edges'], right['edges'])):
        for field in ('id', 'declaration', 'eligible', 'polarity'):
            if a[field] != b[field]:
                result.append({'code': 'REQUIREMENT_MISMATCH', 'field': field, 'edge_index': index})
    return result


def check_intent(proposal_json, request, *, registry, source_root,
                 intent=None, expected_intent_sha256=None):
    """Check raw proposal against explicit host-pinned requirements, never execute.

    The host must obtain expected_intent_sha256 independently after reviewing the
    draft. Supplying a digest read from model output defeats that host contract;
    this local function cannot authenticate a human review or sandbox its caller.
    Even MATCH only covers the structured requirements, not free-form meaning.
    """
    result = {'schema': RESULT_SCHEMA, 'status': 'UNCONFIRMED', 'execution': 'NOT_RUN',
              'natural_language_intent': 'NOT_ESTABLISHED', 'explanation_truth': 'NOT_VERIFIED',
              'confirmation': 'UNCONFIRMED', 'intent_sha256': None, 'request_sha256': None,
              'registry_sha256': None, 'capability_sha256': capability_digest(),
              'feasibility': 'NOT_CHECKED', 'blockers': [], 'differences': [],
              'source_verification': None, 'proposal': None, 'diagnostic': None}
    phase = 'host'
    try:
        owned_request, owned_registry, _ = proposals._prepare(request, registry)
        result.update(request_sha256=digest(owned_request.to_json().encode('utf-8')),
                      registry_sha256=owned_registry.sha256)
        phase = 'intent'
        require(intent is not None or expected_intent_sha256 is None,
                'INTENT_MISSING', 'a host pin requires intent data')
        owned = None
        if intent is not None:
            owned = IntentSpec.from_json(intent.to_json() if type(intent) is IntentSpec else intent)
            result['intent_sha256'] = owned.sha256
        if expected_intent_sha256 is not None:
            check_digest(expected_intent_sha256)
            require(owned.sha256 == expected_intent_sha256,
                    'INTENT_PIN_MISMATCH', 'intent differs from independent host pin')
            for field in ('request_sha256', 'registry_sha256', 'capability_sha256'):
                require(getattr(owned, field) == result[field], 'INTENT_BINDING_MISMATCH',
                        'intent is bound to different host inputs', field=field)
            result['confirmation'] = 'HOST_PIN_MATCHED'
            phase = 'sources'
            # Conservative: all registry records must be healthy even for abstention.
            verified = sources.verify_sources(owned_registry, source_root)
            result['source_verification'] = {
                'status': 'BYTES_VERIFIED', 'registry_sha256': owned_registry.sha256,
                'sources': [b.source for b in verified.bindings]}
            reasons, selected = _blockers(owned.program, owned_request, owned_registry)
            result['blockers'] = reasons
            if reasons:
                result['feasibility'] = 'UNSATISFIABLE'
            else:
                # Demonstrate lowerability with existing rules; no evaluator.
                frontend.compile_source(owned.program.to_json(), context=owned_registry.context,
                    bindings=tuple(b for b in verified.bindings if b.source in selected))
                result['feasibility'] = 'SATISFIABLE'
        phase = 'proposal'
        proposal = proposals.validate_proposal(proposal_json, owned_request,
                                              registry=owned_registry, source_root=source_root)
        result['proposal'] = proposal
        if proposal['status'] in ('REJECTED', 'OPERATIONAL_FAILURE'):
            result['status'] = proposal['status']
        elif result['confirmation'] != 'HOST_PIN_MATCHED':
            result['status'] = 'UNCONFIRMED'
        elif proposal['status'] == 'ABSTAINED':
            result['status'] = ('CORRECT_ABSTENTION' if result['feasibility'] == 'UNSATISFIABLE'
                                else 'UNNECESSARY_ABSTENTION')
        elif result['feasibility'] == 'UNSATISFIABLE':
            result['status'] = 'MISMATCH'
            result['differences'] = [{'code': 'REQUIRED_ABSTENTION', 'field': 'decision'}]
        else:
            actual = frontend.SourceProgram.from_json(proposal['candidate_source'])
            result['differences'] = _differences(owned.program, actual)
            result['status'] = 'MISMATCH' if result['differences'] else 'MATCH'
    except (WorkbenchError, frontend.FrontendError, OSError, TypeError, ValueError) as exc:
        result['status'] = 'INVALID_INTENT' if phase == 'intent' else 'OPERATIONAL_FAILURE'
        result['diagnostic'] = proposals._diagnostic(exc)
    return result


__all__ = ('IntentSpec', 'draft_intent', 'check_intent', 'INTENT_SCHEMA', 'RESULT_SCHEMA')
