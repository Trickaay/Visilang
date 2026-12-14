"""Inert VisiLang proposal declarations and deterministic host validation.

A proposal is never a registry, binding, evidence record or execution request.
This module has no DSPy dependency and never evaluates candidate programs.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import source_registry as sources
from . import visilang_frontend as frontend
from . import visilang_workbench as workbench
from ._workbench_io import WorkbenchError, digest, dumps, fields, loads, require, text

REQUEST_SCHEMA = 'relativity.visilang-proposal-request/v1'
PROPOSAL_SCHEMA = 'visilang.proposal.v1'
RESULT_SCHEMA = 'relativity.visilang-proposal-result/v1'
MAX_PROPOSAL_BYTES = 65536


@dataclass(frozen=True)
class ProposalRequest:
    task: str
    allowed_symbols: tuple[frontend.Declaration, ...]
    max_edges: int = 16
    allow_empty: bool = False

    def __post_init__(self):
        require(type(self.task) is str and bool(self.task.strip()), 'INVALID_REQUEST', 'task must be nonempty text')
        text(self.task, 8192)
        require(type(self.allowed_symbols) is tuple and len(self.allowed_symbols) <= 64,
                'INVALID_REQUEST', 'allowed symbols must be a bounded tuple')
        owned, seen = [], set()
        for symbol in self.allowed_symbols:
            require(type(symbol) is frontend.Declaration, 'INVALID_REQUEST', 'expected lexical Declaration')
            symbol = frontend.Declaration.from_json(symbol.to_json())
            key = symbol.to_json()
            require(key not in seen, 'INVALID_REQUEST', 'duplicate allowed lexical symbol')
            seen.add(key)
            owned.append(symbol)
        object.__setattr__(self, 'allowed_symbols', tuple(owned))
        require(type(self.max_edges) is int and 1 <= self.max_edges <= 256,
                'INVALID_REQUEST', 'max_edges must be an integer in 1..256')
        require(type(self.allow_empty) is bool, 'INVALID_REQUEST', 'allow_empty must be Boolean')

    def to_json(self):
        snapshot = ProposalRequest(self.task, self.allowed_symbols, self.max_edges, self.allow_empty)
        return dumps({'schema': REQUEST_SCHEMA, 'task': snapshot.task,
                      'allowed_symbols': [symbol.to_dict() for symbol in snapshot.allowed_symbols],
                      'max_edges': snapshot.max_edges, 'allow_empty': snapshot.allow_empty})

    @classmethod
    def from_json(cls, data):
        doc = loads(data)
        fields(doc, ('schema', 'task', 'allowed_symbols', 'max_edges', 'allow_empty'))
        require(doc['schema'] == REQUEST_SCHEMA, 'INVALID_SCHEMA', 'unsupported proposal request schema')
        require(type(doc['allowed_symbols']) is list and len(doc['allowed_symbols']) <= 64,
                'INVALID_REQUEST', 'allowed symbols must be a bounded array')
        return cls(doc['task'], tuple(frontend.Declaration.from_json(dumps(x)) for x in doc['allowed_symbols']),
                   doc['max_edges'], doc['allow_empty'])


def _prepare(request, registry):
    require(type(request) is ProposalRequest, 'INVALID_REQUEST', 'expected host ProposalRequest')
    request = ProposalRequest.from_json(request.to_json())
    require(type(registry) is sources.Registry, 'INVALID_REGISTRY', 'expected independently pinned host registry')
    registry = sources.load_registry(registry.raw, expected_sha256=registry.sha256)
    _, context, entries = registry.validated()
    mapping = {symbol.declaration.to_json(): symbol.sources for symbol in context.symbols}
    eligibility = {entry.source: entry.eligible for entry in entries}
    catalog = []
    for symbol in request.allowed_symbols:
        key = symbol.to_json()
        require(key in mapping, 'UNREGISTERED_SYMBOL', 'host selected a symbol absent from pinned context')
        candidates = mapping[key]
        catalog.append({'declaration': symbol.to_dict(), 'safe': frontend.render_declaration(symbol),
                        'resolution': 'UNRESOLVED' if not candidates else 'RESOLVED' if len(candidates) == 1 else 'AMBIGUOUS',
                        'candidate_count': len(candidates),
                        'eligibility_ceilings': [eligibility[source] for source in candidates]})
    constraints = {'source_schema': frontend.SOURCE_SCHEMA,
                   'context': {'id': context.context_id, 'revision': context.revision},
                   'destination': context.destination, 'max_edges': request.max_edges,
                   'allow_empty': request.allow_empty}
    inputs = {'task': request.task, 'catalog_json': dumps(catalog), 'constraints_json': dumps(constraints)}
    return request, registry, inputs


def _diagnostic(exc):
    if isinstance(exc, WorkbenchError):
        return {'code': exc.code, 'message': exc.message, 'details': exc.details}
    if isinstance(exc, frontend.FrontendError):
        diagnostic = exc.diagnostic
        return {'code': diagnostic.code, 'message': diagnostic.message,
                'details': {'edge_id': diagnostic.edge_id, 'offset': diagnostic.offset,
                            'candidates': list(exc.candidates)}}
    return {'code': 'VALIDATION_FAILURE', 'message': 'validation failed without execution', 'details': {}}


def _result(request=None, registry=None, *, status, candidate=None, explanation='', compilation=None, diagnostic=None):
    return {'schema': RESULT_SCHEMA, 'status': status, 'execution': 'NOT_RUN', 'intent': 'NOT_ESTABLISHED',
            'request_sha256': digest(request.to_json().encode('utf-8')) if request is not None else None,
            'registry_sha256': registry.sha256 if registry is not None else None,
            'candidate_source': candidate, 'explanation': explanation,
            'compilation': compilation, 'diagnostic': diagnostic}


def validate_proposal(data, request, *, registry, source_root):
    """Validate a candidate under host authority; no evaluation or repair calls."""
    candidate, explanation, phase = None, '', 'preflight'
    owned_request = owned_registry = None
    try:
        owned_request, owned_registry, _ = _prepare(request, registry)
        phase = 'envelope'
        proposal = loads(data, MAX_PROPOSAL_BYTES)
        fields(proposal, ('schema', 'decision', 'source', 'explanation'))
        require(proposal['schema'] == PROPOSAL_SCHEMA, 'INVALID_SCHEMA', 'unsupported proposal schema')
        require(type(proposal['decision']) is str and proposal['decision'] in ('propose', 'abstain'),
                'INVALID_PROPOSAL', 'decision must be propose or abstain')
        require(type(proposal['source']) is str and type(proposal['explanation']) is str,
                'INVALID_PROPOSAL', 'proposal source and explanation must be strings')
        source = text(proposal['source'], MAX_PROPOSAL_BYTES)
        explanation = text(proposal['explanation'], 2048)
        if proposal['decision'] == 'abstain':
            require(source == '' and bool(explanation.strip()), 'INVALID_ABSTENTION', 'abstention requires empty source and a reason')
            return _result(owned_request, owned_registry, status='ABSTAINED', explanation=explanation)
        require(bool(source), 'INVALID_PROPOSAL', 'a proposed source must be nonempty')
        candidate = source
        phase = 'source'
        program = frontend.SourceProgram.from_json(candidate)
        require(len(program.edges) <= owned_request.max_edges, 'EDGE_BUDGET', 'candidate exceeds host edge limit')
        require(bool(program.edges) or owned_request.allow_empty, 'EMPTY_PROPOSAL', 'host did not allow an empty candidate')
        allowed = {symbol.to_json() for symbol in owned_request.allowed_symbols}
        for edge in program.edges:
            key = frontend.parse_declaration(edge.source).declaration.to_json()
            require(key in allowed, 'SYMBOL_NOT_ALLOWED', 'candidate refers outside the host-selected symbol subset', edge_id=edge.id)
        phase = 'compile'
        compilation = workbench.compile_registered(candidate, registry=owned_registry, source_root=source_root)
        return _result(owned_request, owned_registry, status='CANDIDATE_VALIDATED', candidate=candidate,
                       explanation=explanation, compilation=compilation)
    except (WorkbenchError, frontend.FrontendError) as exc:
        status = 'REJECTED'
        if phase == 'preflight' or (phase == 'compile' and isinstance(exc, WorkbenchError)
                                  and exc.code not in ('CONTEXT_MISMATCH', 'DESTINATION_MISMATCH', 'UNRESOLVED_PROGRAM')):
            status = 'OPERATIONAL_FAILURE'
        return _result(owned_request, owned_registry, status=status, candidate=candidate,
                       explanation=explanation, diagnostic=_diagnostic(exc))
    except (OSError, ValueError, TypeError) as exc:
        return _result(owned_request, owned_registry, status='OPERATIONAL_FAILURE', candidate=candidate,
                       explanation=explanation, diagnostic=_diagnostic(exc))


__all__ = ('ProposalRequest', 'validate_proposal', 'REQUEST_SCHEMA', 'PROPOSAL_SCHEMA', 'RESULT_SCHEMA')
