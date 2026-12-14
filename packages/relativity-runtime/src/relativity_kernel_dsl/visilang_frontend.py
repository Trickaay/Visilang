"""Bounded declaration frontend; explicit host context, no evaluation or routing.

Lexical syntax is not semantic authority. This module lowers only the new
visilang.tva-source.v1 profile to the unchanged exact runtime candidate plan.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import re
import unicodedata

from .structured_runtime import Edge, Program, SourceBinding, StructuredPlan

DECLARATION_SCHEMA = 'visilang.declaration.v1'
SOURCE_SCHEMA = 'visilang.tva-source.v1'
CONTEXT_SCHEMA = 'visilang.tva-context.v1'
MAX_SURFACE_BYTES = 4096
MAX_COMPONENT_BYTES = 512
MAX_JSON_BYTES = 1024 * 1024
MAX_EDGES = 4096
MAX_SYMBOLS = 1024
MAX_CANDIDATES = 8
MAX_IDENTIFIER = 2**31 - 1

# Frozen language-owned presentation tables from the supplied v0.2 prototype.
_SUB = {'₀': '0', '₁': '1', '₂': '2', '₃': '3', '₄': '4', '₅': '5', '₆': '6', '₇': '7', '₈': '8', '₉': '9', 'ₐ': 'a', 'ₑ': 'e', 'ₕ': 'h', 'ᵢ': 'i', 'ⱼ': 'j', 'ₖ': 'k', 'ₗ': 'l', 'ₘ': 'm', 'ₙ': 'n', 'ₒ': 'o', 'ₚ': 'p', 'ᵣ': 'r', 'ₛ': 's', 'ₜ': 't', 'ᵤ': 'u', 'ᵥ': 'v', 'ₓ': 'x'}
_SUP = {'⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4', '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9', 'ᵃ': 'a', 'ᵇ': 'b', 'ᶜ': 'c', 'ᵈ': 'd', 'ᵉ': 'e', 'ᶠ': 'f', 'ᵍ': 'g', 'ʰ': 'h', 'ⁱ': 'i', 'ʲ': 'j', 'ᵏ': 'k', 'ˡ': 'l', 'ᵐ': 'm', 'ⁿ': 'n', 'ᵒ': 'o', 'ᵖ': 'p', 'ʳ': 'r', 'ˢ': 's', 'ᵗ': 't', 'ᵘ': 'u', 'ᵛ': 'v', 'ʷ': 'w', 'ˣ': 'x', 'ʸ': 'y', 'ᶻ': 'z'}
_SUB_ENC = {v: k for k, v in _SUB.items()}
_SUP_ENC = {v: k for k, v in _SUP.items()}
_ALNUM = re.compile(r'[A-Za-z0-9]+')
_ELIGIBILITY = {'✓': True, '×': False}
_POLARITY = {'⊕': 1, '⊖': -1, '?': 0}


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str
    offset: int | None = None
    edge_id: int | None = None


class FrontendError(ValueError):
    def __init__(self, code, message, *, offset=None, edge_id=None, candidates=()):
        self.diagnostic = Diagnostic(code, message, offset, edge_id)
        self.candidates = tuple(candidates)
        super().__init__(f'{code}: {message}')


def _require(condition, code, message, **details):
    if not condition:
        raise FrontendError(code, message, **details)


def _text(value, cap, name):
    _require(type(value) is str and bool(value), 'INVALID_TEXT', f'{name} must be nonempty text')
    _require(len(value) <= cap, 'INPUT_LIMIT', f'{name} exceeds byte limit')
    try:
        size = len(value.encode('utf-8'))
    except UnicodeError as exc:
        raise FrontendError('INVALID_UTF8', f'{name} must be valid UTF-8') from exc
    _require(size <= cap, 'INPUT_LIMIT', f'{name} exceeds byte limit')
    return value


def _component(value):
    _text(value, MAX_COMPONENT_BYTES, 'component')
    _require(not any(unicodedata.category(ch) in ('Cc', 'Cf', 'Cs', 'Zl', 'Zp') for ch in value),
             'INVALID_CHARACTER', 'control, format and separator characters are forbidden')
    return value


def _identifier(value):
    _require(type(value) is int and 0 <= value <= MAX_IDENTIFIER,
             'INVALID_INTEGER', 'identifier must be an integer in 0..2^31-1')


def _dump(value):
    try:
        result = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
        _require(len(result.encode('utf-8')) <= MAX_JSON_BYTES, 'INPUT_LIMIT', 'canonical JSON exceeds byte limit')
        return result
    except (UnicodeError, TypeError, ValueError, RecursionError) as exc:
        if isinstance(exc, FrontendError):
            raise
        raise FrontendError('INVALID_JSON', 'not bounded UTF-8 JSON') from exc


def _input(data, cap=MAX_JSON_BYTES):
    _require(type(data) in (str, bytes), 'INVALID_TEXT', 'input must be str or bytes')
    _require(len(data) <= cap, 'INPUT_LIMIT', 'input exceeds byte limit')
    try:
        text = data.decode('utf-8') if type(data) is bytes else data
        _text(text, cap, 'input')
    except UnicodeError as exc:
        raise FrontendError('INVALID_UTF8', 'input must be strict UTF-8') from exc
    return text


def _load(data):
    text = _input(data)
    def unique(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, 'DUPLICATE_KEY', 'duplicate JSON key')
            result[key] = value
        return result
    def integer(value):
        _require(len(value) <= 20, 'INVALID_INTEGER', 'integer literal exceeds profile size')
        return int(value)
    def no_float(value):
        raise FrontendError('INVALID_INTEGER', 'floating-point JSON values are forbidden')
    try:
        return json.loads(text, object_pairs_hook=unique, parse_int=integer,
                          parse_float=no_float, parse_constant=no_float)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise FrontendError('INVALID_JSON', 'malformed source JSON') from exc


def _fields(value, expected):
    _require(type(value) is dict and set(value) == set(expected), 'INVALID_SCHEMA', 'missing or extra fields')


def _hash(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


@dataclass(frozen=True)
class Declaration:
    base: str
    suffix: str | None = None
    modifier: str | None = None

    def __post_init__(self):
        _component(self.base)
        for value in (self.suffix, self.modifier):
            if value is not None:
                _component(value)

    def to_dict(self):
        self.__post_init__()
        return {'schema': DECLARATION_SCHEMA, 'base': self.base,
                'suffix': self.suffix, 'modifier': self.modifier}

    def to_json(self):
        return _dump(self.to_dict())

    @classmethod
    def from_json(cls, data):
        value = _load(data)
        _fields(value, ('schema', 'base', 'suffix', 'modifier'))
        _require(value['schema'] == DECLARATION_SCHEMA, 'INVALID_SCHEMA', 'unsupported declaration profile')
        return cls(value['base'], value['suffix'], value['modifier'])


def _declaration(value):
    _require(type(value) is Declaration, 'INVALID_AST', 'expected exact Declaration')
    return Declaration(value.base, value.suffix, value.modifier)


@dataclass(frozen=True)
class ParsedDeclaration:
    declaration: Declaration
    surface: str
    mode: str


def _atom(text, offset):
    if offset < len(text) and text[offset] == '"':
        try:
            value, end = json.JSONDecoder().raw_decode(text, offset)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise FrontendError('SURFACE_SYNTAX', 'invalid quoted component', offset=offset) from exc
        _component(value)
        return value, end
    match = _ALNUM.match(text, offset)
    _require(match is not None, 'SURFACE_SYNTAX', 'expected ASCII alphanumeric or quoted component', offset=offset)
    return _component(match.group()), match.end()


def parse_declaration(data):
    """Consume one complete lexical declaration; no context or interpretation."""
    text = _input(data, MAX_SURFACE_BYTES)
    base, pos = _atom(text, 0)
    suffix = modifier = None
    mode = 'safe' if text.startswith('"') else 'plain'
    if pos < len(text) and text[pos] in '_^':
        mode = 'safe'
        for marker, kind in (('_{', 'suffix'), ('^{', 'modifier')):
            if text.startswith(marker, pos):
                value, end = _atom(text, pos + 2)
                _require(end < len(text) and text[end] == '}', 'SURFACE_SYNTAX', 'expected closing brace', offset=end)
                pos = end + 1
                if kind == 'suffix':
                    suffix = value
                else:
                    modifier = value
    elif pos < len(text) and not text.startswith('"'):
        mode = 'unicode'
        values = []
        while pos < len(text) and text[pos] in _SUB:
            values.append(_SUB[text[pos]])
            pos += 1
        suffix = ''.join(values) or None
        values = []
        while pos < len(text) and text[pos] in _SUP:
            values.append(_SUP[text[pos]])
            pos += 1
        modifier = ''.join(values) or None
    _require(pos == len(text), 'SURFACE_SYNTAX', 'unsupported or malformed declaration tail', offset=pos)
    return ParsedDeclaration(Declaration(base, suffix, modifier), text, mode)


def render_declaration(declaration, *, mode='safe'):
    value = _declaration(declaration)
    _require(type(mode) is str and mode in ('safe', 'unicode'), 'UNSUPPORTED_MODE', 'expected safe or unicode mode')
    if mode == 'unicode':
        _require(_ALNUM.fullmatch(value.base) is not None
                 and all(ch in _SUB_ENC for ch in value.suffix or '')
                 and all(ch in _SUP_ENC for ch in value.modifier or ''),
                 'UNREPRESENTABLE', 'declaration has no representation in the Unicode table profile')
        result = value.base + ''.join(_SUB_ENC[ch] for ch in value.suffix or '') + ''.join(_SUP_ENC[ch] for ch in value.modifier or '')
    else:
        def atom(part):
            return part if _ALNUM.fullmatch(part) else json.dumps(part, ensure_ascii=False)
        result = atom(value.base)
        if value.suffix is not None:
            result += '_{' + atom(value.suffix) + '}'
        if value.modifier is not None:
            result += '^{' + atom(value.modifier) + '}'
    _text(result, MAX_SURFACE_BYTES, 'rendered surface')
    return result


@dataclass(frozen=True)
class SymbolBinding:
    declaration: Declaration
    sources: tuple[int, ...]

    def __post_init__(self):
        object.__setattr__(self, 'declaration', _declaration(self.declaration))
        _require(type(self.sources) is tuple and len(self.sources) <= MAX_CANDIDATES,
                 'CONTEXT_LIMIT', 'sources must be a bounded tuple')
        for source in self.sources:
            _identifier(source)
        _require(len(set(self.sources)) == len(self.sources), 'DUPLICATE_SOURCE', 'duplicate candidate source')
        object.__setattr__(self, 'sources', tuple(sorted(self.sources)))


@dataclass(frozen=True)
class Context:
    context_id: str
    revision: str
    destination: int
    symbols: tuple[SymbolBinding, ...]

    def __post_init__(self):
        _component(self.context_id)
        _component(self.revision)
        _identifier(self.destination)
        _require(type(self.symbols) is tuple and len(self.symbols) <= MAX_SYMBOLS,
                 'CONTEXT_LIMIT', 'symbols must be a bounded tuple')
        snapshot, seen, size = [], set(), 0
        for item in self.symbols:
            _require(type(item) is SymbolBinding, 'INVALID_CONTEXT', 'expected SymbolBinding')
            item = SymbolBinding(item.declaration, item.sources)
            key = item.declaration.to_json()
            _require(key not in seen, 'DUPLICATE_SYMBOL', 'duplicate lexical key in context')
            seen.add(key)
            size += len(key.encode('utf-8')) + len(_dump(item.sources).encode('utf-8')) + 64
            _require(size <= MAX_JSON_BYTES, 'CONTEXT_LIMIT', 'context exceeds byte limit')
            snapshot.append(item)
        object.__setattr__(self, 'symbols', tuple(sorted(snapshot, key=lambda x: x.declaration.to_json())))
        _dump(_context_dict(self))


def _context_dict(context):
    return {'schema': CONTEXT_SCHEMA, 'id': context.context_id, 'revision': context.revision,
            'destination': context.destination,
            'symbols': [{'declaration': x.declaration.to_dict(), 'sources': list(x.sources)} for x in context.symbols]}


def _context(value):
    _require(type(value) is Context, 'INVALID_CONTEXT', 'expected caller-owned Context')
    return Context(value.context_id, value.revision, value.destination, value.symbols)


@dataclass(frozen=True)
class Resolution:
    status: str
    candidates: tuple[int, ...]


def _resolution(declaration, mapping):
    candidates = mapping.get(declaration.to_json(), ())
    return Resolution('UNRESOLVED' if not candidates else 'RESOLVED' if len(candidates) == 1 else 'AMBIGUOUS', candidates)


def resolve(declaration, *, context):
    """Keep all unranked candidates; never guess a meaning or evaluate."""
    declaration, context = _declaration(declaration), _context(context)
    return _resolution(declaration, {x.declaration.to_json(): x.sources for x in context.symbols})


@dataclass(frozen=True)
class SourceEdge:
    id: int
    source: str
    eligible: bool
    polarity: int

    def __post_init__(self):
        _identifier(self.id)
        _require(type(self.source) is str, 'INVALID_TEXT', 'edge source must be text')
        parse_declaration(self.source)
        _require(type(self.eligible) is bool, 'INVALID_ELIGIBILITY', 'eligibility must be Boolean')
        _require(type(self.polarity) is int and self.polarity in (-1, 0, 1),
                 'INVALID_POLARITY', 'polarity must be exactly -1, 0 or 1')


@dataclass(frozen=True)
class SourceProgram:
    destination: int
    context_id: str
    context_revision: str
    edges: tuple[SourceEdge, ...]

    def __post_init__(self):
        _identifier(self.destination)
        _component(self.context_id)
        _component(self.context_revision)
        _require(type(self.edges) is tuple and len(self.edges) <= MAX_EDGES,
                 'EDGE_LIMIT', 'edges must be a bounded immutable tuple')
        snapshot, seen = [], set()
        for edge in self.edges:
            _require(type(edge) is SourceEdge, 'INVALID_EDGE', 'expected exact SourceEdge')
            edge = SourceEdge(edge.id, edge.source, edge.eligible, edge.polarity)
            _require(edge.id not in seen, 'DUPLICATE_EDGE', 'duplicate edge ID', edge_id=edge.id)
            seen.add(edge.id)
            snapshot.append(edge)
        object.__setattr__(self, 'edges', tuple(snapshot))

    def to_dict(self):
        # Validate an owned copy without mutating a caller object, including when
        # a caller has bypassed frozen dataclass protections.
        value = SourceProgram(self.destination, self.context_id, self.context_revision, self.edges)
        return {'schema': SOURCE_SCHEMA,
                'context': {'id': value.context_id, 'revision': value.context_revision},
                'destination': value.destination,
                'edges': [{'id': edge.id, 'source': edge.source,
                           'eligibility': '✓' if edge.eligible else '×',
                           'polarity': {1: '⊕', -1: '⊖', 0: '?'}[edge.polarity]} for edge in value.edges]}

    def to_json(self):
        return _dump(self.to_dict())

    @classmethod
    def from_json(cls, data):
        value = _load(data)
        _fields(value, ('schema', 'context', 'destination', 'edges'))
        _require(value['schema'] == SOURCE_SCHEMA, 'INVALID_SCHEMA', 'unsupported source profile')
        _fields(value['context'], ('id', 'revision'))
        _require(type(value['edges']) is list and len(value['edges']) <= MAX_EDGES,
                 'EDGE_LIMIT', 'edges must be a bounded JSON array')
        edges = []
        for item in value['edges']:
            _fields(item, ('id', 'source', 'eligibility', 'polarity'))
            _require(type(item['eligibility']) is str and item['eligibility'] in _ELIGIBILITY,
                     'INVALID_ELIGIBILITY', 'expected exact eligibility glyph')
            _require(type(item['polarity']) is str and item['polarity'] in _POLARITY,
                     'INVALID_POLARITY', 'expected exact polarity glyph')
            edges.append(SourceEdge(item['id'], item['source'], _ELIGIBILITY[item['eligibility']], _POLARITY[item['polarity']]))
        return cls(value['destination'], value['context']['id'], value['context']['revision'], tuple(edges))


@dataclass(frozen=True)
class EdgeResolution:
    edge_id: int
    declaration: Declaration
    source: int


@dataclass(frozen=True)
class FrontendReceipt:
    source_sha256: str
    ast_sha256: str
    context_sha256: str
    bindings_sha256: str
    program_sha256: str
    schema: str = 'relativity.visilang-frontend-receipt/v1'
    frontend_profile: str = SOURCE_SCHEMA
    context_profile: str = CONTEXT_SCHEMA
    parser_version: str = '1'
    status: str = 'CANDIDATE'
    execution: str = 'NOT_RUN'
    proof_check_status: str = 'NOT_RUN'
    provenance_claim: str = 'CALLER_SUPPLIED_NOT_ATTESTED'

    def __post_init__(self):
        for value in (self.source_sha256, self.ast_sha256, self.context_sha256,
                      self.bindings_sha256, self.program_sha256):
            _require(type(value) is str and re.fullmatch(r'[0-9a-f]{64}', value) is not None,
                     'INVALID_RECEIPT', 'receipt digest must be lowercase SHA-256')
        fixed = {'schema': 'relativity.visilang-frontend-receipt/v1',
                 'frontend_profile': SOURCE_SCHEMA, 'context_profile': CONTEXT_SCHEMA,
                 'parser_version': '1', 'status': 'CANDIDATE', 'execution': 'NOT_RUN',
                 'proof_check_status': 'NOT_RUN', 'provenance_claim': 'CALLER_SUPPLIED_NOT_ATTESTED'}
        for name, expected in fixed.items():
            _require(type(getattr(self, name)) is str and getattr(self, name) == expected,
                     'INVALID_RECEIPT', 'unsupported frontend receipt claim')

    def to_json(self):
        self.__post_init__()
        return _dump(asdict(self))


@dataclass(frozen=True)
class CompiledProgram:
    plan: StructuredPlan
    bindings: tuple[SourceBinding, ...]
    resolutions: tuple[EdgeResolution, ...]
    receipt: FrontendReceipt
    source: str


def _bindings(values, expected):
    _require(type(values) is tuple and len(values) <= MAX_EDGES,
             'INVALID_BINDINGS', 'bindings must be a bounded immutable tuple')
    result, identities = {}, set()
    for value in values:
        _require(type(value) is SourceBinding, 'INVALID_BINDINGS', 'expected existing SourceBinding records')
        try:
            value = SourceBinding(**asdict(value))
        except (ValueError, TypeError) as exc:
            raise FrontendError('INVALID_BINDINGS', 'invalid host binding') from exc
        _require(value.source not in result and value.source_id not in identities,
                 'DUPLICATE_BINDING', 'duplicate source integer or host identity')
        result[value.source] = value
        identities.add(value.source_id)
    _require(set(result) == expected, 'SOURCE_SET_MISMATCH', 'host bindings must exactly cover resolved sources')
    # Binding hashing matches the unchanged runtime's sorted canonical list.
    snapshot = tuple(result[key] for key in sorted(result))
    _dump([asdict(value) for value in snapshot])
    return snapshot, result


def compile_source(data, *, context, bindings):
    """Lower a fully resolved candidate, without aggregation or state effects.

    The declared destination and context version must match the explicit host
    context. Every scalar and eligibility ceiling comes from independent host
    bindings. A successful lowering does not attest meaning, evidence or truth.
    """
    source = _input(data)
    program = SourceProgram.from_json(source)
    context = _context(context)
    _require((program.context_id, program.context_revision) == (context.context_id, context.revision),
             'CONTEXT_MISMATCH', 'source context identity/revision differs from host context')
    _require(program.destination == context.destination, 'DESTINATION_MISMATCH', 'destination not admitted by host context')
    mapping = {item.declaration.to_json(): item.sources for item in context.symbols}
    resolutions, ast_edges = [], []
    for edge in program.edges:
        declaration = parse_declaration(edge.source).declaration
        resolution = _resolution(declaration, mapping)
        _require(resolution.status == 'RESOLVED', resolution.status,
                 'source declaration must have exactly one host-context meaning',
                 edge_id=edge.id, candidates=resolution.candidates)
        resolutions.append(EdgeResolution(edge.id, declaration, resolution.candidates[0]))
        ast_edges.append({'id': edge.id, 'source': declaration.to_dict(),
                          'eligible': edge.eligible, 'polarity': edge.polarity})
    snapshot, by_source = _bindings(bindings, {item.source for item in resolutions})
    edges = []
    for edge, resolution in zip(program.edges, resolutions):
        binding = by_source[resolution.source]
        _require(not edge.eligible or binding.eligible, 'INELIGIBLE_SOURCE',
                 'source request cannot increase host eligibility', edge_id=edge.id)
        edges.append(Edge(edge.id, binding.source, edge.eligible, edge.polarity, binding.value))
    plan = StructuredPlan(Program(program.destination, tuple(edges)))
    ast = {'schema': 'visilang.tva-source-ast.v1',
           'context': {'id': program.context_id, 'revision': program.context_revision},
           'destination': program.destination, 'edges': ast_edges}
    receipt = FrontendReceipt(_hash(source), _hash(_dump(ast)), _hash(_dump(_context_dict(context))),
                              _hash(_dump([asdict(value) for value in snapshot])), _hash(plan.to_json()))
    return CompiledProgram(plan, snapshot, tuple(resolutions), receipt, source)


__all__ = ('Declaration', 'ParsedDeclaration', 'parse_declaration', 'render_declaration',
           'SymbolBinding', 'Context', 'Resolution', 'resolve', 'SourceEdge', 'SourceProgram',
           'EdgeResolution', 'FrontendReceipt', 'CompiledProgram', 'compile_source',
           'Diagnostic', 'FrontendError', 'DECLARATION_SCHEMA', 'SOURCE_SCHEMA', 'CONTEXT_SCHEMA')
