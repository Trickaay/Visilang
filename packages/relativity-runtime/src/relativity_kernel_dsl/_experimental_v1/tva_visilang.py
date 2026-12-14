"""Exact TVA scalar-message semantics and a narrow typed pictographic JSON codec.

This implements ``visilang.tva-message.v1`` only, not screenshot recognition or
the complete VisiLang language. Canonical program objects have the separate
``tva.message-int.v1`` schema. No Unicode normalization or glyph aliases apply.

Executable bounds: at most 1,000,000 edges, identifiers in [0, 2**31 - 1],
and scalar values in [-2**63, 2**63 - 1]. Repeated source IDs retain their
multiplicity but must name the same scalar value; eligibility and polarity
remain edge-specific. Edge IDs are unique. Aggregated integers are unbounded.
JSON text is UTF-8, at most 64 MiB, with no duplicate keys or floating numbers.
These input limits are not an OS memory or execution-resource sandbox.
"""

from __future__ import annotations

from dataclasses import dataclass
import json


TOKEN_SCHEMA = "visilang.tva-message.v1"
PROGRAM_SCHEMA = "tva.message-int.v1"
MAX_EDGES = 1_000_000
MAX_IDENTIFIER = 2**31 - 1
MIN_VALUE = -(2**63)
MAX_VALUE = 2**63 - 1
MAX_JSON_BYTES = 64 * 1024 * 1024

_DOCUMENT_FIELDS = frozenset(("schema", "destination", "edges"))
_EDGE_FIELDS = frozenset(("id", "source", "eligibility", "polarity", "value"))
_POLARITY_GLYPHS = {-1: "⊖", 0: "?", 1: "⊕"}
_GLYPH_POLARITIES = {"⊖": -1, "?": 0, "⊕": 1}
_ELIGIBILITY_GLYPHS = {False: "×", True: "✓"}
_GLYPH_ELIGIBILITIES = {"×": False, "✓": True}


class ValidationError(ValueError):
    """Input does not conform to the bounded executable profile."""


@dataclass(frozen=True)
class Edge:
    id: int
    source: int
    eligible: bool
    polarity: int
    value: int

    def __post_init__(self):
        _validate_edge(self)


@dataclass(frozen=True)
class Program:
    destination: int
    edges: tuple[Edge, ...]

    def __post_init__(self):
        # Copy list input so caller mutation cannot change the frozen program.
        # Do not consume arbitrary iterables, which may be unbounded or active.
        if type(self.edges) not in (tuple, list):
            raise ValidationError("edges must be a list or tuple of Edge objects")
        if len(self.edges) > MAX_EDGES:
            raise ValidationError("too many edges")
        object.__setattr__(self, "edges", tuple(self.edges))
        validate(self)


def _integer(value, name, minimum, maximum):
    if type(value) is not int:
        raise ValidationError(f"{name} must be an integer, not a Boolean or coercible value")
    if not minimum <= value <= maximum:
        raise ValidationError(f"{name} is outside executable bounds")


def _validate_edge(edge):
    if type(edge) is not Edge:
        raise ValidationError("each edge must be an Edge object")
    _integer(edge.id, "edge.id", 0, MAX_IDENTIFIER)
    _integer(edge.source, "edge.source", 0, MAX_IDENTIFIER)
    if type(edge.eligible) is not bool:
        raise ValidationError("edge.eligible must be a Boolean")
    _integer(edge.polarity, "edge.polarity", -1, 1)
    _integer(edge.value, "edge.value", MIN_VALUE, MAX_VALUE)


def validate(program: Program) -> None:
    """Return None for a valid Program; otherwise raise ValidationError.

    Constructors perform the same validation. Public consumers revalidate so
    even objects modified by bypassing frozen-dataclass protections are checked.
    """
    if type(program) is not Program:
        raise ValidationError("program must be a Program object")
    _integer(program.destination, "destination", 0, MAX_IDENTIFIER)
    if type(program.edges) is not tuple:
        raise ValidationError("program.edges must be an immutable tuple")
    if len(program.edges) > MAX_EDGES:
        raise ValidationError("too many edges")
    ids = set()
    source_values = {}
    for edge in program.edges:
        _validate_edge(edge)
        if edge.id in ids:
            raise ValidationError("duplicate edge id")
        ids.add(edge.id)
        if edge.source in source_values and source_values[edge.source] != edge.value:
            raise ValidationError("repeated source has conflicting scalar values")
        source_values[edge.source] = edge.value


def encode(program: Program) -> dict:
    """Return a detached typed-token document, preserving exact edge order."""
    validate(program)
    return {
        "schema": TOKEN_SCHEMA,
        "destination": program.destination,
        "edges": [
            {
                "id": edge.id,
                "source": edge.source,
                "eligibility": _ELIGIBILITY_GLYPHS[edge.eligible],
                "polarity": _POLARITY_GLYPHS[edge.polarity],
                "value": edge.value,
            }
            for edge in program.edges
        ],
    }


def _fields(document, expected, name):
    if type(document) is not dict:
        raise ValidationError(f"{name} must be a JSON object")
    if any(type(key) is not str for key in document):
        raise ValidationError(f"{name} field names must be strings")
    if frozenset(document) != expected:
        raise ValidationError(f"{name} has missing or extra fields")


def _glyph(value, mapping, name):
    if type(value) is not str or value not in mapping:
        raise ValidationError(f"invalid exact {name} glyph")
    return mapping[value]


def decode(document: dict) -> Program:
    """Validate and decode a typed-token object without modifying its input.

    Use loads for raw JSON: duplicate keys cannot be recovered from an already
    constructed Python dictionary and are rejected at the JSON parsing layer.
    """
    _fields(document, _DOCUMENT_FIELDS, "document")
    if type(document["schema"]) is not str or document["schema"] != TOKEN_SCHEMA:
        raise ValidationError("unknown token schema")
    _integer(document["destination"], "destination", 0, MAX_IDENTIFIER)
    tokens = document["edges"]
    if type(tokens) is not list:
        raise ValidationError("edges must be a JSON array")
    if len(tokens) > MAX_EDGES:
        raise ValidationError("too many edges")
    edges = []
    for token in tokens:
        _fields(token, _EDGE_FIELDS, "edge")
        edges.append(Edge(
            id=token["id"],
            source=token["source"],
            eligible=_glyph(token["eligibility"], _GLYPH_ELIGIBILITIES, "eligibility"),
            polarity=_glyph(token["polarity"], _GLYPH_POLARITIES, "polarity"),
            value=token["value"],
        ))
    return Program(document["destination"], tuple(edges))


def aggregate(program: Program) -> tuple[int, int]:
    """Return exact (total, count); unknown or ineligible edges add (0, 0).

    A normalized value is the rational total / max(count, 1). No floating-point
    division or averaging of chunk means is performed here.
    """
    validate(program)
    total = 0
    count = 0
    for edge in program.edges:
        if edge.eligible and edge.polarity != 0:
            total += edge.polarity * edge.value
            count += 1
    return total, count


def canonical_program(program: Program) -> dict:
    """Return a detached ordinary representation with numeric polarity."""
    validate(program)
    return {
        "schema": PROGRAM_SCHEMA,
        "destination": program.destination,
        "edges": [
            {
                "id": edge.id,
                "source": edge.source,
                "eligible": edge.eligible,
                "polarity": edge.polarity,
                "value": edge.value,
            }
            for edge in program.edges
        ],
    }


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValidationError("duplicate JSON object key")
        result[key] = value
    return result


def _parse_integer(text):
    # The largest profile number is signed64 (at most 20 characters). This
    # avoids accepting giant integers before field-level validation occurs.
    if len(text) > 20:
        raise ValidationError("JSON integer exceeds profile bounds")
    return int(text)


def _reject_noninteger_number(text):
    raise ValidationError("JSON numbers must be integers; floats and nonfinite values are forbidden")


def loads(data: str | bytes) -> Program:
    """Parse at most 64 MiB of strict UTF-8 JSON and decode the profile."""
    if type(data) not in (str, bytes):
        raise ValidationError("JSON input must be str or bytes")
    if len(data) > MAX_JSON_BYTES:
        raise ValidationError("JSON exceeds 64 MiB")
    try:
        if type(data) is bytes:
            text = data.decode("utf-8")
        else:
            if len(data.encode("utf-8")) > MAX_JSON_BYTES:
                raise ValidationError("JSON exceeds 64 MiB")
            text = data
        document = json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_int=_parse_integer,
            parse_float=_reject_noninteger_number,
            parse_constant=_reject_noninteger_number,
        )
    except (UnicodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValidationError("malformed UTF-8 JSON") from exc
    return decode(document)


def dumps(program: Program) -> str:
    """Serialize tokens deterministically as compact UTF-8-compatible JSON.

    This is a serialization convention for this profile, not a cryptographic
    canonicalization standard, authentication mechanism or signature.
    """
    text = json.dumps(encode(program), ensure_ascii=False, allow_nan=False,
                      sort_keys=True, separators=(",", ":"))
    if len(text.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValidationError("JSON exceeds 64 MiB")
    return text
