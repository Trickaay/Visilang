"""Exact private frontend for ADR-0017 SegmentedReduce Contract Slices 1-2."""
from __future__ import annotations

from dataclasses import dataclass
import re


_PROFILE = ("poc0", "segmented_reduce_csr_f64_add_source_v1")
_CANONICAL_SOURCE = """\
field contributions: f64[]
field segment_offsets: u32[]
field segment_sums: f64[]

kernel fmm_segmented_sum_v1(value_count: u32, segment_count: u32):
    segmented_reduce input=contributions offsets=segment_offsets output=segment_sums value_count=value_count segment_count=segment_count type=f64 operator=add identity=0.0 layout=csr_offsets scope=dispatch order=source empty=identity
"""
_STATEMENT_WORDS = (
    ("input", "contributions"),
    ("offsets", "segment_offsets"),
    ("output", "segment_sums"),
    ("value_count", "value_count"),
    ("segment_count", "segment_count"),
    ("type", "f64"),
    ("operator", "add"),
    ("identity", "0.0"),
    ("layout", "csr_offsets"),
    ("scope", "dispatch"),
    ("order", "source"),
    ("empty", "identity"),
)
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_FIELD_CONTRACT = (
    ("contributions", "f64[]"),
    ("segment_offsets", "u32[]"),
    ("segment_sums", "f64[]"),
)


@dataclass(frozen=True, slots=True)
class SegmentedReduceDiagnostic:
    code: str
    message: str
    line: int | None = None


class SegmentedReduceFrontendError(ValueError):
    def __init__(self, diagnostics: tuple[SegmentedReduceDiagnostic, ...]):
        if type(diagnostics) is not tuple or not diagnostics or any(
                type(item) is not SegmentedReduceDiagnostic for item in diagnostics):
            raise TypeError("diagnostics must be a non-empty exact tuple of SegmentedReduceDiagnostic")
        self.diagnostics = diagnostics
        first = diagnostics[0]
        location = f"line {first.line}: " if first.line is not None else ""
        super().__init__(f"{first.code}: {location}{first.message}")


@dataclass(frozen=True, slots=True)
class SegmentedReduceField:
    name: str
    type: str
    line: int


@dataclass(frozen=True, slots=True)
class SegmentedReduceParameter:
    name: str
    type: str


@dataclass(frozen=True, slots=True)
class SegmentedReduceStatement:
    line: int
    words: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class SegmentedReduceEntry:
    name: str
    line: int
    parameters: tuple[SegmentedReduceParameter, ...]
    statement: SegmentedReduceStatement


@dataclass(frozen=True, slots=True)
class SegmentedReduceSyntax:
    source_id: str
    profile: tuple[str, str]
    fields: tuple[SegmentedReduceField, ...]
    entries: tuple[SegmentedReduceEntry, ...]


def _stable_source_id(value: object) -> bool:
    return (
        type(value) is str
        and bool(value)
        and "\x00" not in value
        and not value.startswith(("/", "\\"))
        and re.match(r"^[A-Za-z]:", value) is None
        and ".." not in value.replace("\\", "/").split("/")
    )


def _fail(code: str, message: str, line: int | None = None) -> None:
    raise SegmentedReduceFrontendError((SegmentedReduceDiagnostic(code, message, line),))


def parse_segmented_reduce_v1(source: str, *, source_id: str) -> SegmentedReduceSyntax:
    """Parse the exact ADR-0017 source shape with stable fail-closed diagnostics."""
    if type(source) is not str or not source:
        _fail("SRD001", "source must be an exact non-empty str")
    if not _stable_source_id(source_id):
        _fail("SRD001", "source_id must be a stable relative identifier")

    nonblank = [(line, text) for line, text in enumerate(source.splitlines(), 1) if text.strip()]
    field_lines = [(line, text) for line, text in nonblank if text.startswith("field ")]
    kernel_lines = [(line, text) for line, text in nonblank if text.startswith("kernel ")]

    if len(field_lines) != 3:
        if len(nonblank) == 5 and len(field_lines) == 2:
            bad_line = next(line for line, text in nonblank[:3] if not text.startswith("field "))
            _fail("SRD002", "malformed mandatory field declaration", bad_line)
        _fail("SRD003", "SegmentedReduce-v1 requires exactly three field declarations")
    if len(kernel_lines) != 1:
        if len(kernel_lines) == 0 and len(nonblank) == 5 and nonblank[3][1].startswith("entry "):
            _fail("SRD002", "malformed mandatory kernel declaration", nonblank[3][0])
        _fail("SRD004", "SegmentedReduce-v1 requires exactly one kernel entry")
    if len(nonblank) != 5:
        _fail(
            "SRD004",
            "SegmentedReduce-v1 forbids helpers, extra statements, loops, Scan, Reduce, Compact, atomics, barriers, stores, and fragments",
        )
    if field_lines != nonblank[:3] or kernel_lines[0] != nonblank[3]:
        _fail("SRD002", "SegmentedReduce-v1 mandatory declarations are reordered")

    diagnostics: list[SegmentedReduceDiagnostic] = []
    field_pattern = re.compile(rf"^field\s+({_IDENT})\s*:\s*(\S+)$")
    fields: list[SegmentedReduceField] = []
    for index, (line, text) in enumerate(field_lines):
        match = field_pattern.fullmatch(text)
        if match is None:
            _fail("SRD002", "malformed mandatory field declaration", line)
        name, type_text = match.groups()
        if (name, type_text) != _FIELD_CONTRACT[index]:
            diagnostics.append(SegmentedReduceDiagnostic(
                "SRD003",
                "SegmentedReduce-v1 fields require exact canonical names, order, and rank-1 types f64[]/u32[]/f64[]",
                line,
            ))
        fields.append(SegmentedReduceField(name, type_text, line))

    kernel_line, kernel_text = kernel_lines[0]
    kernel = re.fullmatch(rf"kernel\s+({_IDENT})\((.*)\):", kernel_text)
    if kernel is None:
        _fail("SRD002", "malformed mandatory kernel declaration", kernel_line)
    entry_name, parameters_text = kernel.groups()
    if entry_name != "fmm_segmented_sum_v1":
        diagnostics.append(SegmentedReduceDiagnostic(
            "SRD004", "SegmentedReduce-v1 requires the canonical sole kernel entry", kernel_line
        ))
    parameter_match = re.fullmatch(
        rf"({_IDENT}):\s*({_IDENT}),\s*({_IDENT}):\s*({_IDENT})", parameters_text
    )
    if parameter_match is None:
        _fail("SRD005", "SegmentedReduce-v1 requires exactly two direct u32 count parameters", kernel_line)
    if parameter_match.groups() != ("value_count", "u32", "segment_count", "u32"):
        diagnostics.append(SegmentedReduceDiagnostic(
            "SRD005",
            "SegmentedReduce-v1 parameters must be exactly value_count: u32, segment_count: u32",
            kernel_line,
        ))

    statement_line, statement_text = nonblank[4]
    if (not statement_text.startswith("    ") or statement_text.startswith("     ") or
            statement_text.startswith("\t")):
        _fail("SRD002", "SegmentedReduce-v1 statement requires exactly four spaces of indentation", statement_line)
    tokens = statement_text[4:].split()
    if not tokens or tokens[0] != "segmented_reduce":
        _fail("SRD007", "SegmentedReduce-v1 requires exact segmented_reduce primitive spelling", statement_line)
    expected_keys = tuple(key for key, _ in _STATEMENT_WORDS)
    if len(tokens) != 1 + len(expected_keys):
        _fail("SRD002", "malformed or missing SegmentedReduce-v1 mandatory words", statement_line)
    assignments: dict[str, str] = {}
    for token, expected_key in zip(tokens[1:], expected_keys):
        if "=" not in token:
            _fail("SRD002", "malformed SegmentedReduce-v1 mandatory assignment", statement_line)
        key, value = token.split("=", 1)
        if key != expected_key:
            _fail("SRD002", "SegmentedReduce-v1 mandatory words must remain in canonical order", statement_line)
        assignments[key] = value

    if (assignments["value_count"], assignments["segment_count"]) != ("value_count", "segment_count"):
        diagnostics.append(SegmentedReduceDiagnostic(
            "SRD005", "SegmentedReduce-v1 counts must directly name the two canonical u32 parameters", statement_line
        ))
    roles = tuple(assignments[key] for key in ("input", "offsets", "output"))
    if roles != ("contributions", "segment_offsets", "segment_sums") or len(set(roles)) != 3:
        diagnostics.append(SegmentedReduceDiagnostic(
            "SRD006", "SegmentedReduce-v1 resource roles must be distinct canonical declared fields", statement_line
        ))
    if (assignments["type"], assignments["operator"], assignments["identity"]) != ("f64", "add", "0.0"):
        diagnostics.append(SegmentedReduceDiagnostic(
            "SRD008", "SegmentedReduce-v1 requires type=f64, operator=add, identity=0.0", statement_line
        ))
    if (assignments["layout"], assignments["scope"], assignments["order"], assignments["empty"]) != (
            "csr_offsets", "dispatch", "source", "identity"):
        diagnostics.append(SegmentedReduceDiagnostic(
            "SRD009", "SegmentedReduce-v1 requires layout=csr_offsets, scope=dispatch, order=source, empty=identity",
            statement_line,
        ))
    if diagnostics:
        ordered = sorted(diagnostics, key=lambda item: (item.code, item.line or 0, item.message))
        unique: list[SegmentedReduceDiagnostic] = []
        seen_codes: set[str] = set()
        for diagnostic in ordered:
            if diagnostic.code not in seen_codes:
                unique.append(diagnostic)
                seen_codes.add(diagnostic.code)
        raise SegmentedReduceFrontendError(tuple(unique))

    parameters = (
        SegmentedReduceParameter("value_count", "u32"),
        SegmentedReduceParameter("segment_count", "u32"),
    )
    entry = SegmentedReduceEntry(
        "fmm_segmented_sum_v1",
        kernel_line,
        parameters,
        SegmentedReduceStatement(statement_line, _STATEMENT_WORDS),
    )
    return SegmentedReduceSyntax(source_id, _PROFILE, tuple(fields), (entry,))


__all__ = (
    "SegmentedReduceDiagnostic", "SegmentedReduceFrontendError", "SegmentedReduceSyntax",
    "parse_segmented_reduce_v1",
)
