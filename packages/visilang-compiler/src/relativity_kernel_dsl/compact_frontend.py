"""Private parser for the single canonical Compact-v1 compiler tracer."""
from __future__ import annotations

from dataclasses import dataclass
import re

_PROFILE = ("poc0", "compact_region_u32_nonzero_v1")
_FIELD_NAMES = ("candidate_cell_ids", "occupancy", "active_cell_ids", "active_count")
_ENTRY_NAME = "fmm_leaf_active_cells_compact_v1"
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"


@dataclass(frozen=True, slots=True)
class CompactDiagnostic:
    code: str
    message: str
    line: int | None = None


class CompactFrontendError(ValueError):
    def __init__(self, diagnostics: tuple[CompactDiagnostic, ...]):
        if type(diagnostics) is not tuple or not diagnostics or any(
                type(item) is not CompactDiagnostic for item in diagnostics):
            raise TypeError("diagnostics must be a non-empty exact tuple of CompactDiagnostic")
        self.diagnostics = diagnostics
        first = diagnostics[0]
        location = f"line {first.line}: " if first.line is not None else ""
        super().__init__(f"{first.code}: {location}{first.message}")


@dataclass(frozen=True, slots=True)
class CompactField:
    name: str
    line: int


@dataclass(frozen=True, slots=True)
class CompactParameter:
    name: str
    type: str


@dataclass(frozen=True, slots=True)
class CompactStatement:
    line: int
    input_name: str
    selector_name: str
    output_name: str
    result_count_name: str
    count_name: str
    type: str
    predicate: str
    scope: str
    order: str


@dataclass(frozen=True, slots=True)
class CompactEntry:
    name: str
    line: int
    parameters: tuple[CompactParameter, ...]
    statement: CompactStatement


@dataclass(frozen=True, slots=True)
class CompactSyntax:
    source_id: str
    profile: tuple[str, str]
    fields: tuple[CompactField, ...]
    entries: tuple[CompactEntry, ...]


def _stable_source_id(value: object) -> bool:
    return (type(value) is str and bool(value) and "\x00" not in value
            and not value.startswith(("/", "\\"))
            and re.match(r"^[A-Za-z]:", value) is None
            and ".." not in re.split(r"[/\\]+", value))


def _fail(code: str, message: str, line: int | None = None) -> None:
    raise CompactFrontendError((CompactDiagnostic(code, message, line),))


def parse_compact_v1(source: str, *, source_id: str) -> CompactSyntax:
    """Parse exactly ADR-0016's fixed nonzero-u32 Compact source shape."""
    if type(source) is not str or not source:
        _fail("CMP001", "source must be an exact non-empty str")
    if not _stable_source_id(source_id):
        _fail("CMP001", "source_id must be a stable relative identifier")

    nonblank = [(line, text) for line, text in enumerate(source.splitlines(), 1) if text.strip()]
    field_lines = [(line, text) for line, text in nonblank if text.startswith("field ")]
    kernel_lines = [(line, text) for line, text in nonblank if text.startswith("kernel ")]

    if len(field_lines) != 4:
        if len(nonblank) == 6 and len(field_lines) == 3:
            bad_line = next(line for line, text in nonblank[:4] if not text.startswith("field "))
            _fail("CMP002", "malformed mandatory field declaration", bad_line)
        _fail("CMP003", "Compact-v1 requires exactly four field declarations")
    if len(kernel_lines) != 1:
        if len(kernel_lines) == 0 and len(nonblank) == 6 and nonblank[4][1].startswith("entry "):
            _fail("CMP002", "malformed mandatory kernel declaration", nonblank[4][0])
        _fail("CMP004", "Compact-v1 requires exactly one kernel entry")
    if len(nonblank) != 6:
        _fail("CMP004", "Compact-v1 forbids helpers, extra statements, loops, Scan, Reduce, atomics, barriers, stores, and fragments")
    if field_lines != nonblank[:4] or kernel_lines[0] != nonblank[4]:
        _fail("CMP002", "Compact-v1 mandatory declarations are reordered")

    diagnostics: list[CompactDiagnostic] = []
    field_pattern = re.compile(rf"^field\s+({_IDENT})\s*:\s*(\S+)$")
    parsed_fields: list[CompactField] = []
    for index, (line, text) in enumerate(field_lines):
        match = field_pattern.fullmatch(text)
        if match is None:
            _fail("CMP002", "malformed mandatory field declaration", line)
        name, type_text = match.groups()
        if name != _FIELD_NAMES[index] or type_text != "u32[]":
            diagnostics.append(CompactDiagnostic(
                "CMP003", "Compact-v1 fields require exact canonical names, order, and rank-1 u32 type", line
            ))
        parsed_fields.append(CompactField(name, line))

    kernel_line, kernel_text = kernel_lines[0]
    kernel = re.fullmatch(rf"kernel\s+({_IDENT})\((.*)\):", kernel_text)
    if kernel is None:
        _fail("CMP002", "malformed mandatory kernel declaration", kernel_line)
    entry_name, parameters_text = kernel.groups()
    if entry_name != _ENTRY_NAME:
        diagnostics.append(CompactDiagnostic(
            "CMP004", "Compact-v1 requires the canonical sole kernel entry", kernel_line
        ))
    parameter = re.fullmatch(rf"({_IDENT}):\s*({_IDENT})", parameters_text)
    if parameter is None:
        _fail("CMP005", "Compact-v1 requires one sole direct u32 count parameter", kernel_line)
    parameter_name, parameter_type = parameter.groups()
    if parameter_name != "count" or parameter_type != "u32":
        diagnostics.append(CompactDiagnostic(
            "CMP005", "Compact-v1 count parameter must be exactly count: u32", kernel_line
        ))

    statement_line, statement_text = nonblank[5]
    if (not statement_text.startswith("    ") or statement_text.startswith("     ") or
            statement_text.startswith("\t")):
        _fail("CMP002", "Compact-v1 statement requires exactly four spaces of indentation", statement_line)
    tokens = statement_text[4:].split()
    if not tokens or tokens[0] != "compact":
        _fail("CMP007", "Compact-v1 requires exact compact primitive spelling", statement_line)
    expected_keys = ("input", "selector", "output", "result_count", "count", "type",
                     "predicate", "scope", "order")
    if len(tokens) != 10:
        _fail("CMP002", "malformed or missing Compact-v1 mandatory words", statement_line)
    assignments: dict[str, str] = {}
    for token, expected_key in zip(tokens[1:], expected_keys):
        if "=" not in token:
            _fail("CMP002", "malformed Compact-v1 mandatory assignment", statement_line)
        key, value = token.split("=", 1)
        if key != expected_key:
            _fail("CMP002", "Compact-v1 mandatory words must remain in canonical order", statement_line)
        assignments[key] = value

    if assignments["count"] != parameter_name or re.fullmatch(_IDENT, assignments["count"]) is None:
        diagnostics.append(CompactDiagnostic(
            "CMP005", "Compact-v1 count must directly name the sole u32 parameter", statement_line
        ))
    roles = tuple(assignments[key] for key in ("input", "selector", "output", "result_count"))
    if (roles != _FIELD_NAMES or len(set(roles)) != 4 or
            any(re.fullmatch(_IDENT, role) is None for role in roles)):
        diagnostics.append(CompactDiagnostic(
            "CMP006", "Compact-v1 resource roles must be distinct canonical declared fields", statement_line
        ))
    if (assignments["type"], assignments["predicate"]) != ("u32", "nonzero_u32"):
        diagnostics.append(CompactDiagnostic(
            "CMP008", "Compact-v1 requires type=u32 and predicate=nonzero_u32", statement_line
        ))
    if (assignments["scope"], assignments["order"]) != ("dispatch", "source"):
        diagnostics.append(CompactDiagnostic(
            "CMP009", "Compact-v1 requires scope=dispatch and order=source", statement_line
        ))
    if diagnostics:
        ordered = sorted(diagnostics, key=lambda item: (item.code, item.line or 0, item.message))
        unique: list[CompactDiagnostic] = []
        seen_codes: set[str] = set()
        for diagnostic in ordered:
            if diagnostic.code not in seen_codes:
                unique.append(diagnostic)
                seen_codes.add(diagnostic.code)
        raise CompactFrontendError(tuple(unique))

    statement = CompactStatement(
        statement_line, roles[0], roles[1], roles[2], roles[3], assignments["count"],
        assignments["type"], assignments["predicate"], assignments["scope"], assignments["order"],
    )
    entry = CompactEntry(
        entry_name, kernel_line, (CompactParameter(parameter_name, parameter_type),), statement,
    )
    return CompactSyntax(source_id, _PROFILE, tuple(parsed_fields), (entry,))


__all__ = ("CompactDiagnostic", "CompactFrontendError", "CompactSyntax", "parse_compact_v1")
