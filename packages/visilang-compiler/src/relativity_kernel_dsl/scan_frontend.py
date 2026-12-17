"""Private parser for the bounded exclusive/inclusive Scan-v1 tracer."""
from __future__ import annotations

from dataclasses import dataclass
import re


_PROFILE = ("poc0", "scan_region_u32_add_v1")
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"


@dataclass(frozen=True, slots=True)
class ScanDiagnostic:
    code: str
    message: str
    line: int | None = None


class ScanFrontendError(ValueError):
    def __init__(self, diagnostics: tuple[ScanDiagnostic, ...]):
        if type(diagnostics) is not tuple or not diagnostics or any(
                type(item) is not ScanDiagnostic for item in diagnostics):
            raise TypeError("diagnostics must be a non-empty exact tuple of ScanDiagnostic")
        self.diagnostics = diagnostics
        first = diagnostics[0]
        location = f"line {first.line}: " if first.line is not None else ""
        super().__init__(f"{first.code}: {location}{first.message}")


@dataclass(frozen=True, slots=True)
class ScanField:
    name: str
    line: int


@dataclass(frozen=True, slots=True)
class ScanParameter:
    name: str
    type: str


@dataclass(frozen=True, slots=True)
class ScanStatement:
    line: int
    mode: str
    input_name: str
    output_name: str
    count_name: str
    operator: str
    type: str
    identity: str
    scope: str
    order: str
    initialization: str


@dataclass(frozen=True, slots=True)
class ScanEntry:
    name: str
    line: int
    parameters: tuple[ScanParameter, ...]
    statement: ScanStatement


@dataclass(frozen=True, slots=True)
class ScanSyntax:
    source_id: str
    profile: tuple[str, str]
    fields: tuple[ScanField, ...]
    entries: tuple[ScanEntry, ...]


def _stable_source_id(value: object) -> bool:
    return (type(value) is str and bool(value) and "\x00" not in value
            and not value.startswith(("/", "\\"))
            and re.match(r"^[A-Za-z]:", value) is None
            and ".." not in re.split(r"[/\\]+", value))


def _fail(code: str, message: str, line: int | None = None) -> None:
    raise ScanFrontendError((ScanDiagnostic(code, message, line),))


def parse_scan_v1(source: str, *, source_id: str) -> ScanSyntax:
    """Parse exactly one canonical exclusive or inclusive u32/add Scan-v1 entry."""
    if type(source) is not str or not source:
        _fail("SCN001", "source must be an exact non-empty str")
    if not _stable_source_id(source_id):
        _fail("SCN001", "source_id must be a stable relative identifier")

    lines = source.splitlines()
    diagnostics: list[ScanDiagnostic] = []
    nonblank = [(index, text) for index, text in enumerate(lines, 1) if text.strip()]
    field_lines = [(line, text) for line, text in nonblank if text.startswith("field ")]
    kernel_lines = [(line, text) for line, text in nonblank if text.startswith("kernel ")]
    scan_lines = [(line, text) for line, text in nonblank if text.lstrip().startswith("scan")]

    # Cardinality/construct diagnostics precede exact grammar so hostile extra
    # declarations never get mistaken for a malformed canonical line.
    if len(field_lines) != 2:
        if len(nonblank) == 4 and len(field_lines) == 1:
            bad_line = next(line for line, text in nonblank[:2] if not text.startswith("field "))
            _fail("SCN002", "malformed mandatory field declaration", bad_line)
        _fail("SCN003", "Scan-v1 requires exactly two field declarations")
    if len(kernel_lines) != 1:
        if len(kernel_lines) == 0 and len(nonblank) == 4 and nonblank[2][1].startswith("entry "):
            _fail("SCN002", "malformed mandatory kernel declaration", nonblank[2][0])
        _fail("SCN004", "Scan-v1 requires exactly one kernel entry")
    if len(scan_lines) != 1:
        _fail("SCN004", "Scan-v1 requires exactly one Scan statement")
    if len(nonblank) != 4:
        _fail("SCN004", "Scan-v1 forbids extra entries, statements, functions, loops, stores, atomics, Reduce, fold, and fragments")

    if field_lines != nonblank[:2] or kernel_lines[0] != nonblank[2] or scan_lines[0] != nonblank[3]:
        _fail("SCN002", "Scan-v1 mandatory declarations are reordered")

    field_pattern = re.compile(rf"^field\s+({_IDENT})\s*:\s*(\S+)$")
    fields = []
    for line, text in field_lines:
        match = field_pattern.fullmatch(text)
        if match is None:
            _fail("SCN002", "malformed mandatory field declaration", line)
        name, type_text = match.groups()
        if type_text != "u32[]":
            diagnostics.append(ScanDiagnostic(
                "SCN003", "Scan-v1 fields must be exact rank-1 u32 arrays", line
            ))
        fields.append(ScanField(name, line))
    if fields[0].name == fields[1].name:
        _fail("SCN003", "Scan-v1 field names must be distinct", fields[1].line)

    kernel_line, kernel_text = kernel_lines[0]
    kernel = re.fullmatch(rf"kernel\s+({_IDENT})\((.*)\):", kernel_text)
    if kernel is None:
        _fail("SCN002", "malformed mandatory kernel declaration", kernel_line)
    entry_name, parameters_text = kernel.groups()
    parameter = re.fullmatch(rf"({_IDENT}):\s*({_IDENT})", parameters_text)
    if parameter is None:
        _fail("SCN005", "Scan-v1 requires one sole direct u32 count parameter", kernel_line)
    parameter_name, parameter_type = parameter.groups()
    if parameter_type != "u32":
        diagnostics.append(ScanDiagnostic(
            "SCN005", "Scan-v1 count parameter must have exact type u32", kernel_line
        ))

    statement_line, statement_text = scan_lines[0]
    if not statement_text.startswith("    ") or statement_text.startswith("     ") or statement_text.startswith("\t"):
        _fail("SCN002", "Scan-v1 statement requires exactly four spaces of indentation", statement_line)
    tokens = statement_text[4:].split()
    if len(tokens) > 2 and tokens[:3] == ["scan", "reduce_v1", "exclusive"]:
        _fail("SCN009", "unsupported Scan primitive profile", statement_line)
    if len(tokens) != 11 or not tokens or tokens[0] != "scan":
        _fail("SCN002", "malformed or missing Scan-v1 mandatory words", statement_line)
    expected_keys = ("input", "output", "count", "operator", "type", "identity", "scope", "order", "initialization")
    assignments: dict[str, str] = {}
    for token, expected_key in zip(tokens[2:], expected_keys):
        if "=" not in token:
            _fail("SCN002", "malformed Scan-v1 mandatory assignment", statement_line)
        key, value = token.split("=", 1)
        if key != expected_key:
            _fail("SCN002", "Scan-v1 mandatory words must remain in canonical order", statement_line)
        assignments[key] = value

    mode = tokens[1]
    if mode not in ("exclusive", "inclusive"):
        diagnostics.append(ScanDiagnostic(
            "SCN007", "Scan-v1 requires exact exclusive or inclusive mode spelling", statement_line
        ))
    if (assignments["operator"], assignments["type"], assignments["identity"]) != ("add", "u32", "0u"):
        diagnostics.append(ScanDiagnostic(
            "SCN008", "Scan-v1 requires operator=add, type=u32, identity=0u", statement_line
        ))
    if (assignments["scope"], assignments["order"], assignments["initialization"]) != (
            "dispatch", "forward", "identity"):
        diagnostics.append(ScanDiagnostic(
            "SCN009", "Scan-v1 requires dispatch/forward/identity execution", statement_line
        ))

    count_name = assignments["count"]
    if re.fullmatch(_IDENT, count_name) is None or count_name != parameter_name:
        diagnostics.append(ScanDiagnostic(
            "SCN005", "Scan-v1 count must directly name the sole u32 parameter", statement_line
        ))
    input_name, output_name = assignments["input"], assignments["output"]
    declared = {field.name for field in fields}
    if (re.fullmatch(_IDENT, input_name) is None or re.fullmatch(_IDENT, output_name) is None or
            input_name not in declared or output_name not in declared or input_name == output_name):
        diagnostics.append(ScanDiagnostic(
            "SCN006", "Scan-v1 input/output must be distinct declared fields", statement_line
        ))
    if diagnostics:
        raise ScanFrontendError(tuple(sorted(diagnostics, key=lambda item: (item.code, item.line or 0, item.message))))

    region = ScanStatement(statement_line, mode, input_name, output_name, count_name,
                           assignments["operator"], assignments["type"], assignments["identity"],
                           assignments["scope"], assignments["order"], assignments["initialization"])
    entry = ScanEntry(entry_name, kernel_line, (ScanParameter(parameter_name, parameter_type),), region)
    return ScanSyntax(source_id, _PROFILE, tuple(fields), (entry,))


__all__ = ("ScanDiagnostic", "ScanFrontendError", "ScanSyntax", "parse_scan_v1")
