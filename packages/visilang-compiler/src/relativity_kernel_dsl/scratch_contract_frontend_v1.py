"""Exact private frontend for ADR-0018 Scratch Contract Slice 1 only."""
from __future__ import annotations

from dataclasses import dataclass
import re


_PROFILE = ("poc0", "scratch_workgroup_u32x256_serial_v1")
CANONICAL_SCRATCH_SOURCE_V1 = """\
field hist: u32[]
field morton: u32[]

kernel radix_histogram_scratch_v1(one: u32, n: u32, shift: u32):
    scratch bins: u32[256]
    serial_histogram scratch=bins hist=hist morton=morton one=one n=n shift=shift local_size=64 workgroups=1 invocation=0
"""
_STATEMENT_WORDS = (
    ("scratch", "bins"),
    ("hist", "hist"),
    ("morton", "morton"),
    ("one", "one"),
    ("n", "n"),
    ("shift", "shift"),
    ("local_size", "64"),
    ("workgroups", "1"),
    ("invocation", "0"),
)
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_SCRATCH_DECLARATION = re.compile(rf"^    scratch\s+({_IDENT})\s*:\s*(.+?)\s*$")


@dataclass(frozen=True, slots=True)
class ScratchOriginV1:
    kind: str
    source_id: str
    line: int
    column: None = None

    def as_tuple(self) -> tuple[str, str, int, None]:
        return (self.kind, self.source_id, self.line, self.column)


@dataclass(frozen=True, slots=True)
class ScratchDiagnosticV1:
    code: str
    message: str
    line: int | None = None
    column: None = None


class ScratchFrontendErrorV1(ValueError):
    def __init__(self, diagnostics: tuple[ScratchDiagnosticV1, ...]):
        if type(diagnostics) is not tuple or len(diagnostics) != 1 or type(diagnostics[0]) is not ScratchDiagnosticV1:
            raise TypeError("diagnostics must be an exact one-item tuple of ScratchDiagnosticV1")
        self.diagnostics = diagnostics
        diagnostic = diagnostics[0]
        location = f"line {diagnostic.line}: " if diagnostic.line is not None else ""
        super().__init__(f"{diagnostic.code}: {location}{diagnostic.message}")


@dataclass(frozen=True, slots=True)
class ScratchFieldV1:
    name: str
    type: str
    binding: int
    origin: ScratchOriginV1


@dataclass(frozen=True, slots=True)
class ScratchParameterV1:
    name: str
    type: str
    origin: ScratchOriginV1


@dataclass(frozen=True, slots=True)
class ScratchDeclarationV1:
    name: str
    element_type: str
    rank: int
    extent: int
    origin: ScratchOriginV1


@dataclass(frozen=True, slots=True)
class SerialHistogramStatementV1:
    words: tuple[tuple[str, str], ...]
    origin: ScratchOriginV1


@dataclass(frozen=True, slots=True)
class SerialInvocationZeroProtocolV1:
    local_size: tuple[int, int, int]
    workgroups: tuple[int, int, int]
    active_invocation: tuple[int, int, int]
    origin: ScratchOriginV1


@dataclass(frozen=True, slots=True)
class ScratchEntryV1:
    name: str
    stage: str
    parameters: tuple[ScratchParameterV1, ...]
    scratch: ScratchDeclarationV1
    statement: SerialHistogramStatementV1
    protocol: SerialInvocationZeroProtocolV1
    origin: ScratchOriginV1


@dataclass(frozen=True, slots=True)
class ScratchSyntaxV1:
    source_id: str
    profile: tuple[str, str]
    fields: tuple[ScratchFieldV1, ...]
    entries: tuple[ScratchEntryV1, ...]
    origin: ScratchOriginV1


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
    raise ScratchFrontendErrorV1((ScratchDiagnosticV1(code, message, line),))


def _validate_exact_scratch_declaration(source: str) -> None:
    lines = source.splitlines()
    scratch_like = [
        (line_number, text)
        for line_number, text in enumerate(lines, 1)
        if text.lstrip().startswith("scratch")
    ]
    if not scratch_like:
        kernel_line = next(
            (line for line, text in enumerate(lines, 1) if text.startswith("kernel ")),
            None,
        )
        _fail("SCR002", "Scratch-v1 requires one scratch declaration first in the kernel", kernel_line)
    if len(scratch_like) != 1:
        _fail("SCR002", "Scratch-v1 forbids duplicate or multiple scratch declarations", scratch_like[1][0])

    line, text = scratch_like[0]
    if line != 5 or not text.startswith("    ") or text.startswith("     ") or text.startswith("\t"):
        _fail("SCR002", "scratch declaration must be the first kernel declaration", line)
    match = _SCRATCH_DECLARATION.fullmatch(text)
    if match is None:
        _fail("SCR002", "malformed scratch declaration", line)
    name, type_text = match.groups()
    if name != "bins" or type_text != "u32[256]":
        _fail(
            "SCR003",
            "Scratch-v1 declaration must be exactly 'scratch bins: u32[256]'",
            line,
        )


def parse_scratch_contract_v1(source: str, *, source_id: str) -> ScratchSyntaxV1:
    """Parse only the exact serial Scratch-v1 canonical source profile."""
    if type(source) is not str or not source:
        _fail("SCR001", "source must be an exact non-empty str")
    if not _stable_source_id(source_id):
        _fail("SCR001", "source_id must be a stable relative identifier")

    _validate_exact_scratch_declaration(source)
    if source != CANONICAL_SCRATCH_SOURCE_V1:
        _fail("SCR001", "source is not the exact Scratch-v1 canonical capability")

    module_origin = ScratchOriginV1("source", source_id, 1)
    field_hist = ScratchFieldV1("hist", "u32[]", 0, module_origin)
    field_morton = ScratchFieldV1("morton", "u32[]", 1, ScratchOriginV1("source", source_id, 2))
    entry_origin = ScratchOriginV1("source", source_id, 4)
    parameters = tuple(
        ScratchParameterV1(name, "u32", entry_origin)
        for name in ("one", "n", "shift")
    )
    scratch = ScratchDeclarationV1(
        "bins", "u32", 1, 256, ScratchOriginV1("source", source_id, 5)
    )
    statement_origin = ScratchOriginV1("source", source_id, 6)
    statement = SerialHistogramStatementV1(_STATEMENT_WORDS, statement_origin)
    protocol = SerialInvocationZeroProtocolV1(
        (64, 1, 1), (1, 1, 1), (0, 0, 0), statement_origin
    )
    entry = ScratchEntryV1(
        "radix_histogram_scratch_v1",
        "compute",
        parameters,
        scratch,
        statement,
        protocol,
        entry_origin,
    )
    return ScratchSyntaxV1(source_id, _PROFILE, (field_hist, field_morton), (entry,), module_origin)
