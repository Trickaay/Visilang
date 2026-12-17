"""Private ExecutionScope-v1 parser for ADR-0019 syntax/placement Slice 1 only."""
from __future__ import annotations

from dataclasses import dataclass
import re


_PROFILE = ("poc0", "execution_scope_v1")
_IDENT = r"[A-Za-z_][A-Za-z0-9_]*"
_HEADER = re.compile(rf"^(kernel|func|shader)\s+({_IDENT})\s*\((.*?)\)(?:\s*->\s*[^:]+)?:$")
_FIELD = re.compile(rf"^field\s+({_IDENT})\s*:\s*([^#]+?)(?:\s*#.*)?$")
_PARAMETER = re.compile(rf"^({_IDENT})\s*:\s*({_IDENT}|(?:vec[234]))$")
_LOOP = re.compile(rf"^(\s*)for\s+({_IDENT})\s+in\s+range\((.+)\):$")
_LOCAL_ASSIGNMENT = re.compile(rf"^\s*({_IDENT})\s*=")
_SCRATCH_NAME = re.compile(rf"^\s*scratch\s+({_IDENT})\s*:")
_CANONICAL_U32 = re.compile(r"(?:0|[1-9][0-9]*)")

CANONICAL_MORTON_SHADOW_SOURCE_V1 = """\
field positions: vec4[]
field morton: u32[]
field prim_index: u32[]

func expand_bits(v: u32) -> u32:
    v = (v * 0x00010001) & 0xFF0000FF
    v = (v * 0x00000101) & 0x0F00F00F
    v = (v * 0x00000011) & 0xC30C30C3
    v = (v * 0x00000005) & 0x49249249
    return v

kernel morton_encode(n: u32, scene_min: vec3, scene_scale: f32):
    @dispatch
    for i in range(n):
        p = (positions[i].xyz - scene_min) * scene_scale
        x = u32(clamp(p.x, 0.0, 1023.0))
        y = u32(clamp(p.y, 0.0, 1023.0))
        z = u32(clamp(p.z, 0.0, 1023.0))
        morton[i] = (expand_bits(x) << 2) | (expand_bits(y) << 1) | expand_bits(z)
        prim_index[i] = i
"""

CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1 = """\
field hist: u32[]
field morton: u32[]
field prefix: u32[]
field morton_tmp: u32[]
field prim_index_tmp: u32[]
field prim_index: u32[]

kernel radix_sort_pass(one: u32, n: u32, shift: u32):
    @dispatch
    for pass in range(one):
        @serial
        for clear_bin in range(256):
            hist[clear_bin] = 0u
        @serial
        for item in range(n):
            key = (morton[item] >> shift) & 0xFFu
            hist[key] = hist[key] + 1u
        sum = 0u
        @serial
        for prefix_bin in range(256):
            prefix[prefix_bin] = sum
            sum = sum + hist[prefix_bin]

        @serial
        for scatter_item in range(n):
            key = (morton[scatter_item] >> shift) & 0xFFu
            rank = prefix[key]
            prefix[key] = rank + 1u
            morton_tmp[rank] = morton[scatter_item]
            prim_index_tmp[rank] = prim_index[scatter_item]
"""


@dataclass(frozen=True, slots=True)
class ExecutionScopeOriginV1:
    kind: str
    source_id: str
    line: int
    column: None = None

    def as_tuple(self) -> tuple[str, str, int, None]:
        return (self.kind, self.source_id, self.line, self.column)


@dataclass(frozen=True, slots=True)
class ExecutionScopeDiagnosticV1:
    code: str
    message: str
    line: int | None = None
    column: None = None


class ExecutionScopeFrontendErrorV1(ValueError):
    def __init__(self, diagnostics: tuple[ExecutionScopeDiagnosticV1, ...]):
        if (
            type(diagnostics) is not tuple
            or len(diagnostics) != 1
            or type(diagnostics[0]) is not ExecutionScopeDiagnosticV1
        ):
            raise TypeError("diagnostics must be an exact one-item tuple of ExecutionScopeDiagnosticV1")
        self.diagnostics = diagnostics
        diagnostic = diagnostics[0]
        location = f"line {diagnostic.line}: " if diagnostic.line is not None else ""
        super().__init__(f"{diagnostic.code}: {location}{diagnostic.message}")


@dataclass(frozen=True, slots=True)
class ExecutionScopeParameterV1:
    name: str
    type: str
    origin: ExecutionScopeOriginV1


@dataclass(frozen=True, slots=True)
class ExecutionScopeLoopV1:
    kind: str
    index_name: str
    index_type: str
    count: str
    count_kind: str
    children: tuple["ExecutionScopeLoopV1", ...]
    origin: ExecutionScopeOriginV1
    loop_origin: ExecutionScopeOriginV1


@dataclass(frozen=True, slots=True)
class ExecutionScopeEntryV1:
    name: str
    stage: str
    parameters: tuple[ExecutionScopeParameterV1, ...]
    dispatch: ExecutionScopeLoopV1
    origin: ExecutionScopeOriginV1


@dataclass(frozen=True, slots=True)
class ExecutionScopeSyntaxV1:
    source_id: str
    profile: tuple[str, str]
    entries: tuple[ExecutionScopeEntryV1, ...]
    origin: ExecutionScopeOriginV1


@dataclass(slots=True)
class _LoopBuilder:
    kind: str
    index_name: str
    count: str
    count_kind: str
    indent: int
    annotation_line: int
    loop_line: int
    children: list["_LoopBuilder"]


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
    raise ExecutionScopeFrontendErrorV1((ExecutionScopeDiagnosticV1(code, message, line),))


def _indent(text: str) -> int:
    return len(text) - len(text.lstrip(" "))


def _containing_header(lines: list[str], line_index: int) -> tuple[str, str, int] | None:
    for index in range(line_index - 1, -1, -1):
        text = lines[index]
        if text and not text.startswith((" ", "\t")):
            match = _HEADER.fullmatch(text)
            if match is not None:
                return (match.group(1), match.group(2), index + 1)
    return None


def _parameters(text: str, line: int, source_id: str) -> tuple[ExecutionScopeParameterV1, ...]:
    if not text.strip():
        return ()
    result: list[ExecutionScopeParameterV1] = []
    for raw in text.split(","):
        match = _PARAMETER.fullmatch(raw.strip())
        if match is None:
            _fail("ES001", "malformed entry parameter declaration", line)
        result.append(ExecutionScopeParameterV1(match.group(1), match.group(2), ExecutionScopeOriginV1("source", source_id, line)))
    if len({parameter.name for parameter in result}) != len(result):
        _fail("ES008", "duplicate entry parameter", line)
    return tuple(result)


def _freeze_loop(builder: _LoopBuilder, source_id: str) -> ExecutionScopeLoopV1:
    return ExecutionScopeLoopV1(
        builder.kind,
        builder.index_name,
        "u32",
        builder.count,
        builder.count_kind,
        tuple(_freeze_loop(child, source_id) for child in builder.children),
        ExecutionScopeOriginV1("source", source_id, builder.annotation_line),
        ExecutionScopeOriginV1("source", source_id, builder.loop_line),
    )


def parse_execution_scope_contract_v1(source: str, *, source_id: str) -> ExecutionScopeSyntaxV1:
    """Parse only ExecutionScope-v1 annotation syntax and placement; produce no IR."""
    if type(source) is not str or not source:
        _fail("ES001", "source must be an exact non-empty str")
    if not _stable_source_id(source_id):
        _fail("ES001", "source_id must be a stable relative identifier")
    if "\t" in source:
        tab_line = next(i for i, text in enumerate(source.splitlines(), 1) if "\t" in text)
        _fail("ES001", "tabs are not canonical indentation", tab_line)

    lines = source.splitlines()

    # Unsupported and mixed spellings have stable precedence over attachment errors.
    for line_number, text in enumerate(lines, 1):
        stripped = text.strip()
        if stripped in {"@parallel", "@invocation", "@workgroup"}:
            _fail("ES009", "unsupported execution annotation", line_number)
        if stripped.startswith("parallel for"):
            _fail("ES010", "mixed implicit and explicit execution semantics", line_number)

    annotations: dict[int, tuple[str, int, re.Match[str]]] = {}
    attached_loop_lines: set[int] = set()
    for index, text in enumerate(lines):
        stripped = text.strip()
        if not stripped.startswith("@"):
            continue
        line_number = index + 1
        if stripped not in {"@dispatch", "@serial"}:
            _fail("ES001", "malformed or unsupported annotation", line_number)
        if index + 1 >= len(lines):
            _fail("ES002", "annotation must immediately precede a range loop", line_number)
        loop_match = _LOOP.fullmatch(lines[index + 1])
        if loop_match is None or len(loop_match.group(1)) != _indent(text):
            _fail("ES002", "annotation must immediately precede a range loop at the same indentation", line_number)
        header = _containing_header(lines, index)
        if header is None:
            _fail("ES005", "annotation is outside a compute entry", line_number)
        if header[0] != "kernel":
            _fail("ES005", "annotations are forbidden in helpers and fragment entries", line_number)
        kind = stripped[1:]
        if kind == "dispatch" and len(loop_match.group(1)) != 4:
            _fail("ES005", "nested or conditional dispatch is forbidden", line_number)
        annotations[line_number] = (kind, index + 2, loop_match)
        attached_loop_lines.add(index + 2)

    unannotated_entry_loops: list[tuple[int, str]] = []
    annotated_entries = {
        header[1]
        for annotation_line in annotations
        if (header := _containing_header(lines, annotation_line - 1)) is not None
        and header[0] == "kernel"
    }
    for line_number, text in enumerate(lines, 1):
        if _LOOP.fullmatch(text) is None or line_number in attached_loop_lines:
            continue
        header = _containing_header(lines, line_number - 1)
        if header is not None and header[0] == "kernel":
            unannotated_entry_loops.append((line_number, header[1]))
    for line_number, entry_name in unannotated_entry_loops:
        if annotated_entries and entry_name not in annotated_entries:
            _fail("ES010", "mixed implicit and explicit execution semantics", line_number)
        _fail("ES003", "unannotated loop in explicit execution profile", line_number)

    headers: list[tuple[str, str, str, int]] = []
    fields: list[tuple[str, int]] = []
    seen_entry = False
    for line_number, text in enumerate(lines, 1):
        if not text or text.lstrip().startswith("#") or text.startswith(" "):
            continue
        header = _HEADER.fullmatch(text)
        if header is not None:
            kind, name, parameter_text = header.group(1), header.group(2), header.group(3)
            headers.append((kind, name, parameter_text, line_number))
            if kind == "kernel":
                seen_entry = True
            elif seen_entry:
                _fail("ES004", "all module declarations must precede the compute entry", line_number)
            continue
        field = _FIELD.fullmatch(text)
        if field is not None:
            if seen_entry:
                _fail("ES004", "all module declarations must precede the compute entry", line_number)
            fields.append((field.group(1), line_number))
            continue
        _fail("ES004", "unsupported module executable root", line_number)

    kernels = [header for header in headers if header[0] == "kernel"]
    if len(kernels) != 1:
        line = kernels[1][3] if len(kernels) > 1 else (headers[-1][3] if headers else 1)
        _fail("ES004", "execution-scope source requires exactly one compute entry", line)
    _, entry_name, parameter_text, entry_line = kernels[0]
    parameters = _parameters(parameter_text, entry_line, source_id)
    parameter_types = {parameter.name: parameter.type for parameter in parameters}

    entry_annotations = [
        (annotation_line, value)
        for annotation_line, value in annotations.items()
        if _containing_header(lines, annotation_line - 1) == ("kernel", entry_name, entry_line)
    ]
    dispatches = [(line, value) for line, value in entry_annotations if value[0] == "dispatch"]
    serials = [(line, value) for line, value in entry_annotations if value[0] == "serial"]
    if not dispatches and serials:
        _fail("ES006", "serial loop lacks dispatch invocation context", serials[0][0])
    if len(dispatches) != 1:
        line = dispatches[1][0] if len(dispatches) > 1 else entry_line
        _fail("ES004", "compute entry requires exactly one sole leading dispatch loop", line)
    dispatch_line, (_, dispatch_loop_line, dispatch_match) = dispatches[0]
    dispatch_indent = len(dispatch_match.group(1))
    if dispatch_indent != 4:
        _fail("ES005", "dispatch must be the sole top-level entry loop", dispatch_line)

    # The annotation/loop pair is the only executable root operation.
    dispatch_end = len(lines) + 1
    for header in headers:
        if header[3] > entry_line:
            dispatch_end = header[3]
            break
    for line_number in range(entry_line + 1, dispatch_end):
        text = lines[line_number - 1]
        if not text.strip() or text.lstrip().startswith("#"):
            continue
        if _indent(text) == 4 and line_number not in {dispatch_line, dispatch_loop_line}:
            _fail("ES004", "dispatch loop must be the sole executable root operation", line_number)

    all_names = {name for name, _ in fields} | set(parameter_types)
    for text in lines[entry_line:dispatch_end - 1]:
        local = _LOCAL_ASSIGNMENT.match(text)
        scratch = _SCRATCH_NAME.match(text)
        if local is not None:
            all_names.add(local.group(1))
        if scratch is not None:
            all_names.add(scratch.group(1))
    builders: list[_LoopBuilder] = []
    stack: list[_LoopBuilder] = []
    for annotation_line, (kind, loop_line, loop_match) in sorted(entry_annotations):
        indent = len(loop_match.group(1))
        index_name = loop_match.group(2)
        count = loop_match.group(3).strip()
        if kind == "dispatch" and indent != 4:
            _fail("ES005", "nested or conditional dispatch is forbidden", annotation_line)
        if kind == "serial" and indent <= dispatch_indent:
            _fail("ES006", "serial loop lacks dispatch invocation context", annotation_line)
        if kind == "dispatch":
            valid_count = count in parameter_types and parameter_types[count] == "u32"
            count_kind = "parameter"
        elif count in parameter_types and parameter_types[count] == "u32":
            valid_count = True
            count_kind = "parameter"
        elif _CANONICAL_U32.fullmatch(count) is not None and int(count) <= 0xFFFFFFFF:
            valid_count = True
            count_kind = "literal"
        else:
            valid_count = False
            count_kind = "invalid"
        if not valid_count:
            _fail("ES007", "count is not a direct canonical u32 parameter/literal", loop_line)
        if index_name in all_names:
            _fail("ES008", "duplicate or shadowing loop index", loop_line)
        all_names.add(index_name)
        builder = _LoopBuilder(kind, index_name, count, count_kind, indent, annotation_line, loop_line, [])
        while stack and stack[-1].indent >= indent:
            stack.pop()
        if stack:
            stack[-1].children.append(builder)
        else:
            builders.append(builder)
        stack.append(builder)

    if len(builders) != 1 or builders[0].kind != "dispatch":
        _fail("ES004", "dispatch loop must be the sole executable root operation", dispatch_line)

    loop_ranges: list[tuple[int, int]] = []
    loop_lines = sorted(builder.loop_line for builder in _walk_builders(builders[0]))
    for position, loop_line in enumerate(loop_lines):
        indent = _indent(lines[loop_line - 1])
        end = len(lines) + 1
        for next_line in range(loop_line + 1, len(lines) + 1):
            text = lines[next_line - 1]
            if text.strip() and _indent(text) <= indent:
                end = next_line
                break
        loop_ranges.append((loop_line, end))
    for line_number, text in enumerate(lines, 1):
        if re.match(r"^\s*(break|continue|return)(?:\s|$)", text):
            if any(start < line_number < end for start, end in loop_ranges):
                _fail("ES011", "loop control alters exact cardinality", line_number)

    entry_origin = ExecutionScopeOriginV1("source", source_id, entry_line)
    entry = ExecutionScopeEntryV1(
        entry_name,
        "compute",
        parameters,
        _freeze_loop(builders[0], source_id),
        entry_origin,
    )
    return ExecutionScopeSyntaxV1(
        source_id,
        _PROFILE,
        (entry,),
        ExecutionScopeOriginV1("source", source_id, 1),
    )


def _walk_builders(root: _LoopBuilder) -> tuple[_LoopBuilder, ...]:
    result = [root]
    for child in root.children:
        result.extend(_walk_builders(child))
    return tuple(result)
