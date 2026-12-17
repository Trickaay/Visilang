"""Thin, explicitly versioned Reduce-v1 parser extension.

This extension recognizes the scalar f32/add tracer from Slice 1 and the
multi-output vec3 scene-bounds tracer from Slice 2.  It reuses the protected
tokenizer and the protected Parser's block, parameter, and expression
machinery; legacy parsing remains untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from . import ast_nodes as legacy_ast
from .lexer import tokenize
from .parser import ParseError, Parser


_PROFILE = ("poc0", "reduce_region_unordered_v1")


@dataclass(frozen=True, slots=True)
class ReduceDiagnostic:
    code: str
    line: int
    message: str


@dataclass(frozen=True, slots=True)
class ReduceFrontendError(ValueError):
    diagnostics: tuple[ReduceDiagnostic, ...]

    def __str__(self) -> str:
        first = self.diagnostics[0]
        return f"{first.code}: line {first.line}: {first.message}"


def _fail(code: str, line: int, message: str) -> None:
    raise ReduceFrontendError((ReduceDiagnostic(code, line, message),))


def _stable_source_id(source_id: object) -> bool:
    return (type(source_id) is str and bool(source_id) and "\x00" not in source_id
            and not source_id.startswith(("/", "\\"))
            and re.match(r"^[A-Za-z]:", source_id) is None
            and ".." not in re.split(r"[/\\]+", source_id))


def _diagnose_source(source: str, source_id: str) -> None:
    lines = source.splitlines()
    if not _stable_source_id(source_id):
        _fail("RDX009", 1, "source_id must be a stable non-empty relative identifier")
    kernels = [(i, line) for i, line in enumerate(lines, 1) if re.match(r"^kernel\s+", line)]
    if len(kernels) != 1:
        _fail("RDX008", kernels[1][0] if len(kernels) > 1 else 1,
              "reduce-v1 source requires exactly one entry")
    kernel_line, kernel = kernels[0]
    param_match = re.search(r"\((.*)\)", kernel)
    params = {}
    if param_match:
        for item in filter(None, (x.strip() for x in param_match.group(1).split(","))):
            if ":" in item:
                name, type_name = (x.strip() for x in item.split(":", 1))
                params[name] = type_name
    reduce_lines = [(i, line) for i, line in enumerate(lines, 1)
                    if re.match(r"^\s+reduce\b", line)]
    if len(reduce_lines) != 1:
        _fail("RDX001", reduce_lines[1][0] if len(reduce_lines) > 1 else kernel_line,
              "reduce entry requires exactly one correctly placed region")
    reduce_line, header = reduce_lines[0]
    indent = len(header) - len(header.lstrip())
    header_match = re.match(r"^\s+reduce\s+(\w+)\s+in\s+range\((.*?)\)\s+ordering=(\w+):\s*$", header)
    if header_match is None or header_match.group(3) != "unordered":
        _fail("RDX001", reduce_line, "reduce region requires ordering=unordered")
    index_name, count_name = header_match.group(1), header_match.group(2).strip()
    if not re.fullmatch(r"[A-Za-z_]\w*", count_name) or params.get(count_name) not in {"i32", "u32"}:
        _fail("RDX002", reduce_line, "range count must be a direct i32/u32 entry parameter")
    field_names = {m.group(1) for line in lines
                   if (m := re.match(r"^field\s+(\w+)\s*:", line))}
    body_before = [
        (i, line) for i, line in enumerate(lines[kernel_line:reduce_line - 1], kernel_line + 1)
        if line.strip()
    ]
    if body_before:
        _fail("RDX008", body_before[0][0], "reduce entry cannot mix ordinary statements with a region")
    clause_lines = []
    trailing_ordinary = []
    for i, line in enumerate(lines[reduce_line:], reduce_line + 1):
        if not line.strip():
            continue
        line_indent = len(line) - len(line.lstrip())
        if line_indent <= indent:
            trailing_ordinary.append((i, line)); continue
        if re.match(r"^\s+\w+\s*:", line): clause_lines.append((i, line.strip()))
        else: trailing_ordinary.append((i, line))
    if trailing_ordinary:
        _fail("RDX008", trailing_ordinary[0][0], "reduce entry cannot mix ordinary statements with a region")
    if not 1 <= len(clause_lines) <= 4:
        _fail("RDX003", reduce_line, "reduce region requires 1-4 clauses")
    clauses = []
    for line_no, text in clause_lines:
        match = re.match(r"^(\w+)\s*:\s*(\w+)\s*=\s*(\w+)\(identity=(.*?)\)\s+of\s+(.+)$", text)
        if match is None:
            _fail("RDX001", line_no, "malformed reduce clause")
        name, type_name, operator, identity, value = match.groups()
        if type_name not in {"f32", "vec2", "vec3", "vec4"}:
            _fail("RDX004", line_no, f"unsupported reduction result type '{type_name}'")
        if operator not in {"min", "max", "add"}:
            _fail("RDX004", line_no, f"unsupported reduction operator '{operator}'")
        expected = {"min": "+inf", "max": "-inf", "add": "+0.0"}[operator]
        width = 1 if type_name == "f32" else int(type_name[-1])
        if width == 1:
            valid = identity == ("0.0" if operator == "add" else expected)
        else:
            ctor = re.fullmatch(rf"{type_name}\((.*)\)", identity)
            lanes = tuple(x.strip() for x in ctor.group(1).split(",")) if ctor else ()
            valid = len(lanes) == width and all(x == expected for x in lanes)
        if not valid:
            message = (f"{operator} identity must be {expected}" if width == 1 else
                       f"{operator} identity must have {width} {expected} lanes")
            _fail("RDX005", line_no, message)
        clauses.append((line_no, name, value))
    names = [x[1] for x in clauses]
    for line_no, name, _ in clauses:
        if names.count(name) > 1:
            _fail("RDX006", line_no, f"duplicate reduction result name '{name}'")
        if name in field_names or name in params or name == index_name:
            _fail("RDX006", line_no, f"result name '{name}' collides with a field, parameter, or index")
    result_names = set(names)
    for line_no, _, value in clauses:
        for name in names:
            if re.search(rf"\b{re.escape(name)}\b", value):
                _fail("RDX007", line_no, f"reduction result '{name}' cannot be referenced in a clause")
    helpers = {}
    current = None
    for line_no, line in enumerate(lines, 1):
        match = re.match(r"^func\s+(\w+)\s*\(", line)
        if match:
            current = match.group(1)
            helpers[current] = {"line": line_no, "body": []}
        elif re.match(r"^(field|kernel)\b", line):
            current = None
        elif current is not None and line.strip():
            helpers[current]["body"].append((line_no, line.strip()))
    for helper, record in helpers.items():
        for line_no, text in record["body"]:
            if ("atomic" in text or ("=" in text and not text.startswith("return "))):
                _fail("RDX007", line_no, "reduce helpers must be transitively read-only")
            for result_name in result_names:
                if re.search(rf"\b{re.escape(result_name)}\b", text):
                    _fail("RDX007", line_no,
                          f"reduction result '{result_name}' cannot be referenced through helper '{helper}'")
    edges = {}
    for helper, record in helpers.items():
        text = " ".join(x[1] for x in record["body"])
        edges[helper] = [name for name in helpers if re.search(rf"\b{re.escape(name)}\s*\(", text)]
    state = {}
    stack = []
    def visit(name):
        state[name] = 1; stack.append(name)
        for target in edges[name]:
            if state.get(target) == 1:
                cycle = stack[stack.index(target):] + [target]
                _fail("RDX007", helpers[target]["line"],
                      "recursive reduce helper cycle: " + " -> ".join(cycle))
            if state.get(target, 0) == 0: visit(target)
        stack.pop(); state[name] = 2
    for helper in helpers:
        if state.get(helper, 0) == 0: visit(helper)


@dataclass(frozen=True, slots=True)
class ReduceName:
    name: str


@dataclass(frozen=True, slots=True)
class ReduceIndex:
    base: object
    index: object


@dataclass(frozen=True, slots=True)
class ReduceMember:
    base: object
    attr: str


@dataclass(frozen=True, slots=True)
class ReduceBinary:
    op: str
    left: object
    right: object


@dataclass(frozen=True, slots=True)
class ReduceCall:
    function: str
    arguments: tuple[object, ...]


@dataclass(frozen=True, slots=True)
class ReduceIdentity:
    type: str
    lanes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReduceField:
    name: str
    element_type: str
    line: int


@dataclass(frozen=True, slots=True)
class ReduceParameter:
    name: str
    type: str


@dataclass(frozen=True, slots=True)
class ReduceClause:
    logical_name: str
    line: int
    result_type: str
    operator: str
    identity: object
    value: object


@dataclass(frozen=True, slots=True)
class ReduceRegion:
    logical_name: str
    line: int
    index_name: str
    count: ReduceName
    ordering: str
    clauses: tuple[ReduceClause, ...]


@dataclass(frozen=True, slots=True)
class ReduceEntry:
    logical_name: str
    line: int
    parameters: tuple[ReduceParameter, ...]
    region: ReduceRegion


@dataclass(frozen=True, slots=True)
class ReduceFunction:
    logical_name: str
    line: int
    parameters: tuple[ReduceParameter, ...]
    return_type: str
    value: object


@dataclass(frozen=True, slots=True)
class ReduceSyntax:
    source_id: str
    profile: tuple[str, str]
    fields: tuple[ReduceField, ...]
    functions: tuple[ReduceFunction, ...]
    entries: tuple[ReduceEntry, ...]


def _name(expression: object, role: str) -> ReduceName:
    if not isinstance(expression, legacy_ast.Name):
        raise ParseError(f"reduce-v1 tracer requires {role} to be a direct name")
    return ReduceName(expression.id)


def _freeze_expression(expression: object) -> object:
    """Detach the expression subset used by the first two slices from legacy AST."""

    if isinstance(expression, legacy_ast.Name):
        return ReduceName(expression.id)
    if isinstance(expression, legacy_ast.Index):
        return ReduceIndex(
            base=_freeze_expression(expression.base),
            index=_freeze_expression(expression.index),
        )
    if isinstance(expression, legacy_ast.Member):
        return ReduceMember(
            base=_freeze_expression(expression.base),
            attr=expression.attr,
        )
    if isinstance(expression, legacy_ast.BinOp) and expression.op in {"+", "-"}:
        return ReduceBinary(
            op=expression.op,
            left=_freeze_expression(expression.left),
            right=_freeze_expression(expression.right),
        )
    if isinstance(expression, legacy_ast.Call):
        return ReduceCall(expression.func, tuple(_freeze_expression(x) for x in expression.args))
    raise ParseError("reduce-v1 tracer requires name/index/member/additive clause expressions")


class _ReduceV1Parser(Parser):
    """Thin parser adapter for the Slice 1 and Slice 2 tracers."""

    def __init__(self, tokens):
        super().__init__(tokens)
        self._entry_name = ""
        self._inside_reduce = False
        self._inside_helper = False

    def parse_reduce_syntax(self, source_id: str) -> ReduceSyntax:
        self._skip_newlines()
        fields = []
        while self._check("KEYWORD", "field"):
            fields.append(self._parse_reduce_field())
            self._skip_newlines()
        functions = []
        while self._check("KEYWORD", "func"):
            functions.append(self._parse_reduce_function())
            self._skip_newlines()
        entry = self._parse_reduce_entry()
        self._skip_newlines()
        self._expect("EOF")
        return ReduceSyntax(
            source_id=source_id,
            profile=_PROFILE,
            fields=tuple(fields),
            functions=tuple(functions),
            entries=(entry,),
        )

    def _parse_reduce_function(self) -> ReduceFunction:
        token = self._peek()
        self._inside_helper = True
        try:
            function = self._parse_func_or_kernel(is_func=True)
        finally:
            self._inside_helper = False
        if (function.return_type not in {"f32", "vec2", "vec3", "vec4"} or
                len(function.body) != 1 or not isinstance(function.body[0], legacy_ast.Return)):
            _fail("RDX007", token.line, "reduce helpers require one typed return expression")
        return ReduceFunction(
            function.name, token.line,
            tuple(ReduceParameter(x.name, x.type) for x in function.params),
            function.return_type, _freeze_expression(function.body[0].value),
        )

    def _parse_reduce_field(self) -> ReduceField:
        field_token = self._expect("KEYWORD", "field")
        name = self._expect("IDENT").value
        self._expect("PUNCT", ":")
        element_type = self._parse_type()
        self._expect("PUNCT", "[")
        self._expect("PUNCT", "]")
        self._expect("NEWLINE")
        return ReduceField(name=name, element_type=element_type, line=field_token.line)

    def _parse_reduce_entry(self) -> ReduceEntry:
        entry_token = self._expect("KEYWORD", "kernel")
        name = self._expect("IDENT").value
        self._entry_name = name
        parameters = tuple(
            ReduceParameter(param.name, param.type) for param in self._parse_params()
        )
        body = self._parse_block()
        if len(body) != 1 or not isinstance(body[0], ReduceRegion):
            raise ParseError("reduce-v1 tracer requires exactly one reduce region")
        return ReduceEntry(
            logical_name=name,
            line=entry_token.line,
            parameters=parameters,
            region=body[0],
        )

    def _parse_statement(self):
        if self._inside_helper:
            return super()._parse_statement()
        if self._inside_reduce:
            return self._parse_reduce_clause()
        if self._check("IDENT", "reduce"):
            return self._parse_reduce_region()
        token = self._peek()
        raise ParseError(
            f"line {token.line}: reduce-v1 tracer requires exactly one reduce region"
        )

    def _parse_reduce_region(self) -> ReduceRegion:
        reduce_token = self._expect("IDENT", "reduce")
        index_name = self._expect("IDENT").value
        self._expect("KEYWORD", "in")
        self._expect("KEYWORD", "range")
        self._expect("PUNCT", "(")
        count = _name(self._parse_expr(), "range count")
        self._expect("PUNCT", ")")
        self._expect("IDENT", "ordering")
        self._expect("OP", "=")
        ordering = self._expect("IDENT", "unordered").value

        self._inside_reduce = True
        try:
            clauses = tuple(self._parse_block())
        finally:
            self._inside_reduce = False
        if not 1 <= len(clauses) <= 4:
            raise ParseError("reduce-v1 tracer requires one to four clauses")
        return ReduceRegion(
            logical_name=f"{self._entry_name}.reduce",
            line=reduce_token.line,
            index_name=index_name,
            count=count,
            ordering=ordering,
            clauses=clauses,
        )

    def _parse_reduce_clause(self) -> ReduceClause:
        result_token = self._expect("IDENT")
        self._expect("PUNCT", ":")
        result_type = self._parse_type()
        if result_type not in {"f32", "vec2", "vec3", "vec4"}:
            raise ParseError("reduce-v1 tracer requires an f32 or vec2/vec3/vec4 result")
        self._expect("OP", "=")
        operator = self._expect("IDENT").value
        if operator not in {"min", "max", "add"}:
            raise ParseError("reduce-v1 tracer requires min, max, or add")
        self._expect("PUNCT", "(")
        self._expect("IDENT", "identity")
        self._expect("OP", "=")
        identity = self._parse_reduce_identity(result_type, operator)
        self._expect("PUNCT", ")")
        self._expect("IDENT", "of")
        value = _freeze_expression(self._parse_expr())
        self._expect("NEWLINE")
        return ReduceClause(
            logical_name=result_token.value,
            line=result_token.line,
            result_type=result_type,
            operator=operator,
            identity=identity,
            value=value,
        )

    def _parse_reduce_identity(self, result_type: str, operator: str) -> object:
        expected = {"min": "+inf", "max": "-inf", "add": "+0.0"}[operator]
        if result_type == "f32":
            spelling = self._parse_identity_lane(allow_unsigned_zero=operator == "add")
            if spelling != expected and not (operator == "add" and spelling == "0.0"):
                raise ParseError(f"reduce-v1 {operator} identity must be {expected}")
            return 0.0 if operator == "add" else spelling

        constructor = self._expect(("TYPE" if result_type in {"vec3", "vec4"} else "IDENT"), result_type)
        self._expect("PUNCT", "(")
        lane_count = int(constructor.value[-1])
        lanes = []
        for lane_index in range(lane_count):
            lanes.append(self._parse_identity_lane())
            if lane_index + 1 < lane_count:
                self._expect("PUNCT", ",")
        self._expect("PUNCT", ")")
        if any(lane != expected for lane in lanes):
            raise ParseError(f"reduce-v1 {operator} identity lanes must be {expected}")
        return ReduceIdentity(type=result_type, lanes=tuple(lanes))

    def _parse_identity_lane(self, *, allow_unsigned_zero: bool = False) -> str:
        sign_token = self._accept("OP", "+") or self._accept("OP", "-")
        sign = sign_token.value if sign_token else ""
        if self._check("IDENT", "inf"):
            self._advance()
            return f"{sign}inf"
        number = self._expect("FLOAT").value
        spelling = f"{sign}{number}"
        if float(number) != 0.0 or (not sign and not allow_unsigned_zero):
            raise ParseError("reduce-v1 identity lane must be an explicit infinity or zero")
        return spelling


def parse_reduce_v1(source: str, source_id: str = "<memory>") -> ReduceSyntax:
    """Parse the Slice-1 scalar-add or Slice-2 scene-bounds Reduce-v1 tracer."""

    _diagnose_source(source, source_id)
    return _ReduceV1Parser(tokenize(source)).parse_reduce_syntax(source_id)
