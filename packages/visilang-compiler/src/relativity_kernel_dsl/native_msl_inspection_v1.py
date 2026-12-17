"""Independent bounded lexer/parser and semantic inspection for NativeMSL-v1."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

from .native_msl_v1 import (
    NativeMSLArtifactV1,
    NativeMSLEligibilityV1,
)


_ERROR_MESSAGE = "NativeMSL-v1 source inspection failed"
_TRIVIA = frozenset({"WS", "COMMENT"})
_TYPES = frozenset({"bool", "int", "uint", "float", "float2", "float3", "float4", "packed_float3", "uchar", "uint3"})
_FORBIDDEN = frozenset({"texture", "texture1d", "texture2d", "texture3d", "sampler", "threadgroup", "atomic", "atomic_uint", "atomic_int"})
_TWO_CHAR = frozenset({"[[", "]]", "++", "--", "<=", ">=", "==", "!=", "||", "&&", "<<", ">>", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="})
_ONE_CHAR = frozenset("#<>{}()[];,.&=+-*/%!?:|^~")
_ASSIGN = frozenset({"=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^="})
_TYPE_LAYOUT = {
    "int": (4, 4), "uint": (4, 4), "float": (4, 4),
    "float2": (8, 8), "packed_float3": (12, 16), "float4": (16, 16),
}
_BUFFER_LAYOUT = {"int": 4, "uint": 4, "float": 4, "float2": 8, "float3": 16, "float4": 16}


@dataclass(frozen=True, slots=True)
class NativeMSLInspectionDiagnosticV1:
    code: str
    message: str
    node_id: None = None

    def __post_init__(self) -> None:
        if self.code != "NMSL200" or self.message != _ERROR_MESSAGE or self.node_id is not None:
            raise ValueError("invalid NativeMSL-v1 inspection diagnostic")


class NativeMSLInspectionErrorV1(ValueError):
    """Closed deterministic source-inspection failure with no partial result."""

    def __init__(self) -> None:
        self.diagnostics = (NativeMSLInspectionDiagnosticV1("NMSL200", _ERROR_MESSAGE),)
        super().__init__(f"NMSL200: {_ERROR_MESSAGE}")


@dataclass(frozen=True, slots=True)
class NativeMSLTokenV1:
    kind: str
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class NativeMSLInspectedUniformMemberV1:
    parameter_id: str
    msl_type: str
    offset: int
    size: int
    alignment: int


@dataclass(frozen=True, slots=True)
class NativeMSLInspectedPaddingV1:
    name: str
    offset: int
    size: int


@dataclass(frozen=True, slots=True)
class NativeMSLInspectedBufferStructV1:
    resource_id: str
    element_type: str
    element_stride: int


@dataclass(frozen=True, slots=True)
class NativeMSLInspectedArgumentV1:
    resource_id: str
    address_space: str
    is_const: bool
    msl_type: str
    category: str
    metal_index: int


@dataclass(frozen=True, slots=True)
class NativeMSLInspectedHelperV1:
    name: str
    return_type: str
    value_parameters: tuple[tuple[str, str], ...]
    hidden_resources: tuple[tuple[str, bool], ...]
    calls: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class NativeMSLAccessSiteV1:
    callable_name: str
    resource_id: str
    mode: str
    ordinal: int


@dataclass(frozen=True, slots=True)
class NativeMSLInspectionV1:
    schema: str
    source_sha256: str
    tokens: tuple[NativeMSLTokenV1, ...]
    uniform_members: tuple[NativeMSLInspectedUniformMemberV1, ...]
    uniform_pads: tuple[NativeMSLInspectedPaddingV1, ...]
    uniform_total_size: int
    buffer_structs: tuple[NativeMSLInspectedBufferStructV1, ...]
    logical_arguments: tuple[NativeMSLInspectedArgumentV1, ...]
    helper_signatures: tuple[NativeMSLInspectedHelperV1, ...]
    helper_graph: tuple[tuple[str, tuple[str, ...]], ...]
    access_sites: tuple[NativeMSLAccessSiteV1, ...]
    emitted_temp_order: tuple[str, ...]
    operation_order: tuple[str, ...]
    dispatch_guard_before_first_access: bool
    entrypoint_count: int
    unsupported_features: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _Function:
    return_type: str
    name: str
    arguments: tuple[tuple[NativeMSLTokenV1, ...], ...]
    body: tuple[NativeMSLTokenV1, ...]


@dataclass(frozen=True, slots=True)
class _Parsed:
    ubo_fields: tuple[tuple[str, str, int | None], ...]
    buffers: tuple[tuple[str, str], ...]
    helpers: tuple[_Function, ...]
    kernel: _Function


def _bad() -> None:
    raise NativeMSLInspectionErrorV1()


def lex_native_msl_v1(source: str) -> tuple[NativeMSLTokenV1, ...]:
    """Tokenize every ASCII source byte, retaining trivia spans for audit."""
    if type(source) is not str or not source or not source.isascii() or "\x00" in source or "\r" in source:
        _bad()
    result: list[NativeMSLTokenV1] = []
    i = 0
    n = len(source)
    while i < n:
        start = i
        ch = source[i]
        if ch in " \t\n\v\f":
            i += 1
            while i < n and source[i] in " \t\n\v\f":
                i += 1
            kind = "WS"
        elif source.startswith("//", i):
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            kind = "COMMENT"
        elif source.startswith("/*", i):
            end = source.find("*/", i + 2)
            if end < 0:
                _bad()
            i = end + 2
            kind = "COMMENT"
        elif ch == '"':
            i += 1
            escaped = False
            while i < n:
                current = source[i]
                if current == "\n":
                    _bad()
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    i += 1
                    break
                i += 1
            else:
                _bad()
            kind = "STRING"
        elif ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ch == "_":
            i += 1
            while i < n and (("A" <= source[i] <= "Z") or ("a" <= source[i] <= "z") or
                             ("0" <= source[i] <= "9") or source[i] == "_"):
                i += 1
            kind = "IDENT"
        elif "0" <= ch <= "9":
            i += 1
            while i < n and (("0" <= source[i] <= "9") or ("A" <= source[i] <= "F") or
                             ("a" <= source[i] <= "f") or source[i] in "xXuU.eE+-"):
                # Signs belong to a number only immediately after an exponent.
                if source[i] in "+-" and source[i - 1] not in "eE":
                    break
                i += 1
            kind = "NUMBER"
        elif source[i:i + 2] in _TWO_CHAR:
            i += 2
            kind = "PUNCT"
        elif ch in _ONE_CHAR:
            i += 1
            kind = "PUNCT"
        else:
            _bad()
        result.append(NativeMSLTokenV1(kind, source[start:i], start, i))
    if not result or result[0].start != 0 or result[-1].end != n or any(a.end != b.start for a, b in zip(result, result[1:])):
        _bad()
    return tuple(result)


class _Cursor:
    def __init__(self, tokens: tuple[NativeMSLTokenV1, ...]):
        self.tokens = tuple(token for token in tokens if token.kind not in _TRIVIA)
        self.i = 0

    def peek(self, offset: int = 0) -> NativeMSLTokenV1 | None:
        index = self.i + offset
        return self.tokens[index] if index < len(self.tokens) else None

    def take(self, text: str | None = None, kind: str | None = None) -> NativeMSLTokenV1:
        token = self.peek()
        if token is None or (text is not None and token.text != text) or (kind is not None and token.kind != kind):
            _bad()
        self.i += 1
        return token

    def done(self) -> bool:
        return self.i == len(self.tokens)


def _split(tokens: tuple[NativeMSLTokenV1, ...], separator: str = ",") -> tuple[tuple[NativeMSLTokenV1, ...], ...]:
    if not tokens:
        return ()
    result: list[tuple[NativeMSLTokenV1, ...]] = []
    start = 0
    depth = 0
    pairs = {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}
    for index, token in enumerate(tokens):
        if token.text == separator and depth == 0:
            if index == start:
                _bad()
            result.append(tokens[start:index])
            start = index + 1
        depth += pairs.get(token.text, 0)
        if depth < 0:
            _bad()
    if depth or start == len(tokens):
        _bad()
    result.append(tokens[start:])
    return tuple(result)


def _between(cursor: _Cursor, opening: str, closing: str) -> tuple[NativeMSLTokenV1, ...]:
    cursor.take(opening)
    start = cursor.i
    depth = 1
    while depth:
        token = cursor.peek()
        if token is None:
            _bad()
        cursor.i += 1
        if token.text == opening:
            depth += 1
        elif token.text == closing:
            depth -= 1
    return cursor.tokens[start:cursor.i - 1]


def _validate_balanced_expression(tokens: tuple[NativeMSLTokenV1, ...]) -> None:
    if not tokens or any(token.kind == "STRING" for token in tokens):
        _bad()
    stack: list[str] = []
    match = {")": "(", "]": "["}
    for token in tokens:
        if token.text in {"(", "["}:
            stack.append(token.text)
        elif token.text in match:
            if not stack or stack.pop() != match[token.text]:
                _bad()
        elif token.text in {"{", "}"}:
            _bad()
    if stack:
        _bad()


def _validate_block(tokens: tuple[NativeMSLTokenV1, ...]) -> None:
    """Consume the emitted statement/control subset; expressions stay bounded/balanced."""
    cursor = _Cursor(tokens)

    def block(stop_on_brace: bool = False) -> None:
        while not cursor.done() and (not stop_on_brace or cursor.peek().text != "}"):
            token = cursor.peek()
            if token.kind == "STRING" or token.text == "#":
                _bad()
            if token.text == "if":
                cursor.take("if")
                condition = _between(cursor, "(", ")")
                _validate_balanced_expression(condition)
                condition_text = tuple(item.text for item in condition)
                is_temp = len(condition_text) == 1 and condition_text[0].startswith("t_")
                is_guard = (len(condition_text) == 9 and condition_text[0].startswith(("i_", "s_")) and
                            condition_text[1:4] == ("<", "0", "||") and
                            condition_text[4] == condition_text[0] and
                            condition_text[5:8] == (">=", "ubo", ".") and condition_text[8].startswith("p_"))
                if not (is_temp or is_guard):
                    _bad()
                inner = _between(cursor, "{", "}")
                _validate_block(inner)
                if cursor.peek() is not None and cursor.peek().text == "else":
                    cursor.take("else")
                    _validate_block(_between(cursor, "{", "}"))
                continue
            if token.text == "for":
                cursor.take("for")
                header = _between(cursor, "(", ")")
                pieces = _split(header, ";")
                if len(pieces) != 3 or pieces[0][0].text != "int" or not any(t.text == "=" for t in pieces[0]):
                    _bad()
                for piece in pieces:
                    _validate_balanced_expression(piece)
                _validate_block(_between(cursor, "{", "}"))
                continue
            start = cursor.i
            depth = 0
            while True:
                current = cursor.peek()
                if current is None or (current.text == "}" and depth == 0):
                    _bad()
                cursor.i += 1
                if current.text in {"(", "["}:
                    depth += 1
                elif current.text in {")", "]"}:
                    depth -= 1
                    if depth < 0:
                        _bad()
                elif current.text == ";" and depth == 0:
                    break
                elif current.text in {"{", "}"}:
                    _bad()
            statement = cursor.tokens[start:cursor.i - 1]
            if not statement:
                _bad()
            _validate_balanced_expression(statement)
    block()
    if not cursor.done():
        _bad()


def _block_inventory(tokens: tuple[NativeMSLTokenV1, ...]):
    """Return a closed inventory of every executable statement/control node."""
    cursor = _Cursor(tokens)
    inventory = []
    while not cursor.done():
        token = cursor.peek()
        if token.text in {"if", "for"}:
            kind = cursor.take().text
            header = _between(cursor, "(", ")")
            inventory.append((kind, tuple(item.text for item in header)))
            inventory.extend(_block_inventory(_between(cursor, "{", "}")))
            if kind == "if" and cursor.peek() is not None and cursor.peek().text == "else":
                cursor.take("else")
                inventory.extend(_block_inventory(_between(cursor, "{", "}")))
            continue
        start = cursor.i
        depth = 0
        while True:
            current = cursor.peek()
            if current is None:
                _bad()
            cursor.i += 1
            depth += current.text in {"(", "["}
            depth -= current.text in {")", "]"}
            if current.text == ";" and depth == 0:
                break
        statement = cursor.tokens[start:cursor.i - 1]
        if not statement:
            _bad()
        texts = tuple(item.text for item in statement)
        if texts[0] == "return":
            inventory.append(("return_bare" if len(texts) == 1 else "return_value", texts))
        elif (len(texts) >= 4 and texts[0] in _TYPES and statement[1].kind == "IDENT" and texts[2] == "="):
            name = texts[1]
            if name.startswith("t_"):
                inventory.append(("temp_declaration", texts))
            elif name.startswith("v_"):
                inventory.append(("value_declaration", texts))
            elif (texts[0] == "int" and tuple(texts[3:]) == ("int", "(", "gid", ".", "x", ")")):
                inventory.append(("grid_declaration", texts))
            else:
                _bad()
        elif texts[:3] == ("(", "void", ")"):
            inventory.append(("evaluate", texts))
        else:
            assignment = next((item for item in _ASSIGN if item in texts), None)
            if assignment is None:
                _bad()
            lhs = texts[0]
            if lhs.startswith("buf_"):
                inventory.append(("store", texts))
            elif lhs.startswith("v_"):
                inventory.append(("set_local", texts))
            elif lhs.startswith("t_"):
                inventory.append(("temp_assignment", texts))
            else:
                _bad()
    return tuple(inventory)


def _parse_function(cursor: _Cursor, *, kernel: bool) -> _Function:
    if kernel:
        cursor.take("kernel")
        return_type = cursor.take("void").text
        name = cursor.take(kind="IDENT").text
    else:
        return_type = cursor.take(kind="IDENT").text
        name = cursor.take(kind="IDENT").text
        if return_type not in _TYPES - {"uchar", "uint3", "packed_float3"} or not name.startswith("fn_"):
            _bad()
    arguments = _split(_between(cursor, "(", ")"))
    body = _between(cursor, "{", "}")
    _validate_block(body)
    return _Function(return_type, name, arguments, body)


def _parse(tokens: tuple[NativeMSLTokenV1, ...]) -> _Parsed:
    cursor = _Cursor(tokens)
    cursor.take("#")
    cursor.take("include")
    cursor.take("<")
    cursor.take("metal_stdlib")
    cursor.take(">")
    cursor.take("using")
    cursor.take("namespace")
    cursor.take("metal")
    cursor.take(";")

    cursor.take("struct")
    cursor.take("UBO")
    ubo_body = _between(cursor, "{", "}")
    cursor.take(";")
    if not ubo_body or ubo_body[-1].text != ";":
        _bad()
    fields = []
    for declaration in _split(ubo_body[:-1], ";"):
        if not declaration:
            continue
        if len(declaration) == 2:
            field_type, name = declaration
            if field_type.text not in _TYPE_LAYOUT or name.kind != "IDENT" or not name.text.startswith("p_"):
                _bad()
            fields.append((field_type.text, name.text, None))
        elif (len(declaration) == 5 and declaration[0].text == "uchar" and
              declaration[1].kind == "IDENT" and declaration[2].text == "[" and
              declaration[3].kind == "NUMBER" and declaration[4].text == "]"):
            fields.append(("uchar", declaration[1].text, _decimal(declaration[3].text)))
        else:
            _bad()
    if not fields:
        _bad()

    buffers = []
    while cursor.peek() is not None and cursor.peek().text == "struct" and cursor.peek(1) is not None and cursor.peek(1).text.startswith("B_"):
        cursor.take("struct")
        name = cursor.take(kind="IDENT").text
        body = _between(cursor, "{", "}")
        cursor.take(";")
        if len(body) != 6 or body[0].text not in _BUFFER_LAYOUT or body[1].text != "data" or body[2].text != "[" or body[3].text != "1" or body[4].text != "]" or body[5].text != ";":
            _bad()
        buffers.append((name[2:], body[0].text))

    helpers = []
    while cursor.peek() is not None and cursor.peek().text != "kernel":
        helpers.append(_parse_function(cursor, kernel=False))
    kernel = _parse_function(cursor, kernel=True)
    if not cursor.done() or kernel.name != "main0" or kernel.return_type != "void":
        _bad()
    return _Parsed(tuple(fields), tuple(buffers), tuple(helpers), kernel)


def _decimal(text: str) -> int:
    if not text or any(ch < "0" or ch > "9" for ch in text):
        _bad()
    value = int(text, 10)
    if value < 0 or value > 0xFFFFFFFF:
        _bad()
    return value


def _identifier_id(token: str, prefix: str, expected: tuple[str, ...]) -> str:
    if not token.startswith(prefix):
        _bad()
    suffix = token[len(prefix):]
    direct = tuple(item for item in expected if item == suffix)
    encoded = []
    if len(suffix) % 2 == 0 and suffix and all(ch in "0123456789abcdef" for ch in suffix):
        try:
            decoded = bytes.fromhex(suffix).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            decoded = ""
        encoded = [item for item in expected if item == decoded]
    choices = tuple((*direct, *encoded))
    if len(set(choices)) != 1:
        _bad()
    return choices[0]


def _subsequence(tokens: tuple[NativeMSLTokenV1, ...], texts: tuple[str, ...]) -> int:
    values = tuple(token.text for token in tokens)
    for index in range(len(values) - len(texts) + 1):
        if values[index:index + len(texts)] == texts:
            return index
    return -1


def _parse_kernel_argument(segment: tuple[NativeMSLTokenV1, ...], resource_ids: tuple[str, ...]):
    texts = tuple(token.text for token in segment)
    if texts == ("constant", "UBO", "&", "ubo", "[[", "buffer", "(", "0", ")", "]]" ):
        return ("ubo", None)
    if texts == ("uint3", "gid", "[[", "thread_position_in_grid", "]]" ):
        return ("grid", None)
    const = bool(texts and texts[0] == "const")
    offset = 1 if const else 0
    if len(texts) != offset + 10 or texts[offset] != "device" or not texts[offset + 1].startswith("B_") or texts[offset + 2] != "&" or not texts[offset + 3].startswith("buf_") or texts[offset + 4:offset + 7] != ("[[", "buffer", "(") or texts[offset + 8:offset + 10] != (")", "]]",):
        _bad()
    rid_type = _identifier_id(texts[offset + 1], "B_", resource_ids)
    rid_name = _identifier_id(texts[offset + 3], "buf_", resource_ids)
    if rid_type != rid_name:
        _bad()
    return ("resource", (rid_type, const, _decimal(texts[offset + 7])))


def _parse_helper_argument(segment: tuple[NativeMSLTokenV1, ...], resource_ids: tuple[str, ...]):
    texts = tuple(token.text for token in segment)
    const = bool(texts and texts[0] == "const")
    offset = 1 if const else 0
    if len(texts) == offset + 4 and texts[offset] == "device" and texts[offset + 1].startswith("B_") and texts[offset + 2] == "&" and texts[offset + 3].startswith("buf_"):
        first = _identifier_id(texts[offset + 1], "B_", resource_ids)
        second = _identifier_id(texts[offset + 3], "buf_", resource_ids)
        if first != second:
            _bad()
        return ("resource", (first, const))
    if len(texts) == 2 and texts[0] in _TYPES and segment[1].kind == "IDENT" and texts[1].startswith("v_"):
        return ("value", (texts[0], texts[1]))
    _bad()


def _calls(body: tuple[NativeMSLTokenV1, ...], helper_names: frozenset[str]) -> tuple[str, ...]:
    result = []
    for index, token in enumerate(body[:-1]):
        if token.text in helper_names and body[index + 1].text == "(":
            result.append(token.text)
    return tuple(result)


def _resource_references(body: tuple[NativeMSLTokenV1, ...], resource_ids: tuple[str, ...]):
    result = []
    for i in range(len(body) - 3):
        token = body[i]
        if token.kind != "IDENT" or not token.text.startswith("buf_") or body[i + 1].text != "." or body[i + 2].text != "data" or body[i + 3].text != "[":
            continue
        rid = _identifier_id(token.text, "buf_", resource_ids)
        depth = 1
        j = i + 4
        while j < len(body) and depth:
            depth += (body[j].text == "[") - (body[j].text == "]")
            j += 1
        if depth:
            _bad()
        mode = "write" if j < len(body) and body[j].text in _ASSIGN else "read"
        result.append((i, rid, mode))
    return tuple(result)


def _ordered_union(items):
    result = []
    for item in items:
        if item not in result:
            result.append(item)
    return tuple(result)


def _temporary_node_id(name: str) -> str:
    value = name[:-7] if name.endswith("_target") else name
    if not value.startswith("t_"):
        _bad()
    encoded = value[2:]
    if not encoded or len(encoded) % 2 or any(ch not in "0123456789abcdef" for ch in encoded):
        _bad()
    try:
        return bytes.fromhex(encoded).decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        _bad()


def _temporary_operation_matches(operation: str, statement: tuple[NativeMSLTokenV1, ...]) -> bool:
    texts = tuple(token.text for token in statement)
    if "=" not in texts:
        return False
    rhs = texts[texts.index("=") + 1:]
    if operation in {"load", "store_read"}:
        return "data" in rhs and any(item.startswith("buf_") for item in rhs)
    if operation == "call":
        return any(item.startswith("fn_") for item in rhs)
    if operation == "constant":
        return any(token.kind == "NUMBER" for token in statement) or any(item in {"true", "false"} for item in rhs)
    if operation == "construct":
        return bool(rhs and rhs[0] in _TYPES and "(" in rhs)
    if operation.startswith("intrinsic:"):
        return operation.split(":", 1)[1] in rhs
    if operation.startswith("swizzle:"):
        return "." in rhs and operation.split(":", 1)[1] in rhs
    if operation.startswith("cast:"):
        return "as_type" in rhs or bool(rhs and rhs[0] in _TYPES)
    if operation.startswith("unary:"):
        operator = operation.split(":", 1)[1]
        return ("!" in rhs) if operator == "not" else (operator in rhs or "uint" in rhs)
    if operation.startswith("binary:"):
        operator = operation.split(":", 1)[1]
        return operator in rhs or (operator in {"+", "-", "*", ">>"} and "as_type" in rhs)
    if operation.startswith("short_circuit:"):
        return True
    if operation == "value_ref":
        return bool(rhs) and not any(item.startswith("buf_") or item.startswith("fn_") for item in rhs)
    return False


def _trace_positions(significant: tuple[NativeMSLTokenV1, ...], events) -> tuple[int, ...]:
    """Bind every trace event to ordered source syntax without emitter helpers."""
    positions = []
    cursor = 0
    last_for = -1
    for event in events:
        operation = event.operation
        position = -1
        if event.temporary:
            if _temporary_node_id(event.temporary) != event.node_id:
                _bad()
            for index in range(cursor, len(significant)):
                if significant[index].text == event.temporary and index + 1 < len(significant) and significant[index + 1].text == "=":
                    end = index + 2
                    depth = 0
                    while end < len(significant):
                        depth += significant[end].text in {"(", "["}
                        depth -= significant[end].text in {")", "]"}
                        if significant[end].text == ";" and depth == 0:
                            break
                        end += 1
                    if end >= len(significant) or not _temporary_operation_matches(operation, significant[max(0, index - 1):end]):
                        _bad()
                    position = index
                    break
        elif operation == "let":
            needle = "v_" + event.node_id
            position = next((i for i in range(cursor, len(significant) - 1)
                             if significant[i].text == needle and significant[i + 1].text == "="), -1)
        elif operation.startswith("set_local"):
            position = next((i for i in range(cursor, len(significant) - 1)
                             if significant[i].text.startswith("v_") and significant[i + 1].text == "="), -1)
        elif operation == "evaluate":
            position = next((i for i in range(max(cursor, 1), len(significant))
                             if significant[i].text == "void" and significant[i - 1].text == "("), -1)
        elif operation == "store_write":
            for i in range(cursor, len(significant) - 4):
                if significant[i].text.startswith("buf_") and significant[i + 1].text == "." and significant[i + 2].text == "data":
                    depth = 0
                    j = i + 3
                    while j < len(significant):
                        depth += significant[j].text == "["
                        depth -= significant[j].text == "]"
                        j += 1
                        if depth == 0:
                            break
                    if j < len(significant) and significant[j].text in _ASSIGN:
                        position = i
                        break
        elif operation == "if":
            position = next((i for i in range(cursor, len(significant)) if significant[i].text == "if"), -1)
        elif operation == "serial_for:count":
            position = next((i for i in range(cursor, len(significant)) if significant[i].text == "for"), -1)
            last_for = position
        elif operation == "serial_for:index":
            position = last_for
        elif operation == "return":
            position = next((i for i in range(cursor, len(significant)) if significant[i].text == "return"), -1)
        if position < 0 or (positions and position < positions[-1]):
            _bad()
        positions.append(position)
        cursor = position + (0 if operation == "serial_for:count" else 1)
    return tuple(positions)


def _inspect(artifact: NativeMSLArtifactV1, eligibility: NativeMSLEligibilityV1) -> NativeMSLInspectionV1:
    if type(artifact) is not NativeMSLArtifactV1 or type(eligibility) is not NativeMSLEligibilityV1 or eligibility.status != "ELIGIBLE":
        _bad()
    source = artifact.msl_source
    if artifact.msl_utf8 != source.encode("utf-8") or not source.endswith("\n"):
        _bad()
    tokens = lex_native_msl_v1(source)
    significant = tuple(token for token in tokens if token.kind not in _TRIVIA)
    forbidden = tuple(sorted({token.text for token in significant
                              if token.kind == "IDENT" and
                              (token.text in _FORBIDDEN or token.text.startswith(("texture", "threadgroup", "atomic_")))}))
    if forbidden or any(token.kind == "STRING" for token in significant):
        _bad()
    parsed = _parse(tokens)

    member_ids = tuple(item.parameter_id for item in artifact.uniform_members)
    members = []
    pads = []
    cursor = 0
    pad_index = 0
    member_index = 0
    for physical, name, array_size in parsed.ubo_fields:
        if physical == "uchar":
            size = array_size
            if size is None or name != f"_pad{pad_index}":
                _bad()
            pads.append(NativeMSLInspectedPaddingV1(name, cursor, size))
            cursor += size
            pad_index += 1
        else:
            if member_index >= len(member_ids):
                _bad()
            parameter_id = _identifier_id(name, "p_", member_ids)
            size, alignment = _TYPE_LAYOUT[physical]
            expected_offset = ((cursor + alignment - 1) // alignment) * alignment
            if expected_offset != cursor:
                _bad()
            members.append(NativeMSLInspectedUniformMemberV1(parameter_id, physical, cursor, size, alignment))
            cursor += size
            member_index += 1
    if cursor % 16 or member_index != len(member_ids):
        _bad()
    actual_members = tuple((x.parameter_id, x.msl_type, x.offset, x.size, x.alignment) for x in members)
    expected_members = tuple((x.parameter_id, x.msl_type, x.offset, x.size, x.alignment) for x in artifact.uniform_members)
    actual_pads = tuple((x.name, x.offset, x.size) for x in pads)
    expected_pads = tuple((x.name, x.offset, x.size) for x in artifact.uniform_pads)
    if actual_members != expected_members or actual_pads != expected_pads or cursor != artifact.uniform_total_size:
        _bad()

    resource_ids = tuple(item.resource_id for item in artifact.resources)
    buffer_structs = []
    for source_id, element_type in parsed.buffers:
        rid = _identifier_id("B_" + source_id, "B_", resource_ids)
        buffer_structs.append(NativeMSLInspectedBufferStructV1(rid, element_type, _BUFFER_LAYOUT[element_type]))
    if len(buffer_structs) != len(resource_ids) or len({x.resource_id for x in buffer_structs}) != len(resource_ids):
        _bad()
    expected_buffers = {x.resource_id: (x.msl_element_type, x.element_stride) for x in artifact.resources}
    if {x.resource_id: (x.element_type, x.element_stride) for x in buffer_structs} != expected_buffers:
        _bad()

    kernel_parts = tuple(_parse_kernel_argument(part, resource_ids) for part in parsed.kernel.arguments)
    if not kernel_parts or kernel_parts[0][0] != "ubo" or kernel_parts[-1][0] != "grid" or sum(x[0] == "ubo" for x in kernel_parts) != 1 or sum(x[0] == "grid" for x in kernel_parts) != 1:
        _bad()
    raw_arguments = tuple(item[1] for item in kernel_parts if item[0] == "resource")
    if tuple(x[2] for x in raw_arguments) != tuple(range(1, len(raw_arguments) + 1)):
        _bad()
    by_binding = {item.resource_id: item for item in artifact.resources}
    arguments = tuple(NativeMSLInspectedArgumentV1(
        rid, "device", const, expected_buffers[rid][0], "readonly" if const else "readwrite", index
    ) for rid, const, index in raw_arguments)
    expected_argument_order = tuple(item.resource_id for item in sorted(artifact.resources, key=lambda x: x.metal_index))
    if tuple(x.resource_id for x in arguments) != expected_argument_order:
        _bad()
    for argument in arguments:
        binding = by_binding[argument.resource_id]
        if (argument.metal_index != binding.metal_index or argument.is_const != (binding.semantic_mode == "read") or
                argument.category != binding.metal_category):
            _bad()
    categories = tuple(x.category for x in arguments)
    if categories != tuple(sorted(categories, key=lambda x: 0 if x == "readonly" else 1)):
        _bad()

    helper_names = frozenset(function.name for function in parsed.helpers)
    expected_helper_names = tuple("fn_" + item for item in eligibility.closure_function_ids)
    if tuple(function.name for function in parsed.helpers) != expected_helper_names or len(helper_names) != len(parsed.helpers):
        _bad()
    helper_arguments = {}
    helper_calls = {}
    direct_refs = {}
    for function in parsed.helpers:
        parts = tuple(_parse_helper_argument(part, resource_ids) for part in function.arguments)
        values = tuple(item[1] for item in parts if item[0] == "value")
        hidden = tuple(item[1] for item in parts if item[0] == "resource")
        if parts != tuple((*(("value", item) for item in values), *(("resource", item) for item in hidden))):
            _bad()
        helper_arguments[function.name] = (values, hidden)
        helper_calls[function.name] = _calls(function.body, helper_names)
        if any(call not in helper_names for call in helper_calls[function.name]):
            _bad()
        direct_refs[function.name] = _resource_references(function.body, resource_ids)

    closure_resources = {}
    closure_modes = {}
    for function in parsed.helpers:
        ordered = [rid for _, rid, _ in direct_refs[function.name]]
        modes = {rid: mode for _, rid, mode in direct_refs[function.name]}
        for callee in helper_calls[function.name]:
            if callee not in closure_resources:
                _bad()
            for rid in closure_resources[callee]:
                if rid not in ordered:
                    ordered.append(rid)
                inherited = closure_modes[callee][rid]
                if modes.get(rid) != "write" and inherited == "write":
                    modes[rid] = "write"
                else:
                    modes.setdefault(rid, inherited)
        closure_resources[function.name] = tuple(ordered)
        closure_modes[function.name] = modes
        _, hidden = helper_arguments[function.name]
        expected_hidden = tuple((rid, modes.get(rid) != "write") for rid in ordered)
        if hidden != expected_hidden:
            _bad()

    helpers = tuple(NativeMSLInspectedHelperV1(
        function.name, function.return_type, helper_arguments[function.name][0],
        helper_arguments[function.name][1], helper_calls[function.name],
    ) for function in parsed.helpers)

    kernel_refs = _resource_references(parsed.kernel.body, resource_ids)
    kernel_calls = _calls(parsed.kernel.body, helper_names)
    modes = {}
    first_callable = {}
    for _, rid, mode in kernel_refs:
        first_callable.setdefault(rid, "main0")
        if mode == "write" or rid not in modes:
            modes[rid] = mode
    for callee in kernel_calls:
        for rid in closure_resources[callee]:
            first_callable.setdefault(rid, callee)
            inherited = closure_modes[callee][rid]
            if inherited == "write" or rid not in modes:
                modes[rid] = inherited
    eligibility_by_id = {item.resource_id: item for item in eligibility.resources}
    if set(modes) != set(eligibility_by_id) or tuple(artifact.logical_resource_order) != eligibility.logical_resource_order:
        _bad()
    site_order = _ordered_union(
        tuple(rid for function in parsed.helpers for _, rid, _ in direct_refs[function.name]) +
        tuple(rid for _, rid, _ in kernel_refs)
    )
    if set(site_order) != set(eligibility.logical_resource_order):
        _bad()
    sites_by_id = {}
    for rid in eligibility.logical_resource_order:
        expected = eligibility_by_id[rid].access
        actual = modes[rid]
        if expected == "readwrite":
            # Multiple direct sites can aggregate to readwrite.
            direct_modes = {mode for _, item, mode in kernel_refs if item == rid}
            for function in parsed.helpers:
                direct_modes.update(mode for _, item, mode in direct_refs[function.name] if item == rid)
            actual = "readwrite" if direct_modes == {"read", "write"} else actual
        if actual != expected:
            _bad()
        sites_by_id[rid] = (first_callable[rid], actual)
    sites = tuple(NativeMSLAccessSiteV1(sites_by_id[rid][0], rid, sites_by_id[rid][1], ordinal)
                  for ordinal, rid in enumerate(site_order))
    for argument in arguments:
        if argument.is_const and modes[argument.resource_id] != "read":
            _bad()

    count_names = ("p_" + artifact.dispatch.count_parameter_id,
                   "p_" + artifact.dispatch.count_parameter_id.encode("utf-8").hex())
    body = parsed.kernel.body
    body_text = tuple(token.text for token in body)
    declarations = []
    for index in range(len(body) - 5):
        if body[index].text == "int" and body[index + 1].kind == "IDENT" and body[index + 2].text == "=" and body[index + 3].text == "int" and body[index + 4].text == "(" and body[index + 5].text == "gid":
            declarations.append(body[index + 1].text)
    if len(declarations) != 1:
        _bad()
    index_name = declarations[0]
    guard_positions = []
    for count_name in count_names:
        shape = ("if", "(", index_name, "<", "0", "||", index_name, ">=", "ubo", ".", count_name, ")", "{", "return", ";", "}")
        pos = _subsequence(body, shape)
        if pos >= 0:
            guard_positions.append(pos)
    if len(guard_positions) != 1:
        _bad()
    first_access = next((i for i, token in enumerate(body) if token.text.startswith("buf_")), len(body))
    if guard_positions[0] >= first_access:
        _bad()

    declared_temps = []
    all_function_bodies = tuple(function.body for function in parsed.helpers) + (body,)
    for function_body in all_function_bodies:
        for index in range(1, len(function_body) - 1):
            token = function_body[index]
            if token.kind == "IDENT" and token.text.startswith("t_") and function_body[index - 1].text in _TYPES and function_body[index + 1].text == "=":
                declared_temps.append(token.text)
    expected_temps = tuple(item.temporary for item in artifact.emitted_operations if item.temporary)
    if tuple(declared_temps) != expected_temps or len(declared_temps) != len(set(declared_temps)):
        _bad()
    operations = tuple(item.operation for item in artifact.emitted_operations)
    kernel_inventory = _block_inventory(body)
    helper_inventory = tuple(item for function in parsed.helpers for item in _block_inventory(function.body))
    complete_inventory = helper_inventory + kernel_inventory
    kinds = tuple(item[0] for item in complete_inventory)
    kernel_kinds = tuple(item[0] for item in kernel_inventory)
    helper_kinds = tuple(item[0] for item in helper_inventory)
    if (kernel_kinds.count("grid_declaration") != 1 or helper_kinds.count("grid_declaration") != 0 or
            kernel_kinds.count("return_bare") != 1 or helper_kinds.count("return_bare") != 0 or
            helper_kinds.count("return_value") != operations.count("return")):
        _bad()
    if operations:
        expected_if = 1 + operations.count("if") + sum(item.startswith("short_circuit:") for item in operations)
        if (kinds.count("if") != expected_if or
                kinds.count("for") != operations.count("serial_for:index") or
                kinds.count("value_declaration") != operations.count("let") or
                kinds.count("store") != operations.count("store_write") or
                kinds.count("set_local") != sum(item.startswith("set_local") for item in operations) or
                kinds.count("temp_assignment") != sum(item.startswith("short_circuit:") for item in operations) or
                kinds.count("evaluate") != operations.count("evaluate")):
            _bad()
    else:
        # Frozen scalar-copy fast path predates the trace ledger but has one exact
        # load declaration and one store in addition to the grid declaration/guard.
        if (kinds.count("if") != 1 or kinds.count("for") or kinds.count("evaluate") or
                kinds.count("value_declaration") != 1 or kinds.count("store") != 1 or
                kinds.count("set_local") or kinds.count("temp_assignment") or kinds.count("return_value")):
            _bad()
    if operations:
        _trace_positions(significant, artifact.emitted_operations)
        if operations.count("serial_for:index") != sum(1 for function_body in all_function_bodies for token in function_body if token.text == "for"):
            _bad()
        if operations.count("store_write") != sum(1 for function_body in all_function_bodies for _, _, mode in _resource_references(function_body, resource_ids) if mode == "write"):
            _bad()

    return NativeMSLInspectionV1(
        "relativity.native-msl-inspection/v1", hashlib.sha256(artifact.msl_utf8).hexdigest(), tokens,
        tuple(members), tuple(pads), cursor, tuple(buffer_structs), arguments, helpers,
        tuple((item.name, item.calls) for item in helpers), tuple(sites), expected_temps,
        operations, True, 1, (),
    )


def inspect_native_msl_v1(artifact, eligibility) -> NativeMSLInspectionV1:
    """Inspect one artifact independently; any mismatch is exact NMSL200."""
    try:
        return _inspect(artifact, eligibility)
    except NativeMSLInspectionErrorV1:
        raise
    except Exception:
        raise NativeMSLInspectionErrorV1() from None


__all__ = (
    "NativeMSLInspectionDiagnosticV1", "NativeMSLInspectionErrorV1", "NativeMSLTokenV1",
    "NativeMSLInspectedUniformMemberV1", "NativeMSLInspectedPaddingV1",
    "NativeMSLInspectedBufferStructV1", "NativeMSLInspectedArgumentV1",
    "NativeMSLInspectedHelperV1", "NativeMSLAccessSiteV1", "NativeMSLInspectionV1",
    "lex_native_msl_v1", "inspect_native_msl_v1",
)
