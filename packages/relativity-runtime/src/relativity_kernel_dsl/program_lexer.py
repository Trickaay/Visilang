"""Lexer for the VisiLang general-purpose 'program' profile (L1).

Reuses the significant-indentation technique of the frozen `.rfrk` kernel lexer
(`lexer.py`): a flat token stream with INDENT/DEDENT/NEWLINE/EOF, bracket-aware
continuation, and the same indent-stack approach CPython's tokenizer uses. Kept
as a separate module so the frozen kernel lexer is not modified; adds string
literals and the general-purpose keyword set the kernel DSL lacks.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .program_errors import fail

KEYWORDS = {
    "fn", "let", "while", "if", "else", "return", "for", "in",
    "true", "false", "and", "or", "not",
    "import", "from", "export",
    "break", "continue",
    "type", "match",
}

# Longest-match-first so "==" is not two "=" tokens, and "->" is not "-" then ">".
_OPERATORS = ["==", "!=", "<=", ">=", "->", "+", "-", "*", "/", "%", "<", ">", "="]
_PUNCTUATION = ["(", ")", ",", ":", "[", "]", ".", "{", "}", "|"]
_OPENERS = ("(", "[", "{")
_CLOSERS = (")", "]", "}")

_TOKEN_RE = re.compile(r"""
    (?P<COMMENT>\#[^\n]*)
  | (?P<WHITESPACE>[ \t]+)
  | (?P<STRING>"(?:\\.|[^"\\\n])*")
  | (?P<FLOAT>\d+\.\d+([eE][+-]?\d+)?|\d+[eE][+-]?\d+)
  | (?P<INT>\d+)
  | (?P<IDENT>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<OP>""" + "|".join(re.escape(o) for o in _OPERATORS) + r""")
  | (?P<PUNCT>""" + "|".join(re.escape(p) for p in _PUNCTUATION) + r""")
""", re.VERBOSE)

_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r", "0": "\0"}


@dataclass
class Token:
    kind: str   # KEYWORD, IDENT, INT, FLOAT, STRING, OP, PUNCT, NEWLINE, INDENT, DEDENT, EOF
    value: str
    line: int


def _decode_string(text: str, line: int) -> str:
    # text includes the surrounding double quotes.
    body = text[1:-1]
    out = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\":
            i += 1
            if i >= len(body):
                fail("PRG001", "unterminated string escape", line)
            esc = body[i]
            if esc not in _ESCAPES:
                fail("PRG001", f"unsupported string escape '\\{esc}'", line)
            out.append(_ESCAPES[esc])
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def tokenize(source: str) -> list[Token]:
    if type(source) is not str:
        fail("PRG001", "source must be text")
    tokens: list[Token] = []
    indent_stack = [0]
    lines = source.split("\n")
    paren_depth = 0

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if paren_depth == 0 and (stripped == "" or stripped.startswith("#")):
            continue  # blank / comment-only lines never affect indentation

        if paren_depth == 0:
            indent = len(raw_line) - len(raw_line.lstrip(" "))
            if "\t" in raw_line[:indent]:
                fail("PRG001", "tabs are not allowed in indentation", line_no)
            if indent > indent_stack[-1]:
                indent_stack.append(indent)
                tokens.append(Token("INDENT", "", line_no))
            while indent < indent_stack[-1]:
                indent_stack.pop()
                tokens.append(Token("DEDENT", "", line_no))
            if indent != indent_stack[-1]:
                fail("PRG001", "inconsistent indentation", line_no)

        pos = 0
        while pos < len(raw_line):
            m = _TOKEN_RE.match(raw_line, pos)
            if not m:
                ch = raw_line[pos]
                if ch == '"':
                    fail("PRG001", "unterminated string literal", line_no)
                fail("PRG001", f"unexpected character {ch!r}", line_no)
            pos = m.end()
            kind = m.lastgroup
            text = m.group()
            if kind in ("WHITESPACE", "COMMENT"):
                continue
            if kind == "IDENT":
                tokens.append(Token("KEYWORD" if text in KEYWORDS else "IDENT", text, line_no))
            elif kind == "STRING":
                tokens.append(Token("STRING", _decode_string(text, line_no), line_no))
            elif kind == "OP":
                tokens.append(Token("OP", text, line_no))
            elif kind == "PUNCT":
                if text in _OPENERS:
                    paren_depth += 1
                elif text in _CLOSERS:
                    paren_depth = max(0, paren_depth - 1)
                tokens.append(Token("PUNCT", text, line_no))
            else:
                tokens.append(Token(kind, text, line_no))
        if paren_depth == 0:
            tokens.append(Token("NEWLINE", "", line_no))

    while len(indent_stack) > 1:
        indent_stack.pop()
        tokens.append(Token("DEDENT", "", len(lines)))
    tokens.append(Token("EOF", "", len(lines)))
    return tokens


__all__ = ("Token", "tokenize", "KEYWORDS")
