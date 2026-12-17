"""Recursive-descent parser for the VisiLang 'program' profile (L1).

Consumes the `program_lexer` token stream and produces a `program_ast.Program`.
Parse failures raise `ProgramError` (code PRG001) with the offending source line.
Grammar (indentation-delimited blocks, as in the kernel DSL):

    program    := (func_decl | type_decl | import)*
    func_decl  := 'export'? 'fn' IDENT '(' params? ')' ('->' IDENT)? ':' block
    type_decl  := 'export'? 'type' IDENT '=' IDENT ('|' IDENT)*   -- a tagged-union / sum type
    params     := param (',' param)*  --  param := IDENT (':' IDENT)?  (optional type annotation)
    block      := NEWLINE INDENT stmt+ DEDENT
    stmt       := let | assign | if | while | for | match | return | break | continue | expr_stmt
    match      := 'match' expr ':' NEWLINE INDENT arm+ DEDENT -- arm := (IDENT ['(' IDENT ')'] | '_') ':' block
    let        := 'let' IDENT '=' expr
    assign     := IDENT '=' expr
    if         := 'if' expr ':' block ('else' ':' block)?
    while      := 'while' expr ':' block
    return     := 'return' expr?
    expr       := or_expr (precedence: or, and, not, cmp, +/-, * / %, unary -, postfix)
    postfix    := primary ('[' expr ']' | '.' IDENT | '(' args? ')')*
    primary    := INT | FLOAT | STRING | 'true' | 'false' | call | IDENT | '(' expr ')'
    call       := IDENT '(' (expr (',' expr)*)? ')'

A bare `IDENT(args)` parses to an A.Call (name-keyed: builtin / module function /
variable holding a function value). A trailing `(args)` on any other postfix node
parses to an A.CallExpr whose callee expression must evaluate to a function value.
"""
from __future__ import annotations

from . import program_ast as A
from .program_errors import fail
from .program_lexer import Token, tokenize

_CMP = {"==", "!=", "<", "<=", ">", ">="}


class _Parser:
    def __init__(self, tokens: list[Token]):
        self.toks = tokens
        self.i = 0

    def peek(self) -> Token:
        return self.toks[self.i]

    def peek2(self) -> Token:
        j = self.i + 1
        return self.toks[j] if j < len(self.toks) else self.toks[-1]

    def at(self, kind: str, value: str | None = None) -> bool:
        t = self.peek()
        return t.kind == kind and (value is None or t.value == value)

    def advance(self) -> Token:
        t = self.toks[self.i]
        if t.kind != "EOF":
            self.i += 1
        return t

    def expect(self, kind: str, value: str | None = None) -> Token:
        t = self.peek()
        if t.kind != kind or (value is not None and t.value != value):
            want = f"{kind} {value!r}" if value is not None else kind
            got = f"{t.kind} {t.value!r}".strip()
            fail("PRG001", f"expected {want}, got {got}", t.line)
        return self.advance()

    def skip_newlines(self) -> None:
        while self.at("NEWLINE"):
            self.advance()

    # ---- top level ----

    def parse_program(self) -> A.Program:
        funcs = []
        imports = []
        types = []
        self.skip_newlines()
        while not self.at("EOF"):
            if self.at("KEYWORD", "from"):
                imports.append(self.parse_import())
            elif self.at("KEYWORD", "type"):
                types.append(self.parse_type_decl())
            elif self.at("KEYWORD", "export"):
                self.advance()
                if self.at("KEYWORD", "fn"):
                    funcs.append(self.parse_func(exported=True))
                elif self.at("KEYWORD", "type"):
                    types.append(self.parse_type_decl(exported=True))
                else:
                    fail("PRG001", "'export' must be followed by 'fn' or 'type'", self.peek().line)
            elif self.at("KEYWORD", "fn"):
                funcs.append(self.parse_func())
            else:
                t = self.peek()
                fail("PRG001", "only 'fn', 'export fn', 'type', 'export type' and 'from ... import' are allowed at top level", t.line)
            self.skip_newlines()
        return A.Program(funcs, imports, types)

    def parse_type_decl(self, exported: bool = False) -> A.TypeDecl:
        line = self.expect("KEYWORD", "type").line
        name = self.expect("IDENT").value
        self.expect("OP", "=")
        variants = [self.expect("IDENT").value]
        while self.at("PUNCT", "|"):
            self.advance()
            variants.append(self.expect("IDENT").value)
        t = self.peek()
        if t.kind not in ("NEWLINE", "EOF"):
            fail("PRG001", f"unexpected {t.kind} {t.value!r} in type declaration", t.line)
        if t.kind == "NEWLINE":
            self.advance()
        return A.TypeDecl(name, variants, line, exported)

    def parse_import(self) -> A.Import:
        line = self.expect("KEYWORD", "from").line
        module = self.expect("IDENT").value
        self.expect("KEYWORD", "import")
        names = [self.expect("IDENT").value]
        while self.at("PUNCT", ","):
            self.advance()
            names.append(self.expect("IDENT").value)
        t = self.peek()
        if t.kind not in ("NEWLINE", "EOF"):
            fail("PRG001", f"unexpected {t.kind} {t.value!r} after import", t.line)
        if t.kind == "NEWLINE":
            self.advance()
        return A.Import(module, names, line)

    def parse_func(self, exported: bool = False) -> A.Func:
        line = self.expect("KEYWORD", "fn").line
        name = self.expect("IDENT").value
        self.expect("PUNCT", "(")
        params: list[str] = []
        param_types: dict = {}

        def param():
            pname = self.expect("IDENT").value
            params.append(pname)
            if self.at("PUNCT", ":"):               # optional `name: Type`
                self.advance()
                param_types[pname] = self.expect("IDENT").value

        if not self.at("PUNCT", ")"):
            param()
            while self.at("PUNCT", ","):
                self.advance()
                param()
        self.expect("PUNCT", ")")
        return_type = None
        if self.at("OP", "->"):                     # optional `-> Type`
            self.advance()
            return_type = self.expect("IDENT").value
        self.expect("PUNCT", ":")
        body = self.parse_block()
        return A.Func(name, params, body, line, exported,
                      param_types=param_types or None, return_type=return_type)

    def parse_block(self) -> list:
        self.expect("NEWLINE")
        self.expect("INDENT")
        stmts = []
        while not self.at("DEDENT") and not self.at("EOF"):
            stmts.append(self.parse_stmt())
        self.expect("DEDENT")
        if not stmts:
            fail("PRG001", "block must contain at least one statement", self.peek().line)
        return stmts

    # ---- statements ----

    def parse_stmt(self):
        if self.at("KEYWORD", "let"):
            return self.parse_let()
        if self.at("KEYWORD", "if"):
            return self.parse_if()
        if self.at("KEYWORD", "while"):
            return self.parse_while()
        if self.at("KEYWORD", "for"):
            return self.parse_for()
        if self.at("KEYWORD", "match"):
            return self.parse_match()
        if self.at("KEYWORD", "return"):
            return self.parse_return()
        if self.at("KEYWORD", "break"):
            line = self.advance().line
            self.expect("NEWLINE")
            return A.Break(line)
        if self.at("KEYWORD", "continue"):
            line = self.advance().line
            self.expect("NEWLINE")
            return A.Continue(line)
        if self.at("IDENT") and self.peek2().kind == "OP" and self.peek2().value == "=":
            return self.parse_assign()
        line = self.peek().line
        value = self.parse_expr()
        self.expect("NEWLINE")
        return A.ExprStmt(value, line)

    def parse_let(self) -> A.Let:
        line = self.expect("KEYWORD", "let").line
        name = self.expect("IDENT").value
        self.expect("OP", "=")
        value = self.parse_expr()
        self.expect("NEWLINE")
        return A.Let(name, value, line)

    def parse_assign(self) -> A.Assign:
        name_tok = self.expect("IDENT")
        self.expect("OP", "=")
        value = self.parse_expr()
        self.expect("NEWLINE")
        return A.Assign(name_tok.value, value, name_tok.line)

    def parse_if(self) -> A.If:
        line = self.expect("KEYWORD", "if").line
        cond = self.parse_expr()
        self.expect("PUNCT", ":")
        then_body = self.parse_block()
        else_body: list = []
        if self.at("KEYWORD", "else"):
            self.advance()
            self.expect("PUNCT", ":")
            else_body = self.parse_block()
        return A.If(cond, then_body, else_body, line)

    def parse_while(self) -> A.While:
        line = self.expect("KEYWORD", "while").line
        cond = self.parse_expr()
        self.expect("PUNCT", ":")
        body = self.parse_block()
        return A.While(cond, body, line)

    def parse_for(self) -> A.ForIn:
        line = self.expect("KEYWORD", "for").line
        var = self.expect("IDENT").value
        self.expect("KEYWORD", "in")
        iterable = self.parse_expr()
        self.expect("PUNCT", ":")
        body = self.parse_block()
        return A.ForIn(var, iterable, body, line)

    def parse_match(self) -> A.Match:
        line = self.expect("KEYWORD", "match").line
        scrutinee = self.parse_expr()
        self.expect("PUNCT", ":")
        self.expect("NEWLINE")
        self.expect("INDENT")
        arms: list = []
        default = None
        while not self.at("DEDENT") and not self.at("EOF"):
            tag_tok = self.expect("IDENT")
            binder = None
            if self.at("PUNCT", "("):
                self.advance()
                binder = self.expect("IDENT").value
                self.expect("PUNCT", ")")
            self.expect("PUNCT", ":")
            body = self.parse_block()
            if tag_tok.value == "_":
                if binder is not None:
                    fail("PRG001", "the '_' match arm cannot bind a payload", tag_tok.line)
                if default is not None:
                    fail("PRG001", "match has more than one '_' arm", tag_tok.line)
                default = body
            else:
                arms.append(A.MatchArm(tag_tok.value, body, tag_tok.line, binder))
        self.expect("DEDENT")
        if not arms and default is None:
            fail("PRG001", "match must have at least one arm", self.peek().line)
        return A.Match(scrutinee, arms, default, line)

    def parse_return(self) -> A.Return:
        line = self.expect("KEYWORD", "return").line
        value = None
        if not self.at("NEWLINE"):
            value = self.parse_expr()
        self.expect("NEWLINE")
        return A.Return(value, line)

    # ---- expressions (precedence climbing) ----

    def parse_expr(self):
        return self.parse_or()

    def parse_or(self):
        left = self.parse_and()
        while self.at("KEYWORD", "or"):
            line = self.advance().line
            left = A.BinOp("or", left, self.parse_and(), line)
        return left

    def parse_and(self):
        left = self.parse_not()
        while self.at("KEYWORD", "and"):
            line = self.advance().line
            left = A.BinOp("and", left, self.parse_not(), line)
        return left

    def parse_not(self):
        if self.at("KEYWORD", "not"):
            line = self.advance().line
            return A.UnaryOp("not", self.parse_not(), line)
        return self.parse_cmp()

    def parse_cmp(self):
        left = self.parse_add()
        while self.peek().kind == "OP" and self.peek().value in _CMP:
            tok = self.advance()
            left = A.BinOp(tok.value, left, self.parse_add(), tok.line)
        return left

    def parse_add(self):
        left = self.parse_mul()
        while self.peek().kind == "OP" and self.peek().value in ("+", "-"):
            tok = self.advance()
            left = A.BinOp(tok.value, left, self.parse_mul(), tok.line)
        return left

    def parse_mul(self):
        left = self.parse_unary()
        while self.peek().kind == "OP" and self.peek().value in ("*", "/", "%"):
            tok = self.advance()
            left = A.BinOp(tok.value, left, self.parse_unary(), tok.line)
        return left

    def parse_unary(self):
        if self.peek().kind == "OP" and self.peek().value == "-":
            line = self.advance().line
            return A.UnaryOp("-", self.parse_unary(), line)
        return self.parse_postfix()

    def parse_postfix(self):
        node = self.parse_primary()
        while True:
            if self.at("PUNCT", "["):
                line = self.advance().line
                index = self.parse_expr()
                self.expect("PUNCT", "]")
                node = A.Index(node, index, line)
            elif self.at("PUNCT", "."):
                line = self.advance().line
                name = self.expect("IDENT").value
                node = A.Field(node, name, line)
            elif self.at("PUNCT", "("):
                # Postfix call: calling the result of an expression, e.g.
                # fs[0](3), picker(1)(10), (expr)(x). A bare name call
                # `name(args)` is handled earlier in parse_primary and stays an
                # A.Call; this fires only when a '(' follows a built-up node.
                line = self.advance().line
                args = []
                if not self.at("PUNCT", ")"):
                    args.append(self.parse_expr())
                    while self.at("PUNCT", ","):
                        self.advance()
                        args.append(self.parse_expr())
                self.expect("PUNCT", ")")
                node = A.CallExpr(node, args, line)
            else:
                return node

    def parse_primary(self):
        t = self.peek()
        if t.kind == "INT":
            self.advance()
            return A.Lit(int(t.value), t.line)
        if t.kind == "FLOAT":
            self.advance()
            return A.Lit(float(t.value), t.line)
        if t.kind == "STRING":
            self.advance()
            return A.Lit(t.value, t.line)
        if t.kind == "KEYWORD" and t.value in ("true", "false"):
            self.advance()
            return A.Lit(t.value == "true", t.line)
        if t.kind == "IDENT":
            if self.peek2().kind == "PUNCT" and self.peek2().value == "(":
                return self.parse_call()
            self.advance()
            return A.Name(t.value, t.line)
        if t.kind == "PUNCT" and t.value == "(":
            self.advance()
            inner = self.parse_expr()
            self.expect("PUNCT", ")")
            return inner
        if t.kind == "PUNCT" and t.value == "[":
            line = self.advance().line
            elements = []
            if not self.at("PUNCT", "]"):
                elements.append(self.parse_expr())
                while self.at("PUNCT", ","):
                    self.advance()
                    elements.append(self.parse_expr())
            self.expect("PUNCT", "]")
            return A.ListLit(elements, line)
        if t.kind == "PUNCT" and t.value == "{":
            line = self.advance().line
            fields = []
            if not self.at("PUNCT", "}"):
                fields.append(self.parse_field_entry())
                while self.at("PUNCT", ","):
                    self.advance()
                    fields.append(self.parse_field_entry())
            self.expect("PUNCT", "}")
            return A.RecordLit(fields, line)
        got = f"{t.kind} {t.value!r}".strip()
        fail("PRG001", f"unexpected {got} in expression", t.line)

    def parse_field_entry(self):
        name = self.expect("IDENT").value
        self.expect("PUNCT", ":")
        value = self.parse_expr()
        return (name, value)

    def parse_call(self) -> A.Call:
        name_tok = self.expect("IDENT")
        self.expect("PUNCT", "(")
        args = []
        if not self.at("PUNCT", ")"):
            args.append(self.parse_expr())
            while self.at("PUNCT", ","):
                self.advance()
                args.append(self.parse_expr())
        self.expect("PUNCT", ")")
        return A.Call(name_tok.value, args, name_tok.line)


def parse(source: str) -> A.Program:
    return _Parser(tokenize(source)).parse_program()


__all__ = ("parse",)
