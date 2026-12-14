"""Private POC0 compatibility adapter: TypedIR -> legacy AST -> GLSL backend.

This is the only TypedIR file allowed to consume legacy backend types.  It is
migration evidence, not a direct backend and not a runtime cutover.
"""
from __future__ import annotations

from . import ast_nodes as A
from .codegen_glsl import compile_kernel
from . import _ir_model as M
from ._ir_validation import validate_module


class IRAdapterError(ValueError):
    pass


_TYPE_NAMES = {M.TypeKind.VOID: "void", M.TypeKind.BOOL: "bool", M.TypeKind.I32: "i32",
               M.TypeKind.U32: "u32", M.TypeKind.F32: "f32", M.TypeKind.VEC2: "vec2",
               M.TypeKind.VEC3: "vec3", M.TypeKind.VEC4: "vec4"}


class _Adapter:
    def __init__(self, module):
        self.module = module
        self.resources = {x.id: x for x in module.resources}
        self.functions = {x.id: x for x in module.functions}
        self.entries = {x.id: x for x in module.entries}
        self.symbols = {}
        for fn in module.functions:
            self._collect_symbols(fn.parameters, fn.body)
        for entry in module.entries:
            extra = ()
            if isinstance(entry.protocol, M.FragmentProtocol): extra = (entry.protocol.frag_coord, entry.protocol.out_color)
            self._collect_symbols(entry.parameters + extra, entry.body)

    def _collect_symbols(self, initial, body):
        for symbol in initial: self.symbols[symbol.id] = symbol
        for op in body:
            if isinstance(op, M.Let): self.symbols[op.symbol.id] = op.symbol
            if isinstance(op, (M.SerialFor, M.ParallelFor)):
                self.symbols[op.index.id] = op.index; self._collect_symbols((), op.body)
            if isinstance(op, M.If):
                self._collect_symbols((), op.then_body); self._collect_symbols((), op.else_body)

    def type_name(self, ty):
        try: return _TYPE_NAMES[ty.kind]
        except KeyError as exc: raise IRAdapterError(f"adapter cannot represent type {ty}") from exc

    def expr(self, value):
        if isinstance(value, M.Constant):
            if value.type is M.BOOL:
                # POC0 parser has no bool literal; currently unreachable.
                raise IRAdapterError("adapter cannot represent bool constants")
            if value.type in (M.I32, M.U32):
                parsed = int(value.literal)
                if value.type is M.I32 and parsed < 0:
                    return A.UnaryOp("-", A.Literal(-parsed))
                return A.Literal(parsed, force_uint=value.type is M.U32)
            parsed = float(value.literal)
            if value.literal.startswith("-"):
                return A.UnaryOp("-", A.Literal(-parsed))
            return A.Literal(parsed)
        if isinstance(value, M.ValueRef): return A.Name(self.symbols[value.symbol].display_name)
        if isinstance(value, M.Unary): return A.UnaryOp(value.operator, self.expr(value.operand))
        if isinstance(value, M.Binary): return A.BinOp(value.operator, self.expr(value.left), self.expr(value.right))
        if isinstance(value, M.Cast): return A.Call(self.type_name(value.type), [self.expr(value.value)])
        if isinstance(value, M.Construct): return A.Call(self.type_name(value.type), [self.expr(x) for x in value.values])
        if isinstance(value, M.Intrinsic): return A.Call(value.name, [self.expr(x) for x in value.arguments])
        if isinstance(value, M.Swizzle): return A.Member(self.expr(value.base), value.components)
        if isinstance(value, M.Load): return A.Index(A.Name(self.resources[value.resource].display_name), self.expr(value.index))
        if isinstance(value, M.Call): return A.Call(self.functions[value.function].display_name, [self.expr(x) for x in value.arguments])
        if isinstance(value, M.AtomicAdd):
            target = A.Index(A.Name(self.resources[value.resource].display_name), self.expr(value.index))
            return A.Call("atomic_add", [target, self.expr(value.value)])
        raise IRAdapterError(f"adapter cannot represent expression {type(value).__name__}")

    def op(self, value):
        if isinstance(value, M.Let): return A.Assign(A.Name(value.symbol.display_name), self.expr(value.value))
        if isinstance(value, M.SetLocal):
            name = A.Name(self.symbols[value.symbol].display_name)
            return A.AugAssign(name, value.operator, self.expr(value.value)) if value.operator else A.Assign(name, self.expr(value.value))
        if isinstance(value, M.Store):
            target = A.Index(A.Name(self.resources[value.resource].display_name), self.expr(value.index))
            return A.AugAssign(target, value.operator, self.expr(value.value)) if value.operator else A.Assign(target, self.expr(value.value))
        if isinstance(value, M.Evaluate): return A.ExprStmt(self.expr(value.value))
        if isinstance(value, M.Return): return A.Return(self.expr(value.value))
        if isinstance(value, M.If): return A.If(self.expr(value.condition), [self.op(x) for x in value.then_body], [self.op(x) for x in value.else_body])
        if isinstance(value, (M.SerialFor, M.ParallelFor)):
            return A.ForRange(value.index.display_name, self.expr(value.count), [self.op(x) for x in value.body])
        if isinstance(value, M.LegacyFold):
            resource = self.resources[value.resource]; target = A.Name(resource.display_name); item = self.expr(value.value)
            if resource.combine_operator in ("min", "max"):
                return A.Assign(target, A.Call(resource.combine_operator, [target, item]))
            if resource.combine_operator == "+": return A.Assign(target, A.BinOp("+", target, item))
            raise IRAdapterError("unsupported LegacyFold combine operator")
        raise IRAdapterError(f"adapter cannot represent operation {type(value).__name__}")

    def identity(self, resource):
        values = [A.Literal(float(x)) for x in resource.identity]
        return A.Call("vec3", values) if resource.component_count == 3 else values[0]

    def ast_module(self):
        fields = [A.FieldDecl(x.display_name, self.type_name(x.type.element)) for x in self.module.resources if x.kind is M.ResourceKind.FIELD]
        funcs = [A.FuncDecl(fn.display_name, [A.Param(x.display_name, self.type_name(x.type)) for x in fn.parameters],
                            self.type_name(fn.return_type), [self.op(x) for x in fn.body]) for fn in self.module.functions]
        entries = []
        for entry in self.module.entries:
            used = set(entry.resource_order)
            folds = [x for x in self.module.resources if x.kind is M.ResourceKind.LEGACY_FOLD and x.id in used]
            body = [A.FoldDecl(x.display_name, self.type_name(x.type.element), self.identity(x)) for x in folds]
            body.extend(self.op(x) for x in entry.body)
            entries.append(A.KernelDecl(entry.display_name,
                                       [A.Param(x.display_name, self.type_name(x.type)) for x in entry.parameters],
                                       body, entry.stage.value))
        return A.Module(fields, funcs, entries)


def compile_ir_kernel(module: M.IRModule, entry):
    if type(module) is M.IRModule and module.capabilities == ("poc0", "reduce_region_unordered_v1"):
        raise IRAdapterError("RDXB001: POC0 adapter rejects Reduce-v1 capability")
    if type(module) is M.IRModule and module.capabilities == ("poc0", "scan_region_u32_add_v1"):
        raise IRAdapterError("SCNB001: POC0 adapter rejects Scan-v1 capability")
    if type(module) is M.IRModule and module.capabilities == ("poc0", "compact_region_u32_nonzero_v1"):
        raise IRAdapterError("CMPB001: POC0 adapter rejects Compact-v1 capability")
    diagnostics = validate_module(module)
    if diagnostics:
        raise IRAdapterError(f"invalid TypedIR: {diagnostics[0].code}: {diagnostics[0].message}")
    if module.capabilities != ("poc0", "legacy_fold"):
        raise IRAdapterError("POC0 adapter rejects unsupported capabilities")
    adapter = _Adapter(module)
    if isinstance(entry, M.Entry): entry_id = entry.id
    elif isinstance(entry, M.EntryId): entry_id = entry
    elif type(entry) is str:
        matches = [x.id for x in module.entries if x.display_name == entry]
        if len(matches) != 1: raise IRAdapterError(f"unknown or ambiguous entry '{entry}'")
        entry_id = matches[0]
    else: raise TypeError("entry must be Entry, EntryId, or display-name string")
    ast_module = adapter.ast_module()
    index = [x.id for x in module.entries].index(entry_id)
    compiled = compile_kernel(ast_module.kernels[index], ast_module)
    ir_entry = module.entries[index]
    expected_names = [adapter.resources[x].display_name for x in ir_entry.resource_order]
    if [x.name for x in compiled.bindings] != expected_names:
        raise IRAdapterError("legacy backend resource order disagrees with authoritative TypedIR")
    modes = {x.resource: x.mode for x in ir_entry.effects}
    for binding, rid in zip(compiled.bindings, ir_entry.resource_order):
        expected_mode = "readonly" if modes[rid] is M.AccessMode.READ and adapter.resources[rid].kind is M.ResourceKind.FIELD else "readwrite"
        if binding.mode != expected_mode:
            raise IRAdapterError(f"legacy backend mode disagrees with TypedIR for '{binding.name}'")
    return compiled


def _reconstruct_legacy_ast(module: M.IRModule):
    """Test-only seam for the shadow comparator."""
    return _Adapter(module).ast_module()


def _compare_poc0_shadow(ast_module, ir_module: M.IRModule):
    """Test-only exact legacy/shadow GLSL+metadata comparator.

    Returns paired compiled kernels after asserting the immutable migration
    evidence.  It deliberately does not perform a runtime cutover.
    """
    if len(ast_module.kernels) != len(ir_module.entries):
        raise AssertionError("legacy/shadow entry count differs")
    pairs = []
    for legacy_entry, ir_entry in zip(ast_module.kernels, ir_module.entries):
        legacy = compile_kernel(legacy_entry, ast_module)
        shadow = compile_ir_kernel(ir_module, ir_entry)
        left = (legacy.name, legacy.stage, legacy.glsl_source, legacy.dispatch_param, legacy.local_size,
                tuple((x.name, x.type) for x in legacy.uniform_params),
                tuple((x.name, x.kind, x.mode, x.elem_type, x.combine_op, x.identity) for x in legacy.bindings))
        right = (shadow.name, shadow.stage, shadow.glsl_source, shadow.dispatch_param, shadow.local_size,
                 tuple((x.name, x.type) for x in shadow.uniform_params),
                 tuple((x.name, x.kind, x.mode, x.elem_type, x.combine_op, x.identity) for x in shadow.bindings))
        if left != right:
            raise AssertionError(f"legacy/shadow drift for {legacy.name}")
        pairs.append((legacy, shadow))
    return tuple(pairs)
