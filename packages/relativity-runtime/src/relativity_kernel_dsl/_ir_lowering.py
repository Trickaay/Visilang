"""The sole source-AST consumer: POC0 AST to immutable TypedIR lowering."""
from __future__ import annotations

from dataclasses import replace
import math
import re

from . import ast_nodes as A
from . import _planetary_math_v1 as planetary_math
from ._ir_builder import DeterministicBuilder
from ._ir_model import (
    AccessMode, AtomicAdd, Binary, BOOL, buffer_type, Call, Cast, ComputeProtocol,
    Constant, Construct, Effect, Entry, Evaluate, F32, FragmentProtocol, Function,
    I32, If, IMAGE2D_RGBA32F, Intrinsic, IRModule, IRType, IVEC2, LegacyFold, Let,
    Load, Origin, OriginKind, ParallelFor, ResourceDecl, ResourceKind, Return,
    Sample, SAMPLER2D_CAPABILITIES, SAMPLER_FILTER_MODES, SAMPLER_WRAP_MODES, SerialFor, SetLocal, Stage,
    STORAGE_IMAGE_CAPABILITIES, Store, Swizzle, SymbolDecl, SymbolKind,
    TEXTURE2D_RGBA32F, TypeKind, U32, Unary, ValueRef, VEC2, VEC3, VEC4, VOID,
)


class IRLoweringError(ValueError):
    pass


_TYPES = {"void": VOID, "bool": BOOL, "i32": I32, "u32": U32, "f32": F32,
          "vec2": VEC2, "vec3": VEC3, "vec4": VEC4, "ivec2": IVEC2}
_COMPARE = {"<", "<=", ">", ">=", "==", "!=", "and", "or"}
_INTRINSIC_RETURNS = {"sqrt": F32, "dot": F32, "length": F32,
                      "normalize": VEC3, "cross": VEC3, "findMSB": I32,
                      "wrap_index": I32}


def _type(name: str) -> IRType:
    try:
        return _TYPES[name]
    except KeyError as exc:
        raise IRLoweringError(f"unsupported POC0 type '{name}'") from exc


def _combine_effects(*groups: tuple[Effect, ...]) -> tuple[Effect, ...]:
    order: list = []
    modes: dict = {}
    for group in groups:
        for effect in group:
            rid = effect.resource
            if rid not in modes:
                order.append(rid)
                modes[rid] = effect.mode
            elif modes[rid] != effect.mode:
                modes[rid] = AccessMode.READWRITE
    return tuple(Effect(rid, modes[rid]) for rid in order)


class _Env:
    def __init__(self, scope, parent=None):
        self.scope = scope
        self.parent = parent
        self.symbols: dict[str, SymbolDecl] = {}

    def child(self, scope):
        return _Env(scope, self)

    def lookup(self, name):
        if name in self.symbols:
            return self.symbols[name]
        if self.parent is not None:
            return self.parent.lookup(name)
        raise IRLoweringError(f"unknown identifier '{name}'")

    def maybe(self, name):
        try:
            return self.lookup(name)
        except IRLoweringError:
            return None


class _Lowerer:
    def __init__(self, module: A.Module, origins, source_id: str):
        if not isinstance(module, A.Module):
            raise TypeError("lower_module requires an ast_nodes.Module")
        self.ast = module
        self.origin = Origin(OriginKind.UNKNOWN)
        self.origins = origins
        self.source_id = source_id
        self.b = DeterministicBuilder(self.origin)
        self.resources: list[ResourceDecl] = []
        self.resource_names: dict[str, ResourceDecl] = {}
        self.fn_ids = {fn.name: self.b.function_id() for fn in module.funcs}
        if len(self.fn_ids) != len(module.funcs):
            raise IRLoweringError("duplicate function declaration")
        self.fn_returns = {fn.name: _type(fn.return_type or "void") for fn in module.funcs}
        self.functions: list[Function] = []
        self.entry_folds: dict[str, tuple] = {}

    def node_origin(self, node, synthetic=False):
        if synthetic:
            return Origin(OriginKind.SYNTHETIC)
        if self.origins is None:
            return self.origin
        value = self.origins.get(id(node)) if hasattr(self.origins, "get") else None
        if value is None:
            return self.origin
        if isinstance(value, Origin):
            return value
        if isinstance(value, tuple) and len(value) == 2 and all(type(x) is int and x >= 0 for x in value):
            return Origin(OriginKind.SOURCE, self.source_id, value[0], value[1])
        raise IRLoweringError("invalid supplied origin")

    def add_resource(self, name, ty, kind, origin, **kwargs):
        if name in self.resource_names:
            raise IRLoweringError(f"duplicate resource declaration '{name}'")
        record = ResourceDecl(self.b.resource_id(), name, buffer_type(ty), kind, origin, **kwargs)
        self.resources.append(record)
        self.resource_names[name] = record
        return record

    def add_image_resource(self, name, origin):
        # A storage image is not a buffer: its type is the image2D texel type
        # directly, not a rank-1 buffer wrapper.
        if name in self.resource_names:
            raise IRLoweringError(f"duplicate resource declaration '{name}'")
        record = ResourceDecl(self.b.resource_id(), name, IMAGE2D_RGBA32F,
                              ResourceKind.STORAGE_IMAGE, origin)
        self.resources.append(record)
        self.resource_names[name] = record
        return record

    def add_sampler_resource(self, name, origin, wrap=None, filter=None):
        # A sampled texture is not a buffer either: its type is the texture2D
        # texel type directly, read through a sampler rather than texel-indexed.
        if name in self.resource_names:
            raise IRLoweringError(f"duplicate resource declaration '{name}'")
        if wrap is not None and wrap not in SAMPLER_WRAP_MODES:
            raise IRLoweringError(f"unsupported sampler wrap mode '{wrap}'")
        if filter is not None and filter not in SAMPLER_FILTER_MODES:
            raise IRLoweringError(f"unsupported sampler filter mode '{filter}'")
        record = ResourceDecl(self.b.resource_id(), name, TEXTURE2D_RGBA32F,
                              ResourceKind.SAMPLED_TEXTURE, origin,
                              sampler_wrap=wrap, sampler_filter=filter)
        self.resources.append(record)
        self.resource_names[name] = record
        return record

    def lower(self):
        for field in self.ast.fields:
            self.add_resource(field.name, _type(field.elem_type), ResourceKind.FIELD, self.node_origin(field))
        if len({f.name for f in self.ast.fields}) != len(self.ast.fields):
            raise IRLoweringError("duplicate field declaration")
        images = getattr(self.ast, "images", [])
        for image in images:
            if image.elem_type != "vec4":
                raise IRLoweringError(
                    f"storage image '{image.name}' must have vec4 (rgba32f) texels")
            self.add_image_resource(image.name, self.node_origin(image))
        if len({im.name for im in images}) != len(images):
            raise IRLoweringError("duplicate image declaration")
        samplers = getattr(self.ast, "samplers", [])
        if samplers and images:
            raise IRLoweringError("mixing samplers and storage images is not yet supported")
        for sampler in samplers:
            if sampler.elem_type != "vec4":
                raise IRLoweringError(
                    f"sampled texture '{sampler.name}' must have vec4 (rgba32f) texels")
            self.add_sampler_resource(sampler.name, self.node_origin(sampler),
                                      sampler.wrap, sampler.filter)
        if len({s.name for s in samplers}) != len(samplers):
            raise IRLoweringError("duplicate sampler declaration")
        for fn in self.ast.funcs:
            self.functions.append(self.lower_function(fn))
        self.reject_call_cycles()
        entries = [self.lower_entry(entry) for entry in self.ast.kernels]
        if len({e.display_name for e in entries}) != len(entries):
            raise IRLoweringError("duplicate entry declaration")
        # Calls can point forward. Recompute summaries/resource order after all bodies exist.
        fn_map = {f.id: f for f in self.functions}
        # A bounded fixpoint supplies forward/nested helper summaries, then
        # operation-local effects are rewritten from their authoritative nodes.
        for _ in range(len(self.functions) + 1):
            updated = [replace(f, body=self.finalize_body(f.body, fn_map, {f.id})) for f in self.functions]
            updated = [replace(f, effects=self.body_effects(f.body, {x.id: x for x in updated}, {f.id}),
                               resource_order=self.body_order(f.body, {x.id: x for x in updated}, {f.id}))
                       for f in updated]
            if updated == self.functions:
                break
            self.functions = updated
            fn_map = {f.id: f for f in self.functions}
        fn_map = {f.id: f for f in self.functions}
        entries = [replace(e, body=self.finalize_body(e.body, fn_map, set())) for e in entries]
        finalized_entries = []
        for e in entries:
            declaration_effects = tuple(Effect(rid, AccessMode.WRITE) for rid in self.entry_folds[e.display_name])
            effects = _combine_effects(declaration_effects, self.body_effects(e.body, fn_map, set()))
            finalized_entries.append(replace(e, effects=effects, resource_order=tuple(x.resource for x in effects)))
        entries = finalized_entries
        if getattr(self.ast, "samplers", []):
            capabilities = SAMPLER2D_CAPABILITIES
        elif getattr(self.ast, "images", []):
            capabilities = STORAGE_IMAGE_CAPABILITIES
        else:
            capabilities = ("poc0", "legacy_fold")
        return IRModule(tuple(self.resources), tuple(self.functions), tuple(entries),
                        tuple(self.b.scopes), self.source_id, self.origin, capabilities)

    def reject_call_cycles(self):
        fn_map = {x.id: x for x in self.functions}
        edges = {x.id: [] for x in self.functions}
        def expr_calls(expr, out):
            if isinstance(expr, Call): out.append(expr.function)
            for child in self.expr_children(expr): expr_calls(child, out)
        def body_calls(body, out):
            for op in body:
                for expr in self.op_exprs(op): expr_calls(expr, out)
                if isinstance(op, If): body_calls(op.then_body, out); body_calls(op.else_body, out)
                elif isinstance(op, (SerialFor, ParallelFor)): body_calls(op.body, out)
        for fn in self.functions: body_calls(fn.body, edges[fn.id])
        state, stack = {}, []
        def visit(fid):
            state[fid] = 1; stack.append(fid)
            for target in edges[fid]:
                if state.get(target) == 1:
                    cycle = stack[stack.index(target):] + [target]
                    names = [fn_map[x].display_name for x in cycle]
                    raise IRLoweringError("recursive call cycle: " + " -> ".join(names))
                if state.get(target, 0) == 0: visit(target)
            stack.pop(); state[fid] = 2
        for fn in self.functions:
            if state.get(fn.id, 0) == 0: visit(fn.id)

    @staticmethod
    def expr_children(expr):
        if isinstance(expr, Unary): return (expr.operand,)
        if isinstance(expr, Binary): return (expr.left, expr.right)
        if isinstance(expr, Cast): return (expr.value,)
        if isinstance(expr, Construct): return expr.values
        if isinstance(expr, Intrinsic): return expr.arguments
        if isinstance(expr, Swizzle): return (expr.base,)
        if isinstance(expr, Load): return (expr.index,)
        if isinstance(expr, Sample): return (expr.coordinate,)
        if isinstance(expr, Call): return expr.arguments
        if isinstance(expr, AtomicAdd): return (expr.index, expr.value)
        return ()

    @staticmethod
    def op_exprs(op):
        if isinstance(op, (Let, SetLocal, Evaluate, Return, LegacyFold)): return (op.value,)
        if isinstance(op, Store): return (op.value, op.index)
        if isinstance(op, If): return (op.condition,)
        if isinstance(op, (SerialFor, ParallelFor)): return (op.count,)
        return ()

    def new_symbol(self, name, ty, kind, scope, origin):
        return SymbolDecl(self.b.symbol_id(), name, ty, kind, scope, origin)

    def lower_function(self, fn):
        scope = self.b.scope_id(None)
        env = _Env(scope)
        params = []
        for param in fn.params:
            if param.name in env.symbols:
                raise IRLoweringError(f"duplicate parameter '{param.name}'")
            sym = self.new_symbol(param.name, _type(param.type), SymbolKind.PARAMETER, scope, self.node_origin(param))
            env.symbols[param.name] = sym
            params.append(sym)
        body = self.lower_body(fn.body, env, parallel_first=False)
        return Function(self.fn_ids[fn.name], fn.name, self.fn_returns[fn.name], scope,
                        tuple(params), body, (), (), self.node_origin(fn))

    def lower_entry(self, entry):
        if entry.stage not in ("compute", "fragment"):
            raise IRLoweringError(f"unsupported stage '{entry.stage}'")
        scope = self.b.scope_id(None)
        env = _Env(scope)
        params = []
        for param in entry.params:
            if param.name in env.symbols:
                raise IRLoweringError(f"duplicate parameter '{param.name}'")
            sym = self.new_symbol(param.name, _type(param.type), SymbolKind.PARAMETER, scope, self.node_origin(param))
            env.symbols[param.name] = sym
            params.append(sym)
        # Legacy folds are entry resources, host initialized, and preserve first update.
        fold_stmts = [s for s in entry.body if isinstance(s, A.FoldDecl)]
        fold_ids = []
        for fold in fold_stmts:
            try:
                combine, value = self.find_fold_update(entry.body, fold.name)
            except LookupError as exc:
                raise IRLoweringError(f"fold '{fold.name}': no supported accumulator update found") from exc
            identity = self.fold_identity(fold)
            record = self.add_resource(fold.name, _type(fold.type), ResourceKind.LEGACY_FOLD,
                                       self.node_origin(fold), combine_operator=combine,
                                       identity=identity, component_count=3 if fold.type == "vec3" else 1,
                                       host_initialized=True)
            fold_ids.append(record.id)
        self.entry_folds[entry.name] = tuple(fold_ids)
        body_ast = [s for s in entry.body if not isinstance(s, A.FoldDecl)]
        if entry.stage == "compute":
            if not body_ast or not isinstance(body_ast[0], (A.ForRange, A.ForRange2)):
                raise IRLoweringError(f"kernel '{entry.name}': top-level body must start with a `for i in range(n):` or `for xy in range2(w, h):`")
            self._grid_height = None
            body = self.lower_body(body_ast, env, parallel_first=True)
            outer = body[0]
            assert isinstance(outer, ParallelFor)
            dispatch = outer.count.symbol if isinstance(outer.count, ValueRef) else None
            if isinstance(body_ast[0], A.ForRange2):
                protocol = ComputeProtocol(dispatch, (8, 8, 1), self._grid_height)
            else:
                protocol = ComputeProtocol(dispatch, (64, 1, 1))
            stage = Stage.COMPUTE
        else:
            frag = self.new_symbol("frag_coord", VEC2, SymbolKind.PROTOCOL, scope, self.node_origin(entry, True))
            out = self.new_symbol("out_color", VEC3, SymbolKind.PROTOCOL, scope, self.node_origin(entry, True))
            env.symbols[frag.display_name] = frag
            env.symbols[out.display_name] = out
            protocol = FragmentProtocol(frag, out)
            body = self.lower_body(body_ast, env, parallel_first=False)
            stage = Stage.FRAGMENT
        return Entry(self.b.entry_id(), entry.name, stage, scope, tuple(params), body,
                     (), (), protocol, self.node_origin(entry))

    def fold_identity(self, fold):
        def scalar(node):
            sign = ""
            if isinstance(node, A.UnaryOp) and node.op == "-":
                sign, node = "-", node.operand
            if not isinstance(node, A.Literal) or type(node.value) not in (int, float):
                raise IRLoweringError(f"fold identity must be a literal constant, got {node!r}")
            value = float((sign or "") + str(node.value))
            if not math.isfinite(value):
                raise IRLoweringError("fold identity must be finite")
            return repr(value)
        if fold.type == "vec3":
            node = fold.identity
            if not isinstance(node, A.Call) or node.func != "vec3" or len(node.args) != 3:
                raise IRLoweringError("vec3 fold identity must be a literal vec3(a, b, c)")
            return tuple(scalar(x) for x in node.args)
        return (scalar(fold.identity),)

    def find_fold_update(self, body, name):
        for stmt in body:
            if isinstance(stmt, A.Assign) and isinstance(stmt.target, A.Name) and stmt.target.id == name:
                v = stmt.value
                if isinstance(v, A.Call) and v.func in ("min", "max") and len(v.args) == 2:
                    if isinstance(v.args[0], A.Name) and v.args[0].id == name:
                        return v.func, v.args[1]
                    if isinstance(v.args[1], A.Name) and v.args[1].id == name:
                        return v.func, v.args[0]
                if isinstance(v, A.BinOp) and v.op == "+":
                    if isinstance(v.left, A.Name) and v.left.id == name:
                        return "+", v.right
                    if isinstance(v.right, A.Name) and v.right.id == name:
                        return "+", v.left
                raise IRLoweringError(f"fold '{name}': reassignment must be min(...)/max(...)/+ combine, got {v!r}")
            if isinstance(stmt, A.AugAssign) and isinstance(stmt.target, A.Name) and stmt.target.id == name and stmt.op == "+=":
                return "+", stmt.value
            for sub in (getattr(stmt, "then_body", None), getattr(stmt, "else_body", None), getattr(stmt, "body", None)):
                if sub:
                    try:
                        return self.find_fold_update(sub, name)
                    except LookupError:
                        pass
        raise LookupError(name)

    def lower_body(self, body, env, parallel_first=False):
        result = []
        for index, stmt in enumerate(body):
            result.append(self.lower_stmt(stmt, env, parallel=parallel_first and index == 0))
        return tuple(result)

    def lower_stmt(self, stmt, env, parallel=False):
        origin, node_id = self.node_origin(stmt), self.b.node_id()
        if isinstance(stmt, A.Assign):
            if isinstance(stmt.target, A.Name) and stmt.target.id in self.resource_names:
                resource = self.resource_names[stmt.target.id]
                if resource.kind is not ResourceKind.LEGACY_FOLD:
                    raise IRLoweringError(f"resource '{stmt.target.id}' requires an index")
                _, per_elem = self.find_fold_update([stmt], stmt.target.id)
                value = self.expr(per_elem, env)
                return LegacyFold(node_id, origin, env.scope, resource.id, value,
                                  _combine_effects(self.expr_effects(value), (Effect(resource.id, AccessMode.WRITE),)))
            value = self.expr(stmt.value, env)
            if isinstance(stmt.target, A.Name):
                existing = env.maybe(stmt.target.id)
                if existing is None:
                    sym = self.new_symbol(stmt.target.id, value.type, SymbolKind.LOCAL, env.scope, origin)
                    env.symbols[stmt.target.id] = sym
                    return Let(node_id, origin, env.scope, sym, value, self.expr_effects(value))
                if existing.type != value.type:
                    raise IRLoweringError(f"assignment type mismatch for '{stmt.target.id}'")
                return SetLocal(node_id, origin, env.scope, existing.id, value, None, self.expr_effects(value))
            target = self.store_target(stmt.target, env)
            return Store(node_id, origin, env.scope, target[0].id, target[1], value, None,
                         _combine_effects((Effect(target[0].id, AccessMode.WRITE),),
                                          self.expr_effects(target[1]), self.expr_effects(value)))
        if isinstance(stmt, A.AugAssign):
            value = self.expr(stmt.value, env)
            if isinstance(stmt.target, A.Name):
                if stmt.target.id in self.resource_names and self.resource_names[stmt.target.id].kind is ResourceKind.LEGACY_FOLD:
                    return LegacyFold(node_id, origin, env.scope, self.resource_names[stmt.target.id].id, value,
                                      _combine_effects(self.expr_effects(value), (Effect(self.resource_names[stmt.target.id].id, AccessMode.WRITE),)))
                sym = env.lookup(stmt.target.id)
                return SetLocal(node_id, origin, env.scope, sym.id, value, stmt.op, self.expr_effects(value))
            target = self.store_target(stmt.target, env)
            return Store(node_id, origin, env.scope, target[0].id, target[1], value, stmt.op,
                         _combine_effects((Effect(target[0].id, AccessMode.READWRITE),),
                                          self.expr_effects(target[1]), self.expr_effects(value)))
        if isinstance(stmt, A.ExprStmt):
            value = self.expr(stmt.value, env)
            return Evaluate(node_id, origin, env.scope, value, self.expr_effects(value))
        if isinstance(stmt, A.Return):
            value = self.expr(stmt.value, env)
            return Return(node_id, origin, env.scope, value, self.expr_effects(value))
        if isinstance(stmt, A.If):
            cond = self.expr(stmt.cond, env)
            if cond.type != BOOL:
                raise IRLoweringError("if condition must be bool")
            ts, es = self.b.scope_id(env.scope), self.b.scope_id(env.scope)
            then_body = self.lower_body(stmt.then_body, env.child(ts))
            else_body = self.lower_body(stmt.else_body, env.child(es))
            effects = _combine_effects(self.expr_effects(cond), self.body_effects(then_body, {}, set()),
                                       self.body_effects(else_body, {}, set()))
            return If(node_id, origin, env.scope, cond, ts, then_body, es, else_body, effects)
        if isinstance(stmt, A.ForRange):
            count = self.expr(stmt.count, env)
            body_scope = self.b.scope_id(env.scope)
            child = env.child(body_scope)
            idx_ty = U32 if parallel else I32
            sym = self.new_symbol(stmt.var, idx_ty, SymbolKind.LOOP_INDEX, body_scope, origin)
            child.symbols[stmt.var] = sym
            loop_body = self.lower_body(stmt.body, child)
            effects = _combine_effects(self.expr_effects(count), self.body_effects(loop_body, {}, set()))
            cls = ParallelFor if parallel else SerialFor
            return cls(node_id, origin, env.scope, body_scope, sym, count, loop_body, effects)
        if isinstance(stmt, A.ForRange2):
            if not parallel:
                raise IRLoweringError("range2 is only allowed as the top-level kernel loop")
            # Both grid dimensions must be kernel parameters: width becomes the
            # ParallelFor count (so it lives in the IR tree), and height supplies
            # the second dispatch symbol on the protocol. Resolving height from
            # the AST (not self.expr) consumes no NodeId, so it never orphans an
            # id and the canonical preorder domain stays contiguous.
            if not isinstance(stmt.width, A.Name) or not isinstance(stmt.height, A.Name):
                raise IRLoweringError("range2 dimensions must be kernel parameters")
            width = self.expr(stmt.width, env)
            height_symbol = env.lookup(stmt.height.id)
            body_scope = self.b.scope_id(env.scope)
            child = env.child(body_scope)
            sym = self.new_symbol(stmt.var, IVEC2, SymbolKind.GRID_INDEX, body_scope, origin)
            child.symbols[stmt.var] = sym
            loop_body = self.lower_body(stmt.body, child)
            effects = _combine_effects(self.expr_effects(width),
                                       self.body_effects(loop_body, {}, set()))
            self._grid_height = height_symbol.id
            return ParallelFor(node_id, origin, env.scope, body_scope, sym, width, loop_body, effects)
        if isinstance(stmt, A.FoldDecl):
            raise IRLoweringError("LegacyFold declarations are only supported at entry top level")
        raise IRLoweringError(f"unsupported statement {type(stmt).__name__}")

    def store_target(self, node, env):
        if isinstance(node, A.Index) and isinstance(node.base, A.Name) and node.base.id in self.resource_names:
            return self.resource_names[node.base.id], self.expr(node.index, env)
        raise IRLoweringError("store target must be an indexed resource")

    def expr(self, node, env):
        origin, nid = self.node_origin(node), self.b.node_id()
        if isinstance(node, A.Literal):
            if type(node.value) is bool:
                return Constant(nid, BOOL, origin, "true" if node.value else "false")
            if type(node.value) is int:
                lo, hi = ((0, 2 ** 32 - 1) if node.force_uint else (-(2 ** 31), 2 ** 31 - 1))
                if not lo <= node.value <= hi:
                    raise IRLoweringError("integer literal is outside its canonical i32/u32 range")
                return Constant(nid, U32 if node.force_uint else I32, origin, str(node.value))
            if type(node.value) is float and math.isfinite(node.value):
                return Constant(nid, F32, origin, repr(node.value))
            raise IRLoweringError("literal must be a finite exact int/float/bool")
        if isinstance(node, A.Name):
            sym = env.lookup(node.id)
            return ValueRef(nid, sym.type, origin, sym.id)
        if isinstance(node, A.UnaryOp):
            if node.op == "-" and isinstance(node.operand, A.Literal) and type(node.operand.value) in (int, float):
                if node.operand.force_uint:
                    raise IRLoweringError("u32 literal cannot be negative")
                value = -node.operand.value
                if type(value) is int:
                    if not -(2 ** 31) <= value <= 2 ** 31 - 1:
                        raise IRLoweringError("integer literal is outside its canonical i32 range")
                    return Constant(nid, I32, origin, str(value))
                if not math.isfinite(value):
                    raise IRLoweringError("literal must be finite")
                return Constant(nid, F32, origin, repr(value))
            value = self.expr(node.operand, env)
            return Unary(nid, BOOL if node.op == "not" else value.type, origin, node.op, value)
        if isinstance(node, A.BinOp):
            left, right = self.expr(node.left, env), self.expr(node.right, env)
            ty = BOOL if node.op in _COMPARE else next((x.type for x in (left, right) if x.type.kind in (TypeKind.VEC3, TypeKind.VEC4)),
                                                       F32 if F32 in (left.type, right.type) else left.type)
            return Binary(nid, ty, origin, node.op, left, right)
        if isinstance(node, A.Index):
            if not isinstance(node.base, A.Name) or node.base.id not in self.resource_names:
                raise IRLoweringError("index base must be a declared resource")
            resource = self.resource_names[node.base.id]
            index = self.expr(node.index, env)
            return Load(nid, resource.type.element, origin, resource.id, index)
        if isinstance(node, A.Member):
            base = self.expr(node.base, env)
            if not node.attr or any(c not in "xyzw" for c in node.attr) or len(node.attr) > 4:
                raise IRLoweringError(f"unsupported swizzle '{node.attr}'")
            ty = (F32, VEC2, VEC3, VEC4)[len(node.attr) - 1]
            return Swizzle(nid, ty, origin, base, node.attr)
        if isinstance(node, A.Call):
            if node.func == "atomic_add":
                if len(node.args) != 2 or not isinstance(node.args[0], A.Index) or not isinstance(node.args[0].base, A.Name):
                    raise IRLoweringError("atomic_add target must be indexed resource")
                target = self.resource_names.get(node.args[0].base.id)
                if target is None:
                    raise IRLoweringError("atomic_add target is unknown")
                index = self.expr(node.args[0].index, env)
                value = self.expr(node.args[1], env)
                return AtomicAdd(nid, target.type.element, origin, target.id, index, value)
            if node.func == "sample":
                # sample(resource, uv) -> filtered vec4. The first argument names a
                # sampled-texture resource (not a value); the second is the UV.
                if len(node.args) != 2 or not isinstance(node.args[0], A.Name):
                    raise IRLoweringError("sample(resource, uv) takes a texture name and a coordinate")
                target = self.resource_names.get(node.args[0].id)
                if target is None or target.kind is not ResourceKind.SAMPLED_TEXTURE:
                    raise IRLoweringError(f"sample target '{node.args[0].id}' is not a declared sampler")
                coordinate = self.expr(node.args[1], env)
                return Sample(nid, target.type.element, origin, target.id, coordinate)
            args = tuple(self.expr(x, env) for x in node.args)
            if node.func in ("f32", "i32", "u32"):
                if len(args) != 1:
                    raise IRLoweringError(f"cast '{node.func}' requires one argument")
                return Cast(nid, _type(node.func), origin, args[0])
            if node.func in ("vec2", "vec3", "vec4", "ivec2"):
                return Construct(nid, _type(node.func), origin, args)
            if node.func in self.fn_ids:
                return Call(nid, self.fn_returns[node.func], origin, self.fn_ids[node.func], args)
            if node.func in planetary_math.NAMES:
                result = planetary_math.result_type(node.func, tuple(x.type for x in args))
                if result is None:
                    raise IRLoweringError(f"unsupported planetary intrinsic signature '{node.func}'")
                return Intrinsic(nid, result, origin, node.func, args)
            if node.func in ("min", "max", "clamp"):
                if not args:
                    raise IRLoweringError(f"intrinsic '{node.func}' requires arguments")
                return Intrinsic(nid, args[0].type, origin, node.func, args)
            if node.func in _INTRINSIC_RETURNS:
                return Intrinsic(nid, _INTRINSIC_RETURNS[node.func], origin, node.func, args)
            raise IRLoweringError(f"cannot infer return type of call to '{node.func}'")
        raise IRLoweringError(f"unsupported expression {type(node).__name__}")

    def finalize_body(self, body, fn_map, visiting):
        result = []
        for op in body:
            if isinstance(op, If):
                op = replace(op, then_body=self.finalize_body(op.then_body, fn_map, visiting),
                             else_body=self.finalize_body(op.else_body, fn_map, visiting))
            elif isinstance(op, (SerialFor, ParallelFor)):
                op = replace(op, body=self.finalize_body(op.body, fn_map, visiting))
            result.append(replace(op, effects=self.op_effects(op, fn_map, visiting)))
        return tuple(result)

    def expr_effects(self, expr, fn_map=None, visiting=None):
        fn_map, visiting = fn_map or {}, visiting or set()
        if isinstance(expr, Load):
            return _combine_effects((Effect(expr.resource, AccessMode.READ),), self.expr_effects(expr.index, fn_map, visiting))
        if isinstance(expr, Sample):
            return _combine_effects((Effect(expr.resource, AccessMode.READ),), self.expr_effects(expr.coordinate, fn_map, visiting))
        if isinstance(expr, AtomicAdd):
            return _combine_effects((Effect(expr.resource, AccessMode.READWRITE),),
                                    self.expr_effects(expr.index, fn_map, visiting), self.expr_effects(expr.value, fn_map, visiting))
        if isinstance(expr, Call):
            groups = [self.expr_effects(x, fn_map, visiting) for x in expr.arguments]
            if expr.function in fn_map and expr.function not in visiting:
                groups.append(self.body_effects(fn_map[expr.function].body, fn_map, visiting | {expr.function}))
            return _combine_effects(*groups)
        children = []
        for name in ("operand", "left", "right", "value", "base"):
            child = getattr(expr, name, None)
            if child is not None:
                children.append(self.expr_effects(child, fn_map, visiting))
        for name in ("values", "arguments"):
            for child in getattr(expr, name, ()):
                children.append(self.expr_effects(child, fn_map, visiting))
        return _combine_effects(*children)

    def op_effects(self, op, fn_map, visiting):
        if isinstance(op, (Let, SetLocal, Evaluate, Return)):
            return self.expr_effects(op.value, fn_map, visiting)
        if isinstance(op, Store):
            mode = AccessMode.READWRITE if op.operator else AccessMode.WRITE
            return _combine_effects((Effect(op.resource, mode),), self.expr_effects(op.index, fn_map, visiting),
                                    self.expr_effects(op.value, fn_map, visiting))
        if isinstance(op, LegacyFold):
            return _combine_effects((Effect(op.resource, AccessMode.WRITE),), self.expr_effects(op.value, fn_map, visiting))
        if isinstance(op, If):
            return _combine_effects(self.expr_effects(op.condition, fn_map, visiting),
                                    self.body_effects(op.then_body, fn_map, visiting), self.body_effects(op.else_body, fn_map, visiting))
        if isinstance(op, (SerialFor, ParallelFor)):
            return _combine_effects(self.expr_effects(op.count, fn_map, visiting), self.body_effects(op.body, fn_map, visiting))
        return ()

    def body_effects(self, body, fn_map, visiting):
        return _combine_effects(*(self.op_effects(op, fn_map, visiting) for op in body))

    def expr_order(self, expr, fn_map, visiting):
        return tuple(e.resource for e in self.expr_effects(expr, fn_map, visiting))

    def body_order(self, body, fn_map, visiting):
        return tuple(e.resource for e in self.body_effects(body, fn_map, visiting))


def lower_module(ast_module, *, origins=None, source_id="<ast>") -> IRModule:
    if (type(source_id) is not str or not source_id or "\x00" in source_id or
            source_id.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", source_id) or
            ".." in re.split(r"[/\\]+", source_id)):
        raise ValueError("source_id must be a stable non-empty string")
    return _Lowerer(ast_module, origins, source_id).lower()
