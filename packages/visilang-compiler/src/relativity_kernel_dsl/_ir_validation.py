"""Fail-closed structural and semantic validation for TypedIR."""
from __future__ import annotations

import dataclasses
import math
import re

from . import _ir_model as M
from . import _planetary_math_v1 as planetary_math

_ID_RE = {M.ResourceId: re.compile(r"r(\d+)\Z"), M.FunctionId: re.compile(r"f(\d+)\Z"),
          M.EntryId: re.compile(r"e(\d+)\Z"), M.SymbolId: re.compile(r"s(\d+)\Z"),
          M.NodeId: re.compile(r"n(\d+)\Z"), M.ScopeId: re.compile(r"q(\d+)\Z")}
_RECORDS = tuple(x for x in vars(M).values() if isinstance(x, type) and dataclasses.is_dataclass(x))
_EXPR = (M.Constant, M.ValueRef, M.Unary, M.Binary, M.Cast, M.Construct, M.Intrinsic,
         M.Swizzle, M.Load, M.Sample, M.Call, M.AtomicAdd)
_OP = (M.Let, M.SetLocal, M.Store, M.Evaluate, M.If, M.SerialFor, M.ParallelFor, M.Return,
       M.LegacyFold, M.ReduceRegion, M.ScanRegion, M.CompactRegion)
_ENUMS = (M.OriginKind, M.TypeKind, M.ResourceKind, M.AccessMode, M.Stage, M.SymbolKind,
          M.ReductionOperator, M.ReductionScope, M.ReductionOrder,
          M.ReductionInitialization, M.ReductionSynchronization, M.ScanMode,
          M.ScanOperator, M.ScanScope, M.ScanOrder, M.ScanInitialization, M.ScanOverflow,
          M.CompactPredicate, M.CompactScope, M.CompactOrder)
_INTEGRAL = (M.I32, M.U32)
_FLOAT = (M.F32, M.VEC2, M.VEC3, M.VEC4)
_NUMERIC = _INTEGRAL + _FLOAT
_VECTOR_WIDTH = {M.VEC2: 2, M.VEC3: 3, M.VEC4: 4}
_COMPOUND = {"+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="}

_TYPE_NAME = {M.I32: "i32", M.U32: "u32", M.F32: "f32",
              M.VEC2: "vec2", M.VEC3: "vec3", M.VEC4: "vec4", M.BOOL: "bool"}


def _binary_mismatch_detail(operator, left, right):
    """A specific IR056 message: name the operator, both operand types and a
    safe remedy. Generic cases still report the incompatible operand types; the
    mixed-integral case (e.g. u32 % i32 from a parallel index and a signed
    width) also suggests an explicit cast and, for %, the wrap_index helper."""
    left_name = _TYPE_NAME.get(left, "?")
    right_name = _TYPE_NAME.get(right, "?")
    message = (f"operator '{operator}' has incompatible operand types "
               f"{left_name} (left) and {right_name} (right)")
    if left in _INTEGRAL and right in _INTEGRAL and left != right:
        message += (f"; insert an explicit cast so both are {right_name}, "
                    f"e.g. {right_name}(<left>) {operator} <right>, when the "
                    f"value is in range")
        if operator == "%":
            message += "; for longitude wrapping use wrap_index(index, width)"
    return message


def _canonical_f32(text):
    if type(text) is not str:
        return False
    try:
        value = float(text)
    except (ValueError, OverflowError):
        return False
    return math.isfinite(value) and repr(value) == text


def _binary_result(operator, left, right):
    if operator in {"+", "-", "*", "/"}:
        if left == right and left in _NUMERIC:
            return left
        if left in _INTEGRAL and right in _INTEGRAL:
            return left
        if left in _VECTOR_WIDTH and right == M.F32:
            return left
        if left == M.F32 and right in _VECTOR_WIDTH:
            return right
    elif operator == "%":
        if left == right and left in _INTEGRAL:
            return left
    elif operator in {"&", "|", "^"}:
        if left == right and left in _INTEGRAL:
            return left
    elif operator in {"<<", ">>"}:
        if left in _INTEGRAL and right in _INTEGRAL:
            return left
    elif operator in {"<", "<=", ">", ">="}:
        if left == right and left in _NUMERIC[:3] or left in _INTEGRAL and right in _INTEGRAL:
            return M.BOOL
    elif operator in {"==", "!="}:
        if left == right and left in (M.BOOL,) + _NUMERIC[:3] or left in _INTEGRAL and right in _INTEGRAL:
            return M.BOOL
    elif operator in {"and", "or"} and left == right == M.BOOL:
        return M.BOOL
    return None


def _unary_result(operator, operand):
    if operator in {"+", "-"} and operand in _NUMERIC:
        return operand
    if operator == "~" and operand in _INTEGRAL:
        return operand
    if operator == "not" and operand == M.BOOL:
        return M.BOOL
    return None


def _intrinsic_result(name, args):
    types = tuple(x.type for x in args)
    if name in planetary_math.NAMES:
        return planetary_math.result_type(name, types)
    if name in {"min", "max"} and len(types) == 2:
        a, b = types
        if a == b and a in _NUMERIC:
            return a
        if a in _VECTOR_WIDTH and b == M.F32:
            return a
    elif name == "clamp" and len(types) == 3:
        a, b, c = types
        if a == b == c and a in _NUMERIC:
            return a
        if a in _VECTOR_WIDTH and b == c == M.F32:
            return a
    elif name == "sqrt" and len(types) == 1 and types[0] in _FLOAT:
        return types[0]
    elif name == "dot" and len(types) == 2 and types[0] == types[1] and types[0] in _VECTOR_WIDTH:
        return M.F32
    elif name == "length" and len(types) == 1 and types[0] in _VECTOR_WIDTH:
        return M.F32
    elif name == "normalize" and len(types) == 1 and types[0] in _VECTOR_WIDTH:
        return types[0]
    elif name == "cross" and types == (M.VEC3, M.VEC3):
        return M.VEC3
    elif name == "findMSB" and len(types) == 1 and types[0] in _INTEGRAL:
        return M.I32
    elif name == "wrap_index" and types == (M.I32, M.I32):
        # wrap_index(index: i32, width: i32) -> i32: the unique column in
        # [0, width) for a signed index, with INT_MIN handled in lowering.
        return M.I32
    return None


def _merge(*groups):
    order, modes = [], {}
    for group in groups:
        for effect in group:
            rid = effect.resource
            if rid not in modes:
                order.append(rid); modes[rid] = effect.mode
            elif modes[rid] != effect.mode:
                modes[rid] = M.AccessMode.READWRITE
    return tuple(M.Effect(r, modes[r]) for r in order)


class _Validator:
    def __init__(self, module):
        self.module = module
        self.diagnostics = []
        self.resources = {}
        self.functions = {}
        self.symbols = {}
        self.scopes = {}
        self.node_ids = []

    def error(self, code, message, node=None):
        self.diagnostics.append(M.IRDiagnostic(code, message, node))

    def validate(self):
        if type(self.module) is not M.IRModule:
            return (M.IRDiagnostic("IR001", "root must be exact IRModule"),)
        self.check_graph(self.module, "$", set())
        if self.diagnostics:
            return tuple(self.diagnostics)
        if self.module.capabilities not in (("poc0", "legacy_fold"),
                                            ("poc0", "reduce_region_unordered_v1"),
                                            ("poc0", "scan_region_u32_add_v1"),
                                            ("poc0", "compact_region_u32_nonzero_v1"),
                                            M.STORAGE_IMAGE_CAPABILITIES,
                                            M.SAMPLER2D_CAPABILITIES):
            self.error("IR006", "unsupported TypedIR capability set")
        if not self.safe_source_id(self.module.source_id):
            self.error("IR007", "unstable module source_id")
        for collection, label in ((self.module.resources, "resource"), (self.module.functions, "function"), (self.module.entries, "entry")):
            names = [x.display_name for x in collection]
            if any(type(x) is not str or not x or "\x00" in x for x in names) or len(names) != len(set(names)):
                self.error("IR008", f"invalid or duplicate {label} display name")
        self.check_ids()
        self.check_origins()
        self.resources = {x.id: x for x in self.module.resources}
        self.functions = {x.id: x for x in self.module.functions}
        self.scopes = {x.id: x for x in self.module.scopes}
        for resource in self.module.resources:
            # Wrap and filter modes belong only to a sampled texture; any other
            # resource that carries one is malformed. The sampler gate below checks
            # the values.
            if (resource.kind is not M.ResourceKind.SAMPLED_TEXTURE
                    and (resource.sampler_wrap is not None or resource.sampler_filter is not None)):
                self.error("IR097", f"non-sampler resource {resource.display_name} carries a sampler mode")
            if resource.kind is M.ResourceKind.STORAGE_IMAGE:
                # A storage image lives only under its own capability and carries
                # none of the buffer/fold/reduction metadata.
                if (self.module.capabilities != M.STORAGE_IMAGE_CAPABILITIES or
                        resource.type.kind is not M.TypeKind.IMAGE2D or resource.type.element != M.VEC4 or
                        resource.type.rank is not None or resource.host_initialized or
                        any(x is not None for x in (resource.combine_operator, resource.identity,
                                                    resource.component_count))):
                    self.error("IR092", f"invalid storage image resource for {resource.display_name}")
                continue
            if resource.kind is M.ResourceKind.SAMPLED_TEXTURE:
                # A sampled texture lives only under its own capability and, like a
                # storage image, carries none of the buffer/fold/reduction metadata.
                if (self.module.capabilities != M.SAMPLER2D_CAPABILITIES or
                        resource.type.kind is not M.TypeKind.TEXTURE2D or resource.type.element != M.VEC4 or
                        resource.type.rank is not None or resource.host_initialized or
                        resource.sampler_wrap not in (None, *M.SAMPLER_WRAP_MODES) or
                        resource.sampler_filter not in (None, *M.SAMPLER_FILTER_MODES) or
                        any(x is not None for x in (resource.combine_operator, resource.identity,
                                                    resource.component_count))):
                    self.error("IR095", f"invalid sampled texture resource for {resource.display_name}")
                continue
            if resource.type.kind is not M.TypeKind.BUFFER or resource.type.rank != 1 or resource.type.element is None or resource.type.element.kind in (M.TypeKind.VOID, M.TypeKind.BOOL, M.TypeKind.BUFFER):
                self.error("IR023", f"invalid POC0 resource type for {resource.display_name}")
            if resource.kind is M.ResourceKind.FIELD:
                if any(x is not None for x in (resource.combine_operator, resource.identity, resource.component_count)) or resource.host_initialized:
                    self.error("IR024", "field carries fold metadata")
            elif resource.kind is M.ResourceKind.LEGACY_FOLD:
                expected = 3 if resource.type.element == M.VEC3 else 1
                if (resource.type.element not in (M.F32, M.VEC3) or
                        resource.combine_operator not in ("min", "max", "+") or resource.identity is None or
                        len(resource.identity) != expected or resource.component_count != expected or not resource.host_initialized):
                    self.error("IR025", "invalid LegacyFold metadata")
                else:
                    if not all(_canonical_f32(x) for x in resource.identity):
                        self.error("IR026", "invalid LegacyFold identity")
            elif resource.kind is M.ResourceKind.REDUCTION_RESULT:
                if (self.module.capabilities != ("poc0", "reduce_region_unordered_v1") or
                        resource.type.element not in _FLOAT or
                        any(x is not None for x in (resource.combine_operator, resource.identity,
                                                    resource.component_count)) or resource.host_initialized):
                    self.error("IR027", "invalid Reduce result resource")
        for function in self.module.functions:
            self.validate_callable(function)
        self.check_call_cycles()
        for entry in self.module.entries:
            self.validate_callable(entry)
            def parallel_count(body):
                total = 0
                for op in body:
                    total += type(op) is M.ParallelFor
                    if isinstance(op, M.If): total += parallel_count(op.then_body) + parallel_count(op.else_body)
                    elif isinstance(op, (M.SerialFor, M.ParallelFor)): total += parallel_count(op.body)
                return total
            if entry.stage is M.Stage.COMPUTE:
                reduce_profile = self.module.capabilities == ("poc0", "reduce_region_unordered_v1")
                scan_profile = self.module.capabilities == ("poc0", "scan_region_u32_add_v1")
                compact_profile = self.module.capabilities == ("poc0", "compact_region_u32_nonzero_v1")
                expected_op = (M.CompactRegion if compact_profile else
                               (M.ScanRegion if scan_profile else
                                (M.ReduceRegion if reduce_profile else M.ParallelFor)))
                if type(entry.protocol) is not M.ComputeProtocol or not entry.body or type(entry.body[0]) is not expected_op or len(entry.body) != 1:
                    self.error("IR070", "compute entry requires ComputeProtocol and leading ParallelFor")
                elif entry.protocol.dispatch_symbol_y is not None:
                    # 2D grid dispatch (a `range2` storage-image kernel): both
                    # dimensions must be parameters, local size (8,8,1), under
                    # the storage-image capability. 1D kernels never reach here.
                    params = {x.id for x in entry.parameters}
                    expected_x = entry.body[0].count.symbol if isinstance(entry.body[0].count, M.ValueRef) else None
                    if self.module.capabilities != M.STORAGE_IMAGE_CAPABILITIES:
                        self.error("IR071", "2D grid dispatch requires the storage-image capability")
                    elif entry.protocol.local_size != (8, 8, 1):
                        self.error("IR071", "image grid dispatch local size must be (8,8,1)")
                    elif (entry.protocol.dispatch_symbol != expected_x or expected_x not in params
                          or entry.protocol.dispatch_symbol_y not in params):
                        self.error("IR074", "stale compute dispatch symbol")
                elif entry.protocol.local_size != (64, 1, 1):
                    self.error("IR071", "POC0 compute local size must be (64,1,1)")
                else:
                    expected_dispatch = entry.body[0].count.symbol if isinstance(entry.body[0].count, M.ValueRef) else None
                    if entry.protocol.dispatch_symbol != expected_dispatch or (expected_dispatch is not None and expected_dispatch not in {x.id for x in entry.parameters}):
                        self.error("IR074", "stale compute dispatch symbol")
            elif entry.stage is M.Stage.FRAGMENT:
                if type(entry.protocol) is not M.FragmentProtocol or parallel_count(entry.body):
                    self.error("IR072", "fragment entry requires FragmentProtocol and no ParallelFor")
                elif (entry.protocol.frag_coord.type != M.VEC2 or entry.protocol.out_color.type != M.VEC3 or
                      entry.protocol.frag_coord.scope != entry.scope or entry.protocol.out_color.scope != entry.scope or
                      entry.protocol.frag_coord.kind is not M.SymbolKind.PROTOCOL or
                      entry.protocol.out_color.kind is not M.SymbolKind.PROTOCOL or
                      entry.protocol.frag_coord.display_name != "frag_coord" or
                      entry.protocol.out_color.display_name != "out_color"):
                    self.error("IR075", "invalid fragment protocol symbols")
            else:
                self.error("IR073", "unsupported stage")
        if self.module.capabilities == ("poc0", "reduce_region_unordered_v1"):
            if len(self.module.entries) != 1:
                self.error("IR080", "Reduce profile requires exactly one entry")
            if any(resource.kind is M.ResourceKind.LEGACY_FOLD for resource in self.module.resources):
                self.error("IR081", "Reduce and LegacyFold are mutually exclusive")
        elif self.module.capabilities == ("poc0", "scan_region_u32_add_v1"):
            self.validate_scan_profile()
        elif self.module.capabilities == ("poc0", "compact_region_u32_nonzero_v1"):
            self.validate_compact_profile()
        used_scopes = {x.scope for x in self.module.functions} | {x.scope for x in self.module.entries}
        def note_scopes(body):
            for op in body:
                used_scopes.add(op.scope)
                if isinstance(op, M.If):
                    used_scopes.update((op.then_scope, op.else_scope)); note_scopes(op.then_body); note_scopes(op.else_body)
                elif isinstance(op, (M.SerialFor, M.ParallelFor)):
                    used_scopes.add(op.body_scope); note_scopes(op.body)
                elif isinstance(op, M.ReduceRegion):
                    used_scopes.add(op.body_scope)
        for item in self.module.functions + self.module.entries: note_scopes(item.body)
        if used_scopes != set(self.scopes): self.error("IR045", "orphaned or missing scope declaration")
        return tuple(self.diagnostics)

    @staticmethod
    def safe_source_id(value):
        if type(value) is not str or not value or "\x00" in value:
            return False
        if value.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", value):
            return False
        return ".." not in re.split(r"[/\\]+", value)

    def check_graph(self, value, path, seen):
        # Exact immutable graph: tuples may be shared, records must not cycle.
        if type(value) in (str, int, bool, type(None)) or type(value) in _ENUMS:
            return
        if type(value) is float:
            if not math.isfinite(value): self.error("IR002", f"nonfinite value at {path}")
            return
        if type(value) is tuple:
            for i, child in enumerate(value): self.check_graph(child, f"{path}[{i}]", seen)
            return
        if type(value) in _RECORDS:
            if type(value) is M.IRType:
                if value.kind is M.TypeKind.BUFFER:
                    if value.rank != 1 or type(value.element) is not M.IRType or value.element.kind is M.TypeKind.BUFFER:
                        self.error("IR009", f"invalid buffer type at {path}")
                elif value.kind is M.TypeKind.IMAGE2D:
                    if value.rank is not None or type(value.element) is not M.IRType or value.element.kind is not M.TypeKind.VEC4:
                        self.error("IR009", f"invalid image type at {path}")
                elif value.kind is M.TypeKind.TEXTURE2D:
                    if value.rank is not None or type(value.element) is not M.IRType or value.element.kind is not M.TypeKind.VEC4:
                        self.error("IR009", f"invalid texture type at {path}")
                elif value.element is not None or value.rank is not None:
                    self.error("IR009", f"invalid scalar/vector type at {path}")
            identity = id(value)
            if identity in seen:
                self.error("IR003", f"cyclic record at {path}"); return
            seen.add(identity)
            params = getattr(type(value), "__dataclass_params__", None)
            if not params or not params.frozen or not hasattr(type(value), "__slots__"):
                self.error("IR004", f"mutable record at {path}")
            for field in dataclasses.fields(value): self.check_graph(getattr(value, field.name), f"{path}.{field.name}", seen)
            seen.remove(identity)
            return
        self.error("IR005", f"unsupported or mutable object at {path}: {type(value).__name__}")

    def check_ids(self):
        collected = {kind: [] for kind in _ID_RE}
        def walk(value):
            if type(value) in collected:
                collected[type(value)].append(value.value); return
            if type(value) is tuple:
                for x in value: walk(x)
            elif type(value) in _RECORDS:
                for f in dataclasses.fields(value): walk(getattr(value, f.name))
        walk(self.module)
        # References legitimately repeat. Declarations/nodes/scopes establish the canonical domain.
        declared = {
            M.ResourceId: [x.id.value for x in self.module.resources],
            M.FunctionId: [x.id.value for x in self.module.functions],
            M.EntryId: [x.id.value for x in self.module.entries],
            M.ScopeId: [x.id.value for x in self.module.scopes],
        }
        symbols, nodes = [], []
        def definitions(value):
            if type(value) is M.SymbolDecl: symbols.append(value.id.value)
            if type(value) in _EXPR + _OP: nodes.append(value.id.value)
            if type(value) is tuple:
                for x in value: definitions(x)
            elif type(value) in _RECORDS:
                for f in dataclasses.fields(value): definitions(getattr(value, f.name))
        definitions(self.module)
        declared[M.SymbolId] = symbols; declared[M.NodeId] = nodes
        for kind, values in declared.items():
            if len(values) != len(set(values)):
                self.error("IR010", f"duplicate {kind.__name__}")
                continue
            numbers = []
            for value in values:
                match = _ID_RE[kind].fullmatch(value)
                if not match: self.error("IR011", f"noncanonical {kind.__name__} '{value}'")
                else: numbers.append(int(match.group(1)))
            if sorted(numbers) != list(range(len(numbers))):
                self.error("IR012", f"noncontiguous canonical {kind.__name__} domain")
        for kind, values in ((M.ResourceId, declared[M.ResourceId]), (M.FunctionId, declared[M.FunctionId]),
                             (M.EntryId, declared[M.EntryId]), (M.ScopeId, declared[M.ScopeId])):
            prefix = {M.ResourceId: "r", M.FunctionId: "f", M.EntryId: "e", M.ScopeId: "q"}[kind]
            if values != [f"{prefix}{i}" for i in range(len(values))]:
                self.error("IR013", f"noncanonical declaration order for {kind.__name__}")
        ordered_symbols = []
        def symbols_in_body(body):
            for op in body:
                if isinstance(op, M.Let): ordered_symbols.append(op.symbol.id.value)
                elif isinstance(op, (M.SerialFor, M.ParallelFor)):
                    ordered_symbols.append(op.index.id.value); symbols_in_body(op.body)
                elif isinstance(op, M.ReduceRegion):
                    ordered_symbols.append(op.index.id.value)
                elif isinstance(op, M.If):
                    symbols_in_body(op.then_body); symbols_in_body(op.else_body)
        for fn in self.module.functions:
            ordered_symbols.extend(x.id.value for x in fn.parameters); symbols_in_body(fn.body)
        for entry in self.module.entries:
            ordered_symbols.extend(x.id.value for x in entry.parameters)
            if isinstance(entry.protocol, M.FragmentProtocol):
                ordered_symbols.extend((entry.protocol.frag_coord.id.value, entry.protocol.out_color.id.value))
            symbols_in_body(entry.body)
        if ordered_symbols != [f"s{i}" for i in range(len(ordered_symbols))]:
            self.error("IR014", "noncanonical symbol IDs")
        ordered_nodes = []
        def expr_nodes(expr):
            ordered_nodes.append(expr.id.value)
            for child in self.expr_children(expr): expr_nodes(child)
        def body_nodes(body):
            for op in body:
                ordered_nodes.append(op.id.value)
                if isinstance(op, (M.Let, M.SetLocal, M.Evaluate, M.Return, M.LegacyFold)):
                    expr_nodes(op.value)
                elif isinstance(op, M.Store):
                    expr_nodes(op.value); expr_nodes(op.index)
                elif isinstance(op, M.If):
                    expr_nodes(op.condition); body_nodes(op.then_body); body_nodes(op.else_body)
                elif isinstance(op, (M.SerialFor, M.ParallelFor)):
                    expr_nodes(op.count); body_nodes(op.body)
                elif isinstance(op, M.ReduceRegion):
                    expr_nodes(op.count)
                    for output in op.outputs: expr_nodes(output.value)
                elif isinstance(op, M.ScanRegion):
                    expr_nodes(op.count)
                elif isinstance(op, M.CompactRegion):
                    expr_nodes(op.count)
        for fn in self.module.functions: body_nodes(fn.body)
        for entry in self.module.entries: body_nodes(entry.body)
        if ordered_nodes != [f"n{i}" for i in range(len(ordered_nodes))]:
            self.error("IR015", "noncanonical lexical-preorder NodeIds")

    def check_origins(self):
        def walk(value):
            if type(value) is M.Origin:
                if value.kind is M.OriginKind.UNKNOWN and any(x is not None for x in (value.source_id, value.line, value.column)):
                    self.error("IR020", "UNKNOWN origin cannot carry guessed coordinates")
                elif value.kind is M.OriginKind.SYNTHETIC and (any(x is not None for x in (value.line, value.column)) or
                        value.source_id not in (None, self.module.source_id)):
                    self.error("IR021", "SYNTHETIC origin must be coordinate-free and module-local")
                elif value.kind is M.OriginKind.SOURCE:
                    if (value.source_id != self.module.source_id or not self.safe_source_id(value.source_id) or
                            type(value.line) is not int or value.line < 0 or
                            (value.column is not None and (type(value.column) is not int or value.column < 0))):
                        self.error("IR022", "SOURCE origin requires stable source_id, exact line, and optional exact column")
            elif type(value) is tuple:
                for x in value: walk(x)
            elif type(value) in _RECORDS:
                for f in dataclasses.fields(value): walk(getattr(value, f.name))
        walk(self.module)

    def check_call_cycles(self):
        edges = {fn.id: [] for fn in self.module.functions}
        def expr_calls(expr, out):
            if isinstance(expr, M.Call): out.append(expr.function)
            for child in self.expr_children(expr): expr_calls(child, out)
        def body_calls(body, out):
            for op in body:
                for expr in self.op_exprs(op): expr_calls(expr, out)
                if isinstance(op, M.If): body_calls(op.then_body, out); body_calls(op.else_body, out)
                elif isinstance(op, (M.SerialFor, M.ParallelFor)): body_calls(op.body, out)
        for fn in self.module.functions: body_calls(fn.body, edges[fn.id])
        state, stack = {}, []
        def visit(fid):
            state[fid] = 1; stack.append(fid)
            for target in edges.get(fid, ()):
                if state.get(target) == 1:
                    cycle = stack[stack.index(target):] + [target]
                    self.error("IR076", "recursive call cycle: " + " -> ".join(x.value for x in cycle))
                    return True
                if state.get(target, 0) == 0 and visit(target): return True
            stack.pop(); state[fid] = 2
            return False
        for fn in self.module.functions:
            if state.get(fn.id, 0) == 0 and visit(fn.id): break

    @staticmethod
    def op_exprs(op):
        if isinstance(op, (M.Let, M.SetLocal, M.Evaluate, M.Return, M.LegacyFold)): return (op.value,)
        if isinstance(op, M.Store): return (op.value, op.index)
        if isinstance(op, M.If): return (op.condition,)
        if isinstance(op, (M.SerialFor, M.ParallelFor)): return (op.count,)
        if isinstance(op, M.ReduceRegion): return (op.count,) + tuple(x.value for x in op.outputs)
        if isinstance(op, M.ScanRegion): return (op.count,)
        if isinstance(op, M.CompactRegion): return (op.count,)
        return ()

    def visible(self, declaration_scope, use_scope):
        current, guard = use_scope, set()
        while current is not None and current not in guard:
            if current == declaration_scope: return True
            guard.add(current)
            record = self.scopes.get(current)
            current = record.parent if record else None
        return False

    def validate_callable(self, item):
        if item.scope not in self.scopes or self.scopes[item.scope].parent is not None:
            self.error("IR030", f"callable {item.display_name} has invalid root scope")
        local_symbols = {}
        for param in item.parameters:
            self.add_symbol(param, local_symbols)
            if param.kind is not M.SymbolKind.PARAMETER or param.scope != item.scope:
                self.error("IR047", f"invalid parameter declaration for {item.display_name}")
        if type(item.protocol) is M.FragmentProtocol if isinstance(item, M.Entry) else False:
            self.add_symbol(item.protocol.frag_coord, local_symbols); self.add_symbol(item.protocol.out_color, local_symbols)
        computed = self.body_effects(item.body, set())
        if isinstance(item, M.Entry):
            used_folds = set()
            def note_folds(body):
                for op in body:
                    if isinstance(op, M.LegacyFold): used_folds.add(op.resource)
                    elif isinstance(op, M.If): note_folds(op.then_body); note_folds(op.else_body)
                    elif isinstance(op, (M.SerialFor, M.ParallelFor)): note_folds(op.body)
            note_folds(item.body)
            declarations = tuple(M.Effect(x.id, M.AccessMode.WRITE) for x in self.module.resources
                                 if x.kind is M.ResourceKind.LEGACY_FOLD and x.id in used_folds)
            computed = _merge(declarations, computed)
        if item.effects != computed: self.error("IR060", f"stale transitive effects for {item.display_name}")
        if item.resource_order != tuple(x.resource for x in computed): self.error("IR061", f"stale resource order for {item.display_name}")
        self.validate_body(item.body, item.scope, local_symbols, in_parallel=False)
        if isinstance(item, M.Function):
            def return_types(body):
                result = []
                for op in body:
                    if isinstance(op, M.Return): result.append(op.value.type)
                    elif isinstance(op, M.If): result.extend(return_types(op.then_body)); result.extend(return_types(op.else_body))
                    elif isinstance(op, (M.SerialFor, M.ParallelFor)): result.extend(return_types(op.body))
                return result
            if any(ty != item.return_type for ty in return_types(item.body)):
                self.error("IR046", f"return type mismatch for {item.display_name}")

    def add_symbol(self, symbol, local):
        if symbol.id in local: self.error("IR031", f"duplicate symbol {symbol.id.value}")
        local[symbol.id] = symbol

    def validate_body(self, body, expected_scope, local, in_parallel):
        for op in body:
            if op.scope != expected_scope: self.error("IR032", "operation scope mismatch", op.id)
            actual = self.op_effects(op, set())
            if op.effects != actual: self.error("IR062", "stale operation effects", op.id)
            if isinstance(op, M.Let):
                self.validate_expr(op.value, expected_scope, local); self.add_symbol(op.symbol, local)
                if (op.symbol.scope != expected_scope or op.symbol.type != op.value.type or
                        op.symbol.kind is not M.SymbolKind.LOCAL): self.error("IR033", "invalid let declaration", op.id)
            elif isinstance(op, M.SetLocal):
                self.validate_expr(op.value, expected_scope, local); sym = local.get(op.symbol)
                if sym is None or not self.visible(sym.scope, expected_scope): self.error("IR034", "unknown/out-of-scope local", op.id)
                elif (op.operator is None and sym.type != op.value.type) or (op.operator is not None and (
                        op.operator not in _COMPOUND or sym.kind is M.SymbolKind.PROTOCOL or
                        _binary_result(op.operator.removesuffix("="), sym.type, op.value.type) != sym.type)):
                    self.error("IR035", "set-local type mismatch", op.id)
            elif isinstance(op, M.Store):
                self.validate_expr(op.index, expected_scope, local); self.validate_expr(op.value, expected_scope, local)
                resource = self.resources.get(op.resource)
                if resource is not None and resource.kind is M.ResourceKind.STORAGE_IMAGE:
                    # An image store writes a whole vec4 texel at an ivec2 coordinate;
                    # a compound (+=) store to an image is not representable.
                    if (op.index.type is not M.IVEC2 or op.operator is not None or
                            op.value.type != M.VEC4 or resource.type.element != op.value.type):
                        self.error("IR094", "image store index/operator/value mismatch", op.id)
                elif resource is None or resource.kind is not M.ResourceKind.FIELD: self.error("IR036", "invalid store resource", op.id)
                elif op.index.type not in _INTEGRAL or (op.operator is None and resource.type.element != op.value.type) or (
                        op.operator is not None and (op.operator not in _COMPOUND or
                        _binary_result(op.operator.removesuffix("="), resource.type.element, op.value.type) != resource.type.element)):
                    self.error("IR037", "store index/type mismatch", op.id)
            elif isinstance(op, M.Evaluate): self.validate_expr(op.value, expected_scope, local)
            elif isinstance(op, M.Return): self.validate_expr(op.value, expected_scope, local)
            elif isinstance(op, M.LegacyFold):
                self.validate_expr(op.value, expected_scope, local); resource = self.resources.get(op.resource)
                if resource is None or resource.kind is not M.ResourceKind.LEGACY_FOLD: self.error("IR038", "invalid LegacyFold resource", op.id)
                elif resource.type.element != op.value.type: self.error("IR038", "LegacyFold element type mismatch", op.id)
            elif isinstance(op, M.If):
                self.validate_expr(op.condition, expected_scope, local)
                if op.condition.type != M.BOOL: self.error("IR039", "if condition is not bool", op.id)
                if self.scopes.get(op.then_scope, None) is None or self.scopes[op.then_scope].parent != expected_scope: self.error("IR040", "bad then scope", op.id)
                if self.scopes.get(op.else_scope, None) is None or self.scopes[op.else_scope].parent != expected_scope: self.error("IR041", "bad else scope", op.id)
                self.validate_body(op.then_body, op.then_scope, dict(local), in_parallel)
                self.validate_body(op.else_body, op.else_scope, dict(local), in_parallel)
            elif isinstance(op, (M.SerialFor, M.ParallelFor)):
                self.validate_expr(op.count, expected_scope, local)
                if op.count.type not in _INTEGRAL: self.error("IR048", "loop count must be i32/u32", op.id)
                if self.scopes.get(op.body_scope, None) is None or self.scopes[op.body_scope].parent != expected_scope: self.error("IR042", "bad loop scope", op.id)
                if type(op) is M.ParallelFor and in_parallel: self.error("IR043", "nested ParallelFor unsupported", op.id)
                child = dict(local); self.add_symbol(op.index, child)
                if type(op) is M.ParallelFor and op.index.kind is M.SymbolKind.GRID_INDEX:
                    if self.module.capabilities != M.STORAGE_IMAGE_CAPABILITIES:
                        self.error("IR044", "grid index requires the storage-image capability", op.id)
                    expected_ty, expected_kind = M.IVEC2, M.SymbolKind.GRID_INDEX
                else:
                    expected_ty = M.U32 if type(op) is M.ParallelFor else M.I32
                    expected_kind = M.SymbolKind.LOOP_INDEX
                if (op.index.scope != op.body_scope or op.index.type != expected_ty or
                        op.index.kind is not expected_kind): self.error("IR044", "bad loop index", op.id)
                self.validate_body(op.body, op.body_scope, child, in_parallel or type(op) is M.ParallelFor)
            elif isinstance(op, M.ReduceRegion):
                self.validate_expr(op.count, expected_scope, local)
                child = dict(local); self.add_symbol(op.index, child)
                for output in op.outputs: self.validate_expr(output.value, op.body_scope, child)
                self.validate_reduce_region(op, expected_scope, local)
            elif isinstance(op, M.ScanRegion):
                self.validate_expr(op.count, expected_scope, local)
                self.validate_scan_region(op, expected_scope, local)
            elif isinstance(op, M.CompactRegion):
                self.validate_expr(op.count, expected_scope, local)
                self.validate_compact_region(op, expected_scope, local)

    def validate_compact_profile(self):
        """Accept only the canonical Slice-1 Compact graph."""
        expected_profile = ("poc0", "compact_region_u32_nonzero_v1")
        if self.module.capabilities != expected_profile or self.module.functions:
            self.error("IR110", "Compact profile requires exact capability and no functions")
        if len(self.module.resources) != 4 or len(self.module.entries) != 1 or len(self.module.scopes) != 1:
            self.error("IR111", "Compact profile requires four resources, one entry, and one scope")
            return
        resources = self.module.resources
        entry = self.module.entries[0]
        root = self.module.scopes[0]
        expected_names = ("candidate_cell_ids", "occupancy", "active_cell_ids", "active_count")
        expected_ids = tuple(f"r{i}" for i in range(4))
        if (tuple(resource.display_name for resource in resources) != expected_names or
                tuple(resource.id.value for resource in resources) != expected_ids or
                any(type(resource) is not M.ResourceDecl or resource.kind is not M.ResourceKind.FIELD or
                    resource.type != M.buffer_type(M.U32) or resource.host_initialized or
                    any(value is not None for value in (resource.combine_operator, resource.identity,
                                                        resource.component_count))
                    for resource in resources)):
            self.error("IR111", "Compact resources must be canonical metadata-free u32 fields r0-r3")
        if (type(root) is not M.ScopeDecl or root.id.value != "q0" or root.parent is not None or
                type(entry) is not M.Entry or entry.id.value != "e0" or entry.scope != root.id or
                entry.display_name != "fmm_leaf_active_cells_compact_v1" or
                entry.stage is not M.Stage.COMPUTE or len(entry.parameters) != 1 or
                len(entry.body) != 1 or type(entry.body[0]) is not M.CompactRegion or
                type(entry.protocol) is not M.ComputeProtocol):
            self.error("IR114", "Compact requires canonical e0/q0 compute entry and sole region")
            return
        parameter = entry.parameters[0]
        region = entry.body[0]
        if (type(parameter) is not M.SymbolDecl or parameter.id.value != "s0" or
                parameter.display_name != "count" or parameter.type != M.U32 or
                parameter.kind is not M.SymbolKind.PARAMETER or parameter.scope != entry.scope or
                entry.protocol.dispatch_symbol != parameter.id or
                entry.protocol.local_size != (64, 1, 1) or
                type(region.count) is not M.ValueRef or region.count.id.value != "n1" or
                region.count.type != M.U32 or region.count.symbol != parameter.id):
            self.error("IR112", "Compact requires sole direct u32 count and exact compute protocol")
        if (region.id.value != "n0" or region.scope != entry.scope or
                (region.input_resource, region.selector_resource, region.output_resource,
                 region.result_count_resource) != tuple(resource.id for resource in resources)):
            self.error("IR116", "Compact region requires canonical n0 and semantic r0-r3 roles")
        if (region.type != M.U32 or region.selector_type != M.U32 or
                region.predicate is not M.CompactPredicate.NONZERO_U32 or
                region.scope_kind is not M.CompactScope.DISPATCH or
                region.order is not M.CompactOrder.SOURCE):
            self.error("IR113", "Compact requires fixed nonzero-u32 dispatch/source semantics")
        expected_effects = (
            M.Effect(resources[0].id, M.AccessMode.READ),
            M.Effect(resources[1].id, M.AccessMode.READ),
            M.Effect(resources[2].id, M.AccessMode.WRITE),
            M.Effect(resources[3].id, M.AccessMode.WRITE),
        )
        expected_order = tuple(resource.id for resource in resources)
        if region.effects != expected_effects or entry.effects != expected_effects or \
                region.resource_order != expected_order or entry.resource_order != expected_order:
            self.error("IR115", "Compact effects/order must be r0 READ r1 READ r2 WRITE r3 WRITE")
        origins = (self.module.origin, root.origin, *(resource.origin for resource in resources),
                   entry.origin, parameter.origin, region.origin, region.count.origin)
        expected_lines = (1, 1, 1, 2, 3, 4, 6, 6, 7, 7)
        if (any(type(origin) is not M.Origin or origin.kind is not M.OriginKind.SOURCE or
                origin.source_id != self.module.source_id or type(origin.line) is not int or
                origin.line < 1 or origin.column is not None for origin in origins) or
                tuple(origin.line for origin in origins) != expected_lines or
                self.module.origin != root.origin or self.module.origin != resources[0].origin or
                entry.origin != parameter.origin or region.origin != region.count.origin):
            self.error("IR117", "Compact origins must be exact canonical source coordinates")

    def validate_compact_region(self, region, expected_scope, local):
        resources = tuple(self.resources.get(rid) for rid in region.resource_order)
        if (self.module.capabilities != ("poc0", "compact_region_u32_nonzero_v1") or
                region.scope != expected_scope or len(resources) != 4 or any(resource is None for resource in resources) or
                (region.input_resource, region.selector_resource, region.output_resource,
                 region.result_count_resource) != region.resource_order or
                len(set(region.resource_order)) != 4):
            self.error("IR111", "invalid Compact resources or scope", region.id)
        count_symbol = local.get(region.count.symbol) if isinstance(region.count, M.ValueRef) else None
        if count_symbol is None or count_symbol.kind is not M.SymbolKind.PARAMETER or count_symbol.type != M.U32:
            self.error("IR112", "Compact count must directly reference a u32 parameter", region.id)
        expected_effects = (
            M.Effect(region.input_resource, M.AccessMode.READ),
            M.Effect(region.selector_resource, M.AccessMode.READ),
            M.Effect(region.output_resource, M.AccessMode.WRITE),
            M.Effect(region.result_count_resource, M.AccessMode.WRITE),
        )
        if region.effects != expected_effects:
            self.error("IR060", "stale transitive effects for Compact region", region.id)

    def validate_scan_profile(self):
        """Reconstruct the bounded Scan contract without trusting stored summaries."""
        if self.module.functions or len(self.module.entries) != 1:
            self.error("IR100", "Scan profile requires exactly one entry and no functions")
        if len(self.module.resources) != 2:
            self.error("IR101", "Scan profile requires exactly two u32 fields")
        if len(self.module.scopes) != 1:
            self.error("IR104", "Scan profile requires exactly one root scope")
        if len(self.module.entries) != 1 or len(self.module.resources) != 2 or len(self.module.scopes) != 1:
            return

        input_decl, output_decl = self.module.resources
        entry = self.module.entries[0]
        root_scope = self.module.scopes[0]
        expected_buffer = M.buffer_type(M.U32)
        if any(type(resource) is not M.ResourceDecl or
               resource.kind is not M.ResourceKind.FIELD or
               resource.type != expected_buffer or
               any(value is not None for value in (resource.combine_operator, resource.identity,
                                                   resource.component_count)) or
               type(resource.host_initialized) is not bool or resource.host_initialized
               for resource in self.module.resources):
            self.error("IR101", "Scan profile requires exact metadata-free rank-1 u32 fields")
        if (type(input_decl.id) is not M.ResourceId or input_decl.id.value != "r0" or
                type(output_decl.id) is not M.ResourceId or output_decl.id.value != "r1"):
            self.error("IR106", "Scan resources require canonical r0/r1 declaration IDs")
        if (type(root_scope) is not M.ScopeDecl or type(root_scope.id) is not M.ScopeId or
                root_scope.id.value != "q0" or root_scope.parent is not None):
            self.error("IR104", "Scan profile requires canonical root scope q0")

        if (type(entry) is not M.Entry or entry.stage is not M.Stage.COMPUTE or
                entry.scope != root_scope.id or len(entry.parameters) != 1 or
                len(entry.body) != 1 or type(entry.body[0]) is not M.ScanRegion or
                type(entry.protocol) is not M.ComputeProtocol):
            self.error("IR104", "Scan profile requires one exact compute entry and one Scan region")
            return
        parameter = entry.parameters[0]
        region = entry.body[0]
        protocol = entry.protocol
        if (type(parameter) is not M.SymbolDecl or type(parameter.id) is not M.SymbolId or
                parameter.id.value != "s0" or parameter.type != M.U32 or
                parameter.kind is not M.SymbolKind.PARAMETER or parameter.scope != entry.scope):
            self.error("IR102", "Scan entry requires the canonical sole u32 parameter s0")
        if (type(protocol.dispatch_symbol) is not M.SymbolId or
                protocol.dispatch_symbol != parameter.id or
                type(protocol.local_size) is not tuple or len(protocol.local_size) != 3 or
                any(type(value) is not int for value in protocol.local_size) or
                protocol.local_size != (64, 1, 1)):
            self.error("IR102", "Scan ComputeProtocol must exactly match count and local size")
        if (type(region.id) is not M.NodeId or region.id.value != "n0" or
                region.scope != entry.scope or region.input_resource != input_decl.id or
                region.output_resource != output_decl.id):
            self.error("IR109", "Scan region requires canonical n0 scope and r0-to-r1 direction")
        if (type(region.count) is not M.ValueRef or type(region.count.id) is not M.NodeId or
                region.count.id.value != "n1" or region.count.type != M.U32 or
                region.count.symbol != parameter.id or protocol.dispatch_symbol != region.count.symbol):
            self.error("IR102", "Scan count must be canonical n1 direct parameter/protocol reference")
        if (region.type != M.U32 or type(region.mode) is not M.ScanMode or
                region.mode not in (M.ScanMode.EXCLUSIVE, M.ScanMode.INCLUSIVE) or
                region.operator is not M.ScanOperator.ADD or type(region.identity) is not M.ScanIdentity or
                region.identity.type != M.U32 or region.identity.literal != "0" or
                region.scope_kind is not M.ScanScope.DISPATCH or region.order is not M.ScanOrder.FORWARD or
                region.initialization is not M.ScanInitialization.IDENTITY or
                region.overflow is not M.ScanOverflow.WRAP_U32):
            self.error("IR103", "Scan profile requires exact exclusive/inclusive u32/add algebra")

        expected_effects = (M.Effect(input_decl.id, M.AccessMode.READ),
                            M.Effect(output_decl.id, M.AccessMode.WRITE))
        expected_order = (input_decl.id, output_decl.id)
        if region.effects != expected_effects or entry.effects != expected_effects:
            self.error("IR105", "Scan effects must be independently r0 READ then r1 WRITE")
        if region.resource_order != expected_order or entry.resource_order != expected_order:
            self.error("IR105", "Scan resource order must be independently r0 then r1")

        origins = (self.module.origin, root_scope.origin, input_decl.origin, output_decl.origin,
                   entry.origin, parameter.origin, region.origin, region.count.origin)
        if (any(type(origin) is not M.Origin or origin.kind is not M.OriginKind.SOURCE or
                origin.source_id != self.module.source_id or type(origin.line) is not int or
                origin.line < 1 or origin.column is not None for origin in origins) or
                self.module.origin != root_scope.origin or self.module.origin != input_decl.origin or
                output_decl.origin.line <= input_decl.origin.line or entry.origin != parameter.origin or
                entry.origin.line <= output_decl.origin.line or region.origin != region.count.origin or
                region.origin.line <= entry.origin.line):
            self.error("IR107", "Scan origins must be exact, positive, unguessed, and lowering-consistent")

    def validate_scan_region(self, region, expected_scope, local):
        if self.module.capabilities != ("poc0", "scan_region_u32_add_v1"):
            self.error("IR100", "Scan region requires the Scan-v1 profile", region.id)
        input_resource = self.resources.get(region.input_resource)
        output_resource = self.resources.get(region.output_resource)
        if (region.scope != expected_scope or region.input_resource == region.output_resource or
                input_resource is None or output_resource is None or
                input_resource.kind is not M.ResourceKind.FIELD or
                output_resource.kind is not M.ResourceKind.FIELD or
                input_resource.type != M.buffer_type(M.U32) or
                output_resource.type != M.buffer_type(M.U32)):
            self.error("IR101", "invalid Scan resources or scope", region.id)
        count_symbol = local.get(region.count.symbol) if isinstance(region.count, M.ValueRef) else None
        if (count_symbol is None or count_symbol.kind is not M.SymbolKind.PARAMETER or
                count_symbol.type != M.U32 or region.count.type != M.U32):
            self.error("IR102", "Scan count must directly reference a u32 parameter", region.id)
        if (region.type != M.U32 or type(region.mode) is not M.ScanMode or
                region.mode not in (M.ScanMode.EXCLUSIVE, M.ScanMode.INCLUSIVE) or
                region.operator is not M.ScanOperator.ADD or
                type(region.identity) is not M.ScanIdentity or
                region.identity.type != M.U32 or region.identity.literal != "0" or
                region.scope_kind is not M.ScanScope.DISPATCH or
                region.order is not M.ScanOrder.FORWARD or
                region.initialization is not M.ScanInitialization.IDENTITY or
                region.overflow is not M.ScanOverflow.WRAP_U32):
            self.error("IR103", "invalid exclusive/inclusive Scan algebra contract", region.id)
        expected_effects = (M.Effect(region.input_resource, M.AccessMode.READ),
                            M.Effect(region.output_resource, M.AccessMode.WRITE))
        expected_order = (region.input_resource, region.output_resource)
        if region.effects != expected_effects:
            self.error("IR060", "stale transitive effects for Scan region", region.id)
        if region.resource_order != expected_order:
            self.error("IR061", "stale resource order for Scan region", region.id)

    def validate_reduce_region(self, region, expected_scope, local):
        if self.module.capabilities != ("poc0", "reduce_region_unordered_v1"):
            self.error("IR081", "Reduce and LegacyFold are mutually exclusive", region.id)
        if (region.scope != expected_scope or self.scopes.get(region.body_scope, None) is None or
                self.scopes[region.body_scope].parent != expected_scope):
            self.error("IR082", "invalid Reduce region scopes", region.id)
        if (region.scope_kind is not M.ReductionScope.DISPATCH or
                region.ordering is not M.ReductionOrder.UNORDERED or
                region.initialization is not M.ReductionInitialization.HOST_PER_DISPATCH or
                region.synchronization is not M.ReductionSynchronization.ATOMIC):
            self.error("IR083", "invalid Reduce execution contract", region.id)
        count_symbol = local.get(region.count.symbol) if isinstance(region.count, M.ValueRef) else None
        if (count_symbol is None or count_symbol.kind is not M.SymbolKind.PARAMETER or
                count_symbol.type not in _INTEGRAL or region.count.type != count_symbol.type):
            self.error("IR084", "Reduce count must directly reference an i32/u32 parameter", region.id)
        if (region.index.scope != region.body_scope or region.index.type != M.U32 or
                region.index.kind is not M.SymbolKind.LOOP_INDEX):
            self.error("IR085", "invalid Reduce index declaration", region.id)
        if not 1 <= len(region.outputs) <= 4:
            self.error("IR086", "Reduce region requires 1-4 outputs", region.id)
        output_ids = tuple(output.resource for output in region.outputs)
        if len(output_ids) != len(set(output_ids)):
            self.error("IR087", "duplicate Reduce output resource", region.id)
        read_order = []
        expected_effects = []
        widths = {M.F32: 1, M.VEC2: 2, M.VEC3: 3, M.VEC4: 4}
        identities = {M.ReductionOperator.MIN: "+inf", M.ReductionOperator.MAX: "-inf",
                      M.ReductionOperator.ADD: "0.0"}
        for output in region.outputs:
            resource = self.resources.get(output.resource)
            if (resource is None or resource.kind is not M.ResourceKind.REDUCTION_RESULT or
                    resource.type.element != output.type or output.value.type != output.type or
                    output.type not in widths):
                self.error("IR088", "Reduce output resource/type/value mismatch", region.id)
            expected_lane = identities.get(output.operator)
            if (expected_lane is None or output.identity.type != output.type or
                    output.identity.lanes != (expected_lane,) * widths.get(output.type, 0)):
                self.error("IR089", "invalid Reduce operator identity", region.id)
            value_effects = self.expr_effects(output.value, set())
            for effect in value_effects:
                source = self.resources.get(effect.resource)
                if (effect.mode is not M.AccessMode.READ or source is None or
                        source.kind is not M.ResourceKind.FIELD or effect.resource in output_ids):
                    self.error("IR090", "Reduce values must read only input fields", region.id)
                if effect.resource not in read_order:
                    read_order.append(effect.resource)
        expected_effects.extend(M.Effect(resource, M.AccessMode.READ) for resource in read_order)
        expected_effects.extend(M.Effect(resource, M.AccessMode.READWRITE) for resource in output_ids)
        expected_effects = tuple(expected_effects)
        expected_order = tuple(read_order) + output_ids
        if region.effects != expected_effects:
            self.error("IR060", "stale transitive effects for Reduce region", region.id)
        if region.resource_order != expected_order:
            self.error("IR061", "stale resource order for Reduce region", region.id)

    def validate_expr(self, expr, scope, local):
        for child in self.expr_children(expr): self.validate_expr(child, scope, local)
        inferred = expr.type
        if isinstance(expr, M.Constant):
            valid = False
            if type(expr.literal) is str:
                if expr.type == M.BOOL:
                    valid = expr.literal in ("true", "false")
                elif expr.type in _INTEGRAL:
                    try:
                        value = int(expr.literal, 10)
                        lo, hi = ((-(2 ** 31), 2 ** 31 - 1) if expr.type == M.I32 else (0, 2 ** 32 - 1))
                        valid = lo <= value <= hi and str(value) == expr.literal
                    except (ValueError, OverflowError):
                        pass
                elif expr.type == M.F32:
                    valid = _canonical_f32(expr.literal)
            if not valid: self.error("IR050", "invalid constant literal", expr.id)
        elif isinstance(expr, M.ValueRef):
            sym = local.get(expr.symbol)
            if sym is None or not self.visible(sym.scope, scope): self.error("IR051", "unknown/out-of-scope symbol reference", expr.id)
            elif sym.type != expr.type: self.error("IR052", "reference type mismatch", expr.id)
        elif isinstance(expr, M.Load):
            resource = self.resources.get(expr.resource)
            if resource is not None and resource.kind is M.ResourceKind.STORAGE_IMAGE:
                # An image load reads a whole vec4 texel at an ivec2 coordinate.
                if (resource.type.element != expr.type or expr.type != M.VEC4 or
                        expr.index.type is not M.IVEC2):
                    self.error("IR093", "image load resource/index/type mismatch", expr.id)
            elif (resource is None or resource.kind is not M.ResourceKind.FIELD or resource.type.element != expr.type or
                    expr.index.type not in _INTEGRAL): self.error("IR053", "load resource/index/type mismatch", expr.id)
        elif isinstance(expr, M.Sample):
            # A sample reads a sampled texture at a normalized vec2 UV and yields a
            # filtered vec4 texel.
            resource = self.resources.get(expr.resource)
            if (resource is None or resource.kind is not M.ResourceKind.SAMPLED_TEXTURE or
                    resource.type.element != expr.type or expr.type != M.VEC4 or
                    expr.coordinate.type != M.VEC2):
                self.error("IR096", "sample resource/coordinate/type mismatch", expr.id)
        elif isinstance(expr, M.Call):
            fn = self.functions.get(expr.function)
            if fn is None or fn.return_type != expr.type or tuple(x.type for x in fn.parameters) != tuple(x.type for x in expr.arguments):
                self.error("IR054", "call signature mismatch", expr.id)
        elif isinstance(expr, M.AtomicAdd):
            resource = self.resources.get(expr.resource)
            if (resource is None or resource.kind is not M.ResourceKind.FIELD or resource.type.element not in _INTEGRAL or
                    expr.index.type not in _INTEGRAL or expr.value.type != resource.type.element or
                    expr.type != resource.type.element): self.error("IR055", "atomic resource/index/value/result mismatch", expr.id)
        elif isinstance(expr, M.Unary):
            inferred = _unary_result(expr.operator, expr.operand.type)
        elif isinstance(expr, M.Binary):
            inferred = _binary_result(expr.operator, expr.left.type, expr.right.type)
            if inferred is None:
                self.error("IR056", _binary_mismatch_detail(
                    expr.operator, expr.left.type, expr.right.type), expr.id)
                inferred = expr.type   # reported in detail above; skip the generic report
        elif isinstance(expr, M.Cast):
            if expr.type not in (M.F32, M.I32, M.U32) or expr.value.type not in (M.F32, M.I32, M.U32):
                self.error("IR057", "unsupported cast source/target", expr.id)
        elif isinstance(expr, M.Construct):
            if expr.type is M.IVEC2:
                # An integer 2-vector image coordinate: exactly two i32 lanes.
                valid = len(expr.values) == 2 and all(x.type == M.I32 for x in expr.values)
            else:
                width = _VECTOR_WIDTH.get(expr.type)
                lanes = tuple(1 if x.type == M.F32 else _VECTOR_WIDTH.get(x.type) for x in expr.values)
                valid = width is not None and all(x is not None for x in lanes) and (
                    len(expr.values) == 1 and expr.values[0].type == M.F32 or sum(lanes) == width)
            if not valid: self.error("IR058", "invalid vector construction", expr.id)
        elif isinstance(expr, M.Intrinsic):
            inferred = _intrinsic_result(expr.name, expr.arguments)
            if inferred is None: self.error("IR059", "unsupported intrinsic signature", expr.id)
            elif expr.name == "wrap_index":
                width = expr.arguments[1]
                if isinstance(width, M.Constant) and width.type in _INTEGRAL:
                    try:
                        if int(width.literal, 10) <= 0:
                            self.error("IR091", "wrap_index width literal must be positive", expr.id)
                    except (ValueError, OverflowError):
                        pass   # a malformed literal is already reported as IR050
        elif isinstance(expr, M.Swizzle):
            width = _VECTOR_WIDTH.get(expr.base.type)
            valid = (width is not None and 1 <= len(expr.components) <= 4 and
                     all("xyzw".index(x) < width for x in expr.components if x in "xyzw") and
                     all(x in "xyzw" for x in expr.components))
            inferred = (M.F32, M.VEC2, M.VEC3, M.VEC4)[len(expr.components) - 1] if valid else None
        if inferred is None or inferred != expr.type: self.error("IR056", "expression type mismatch", expr.id)

    def expr_children(self, expr):
        if isinstance(expr, M.Unary): return (expr.operand,)
        if isinstance(expr, M.Binary): return (expr.left, expr.right)
        if isinstance(expr, M.Cast): return (expr.value,)
        if isinstance(expr, M.Construct): return expr.values
        if isinstance(expr, M.Intrinsic): return expr.arguments
        if isinstance(expr, M.Swizzle): return (expr.base,)
        if isinstance(expr, M.Load): return (expr.index,)
        if isinstance(expr, M.Sample): return (expr.coordinate,)
        if isinstance(expr, M.Call): return expr.arguments
        if isinstance(expr, M.AtomicAdd): return (expr.index, expr.value)
        return ()

    def expr_effects(self, expr, visiting):
        groups = [self.expr_effects(x, visiting) for x in self.expr_children(expr)]
        if isinstance(expr, (M.Load, M.Sample)): groups.insert(0, (M.Effect(expr.resource, M.AccessMode.READ),))
        elif isinstance(expr, M.AtomicAdd): groups.insert(0, (M.Effect(expr.resource, M.AccessMode.READWRITE),))
        elif isinstance(expr, M.Call) and expr.function in self.functions and expr.function not in visiting:
            groups.append(self.body_effects(self.functions[expr.function].body, visiting | {expr.function}))
        return _merge(*groups)

    def op_effects(self, op, visiting):
        if isinstance(op, (M.Let, M.SetLocal, M.Evaluate, M.Return)): return self.expr_effects(op.value, visiting)
        if isinstance(op, M.Store): return _merge((M.Effect(op.resource, M.AccessMode.READWRITE if op.operator else M.AccessMode.WRITE),), self.expr_effects(op.index, visiting), self.expr_effects(op.value, visiting))
        if isinstance(op, M.LegacyFold): return _merge((M.Effect(op.resource, M.AccessMode.WRITE),), self.expr_effects(op.value, visiting))
        if isinstance(op, M.If): return _merge(self.expr_effects(op.condition, visiting), self.body_effects(op.then_body, visiting), self.body_effects(op.else_body, visiting))
        if isinstance(op, (M.SerialFor, M.ParallelFor)): return _merge(self.expr_effects(op.count, visiting), self.body_effects(op.body, visiting))
        if isinstance(op, M.ReduceRegion):
            values = _merge(*(self.expr_effects(x.value, visiting) for x in op.outputs))
            outputs = tuple(M.Effect(x.resource, M.AccessMode.READWRITE) for x in op.outputs)
            return _merge(values, outputs)
        if isinstance(op, M.ScanRegion):
            return (M.Effect(op.input_resource, M.AccessMode.READ),
                    M.Effect(op.output_resource, M.AccessMode.WRITE))
        if isinstance(op, M.CompactRegion):
            return (M.Effect(op.input_resource, M.AccessMode.READ),
                    M.Effect(op.selector_resource, M.AccessMode.READ),
                    M.Effect(op.output_resource, M.AccessMode.WRITE),
                    M.Effect(op.result_count_resource, M.AccessMode.WRITE))
        return ()

    def body_effects(self, body, visiting): return _merge(*(self.op_effects(x, visiting) for x in body))


def validate_module(module) -> tuple[M.IRDiagnostic, ...]:
    """Return all deterministic diagnostics; an empty tuple means valid."""
    try:
        return _Validator(module).validate()
    except Exception as exc:  # Fail closed even for hostile object graphs.
        return (M.IRDiagnostic("IR999", f"validation failed closed: {type(exc).__name__}: {exc}"),)
