"""Private NativeMSL-v1 eligibility and bounded direct-source contract."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import struct

from . import _ir_model as M
from ._ir_dump import dump_module
from ._ir_validation import validate_module

_CAPABILITIES = ("poc0", "legacy_fold")
_CODES = frozenset({"NMSL001", "NMSL002", *[f"NMSL{i}" for i in range(100, 111)]})
_VALUE_TYPES = frozenset({M.BOOL, M.I32, M.U32, M.F32, M.VEC2, M.VEC3, M.VEC4})
_ABI_TYPES = frozenset({M.I32, M.U32, M.F32, M.VEC2, M.VEC3, M.VEC4})
_TYPE_NAME = {
    M.BOOL: "bool", M.I32: "i32", M.U32: "u32", M.F32: "f32",
    M.VEC2: "vec2", M.VEC3: "vec3", M.VEC4: "vec4",
}
_INTRINSICS = frozenset({"min", "max", "clamp", "sqrt", "dot", "length", "normalize", "cross"})
_EXPR_TYPES = (
    M.Constant, M.ValueRef, M.Unary, M.Binary, M.Cast, M.Construct,
    M.Intrinsic, M.Swizzle, M.Load, M.Call, M.AtomicAdd,
)
_OP_TYPES = (
    M.Let, M.SetLocal, M.Store, M.Evaluate, M.If, M.SerialFor,
    M.ParallelFor, M.Return, M.LegacyFold, M.ReduceRegion, M.ScanRegion,
    M.CompactRegion,
)


@dataclass(frozen=True, slots=True)
class NativeMSLDiagnosticV1:
    code: str
    message: str
    node_id: str | None = None

    def __post_init__(self) -> None:
        if type(self.code) is not str or self.code not in _CODES:
            raise ValueError("code must be in the closed NativeMSL-v1 vocabulary")
        if type(self.message) is not str or not self.message:
            raise ValueError("message must be a nonempty exact str")
        if self.node_id is not None and (type(self.node_id) is not str or not self.node_id):
            raise ValueError("node_id must be None or a nonempty exact str")


@dataclass(frozen=True, slots=True)
class NativeMSLResourceFactV1:
    resource_id: str
    display_name: str
    access: str
    element_type: str
    logical_index: int

    def __post_init__(self) -> None:
        if (type(self.resource_id) is not str or type(self.display_name) is not str or
                type(self.access) is not str or self.access not in {"read", "write", "readwrite"} or
                type(self.element_type) is not str or self.element_type not in set(_TYPE_NAME.values()) - {"bool"} or
                type(self.logical_index) is not int or self.logical_index < 0):
            raise ValueError("invalid NativeMSL resource fact")


@dataclass(frozen=True, slots=True)
class NativeMSLEligibilityV1:
    status: str
    selected_entry_id: str | None
    selected_entry_name: str | None
    closure_function_ids: tuple[str, ...]
    closure_function_names: tuple[str, ...]
    resources: tuple[NativeMSLResourceFactV1, ...]
    logical_resource_order: tuple[str, ...]
    type_facts: tuple[str, ...]
    operator_facts: tuple[str, ...]
    diagnostics: tuple[NativeMSLDiagnosticV1, ...]

    def __post_init__(self) -> None:
        if type(self.status) is not str or self.status not in {"ELIGIBLE", "INVALID", "UNSUPPORTED_PROFILE"}:
            raise ValueError("invalid eligibility status")
        tuple_fields = (
            self.closure_function_ids, self.closure_function_names, self.resources,
            self.logical_resource_order, self.type_facts, self.operator_facts, self.diagnostics,
        )
        if any(type(value) is not tuple for value in tuple_fields):
            raise TypeError("eligibility collections must be exact tuples")
        if len(self.closure_function_ids) != len(self.closure_function_names):
            raise ValueError("closure fact lengths differ")
        if any(type(item) is not NativeMSLResourceFactV1 for item in self.resources):
            raise TypeError("resources must contain exact NativeMSLResourceFactV1 records")
        if any(type(item) is not NativeMSLDiagnosticV1 for item in self.diagnostics):
            raise TypeError("diagnostics must contain exact NativeMSLDiagnosticV1 records")
        if self.status == "ELIGIBLE":
            if self.selected_entry_id is None or self.selected_entry_name is None or self.diagnostics:
                raise ValueError("eligible result requires selected entry and no diagnostics")
        elif not self.diagnostics:
            raise ValueError("non-eligible result requires diagnostics")
        if self.status == "UNSUPPORTED_PROFILE" and tuple(item.code for item in self.diagnostics) != ("NMSL100",):
            raise ValueError("unsupported profile requires only NMSL100")


def _empty(status: str, diagnostic: NativeMSLDiagnosticV1) -> NativeMSLEligibilityV1:
    return NativeMSLEligibilityV1(status, None, None, (), (), (), (), (), (), (diagnostic,))


def _invalid(code: str, message: str, node=None) -> NativeMSLEligibilityV1:
    node_id = node.value if type(node) is M.NodeId else None
    return _empty("INVALID", NativeMSLDiagnosticV1(code, message, node_id))


def _children(expr):
    kind = type(expr)
    if kind is M.Unary:
        return (expr.operand,)
    if kind is M.Binary:
        return (expr.left, expr.right)
    if kind is M.Cast:
        return (expr.value,)
    if kind is M.Construct:
        return expr.values
    if kind is M.Intrinsic:
        return expr.arguments
    if kind is M.Swizzle:
        return (expr.base,)
    if kind is M.Load:
        return (expr.index,)
    if kind is M.Call:
        return expr.arguments
    if kind is M.AtomicAdd:
        return (expr.index, expr.value)
    return ()


def _op_exprs(op):
    kind = type(op)
    if kind in (M.Let, M.SetLocal, M.Evaluate, M.Return, M.LegacyFold):
        return (op.value,)
    if kind is M.Store:
        return (op.value, op.index)
    if kind is M.If:
        return (op.condition,)
    if kind in (M.SerialFor, M.ParallelFor):
        return (op.count,)
    if kind is M.ReduceRegion:
        return (op.count,) + tuple(output.value for output in op.outputs)
    if kind in (M.ScanRegion, M.CompactRegion):
        return (op.count,)
    return ()


def _nested_bodies(op):
    kind = type(op)
    if kind is M.If:
        return (op.then_body, op.else_body)
    if kind in (M.SerialFor, M.ParallelFor):
        return (op.body,)
    return ()


def _walk_expr(expr):
    yield expr
    for child in _children(expr):
        yield from _walk_expr(child)


def _walk_body(body):
    for op in body:
        yield op
        for expr in _op_exprs(op):
            yield from _walk_expr(expr)
        for nested in _nested_bodies(op):
            yield from _walk_body(nested)


def _calls_in_body(body):
    return tuple(node.function for node in _walk_body(body) if type(node) is M.Call)


def _valid_shift_count(expr):
    if type(expr) is not M.Constant:
        return False
    try:
        value = int(expr.literal, 10)
    except (TypeError, ValueError, OverflowError):
        return False
    return 0 <= value <= 31


def _valid_float_integer_cast_domain(expr: M.Cast) -> bool:
    """Recognize the frozen source-level bounded float->integer domain proof.

    TypedIR-v1 has no free-form range metadata.  NativeMSL-v1 therefore admits
    only the canonical clamp(value, constant-low, constant-high) proof shape.
    """
    value = expr.value
    if type(value) is not M.Intrinsic or value.name != "clamp" or len(value.arguments) != 3:
        return False
    low, high = value.arguments[1:]
    if type(low) is not M.Constant or type(high) is not M.Constant:
        return False
    try:
        lower = float(low.literal)
        upper = float(high.literal)
    except (TypeError, ValueError, OverflowError):
        return False
    # Upper limits are the greatest binary32 values still inside the destination
    # constructor domain; INT_MAX/U32_MAX round upward when represented as f32.
    bounds = (-(1 << 31), 2147483520.0) if expr.type is M.I32 else (0, 4294967040.0)
    return math.isfinite(lower) and math.isfinite(upper) and bounds[0] <= lower <= upper <= bounds[1]


def _merge_effects(*groups):
    order = []
    modes = {}
    for group in groups:
        for effect in group:
            rid = effect.resource
            if rid not in modes:
                order.append(rid)
                modes[rid] = effect.mode
            elif modes[rid] is not effect.mode:
                modes[rid] = M.AccessMode.READWRITE
    return tuple(M.Effect(rid, modes[rid]) for rid in order)


class _Checker:
    def __init__(self, module: M.IRModule, entry: M.Entry):
        self.module = module
        self.entry = entry
        self.functions = {function.id: function for function in module.functions}
        self.resources = {resource.id: resource for resource in module.resources}
        self.types = set()
        self.operators = set()
        self.problem = None

    def fail(self, code, message, node=None):
        if self.problem is None:
            self.problem = NativeMSLDiagnosticV1(
                code, message, node.value if type(node) is M.NodeId else None
            )

    def closure(self):
        reachable = set()
        pending = list(_calls_in_body(self.entry.body))
        while pending:
            fid = pending.pop(0)
            if fid in reachable:
                continue
            function = self.functions.get(fid)
            if function is None:
                self.fail("NMSL107", "selected closure contains an unknown helper")
                continue
            reachable.add(fid)
            pending.extend(call for call in _calls_in_body(function.body) if call not in reachable)

        # Stable callee-before-caller order, with declaration order breaking ties.
        order = []
        state = {}
        declaration = {function.id: index for index, function in enumerate(self.module.functions)}

        def visit(fid):
            if state.get(fid) == 1:
                self.fail("NMSL107", "selected helper closure is recursive")
                return
            if state.get(fid) == 2:
                return
            state[fid] = 1
            function = self.functions[fid]
            callees = sorted(
                {call for call in _calls_in_body(function.body) if call in reachable},
                key=lambda value: declaration[value],
            )
            for callee in callees:
                visit(callee)
            state[fid] = 2
            order.append(function)

        for function in self.module.functions:
            if function.id in reachable:
                visit(function.id)
        return tuple(order)

    def expr_effects(self, expr, visiting):
        groups = [self.expr_effects(child, visiting) for child in _children(expr)]
        kind = type(expr)
        if kind is M.Load:
            groups.insert(0, (M.Effect(expr.resource, M.AccessMode.READ),))
        elif kind is M.AtomicAdd:
            groups.insert(0, (M.Effect(expr.resource, M.AccessMode.READWRITE),))
        elif kind is M.Call:
            function = self.functions.get(expr.function)
            if function is not None and expr.function not in visiting:
                groups.append(self.body_effects(function.body, visiting | {expr.function}))
        return _merge_effects(*groups)

    def op_effects(self, op, visiting):
        kind = type(op)
        if kind in (M.Let, M.SetLocal, M.Evaluate, M.Return):
            return self.expr_effects(op.value, visiting)
        if kind is M.Store:
            direct = M.Effect(op.resource, M.AccessMode.READWRITE if op.operator else M.AccessMode.WRITE)
            return _merge_effects((direct,), self.expr_effects(op.index, visiting), self.expr_effects(op.value, visiting))
        if kind is M.LegacyFold:
            return _merge_effects((M.Effect(op.resource, M.AccessMode.WRITE),), self.expr_effects(op.value, visiting))
        if kind is M.If:
            return _merge_effects(self.expr_effects(op.condition, visiting), self.body_effects(op.then_body, visiting), self.body_effects(op.else_body, visiting))
        if kind in (M.SerialFor, M.ParallelFor):
            return _merge_effects(self.expr_effects(op.count, visiting), self.body_effects(op.body, visiting))
        if kind is M.ReduceRegion:
            return _merge_effects(*(self.expr_effects(output.value, visiting) for output in op.outputs),
                                  tuple(M.Effect(output.resource, M.AccessMode.READWRITE) for output in op.outputs))
        if kind is M.ScanRegion:
            return (M.Effect(op.input_resource, M.AccessMode.READ), M.Effect(op.output_resource, M.AccessMode.WRITE))
        if kind is M.CompactRegion:
            return (M.Effect(op.input_resource, M.AccessMode.READ),
                    M.Effect(op.selector_resource, M.AccessMode.READ),
                    M.Effect(op.output_resource, M.AccessMode.WRITE),
                    M.Effect(op.result_count_resource, M.AccessMode.WRITE))
        return ()

    def body_effects(self, body, visiting=frozenset()):
        return _merge_effects(*(self.op_effects(op, visiting) for op in body))

    def check_stored_facts(self, callable_):
        computed = self.body_effects(callable_.body)
        if callable_.effects != computed or callable_.resource_order != tuple(effect.resource for effect in computed):
            self.fail("NMSL106", "stale effects or resource order in selected closure")
        for item in _walk_body(callable_.body):
            if type(item) in _OP_TYPES:
                actual = self.op_effects(item, frozenset())
                if item.effects != actual:
                    self.fail("NMSL106", "stale operation effects in selected closure", item.id)
                    return computed
        return computed

    def note_type(self, ir_type, placement, node=None):
        allowed = _ABI_TYPES if placement in {"entry parameter", "resource"} else _VALUE_TYPES
        if ir_type not in allowed:
            self.fail("NMSL101", f"unsupported {placement} type")
            return
        self.types.add(_TYPE_NAME[ir_type])

    def scan_expr(self, expr):
        kind = type(expr)
        if kind not in _EXPR_TYPES:
            self.fail("NMSL102", "unsupported expression node")
            return
        self.note_type(expr.type, "expression", expr.id)
        if kind is M.AtomicAdd:
            self.fail("NMSL102", "atomic expressions are unsupported", expr.id)
        elif kind is M.Unary:
            self.operators.add(expr.operator)
        elif kind is M.Binary:
            self.operators.add(expr.operator)
            left, right = expr.left.type, expr.right.type
            if (expr.operator not in {"<<", ">>"} and left in {M.I32, M.U32} and
                    right in {M.I32, M.U32} and left != right):
                self.fail("NMSL104", "mixed signedness is unsupported", expr.id)
            elif expr.operator in {"/", "%"} and left in {M.I32, M.U32}:
                self.fail("NMSL104", "integer division and remainder are unsupported", expr.id)
            elif expr.operator in {"<<", ">>"}:
                if not _valid_shift_count(expr.right):
                    self.fail("NMSL104", "shift count must be a constant in [0,31]", expr.id)
        elif kind is M.Cast:
            self.operators.add("cast")
            if expr.type not in {M.I32, M.U32, M.F32} or expr.value.type not in {M.I32, M.U32, M.F32}:
                self.fail("NMSL104", "unsupported cast domain", expr.id)
            elif expr.value.type is M.F32 and expr.type in {M.I32, M.U32} and not _valid_float_integer_cast_domain(expr):
                self.fail("NMSL104", "float-to-integer cast requires canonical in-range clamp domain", expr.id)
        elif kind is M.Construct:
            self.operators.add("construct")
        elif kind is M.Intrinsic:
            self.operators.add(expr.name)
            if expr.name not in _INTRINSICS:
                self.fail("NMSL104", "unsupported intrinsic", expr.id)
        elif kind is M.Swizzle:
            self.operators.add("swizzle")
        elif kind is M.Load:
            self.operators.add("load")
        elif kind is M.Call:
            self.operators.add("call")
        for child in _children(expr):
            self.scan_expr(child)

    def scan_body(self, body, *, helper, in_parallel=False):
        for op in body:
            kind = type(op)
            if kind not in _OP_TYPES:
                self.fail("NMSL102", "unsupported operation node")
                continue
            if kind in {M.LegacyFold, M.ReduceRegion, M.ScanRegion, M.CompactRegion}:
                self.fail("NMSL102", "fold and region operations are unsupported", op.id)
            elif kind is M.Return:
                self.operators.add("return")
                if not helper:
                    self.fail("NMSL102", "entry Return is unsupported", op.id)
            elif kind is M.ParallelFor:
                self.operators.add("parallel_for")
                if helper:
                    self.fail("NMSL107", "helper ParallelFor is unsupported", op.id)
                elif in_parallel:
                    self.fail("NMSL105", "nested ParallelFor is unsupported", op.id)
            elif kind is M.SerialFor:
                self.operators.add("serial_for")
                self.note_type(op.index.type, "local", op.id)
                if op.count.type is not M.I32:
                    self.fail("NMSL104", "SerialFor count must be i32 for frozen increasing i32 indices", op.id)
            elif kind is M.Let:
                self.operators.add("let")
                self.note_type(op.symbol.type, "local", op.id)
            elif kind is M.SetLocal:
                self.operators.add("set_local" if op.operator is None else op.operator)
                if op.operator in {"/=", "%="} and op.value.type in {M.I32, M.U32}:
                    self.fail("NMSL104", "integer compound division and remainder are unsupported", op.id)
                if op.operator in {"<<=", ">>="} and not _valid_shift_count(op.value):
                    self.fail("NMSL104", "compound shift count must be a constant in [0,31]", op.id)
            elif kind is M.Store:
                self.operators.add("store" if op.operator is None else op.operator)
                if op.operator in {"/=", "%="} and op.value.type in {M.I32, M.U32}:
                    self.fail("NMSL104", "integer compound division and remainder are unsupported", op.id)
                if op.operator in {"<<=", ">>="} and not _valid_shift_count(op.value):
                    self.fail("NMSL104", "compound shift count must be a constant in [0,31]", op.id)
            elif kind is M.Evaluate:
                self.operators.add("evaluate")
            elif kind is M.If:
                self.operators.add("if")
            for expr in _op_exprs(op):
                self.scan_expr(expr)
            for nested in _nested_bodies(op):
                self.scan_body(nested, helper=helper, in_parallel=in_parallel or kind is M.ParallelFor)

    @staticmethod
    def all_paths_return(body):
        for op in body:
            if type(op) is M.Return:
                return True
            if type(op) is M.If and _Checker.all_paths_return(op.then_body) and _Checker.all_paths_return(op.else_body):
                return True
        return False

    def run(self):
        closure = self.closure()
        protocol = self.entry.protocol
        if (self.entry.stage is not M.Stage.COMPUTE or type(protocol) is not M.ComputeProtocol or
                type(protocol.local_size) is not tuple or protocol.local_size != (64, 1, 1) or
                len(self.entry.body) != 1 or type(self.entry.body[0]) is not M.ParallelFor):
            self.fail("NMSL105", "selected entry requires exact compute protocol and sole top-level ParallelFor")
        else:
            loop = self.entry.body[0]
            parameters = {parameter.id: parameter for parameter in self.entry.parameters}
            count_parameter = parameters.get(loop.count.symbol) if type(loop.count) is M.ValueRef else None
            if (count_parameter is None or count_parameter.type is not M.I32 or
                    protocol.dispatch_symbol != count_parameter.id):
                self.fail("NMSL105", "dispatch count must directly reference an i32 entry parameter", loop.id)

        for parameter in self.entry.parameters:
            self.note_type(parameter.type, "entry parameter")
        for function in closure:
            self.note_type(function.return_type, "helper return")
            for parameter in function.parameters:
                self.note_type(parameter.type, "helper parameter")
            if function.return_type is M.VOID or not self.all_paths_return(function.body):
                self.fail("NMSL107", "reachable helper must be non-void and return on all paths")

        entry_effects = self.check_stored_facts(self.entry)
        for function in closure:
            self.check_stored_facts(function)

        for effect in entry_effects:
            resource = self.resources.get(effect.resource)
            if (resource is None or resource.kind is not M.ResourceKind.FIELD or
                    resource.type.kind is not M.TypeKind.BUFFER or resource.type.rank != 1 or
                    resource.type.element is None):
                self.fail("NMSL103", "selected closure requires rank-1 field resources")
            else:
                self.note_type(resource.type.element, "resource")

        self.scan_body(self.entry.body, helper=False)
        for function in closure:
            self.scan_body(function.body, helper=True)

        if self.problem is not None:
            return _empty("INVALID", self.problem)

        facts = []
        for index, effect in enumerate(entry_effects):
            resource = self.resources[effect.resource]
            facts.append(NativeMSLResourceFactV1(
                resource.id.value, resource.display_name, effect.mode.value,
                _TYPE_NAME[resource.type.element], index,
            ))
        return NativeMSLEligibilityV1(
            "ELIGIBLE", self.entry.id.value, self.entry.display_name,
            tuple(function.id.value for function in closure),
            tuple(function.display_name for function in closure),
            tuple(facts), tuple(effect.resource.value for effect in entry_effects),
            tuple(sorted(self.types)), tuple(sorted(self.operators)), (),
        )


def check_native_msl_eligibility_v1(module, entry_selector) -> NativeMSLEligibilityV1:
    """Fail closed while checking only a validated selected entry and helper closure."""
    try:
        if type(module) is not M.IRModule:
            return _invalid("NMSL001", "root must be an exact IRModule")

        validation = validate_module(module)
        if validation:
            stale = any(item.code in {"IR060", "IR061", "IR062"} for item in validation)
            code = "NMSL106" if stale else "NMSL001"
            message = "stale TypedIR effects or resource order" if stale else "whole-module TypedIR validation failed"
            return _invalid(code, message, validation[0].node)

        if module.capabilities != _CAPABILITIES:
            return _empty("UNSUPPORTED_PROFILE", NativeMSLDiagnosticV1(
                "NMSL100", "unsupported NativeMSL-v1 capability profile", None
            ))

        selected = None
        if type(entry_selector) is M.Entry:
            selected = next((entry for entry in module.entries if entry is entry_selector), None)
        elif type(entry_selector) is M.EntryId:
            selected = next((entry for entry in module.entries if entry.id == entry_selector), None)
        elif type(entry_selector) is str:
            matches = tuple(entry for entry in module.entries if entry.display_name == entry_selector)
            selected = matches[0] if len(matches) == 1 else None
        if selected is None:
            return _invalid("NMSL002", "unknown, ambiguous, or stale selected entry")

        return _Checker(module, selected).run()
    except Exception:
        # Exact root validation normally prevents hostile callbacks.  This final
        # boundary deliberately omits exception text so diagnostics remain stable.
        return _invalid("NMSL001", "NativeMSL-v1 eligibility failed closed")


@dataclass(frozen=True, slots=True)
class NativeMSLUniformMemberV1:
    parameter_id: str
    type: str
    offset: int
    size: int
    alignment: int
    msl_type: str = ""

    def __post_init__(self) -> None:
        shapes = {
            "i32": (4, 4, "int"), "u32": (4, 4, "uint"),
            "f32": (4, 4, "float"), "vec2": (8, 8, "float2"),
            "vec3": (12, 16, "packed_float3"), "vec4": (16, 16, "float4"),
        }
        if self.msl_type == "" and self.type in shapes:
            object.__setattr__(self, "msl_type", shapes[self.type][2])
        if (type(self.parameter_id) is not str or not self.parameter_id or
                type(self.type) is not str or self.type not in shapes or
                any(type(value) is not int for value in (self.offset, self.size, self.alignment)) or
                self.offset < 0 or self.offset % self.alignment != 0 or
                (self.size, self.alignment, self.msl_type) != shapes[self.type]):
            raise ValueError("invalid NativeMSL-v1 uniform member")


@dataclass(frozen=True, slots=True)
class NativeMSLUniformPaddingV1:
    name: str
    offset: int
    size: int
    alignment: int = 1
    msl_type: str = "uchar"

    def __post_init__(self) -> None:
        if (type(self.name) is not str or not self.name.startswith("_pad") or
                type(self.offset) is not int or self.offset < 0 or
                type(self.size) is not int or self.size <= 0 or
                type(self.alignment) is not int or self.alignment != 1 or
                type(self.msl_type) is not str or self.msl_type != "uchar"):
            raise ValueError("invalid NativeMSL-v1 uniform padding")


@dataclass(frozen=True, slots=True)
class NativeMSLResourceBindingV1:
    resource_id: str
    logical_index: int
    semantic_mode: str
    element_type: str
    element_stride: int
    metal_category: str
    metal_index: int
    sdl_category: str
    sdl_slot: int
    msl_element_type: str = ""

    def __post_init__(self) -> None:
        representations = {
            "i32": (4, "int"), "u32": (4, "uint"), "f32": (4, "float"),
            "vec2": (8, "float2"), "vec3": (16, "float3"), "vec4": (16, "float4"),
        }
        if self.msl_element_type == "" and self.element_type in representations:
            object.__setattr__(self, "msl_element_type", representations[self.element_type][1])
        if (type(self.resource_id) is not str or not self.resource_id or
                type(self.logical_index) is not int or self.logical_index < 0 or
                type(self.semantic_mode) is not str or self.semantic_mode not in {"read", "write", "readwrite"} or
                type(self.element_type) is not str or self.element_type not in representations or
                type(self.element_stride) is not int or
                (self.element_stride, self.msl_element_type) != representations[self.element_type] or
                self.metal_category not in {"readonly", "readwrite"} or
                type(self.metal_index) is not int or self.metal_index < 1 or
                self.sdl_category not in {"readonly", "readwrite"} or
                type(self.sdl_slot) is not int or self.sdl_slot < 0):
            raise ValueError("invalid NativeMSL-v1 resource binding")


@dataclass(frozen=True, slots=True)
class NativeMSLDispatchMetadataV1:
    count_parameter_id: str
    local_size: tuple[int, int, int]
    host_plan: str
    zero_count_policy: str
    padded_lane_guard: str

    def __post_init__(self) -> None:
        if (type(self.count_parameter_id) is not str or not self.count_parameter_id or
                not self.count_parameter_id.isascii() or
                type(self.local_size) is not tuple or
                self.local_size != (64, 1, 1) or
                self.host_plan != "plan_native_msl_dispatch_v1" or
                self.zero_count_policy != "no-dispatch" or
                self.padded_lane_guard != "signed-index-before-access"):
            raise ValueError("invalid NativeMSL-v1 dispatch metadata")


@dataclass(frozen=True, slots=True)
class NativeMSLEmittedOperationV1:
    """One independently checkable ANF emission event keyed by TypedIR NodeId."""

    node_id: str
    operation: str
    temporary: str

    def __post_init__(self) -> None:
        if (type(self.node_id) is not str or not self.node_id or
                type(self.operation) is not str or not self.operation or
                type(self.temporary) is not str or
                (self.temporary and (not self.temporary.startswith("t_") or
                                     not self.temporary.isascii()))):
            raise ValueError("invalid NativeMSL-v1 emitted operation")


@dataclass(frozen=True, slots=True)
class NativeMSLArtifactV1:
    schema: str
    route: str
    source_id: str
    entry_id: str
    typed_ir_dump: str
    typed_ir_sha256: str
    msl_source: str
    msl_utf8: bytes
    logical_resource_order: tuple[str, ...]
    uniform_members: tuple[NativeMSLUniformMemberV1, ...]
    uniform_total_size: int
    resources: tuple[NativeMSLResourceBindingV1, ...]
    dispatch: NativeMSLDispatchMetadataV1
    uniform_pads: tuple[NativeMSLUniformPaddingV1, ...] = ()
    emitted_operations: tuple[NativeMSLEmittedOperationV1, ...] = ()

    def __post_init__(self) -> None:
        if (self.schema != "relativity.native-msl-source/v1" or
                self.route != "typed-ir-direct-native-msl-v1" or
                type(self.source_id) is not str or not self.source_id or
                type(self.entry_id) is not str or not self.entry_id or
                type(self.typed_ir_dump) is not str or not self.typed_ir_dump or
                type(self.typed_ir_sha256) is not str or
                self.typed_ir_sha256 != hashlib.sha256(self.typed_ir_dump.encode("utf-8")).hexdigest() or
                type(self.msl_source) is not str or type(self.msl_utf8) is not bytes or
                self.msl_utf8 != self.msl_source.encode("utf-8") or "\r" in self.msl_source or
                type(self.logical_resource_order) is not tuple or
                type(self.uniform_members) is not tuple or
                any(type(item) is not NativeMSLUniformMemberV1 for item in self.uniform_members) or
                type(self.uniform_pads) is not tuple or
                any(type(item) is not NativeMSLUniformPaddingV1 for item in self.uniform_pads) or
                type(self.uniform_total_size) is not int or self.uniform_total_size <= 0 or
                self.uniform_total_size % 16 != 0 or
                type(self.resources) is not tuple or
                any(type(item) is not NativeMSLResourceBindingV1 for item in self.resources) or
                type(self.dispatch) is not NativeMSLDispatchMetadataV1 or
                type(self.emitted_operations) is not tuple or
                any(type(item) is not NativeMSLEmittedOperationV1 for item in self.emitted_operations)):
            raise ValueError("invalid immutable NativeMSL-v1 source artifact")


@dataclass(frozen=True, slots=True)
class NativeMSLDispatchPlanV1:
    logical_count: int
    local_size: tuple[int, int, int]
    groups: tuple[int, int, int]
    adapter_call_required: bool
    count_parameter_id: str
    padded_lane_guard: str

    def __post_init__(self) -> None:
        if (type(self.logical_count) is not int or not 0 <= self.logical_count <= 0x7FFFFFFF or
                type(self.local_size) is not tuple or self.local_size != (64, 1, 1) or
                type(self.groups) is not tuple or len(self.groups) != 3 or
                any(type(value) is not int for value in self.groups) or
                self.groups != ((self.logical_count + 63) // 64, 1, 1) or
                type(self.adapter_call_required) is not bool or
                self.adapter_call_required is not (self.logical_count != 0) or
                type(self.count_parameter_id) is not str or not self.count_parameter_id or
                not self.count_parameter_id.isascii() or
                self.padded_lane_guard != "signed-index-before-access"):
            raise ValueError("invalid NativeMSL-v1 dispatch plan")


@dataclass(frozen=True, slots=True)
class NativeMSLABIPlanV1:
    uniform_members: tuple[NativeMSLUniformMemberV1, ...]
    uniform_pads: tuple[NativeMSLUniformPaddingV1, ...]
    uniform_total_size: int
    resources: tuple[NativeMSLResourceBindingV1, ...]
    dispatch: NativeMSLDispatchMetadataV1
    byte_order: str = "<"


# Retain the Slice-2 private identity used by focused fault-injection tests.
_NativeMSLABIPlanV1 = NativeMSLABIPlanV1


class NativeMSLCompileErrorV1(ValueError):
    """Closed failure result: compilation errors deliberately carry no artifact."""

    def __init__(self, diagnostics: tuple[NativeMSLDiagnosticV1, ...]):
        if (type(diagnostics) is not tuple or not diagnostics or
                any(type(item) is not NativeMSLDiagnosticV1 for item in diagnostics)):
            raise TypeError("diagnostics must be a nonempty exact diagnostic tuple")
        self.diagnostics = diagnostics
        super().__init__(f"{diagnostics[0].code}: {diagnostics[0].message}")


def _compile_error(code: str, message: str, node_id: str | None = None):
    raise NativeMSLCompileErrorV1((NativeMSLDiagnosticV1(code, message, node_id),))


def plan_native_msl_dispatch_v1(
        n: int, dispatch: NativeMSLDispatchMetadataV1) -> NativeMSLDispatchPlanV1:
    """Plan a dispatch from the exact validated metadata of one artifact."""
    if type(dispatch) is not NativeMSLDispatchMetadataV1:
        raise TypeError("dispatch must be exact NativeMSLDispatchMetadataV1")
    if type(n) is not int:
        raise TypeError("n must be an exact int")
    if n < 0 or n > 0x7FFFFFFF:
        raise ValueError("n must be in the nonnegative i32 range")
    groups_x = (n + 63) // 64
    if groups_x > 0xFFFFFFFF:  # Kept explicit at the backend-limit seam.
        raise ValueError("dispatch group count exceeds u32")
    return NativeMSLDispatchPlanV1(
        n, dispatch.local_size, (groups_x, 1, 1), n != 0,
        dispatch.count_parameter_id, dispatch.padded_lane_guard,
    )


def _scalar_copy_shape_v1(module: M.IRModule, entry: M.Entry):
    if (entry.id.value != "e0" or len(entry.parameters) != 1 or
            entry.parameters[0].id.value != "s0" or entry.parameters[0].type is not M.I32 or
            len(entry.body) != 1 or type(entry.body[0]) is not M.ParallelFor or
            entry.body[0].index.id.value != "s1" or len(entry.body[0].body) != 1 or
            len(module.functions) != 0 or len(module.resources) != 2):
        return None
    loop = entry.body[0]
    op = loop.body[0]
    if (type(op) is not M.Store or op.operator is not None or
            type(op.index) is not M.ValueRef or op.index.symbol != loop.index.id or
            type(op.value) is not M.Load or type(op.value.index) is not M.ValueRef or
            op.value.index.symbol != loop.index.id or op.value.type is not M.F32):
        return None
    resources = {item.id: item for item in module.resources}
    source = resources.get(op.value.resource)
    destination = resources.get(op.resource)
    if (source is None or destination is None or source is destination or
            source.type != M.buffer_type(M.F32) or destination.type != M.buffer_type(M.F32)):
        return None
    facts = {item.resource_id: item for item in check_native_msl_eligibility_v1(module, entry).resources}
    if (set(facts) != {source.id.value, destination.id.value} or
            facts[source.id.value].access != "read" or
            facts[destination.id.value].access != "write"):
        return None
    return loop, op


def _uniform_store_shape_v1(module: M.IRModule, entry: M.Entry):
    if (len(module.functions) != 0 or len(entry.body) != 1 or
            type(entry.body[0]) is not M.ParallelFor or not entry.body[0].body):
        return None
    loop = entry.body[0]
    parameters = {item.id: item for item in entry.parameters}
    resources = {item.id: item for item in module.resources}
    seen_resources = set()
    for op in loop.body:
        if (type(op) is not M.Store or op.operator is not None or
                type(op.index) is not M.ValueRef or op.index.symbol != loop.index.id or
                type(op.value) is not M.ValueRef or op.value.symbol not in parameters or
                op.resource not in resources or op.resource in seen_resources or
                resources[op.resource].type != M.buffer_type(parameters[op.value.symbol].type)):
            return None
        seen_resources.add(op.resource)
    if seen_resources != set(resources):
        return None
    return loop, loop.body


def _render_uniform_store_msl_v1(plan: _NativeMSLABIPlanV1, loop: M.ParallelFor, stores: tuple[M.Store, ...]) -> str:
    layout = sorted((*plan.uniform_members, *plan.uniform_pads), key=lambda item: item.offset)
    ubo_lines = []
    for item in layout:
        if type(item) is NativeMSLUniformMemberV1:
            ubo_lines.append(f"    {item.msl_type} p_{item.parameter_id};")
        else:
            ubo_lines.append(f"    uchar {item.name}[{item.size}];")
    structs = "".join(
        f"struct B_{item.resource_id} {{\n    {item.msl_element_type} data[1];\n}};\n\n"
        for item in sorted(plan.resources, key=lambda value: value.resource_id)
    )
    arguments = ", ".join(
        (("const device " if item.semantic_mode == "read" else "device ") +
         f"B_{item.resource_id}& buf_{item.resource_id} [[buffer({item.metal_index})]]")
        for item in sorted(plan.resources, key=lambda value: value.metal_index)
    )
    by_resource = {item.resource_id: item for item in plan.resources}
    by_parameter = {item.parameter_id: item for item in plan.uniform_members}
    store_lines = []
    for op in stores:
        resource = by_resource[op.resource.value]
        member = by_parameter[op.value.symbol.value]
        value = f"ubo.p_{member.parameter_id}"
        if member.type == "vec3":
            value = f"float3({value})"
        store_lines.append(f"    buf_{resource.resource_id}.data[i_{loop.index.id.value}] = {value};")
    return (
        "#include <metal_stdlib>\nusing namespace metal;\n\nstruct UBO {\n" +
        "\n".join(ubo_lines) + "\n};\n\n" + structs +
        f"kernel void main0(constant UBO& ubo [[buffer(0)]], {arguments}, uint3 gid [[thread_position_in_grid]]) {{\n" +
        f"    int i_{loop.index.id.value} = int(gid.x);\n" +
        f"    if (i_{loop.index.id.value} < 0 || i_{loop.index.id.value} >= ubo.p_{plan.dispatch.count_parameter_id}) {{\n" +
        "        return;\n    }\n" + "\n".join(store_lines) + "\n}\n"
    )


def _plan_layout_v1(entry: M.Entry) -> tuple[tuple[NativeMSLUniformMemberV1, ...], tuple[NativeMSLUniformPaddingV1, ...], int]:
    shapes = {
        M.I32: ("i32", 4, 4), M.U32: ("u32", 4, 4), M.F32: ("f32", 4, 4),
        M.VEC2: ("vec2", 8, 8), M.VEC3: ("vec3", 12, 16), M.VEC4: ("vec4", 16, 16),
    }
    members = []
    pads = []
    cursor = 0
    for parameter in entry.parameters:
        type_name, size, alignment = shapes[parameter.type]
        offset = ((cursor + alignment - 1) // alignment) * alignment
        if offset != cursor:
            pads.append(NativeMSLUniformPaddingV1(f"_pad{len(pads)}", cursor, offset - cursor))
        members.append(NativeMSLUniformMemberV1(parameter.id.value, type_name, offset, size, alignment))
        cursor = offset + size
    total = ((cursor + 15) // 16) * 16
    if total != cursor:
        pads.append(NativeMSLUniformPaddingV1(f"_pad{len(pads)}", cursor, total - cursor))
    return tuple(members), tuple(pads), total


def _plan_scalar_copy_abi_v1(
        eligibility: NativeMSLEligibilityV1, entry: M.Entry | None = None) -> _NativeMSLABIPlanV1:
    logical = {item.resource_id: item for item in eligibility.resources}
    readonly_ids = tuple(rid for rid in eligibility.logical_resource_order if logical[rid].access == "read")
    readwrite_ids = tuple(rid for rid in eligibility.logical_resource_order if logical[rid].access != "read")
    metal_indices = {
        rid: 1 + index for index, rid in enumerate((*readonly_ids, *readwrite_ids))
    }
    readonly_slots = {rid: index for index, rid in enumerate(readonly_ids)}
    readwrite_slots = {rid: index for index, rid in enumerate(readwrite_ids)}
    strides = {"i32": 4, "u32": 4, "f32": 4, "vec2": 8, "vec3": 16, "vec4": 16}
    bindings = tuple(
        NativeMSLResourceBindingV1(
            item.resource_id, item.logical_index, item.access, item.element_type, strides[item.element_type],
            "readonly" if item.access == "read" else "readwrite",
            metal_indices[item.resource_id],
            "readonly" if item.access == "read" else "readwrite",
            (readonly_slots if item.access == "read" else readwrite_slots)[item.resource_id],
        )
        for item in eligibility.resources
    )
    if entry is None:
        members = (NativeMSLUniformMemberV1("s0", "i32", 0, 4, 4),)
        pads = (NativeMSLUniformPaddingV1("_pad0", 4, 12),)
        total = 16
    else:
        members, pads, total = _plan_layout_v1(entry)
    return _NativeMSLABIPlanV1(
        members, pads, total, bindings,
        NativeMSLDispatchMetadataV1(
            entry.protocol.dispatch_symbol.value if entry is not None else "s0",
            (64, 1, 1), "plan_native_msl_dispatch_v1", "no-dispatch",
            "signed-index-before-access",
        ),
    )


def plan_native_msl_abi_v1(module, entry_selector) -> _NativeMSLABIPlanV1:
    """Plan the exact Slice-3 uniform and rank-1 resource ABI without emitting source."""
    eligibility = check_native_msl_eligibility_v1(module, entry_selector)
    if eligibility.status != "ELIGIBLE":
        raise NativeMSLCompileErrorV1(eligibility.diagnostics)
    entry = next(item for item in module.entries if item.id.value == eligibility.selected_entry_id)
    try:
        plan = _plan_scalar_copy_abi_v1(eligibility, entry)
        return validate_native_msl_abi_v1(plan)
    except NativeMSLCompileErrorV1:
        raise
    except Exception:
        _compile_error("NMSL109", "NativeMSL-v1 ABI planning failed closed", entry.id.value)


def validate_native_msl_abi_v1(plan: _NativeMSLABIPlanV1) -> _NativeMSLABIPlanV1:
    """Independently reconstruct and validate every ABI offset, gap, stride and slot."""
    if type(plan) is not _NativeMSLABIPlanV1:
        raise TypeError("plan must be an exact NativeMSL ABI plan")
    if (type(plan.uniform_members) is not tuple or type(plan.uniform_pads) is not tuple or
            type(plan.resources) is not tuple or type(plan.uniform_total_size) is not int or
            type(plan.dispatch) is not NativeMSLDispatchMetadataV1 or plan.byte_order != "<"):
        raise TypeError("ABI plan fields must have exact immutable types and little endian order")
    if (not plan.uniform_members or any(type(x) is not NativeMSLUniformMemberV1 for x in plan.uniform_members) or
            any(type(x) is not NativeMSLUniformPaddingV1 for x in plan.uniform_pads) or
            any(type(x) is not NativeMSLResourceBindingV1 for x in plan.resources)):
        raise TypeError("ABI plan records must be exact")
    shapes = {
        "i32": (4, 4, "int"), "u32": (4, 4, "uint"), "f32": (4, 4, "float"),
        "vec2": (8, 8, "float2"), "vec3": (12, 16, "packed_float3"),
        "vec4": (16, 16, "float4"),
    }
    expected_members = []
    expected_pads = []
    cursor = 0
    for member in plan.uniform_members:
        size, alignment, physical = shapes[member.type]
        offset = ((cursor + alignment - 1) // alignment) * alignment
        if offset != cursor:
            expected_pads.append((f"_pad{len(expected_pads)}", cursor, offset - cursor, 1, "uchar"))
        expected_members.append((member.parameter_id, member.type, offset, size, alignment, physical))
        cursor = offset + size
    total = ((cursor + 15) // 16) * 16
    if total != cursor:
        expected_pads.append((f"_pad{len(expected_pads)}", cursor, total - cursor, 1, "uchar"))
    actual_members = tuple((x.parameter_id, x.type, x.offset, x.size, x.alignment, x.msl_type) for x in plan.uniform_members)
    actual_pads = tuple((x.name, x.offset, x.size, x.alignment, x.msl_type) for x in plan.uniform_pads)
    if actual_members != tuple(expected_members) or actual_pads != tuple(expected_pads) or plan.uniform_total_size != total:
        raise ValueError("uniform layout does not match the independently reconstructed ABI")
    if total <= 0 or total > 0xFFFFFFFF or total % 16:
        raise ValueError("uniform total size is outside the checked ABI range")
    if tuple(x.logical_index for x in plan.resources) != tuple(range(len(plan.resources))):
        raise ValueError("resource logical indices are not contiguous")
    reads = tuple(x for x in plan.resources if x.semantic_mode == "read")
    writes = tuple(x for x in plan.resources if x.semantic_mode != "read")
    ordered = reads + writes
    if tuple(x.metal_index for x in ordered) != tuple(range(1, len(ordered) + 1)):
        raise ValueError("resource Metal indices do not follow category order")
    if tuple(x.sdl_slot for x in reads) != tuple(range(len(reads))) or tuple(x.sdl_slot for x in writes) != tuple(range(len(writes))):
        raise ValueError("resource SDL slots do not follow category order")
    for item in plan.resources:
        representations = {
            "i32": (4, "int"), "u32": (4, "uint"), "f32": (4, "float"),
            "vec2": (8, "float2"), "vec3": (16, "float3"), "vec4": (16, "float4"),
        }
        if item.element_type not in representations or (item.element_stride, item.msl_element_type) != representations[item.element_type]:
            raise ValueError("resource representation or host stride is inconsistent")
    for item in reads:
        if (item.metal_category, item.sdl_category) != ("readonly", "readonly"):
            raise ValueError("read resource has a mutable category")
    for item in writes:
        if (item.metal_category, item.sdl_category) != ("readwrite", "readwrite"):
            raise ValueError("write resource has a readonly category")
    return plan


def pack_native_msl_uniforms_v1(plan: _NativeMSLABIPlanV1, values: tuple[object, ...]) -> bytes:
    """Pack exact host values as checked little-endian ABI bytes with zero gaps."""
    validate_native_msl_abi_v1(plan)
    if type(values) is not tuple or len(values) != len(plan.uniform_members):
        raise TypeError("values must be an exact tuple matching uniform declaration order")
    payload = bytearray(plan.uniform_total_size)
    formats = {"i32": "i", "u32": "I", "f32": "f", "vec2": "2f", "vec3": "3f", "vec4": "4f"}
    lanes = {"vec2": 2, "vec3": 3, "vec4": 4}
    for member, value in zip(plan.uniform_members, values):
        if member.type == "i32":
            if type(value) is not int:
                raise TypeError("i32 uniform must be an exact int")
            if not -(1 << 31) <= value < (1 << 31):
                raise ValueError("i32 uniform is out of range")
            items = (value,)
        elif member.type == "u32":
            if type(value) is not int:
                raise TypeError("u32 uniform must be an exact int")
            if not 0 <= value <= 0xFFFFFFFF:
                raise ValueError("u32 uniform is out of range")
            items = (value,)
        elif member.type == "f32":
            if type(value) is not float or not math.isfinite(value):
                raise TypeError("f32 uniform must be an exact finite float")
            items = (value,)
        else:
            count = lanes[member.type]
            if type(value) is not tuple or len(value) != count:
                raise TypeError(f"{member.type} uniform must be an exact {count}-tuple")
            if any(type(x) is not float or not math.isfinite(x) for x in value):
                raise TypeError(f"{member.type} lanes must be exact finite floats")
            items = value
        try:
            struct.pack_into("<" + formats[member.type], payload, member.offset, *items)
        except (OverflowError, struct.error) as error:
            raise ValueError("uniform value is not representable in its exact ABI type") from error
    return bytes(payload)


def dump_native_msl_abi_v1(plan: _NativeMSLABIPlanV1) -> str:
    """Return deterministic canonical JSON for the validated ABI plan."""
    validate_native_msl_abi_v1(plan)
    payload = {
        "byte_order": "little", "schema": "relativity.native-msl-abi/v1",
        "uniform_total_size": plan.uniform_total_size,
        "uniform_members": [
            {"alignment": x.alignment, "msl_type": x.msl_type, "offset": x.offset,
             "parameter_id": x.parameter_id, "size": x.size, "type": x.type}
            for x in plan.uniform_members
        ],
        "uniform_pads": [
            {"alignment": x.alignment, "msl_type": x.msl_type, "name": x.name,
             "offset": x.offset, "size": x.size} for x in plan.uniform_pads
        ],
        "resources": [
            {name: getattr(x, name) for name in (
                "resource_id", "logical_index", "semantic_mode", "element_type",
                "element_stride", "msl_element_type", "metal_category", "metal_index",
                "sdl_category", "sdl_slot")}
            for x in plan.resources
        ],
    }
    return json.dumps(payload, allow_nan=False, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n"


def _valid_scalar_copy_abi_v1(plan: _NativeMSLABIPlanV1) -> bool:
    if type(plan) is not _NativeMSLABIPlanV1:
        return False
    expected_uniform = (NativeMSLUniformMemberV1("s0", "i32", 0, 4, 4),)
    expected_dispatch = NativeMSLDispatchMetadataV1(
        "s0", (64, 1, 1), "plan_native_msl_dispatch_v1", "no-dispatch",
        "signed-index-before-access",
    )
    if (plan.uniform_members != expected_uniform or plan.uniform_total_size != 16 or
            plan.dispatch != expected_dispatch or len(plan.resources) != 2):
        return False
    if (len({item.resource_id for item in plan.resources}) != 2 or
            {item.logical_index for item in plan.resources} != {0, 1} or
            len({0, *(item.metal_index for item in plan.resources)}) != 3):
        return False
    reads = tuple(item for item in plan.resources if item.semantic_mode == "read")
    writes = tuple(item for item in plan.resources if item.semantic_mode == "write")
    return (
        len(reads) == len(writes) == 1 and
        (reads[0].element_type, reads[0].element_stride, reads[0].metal_category,
         reads[0].metal_index, reads[0].sdl_category, reads[0].sdl_slot) ==
        ("f32", 4, "readonly", 1, "readonly", 0) and
        (writes[0].element_type, writes[0].element_stride, writes[0].metal_category,
         writes[0].metal_index, writes[0].sdl_category, writes[0].sdl_slot) ==
        ("f32", 4, "readwrite", 2, "readwrite", 0)
    )


def _render_scalar_copy_msl_v1(
        plan: _NativeMSLABIPlanV1, loop: M.ParallelFor, op: M.Store) -> str:
    count_id = plan.uniform_members[0].parameter_id
    index_id = loop.index.id.value
    load = op.value
    read = next(item for item in plan.resources if item.semantic_mode == "read")
    write = next(item for item in plan.resources if item.semantic_mode == "write")
    structs = "".join(
        f"struct B_{item.resource_id} {{\n    float data[1];\n}};\n\n"
        for item in sorted(plan.resources, key=lambda value: value.resource_id)
    )
    arguments = ", ".join(
        (("const device " if item.semantic_mode == "read" else "device ") +
         f"B_{item.resource_id}& buf_{item.resource_id} [[buffer({item.metal_index})]]")
        for item in sorted(plan.resources, key=lambda value: value.metal_index)
    )
    return (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n\n"
        "struct UBO {\n"
        f"    int p_{count_id};\n"
        "    uchar _pad0[12];\n"
        "};\n\n"
        f"{structs}"
        f"kernel void main0(constant UBO& ubo [[buffer(0)]], {arguments}, uint3 gid [[thread_position_in_grid]]) {{\n"
        f"    int i_{index_id} = int(gid.x);\n"
        f"    if (i_{index_id} < 0 || i_{index_id} >= ubo.p_{count_id}) {{\n"
        "        return;\n"
        "    }\n"
        f"    float v_{load.id.value} = buf_{read.resource_id}.data[i_{index_id}];\n"
        f"    buf_{write.resource_id}.data[i_{index_id}] = v_{load.id.value};\n"
        "}\n"
    )


def _emit_scalar_copy_msl_v1(
        plan: _NativeMSLABIPlanV1, loop: M.ParallelFor, op: M.Store) -> str:
    return _render_scalar_copy_msl_v1(plan, loop, op)


def _valid_scalar_copy_source_v1(
        source: str, plan: _NativeMSLABIPlanV1, loop: M.ParallelFor, op: M.Store) -> bool:
    if (type(source) is not str or not source.endswith("\n") or "\r" in source or
            source != _render_scalar_copy_msl_v1(plan, loop, op)):
        return False
    read = next(item for item in plan.resources if item.semantic_mode == "read")
    write = next(item for item in plan.resources if item.semantic_mode == "write")
    return (source.count(f"buf_{read.resource_id}.data[") == 1 and
            source.count(f"buf_{write.resource_id}.data[") == 1)


_MSL_VALUE_TYPE = {
    M.BOOL: "bool", M.I32: "int", M.U32: "uint", M.F32: "float",
    M.VEC2: "float2", M.VEC3: "float3", M.VEC4: "float4",
}


def _id_token(value: str) -> str:
    return value.encode("utf-8").hex()


def _temp(node_id: M.NodeId) -> str:
    return "t_" + _id_token(node_id.value)


def _symbol(symbol_id: M.SymbolId) -> str:
    return "s_" + _id_token(symbol_id.value)


def _resource(resource_id: str) -> str:
    if resource_id.isascii() and resource_id.isidentifier():
        return resource_id
    return "r_" + _id_token(resource_id)


def _expr_operation(expr) -> str:
    kind = type(expr)
    if kind is M.Constant:
        return "constant"
    if kind is M.ValueRef:
        return "value_ref"
    if kind is M.Unary:
        return f"unary:{expr.operator}"
    if kind is M.Binary:
        return f"short_circuit:{expr.operator}" if expr.operator in {"and", "or"} else f"binary:{expr.operator}"
    if kind is M.Cast:
        return f"cast:{_TYPE_NAME[expr.value.type]}->{_TYPE_NAME[expr.type]}"
    if kind is M.Construct:
        return "construct"
    if kind is M.Intrinsic:
        return f"intrinsic:{expr.name}"
    if kind is M.Swizzle:
        return f"swizzle:{expr.components}"
    if kind is M.Load:
        return "load"
    if kind is M.Call:
        return "call"
    raise ValueError("expression is outside NativeMSL-v1 Slice 6")


def _literal_msl(expr: M.Constant) -> str:
    if expr.type is M.U32:
        return expr.literal + "u"
    if expr.type is M.F32:
        return expr.literal if any(mark in expr.literal for mark in (".", "e", "E")) else expr.literal + ".0"
    return expr.literal


def _general_entry_shape_v1(module: M.IRModule, entry: M.Entry) -> M.ParallelFor | None:
    if len(entry.body) != 1 or type(entry.body[0]) is not M.ParallelFor:
        return None
    allowed_exprs = (M.Constant, M.ValueRef, M.Unary, M.Binary, M.Cast,
                     M.Construct, M.Intrinsic, M.Swizzle, M.Load, M.Call)
    allowed_ops = (M.Let, M.SetLocal, M.Store, M.Evaluate, M.If, M.SerialFor)

    def expression_ok(expr) -> bool:
        return type(expr) in allowed_exprs and all(expression_ok(child) for child in _children(expr))

    def body_ok(body) -> bool:
        return all(type(op) in allowed_ops and
                   all(expression_ok(expr) for expr in _op_exprs(op)) and
                   all(body_ok(nested) for nested in _nested_bodies(op))
                   for op in body)

    loop = entry.body[0]
    return loop if body_ok(loop.body) else None


def _reachable_helpers_v1(module: M.IRModule, entry: M.Entry) -> tuple[M.Function, ...]:
    """Independently order the selected helper closure callee-first."""
    functions = {function.id: function for function in module.functions}
    reachable: set[M.FunctionId] = set()
    pending = list(_calls_in_body(entry.body))
    while pending:
        fid = pending.pop(0)
        if fid not in functions:
            raise ValueError("unknown reachable helper")
        if fid not in reachable:
            reachable.add(fid)
            pending.extend(_calls_in_body(functions[fid].body))
    emitted: set[M.FunctionId] = set()
    result: list[M.Function] = []
    candidates = tuple(function for function in module.functions if function.id in reachable)
    while len(result) != len(candidates):
        ready = next((function for function in candidates
                      if function.id not in emitted and
                      set(_calls_in_body(function.body)) <= emitted), None)
        if ready is None:
            raise ValueError("recursive reachable helper closure")
        emitted.add(ready.id)
        result.append(ready)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class _EntryEmissionV1:
    source: str
    emitted_operations: tuple[NativeMSLEmittedOperationV1, ...]


class _ANFEmitterV1:
    def __init__(self, module: M.IRModule, entry: M.Entry, plan: _NativeMSLABIPlanV1,
                 callable_=None):
        self.module = module
        self.entry = entry
        self.plan = plan
        self.callable = entry if callable_ is None else callable_
        self.helper = type(self.callable) is M.Function
        self.lines: list[str] = []
        self.events: list[NativeMSLEmittedOperationV1] = []
        self.parameters = {item.id: item for item in self.callable.parameters}
        # Helper parameters are mutable TypedIR symbols (canonical expand_bits
        # repeatedly SetLocals its argument).  Bind their declaration names in
        # the same symbol table used by SetLocal instead of falling through to
        # an undeclared administrative `s_*` identifier.
        self.locals: dict[M.SymbolId, M.IRType] = {
            item.id: item.type for item in self.callable.parameters
        } if self.helper else {}
        self.local_names: dict[M.SymbolId, str] = {
            item.id: f"v_{item.id.value}" for item in self.callable.parameters
        } if self.helper else {}
        self.resources = {item.id: item for item in module.resources}
        self.bindings = {item.resource_id: item for item in plan.resources}
        self.functions = {item.id: item for item in module.functions}

    def event(self, node_id: M.NodeId, operation: str, temporary: str = "") -> None:
        self.events.append(NativeMSLEmittedOperationV1(node_id.value, operation, temporary))

    @staticmethod
    def _integer_binary_value(ir_type: M.IRType, operator: str, left: str, right: str,
                              shift_count: M.Constant | None = None) -> str | None:
        if ir_type is M.I32 and operator in {"+", "-", "*"}:
            return f"as_type<int>(as_type<uint>({left}) {operator} as_type<uint>({right}))"
        if ir_type is M.I32 and operator == "<<":
            return f"as_type<int>(as_type<uint>({left}) << {right})"
        if ir_type is M.I32 and operator == ">>":
            count = int(shift_count.literal, 10) if shift_count is not None else -1
            if count == 0:
                return left
            return (f"as_type<int>((as_type<uint>({left}) >> {right}) | "
                    f"(((as_type<uint>({left}) & 0x80000000u) != 0u) ? "
                    f"(0xffffffffu << (32u - {right})) : 0u))")
        return None

    def expr(self, expr, indent: str) -> str:
        kind = type(expr)
        name = _temp(expr.id)
        msl_type = _MSL_VALUE_TYPE[expr.type]
        operation = _expr_operation(expr)
        if kind is M.Constant:
            self.lines.append(f"{indent}{msl_type} {name} = {_literal_msl(expr)};")
        elif kind is M.ValueRef:
            if self.helper and expr.symbol in self.parameters:
                value = f"v_{expr.symbol.value}"
            elif expr.symbol in self.parameters:
                member = next(item for item in self.plan.uniform_members if item.parameter_id == expr.symbol.value)
                value = f"ubo.p_{_id_token(expr.symbol.value)}"
                if member.type == "vec3":
                    value = f"float3({value})"
            else:
                value = self.local_names.get(expr.symbol, _symbol(expr.symbol))
            self.lines.append(f"{indent}{msl_type} {name} = {value};")
        elif kind is M.Unary:
            operand = self.expr(expr.operand, indent)
            if expr.operator == "not":
                value = f"!{operand}"
            elif expr.operator == "-" and expr.type is M.I32:
                value = f"as_type<int>(uint(0) - as_type<uint>({operand}))"
            else:
                value = f"{expr.operator}{operand}"
            self.lines.append(f"{indent}{msl_type} {name} = {value};")
        elif kind is M.Binary and expr.operator in {"and", "or"}:
            left = self.expr(expr.left, indent)
            self.lines.append(f"{indent}bool {name} = {left};")
            self.event(expr.id, operation, name)
            predicate = name if expr.operator == "and" else f"!{name}"
            self.lines.append(f"{indent}if ({predicate}) {{")
            right = self.expr(expr.right, indent + "    ")
            self.lines.append(f"{indent}    {name} = {right};")
            self.lines.append(f"{indent}}}")
            return name
        elif kind is M.Binary:
            left = self.expr(expr.left, indent)
            right = self.expr(expr.right, indent)
            value = self._integer_binary_value(
                expr.left.type, expr.operator, left, right,
                expr.right if type(expr.right) is M.Constant else None,
            ) or f"{left} {expr.operator} {right}"
            self.lines.append(f"{indent}{msl_type} {name} = {value};")
        elif kind is M.Cast:
            value = self.expr(expr.value, indent)
            if {expr.type, expr.value.type} == {M.I32, M.U32}:
                rendered = f"as_type<{msl_type}>({value})"
            else:
                rendered = f"{msl_type}({value})"
            self.lines.append(f"{indent}{msl_type} {name} = {rendered};")
        elif kind is M.Construct:
            values = tuple(self.expr(value, indent) for value in expr.values)
            self.lines.append(f"{indent}{msl_type} {name} = {msl_type}({', '.join(values)});")
        elif kind is M.Intrinsic:
            arguments = tuple(self.expr(value, indent) for value in expr.arguments)
            if expr.name == "normalize":
                argument = arguments[0]
                self.lines.append(
                    f"{indent}{msl_type} {name} = (length({argument}) == 0.0 ? "
                    f"{msl_type}(0.0) : normalize({argument}));")
            else:
                self.lines.append(f"{indent}{msl_type} {name} = {expr.name}({', '.join(arguments)});")
        elif kind is M.Swizzle:
            base = self.expr(expr.base, indent)
            self.lines.append(f"{indent}{msl_type} {name} = {base}.{expr.components};")
        elif kind is M.Load:
            index = self.expr(expr.index, indent)
            rid = expr.resource.value
            self.lines.append(f"{indent}{msl_type} {name} = buf_{_resource(rid)}.data[{index}];")
        elif kind is M.Call:
            arguments = [self.expr(value, indent) for value in expr.arguments]
            function = self.functions[expr.function]
            arguments.extend(f"buf_{_resource(rid.value)}" for rid in function.resource_order)
            self.lines.append(
                f"{indent}{msl_type} {name} = fn_{function.id.value}({', '.join(arguments)});"
            )
        else:
            raise ValueError("expression is outside NativeMSL-v1 Slice 6")
        self.event(expr.id, operation, name)
        return name

    @staticmethod
    def _compound_value(ir_type: M.IRType, operator: str, left: str, right: str,
                        shift_count: M.Constant | None = None) -> str:
        binary = operator[:-1]
        rendered = _ANFEmitterV1._integer_binary_value(ir_type, binary, left, right, shift_count)
        if rendered is not None:
            return rendered
        return f"{left} {binary} {right}"

    def body(self, body, indent: str) -> None:
        for op in body:
            kind = type(op)
            if kind is M.Let:
                value = self.expr(op.value, indent)
                self.locals[op.symbol.id] = op.symbol.type
                local_name = f"v_{op.id.value}"
                self.local_names[op.symbol.id] = local_name
                self.lines.append(f"{indent}{_MSL_VALUE_TYPE[op.symbol.type]} {local_name} = {value};")
                self.event(op.id, "let")
            elif kind is M.SetLocal:
                value = self.expr(op.value, indent)
                target = self.local_names.get(op.symbol, _symbol(op.symbol))
                if op.operator is None:
                    rendered = value
                else:
                    rendered = self._compound_value(
                        self.locals[op.symbol], op.operator, target, value,
                        op.value if type(op.value) is M.Constant else None,
                    )
                self.lines.append(f"{indent}{target} = {rendered};")
                self.event(op.id, "set_local" if op.operator is None else f"set_local:{op.operator}")
            elif kind is M.Evaluate:
                value = self.expr(op.value, indent)
                self.lines.append(f"{indent}(void){value};")
                self.event(op.id, "evaluate")
            elif kind is M.Store:
                # Frozen TypedIR/legacy semantics: RHS is fully evaluated first.
                value = self.expr(op.value, indent)
                index = self.expr(op.index, indent)
                rid = op.resource.value
                target = f"buf_{_resource(rid)}.data[{index}]"
                if op.operator is None:
                    self.lines.append(f"{indent}{target} = {value};")
                else:
                    target_name = _temp(op.id) + "_target"
                    element_type = self.resources[op.resource].type.element
                    self.lines.append(f"{indent}{_MSL_VALUE_TYPE[element_type]} {target_name} = {target};")
                    self.event(op.id, "store_read", target_name)
                    rendered = self._compound_value(
                        element_type, op.operator, target_name, value,
                        op.value if type(op.value) is M.Constant else None,
                    )
                    self.lines.append(f"{indent}{target} = {rendered};")
                self.event(op.id, "store_write")
            elif kind is M.If:
                condition = self.expr(op.condition, indent)
                self.event(op.id, "if")
                self.lines.append(f"{indent}if ({condition}) {{")
                self.body(op.then_body, indent + "    ")
                if op.else_body:
                    self.lines.append(f"{indent}}} else {{")
                    self.body(op.else_body, indent + "    ")
                self.lines.append(f"{indent}}}")
            elif kind is M.SerialFor:
                count = self.expr(op.count, indent)
                index_name = f"v_{op.index.id.value}"
                self.event(op.id, "serial_for:count")
                self.lines.append(
                    f"{indent}for (int {index_name} = 0; {index_name} < {count}; ++{index_name}) {{"
                )
                self.event(op.id, "serial_for:index")
                self.locals[op.index.id] = M.I32
                self.local_names[op.index.id] = index_name
                self.body(op.body, indent + "    ")
                self.lines.append(f"{indent}}}")
            elif kind is M.Return and self.helper:
                value = self.expr(op.value, indent)
                self.lines.append(f"{indent}return {value};")
                self.event(op.id, "return")
            else:
                raise ValueError("operation is outside NativeMSL-v1 Slice 6")

    def render_helper(self) -> _EntryEmissionV1:
        function = self.callable
        arguments = [
            f"{_MSL_VALUE_TYPE[parameter.type]} v_{parameter.id.value}"
            for parameter in function.parameters
        ]
        effect_modes = {effect.resource: effect.mode for effect in function.effects}
        for rid in function.resource_order:
            qualifier = "const device " if effect_modes[rid] is M.AccessMode.READ else "device "
            token = _resource(rid.value)
            arguments.append(f"{qualifier}B_{token}& buf_{token}")
        self.body(function.body, "    ")
        source = (
            f"{_MSL_VALUE_TYPE[function.return_type]} fn_{function.id.value}({', '.join(arguments)}) {{\n" +
            "\n".join(self.lines) + "\n}\n\n"
        )
        return _EntryEmissionV1(source, tuple(self.events))

    def render(self, loop: M.ParallelFor, helpers: tuple[M.Function, ...] = ()) -> _EntryEmissionV1:
        layout = sorted((*self.plan.uniform_members, *self.plan.uniform_pads), key=lambda item: item.offset)
        ubo_lines = []
        for item in layout:
            if type(item) is NativeMSLUniformMemberV1:
                ubo_lines.append(f"    {item.msl_type} p_{_id_token(item.parameter_id)};")
            else:
                ubo_lines.append(f"    uchar {item.name}[{item.size}];")
        structs = "".join(
            f"struct B_{_resource(item.resource_id)} {{\n    {item.msl_element_type} data[1];\n}};\n\n"
            for item in sorted(self.plan.resources, key=lambda value: value.resource_id)
        )
        kernel_arguments = ["constant UBO& ubo [[buffer(0)]]"]
        kernel_arguments.extend(
            (("const device " if item.semantic_mode == "read" else "device ") +
             f"B_{_resource(item.resource_id)}& buf_{_resource(item.resource_id)} [[buffer({item.metal_index})]]")
            for item in sorted(self.plan.resources, key=lambda value: value.metal_index)
        )
        kernel_arguments.append("uint3 gid [[thread_position_in_grid]]")
        arguments = ", ".join(kernel_arguments)
        index = _symbol(loop.index.id)
        count_member = next(item for item in self.plan.uniform_members
                            if item.parameter_id == self.plan.dispatch.count_parameter_id)
        count = f"ubo.p_{_id_token(count_member.parameter_id)}"
        helper_sources = []
        helper_events = []
        for function in helpers:
            emitted = _ANFEmitterV1(self.module, self.entry, self.plan, function).render_helper()
            helper_sources.append(emitted.source)
            helper_events.extend(emitted.emitted_operations)
        prefix = (
            "#include <metal_stdlib>\nusing namespace metal;\n\nstruct UBO {\n" +
            "\n".join(ubo_lines) + "\n};\n\n" + structs + "".join(helper_sources) +
            f"kernel void main0({arguments}) {{\n" +
            f"    int {index} = int(gid.x);\n" +
            f"    if ({index} < 0 || {index} >= {count}) {{\n        return;\n    }}\n"
        )
        self.locals[loop.index.id] = loop.index.type
        self.body(loop.body, "    ")
        return _EntryEmissionV1(prefix + "\n".join(self.lines) + "\n}\n",
                                tuple((*helper_events, *self.events)))


def _emit_entry_msl_v1(plan: _NativeMSLABIPlanV1, module: M.IRModule,
                       entry: M.Entry, loop: M.ParallelFor,
                       helpers: tuple[M.Function, ...] = ()) -> _EntryEmissionV1:
    return _ANFEmitterV1(module, entry, plan).render(loop, helpers)


def _expected_body_emitted_operations_v1(body) -> tuple[NativeMSLEmittedOperationV1, ...]:
    """Recompute one callable body trace without consulting emitter state."""
    events: list[NativeMSLEmittedOperationV1] = []

    def expr_events(expr) -> None:
        kind = type(expr)
        if kind is M.Binary and expr.operator in {"and", "or"}:
            expr_events(expr.left)
            events.append(NativeMSLEmittedOperationV1(expr.id.value, _expr_operation(expr), _temp(expr.id)))
            expr_events(expr.right)
            return
        for child in _children(expr):
            expr_events(child)
        events.append(NativeMSLEmittedOperationV1(expr.id.value, _expr_operation(expr), _temp(expr.id)))

    def body_events(body) -> None:
        for op in body:
            if type(op) is M.Store:
                expr_events(op.value)
                expr_events(op.index)
                if op.operator is not None:
                    events.append(NativeMSLEmittedOperationV1(op.id.value, "store_read", _temp(op.id) + "_target"))
                events.append(NativeMSLEmittedOperationV1(op.id.value, "store_write", ""))
            elif type(op) in (M.Let, M.SetLocal, M.Evaluate, M.Return):
                expr_events(op.value)
                if type(op) is M.Let:
                    operation = "let"
                elif type(op) is M.Evaluate:
                    operation = "evaluate"
                elif type(op) is M.Return:
                    operation = "return"
                else:
                    operation = "set_local" if op.operator is None else f"set_local:{op.operator}"
                events.append(NativeMSLEmittedOperationV1(op.id.value, operation, ""))
            elif type(op) is M.If:
                expr_events(op.condition)
                events.append(NativeMSLEmittedOperationV1(op.id.value, "if", ""))
                body_events(op.then_body)
                body_events(op.else_body)
            elif type(op) is M.SerialFor:
                expr_events(op.count)
                events.append(NativeMSLEmittedOperationV1(op.id.value, "serial_for:count", ""))
                events.append(NativeMSLEmittedOperationV1(op.id.value, "serial_for:index", ""))
                body_events(op.body)
            else:
                raise ValueError("operation is outside NativeMSL-v1 Slice 6")

    body_events(body)
    return tuple(events)


def _expected_emitted_operations_v1(
        loop: M.ParallelFor, helpers: tuple[M.Function, ...] = ()) -> tuple[NativeMSLEmittedOperationV1, ...]:
    """Recompute the selected closure then entry trace from immutable TypedIR."""
    return tuple(event for function in helpers
                 for event in _expected_body_emitted_operations_v1(function.body)) + \
        _expected_body_emitted_operations_v1(loop.body)


def _valid_entry_emission_v1(emission: _EntryEmissionV1, loop: M.ParallelFor,
                             helpers: tuple[M.Function, ...] = (),
                             module: M.IRModule | None = None,
                             entry: M.Entry | None = None) -> bool:
    if (type(emission) is not _EntryEmissionV1 or type(emission.source) is not str or
            type(emission.emitted_operations) is not tuple or not emission.source.endswith("\n") or
            "\r" in emission.source or not emission.source.isascii() or
            any(type(item) is not NativeMSLEmittedOperationV1 for item in emission.emitted_operations) or
            emission.emitted_operations != _expected_emitted_operations_v1(loop, helpers)):
        return False
    temporaries = tuple(item.temporary for item in emission.emitted_operations if item.temporary)
    if len(temporaries) != len(set(temporaries)):
        return False
    if module is not None and entry is not None:
        helper_ids = {function.id for function in helpers}
        signature_positions = []
        all_bodies = tuple(function.body for function in helpers) + (entry.body,)
        for function in helpers:
            arguments = [
                f"{_MSL_VALUE_TYPE[parameter.type]} v_{parameter.id.value}"
                for parameter in function.parameters
            ]
            modes = {effect.resource: effect.mode for effect in function.effects}
            for rid in function.resource_order:
                qualifier = "const device " if modes[rid] is M.AccessMode.READ else "device "
                token = _resource(rid.value)
                arguments.append(f"{qualifier}B_{token}& buf_{token}")
            signature = (
                f"{_MSL_VALUE_TYPE[function.return_type]} fn_{function.id.value}"
                f"({', '.join(arguments)}) {{"
            )
            if emission.source.count(signature) != 1:
                return False
            signature_positions.append(emission.source.index(signature))
            expected_calls = sum(_calls_in_body(body).count(function.id) for body in all_bodies)
            if emission.source.count(f"fn_{function.id.value}(") != expected_calls + 1:
                return False
        if signature_positions != sorted(signature_positions):
            return False
        if any(f"fn_{function.id.value}(" in emission.source
               for function in module.functions if function.id not in helper_ids):
            return False

        def serials(body):
            result = []
            for op in body:
                if type(op) is M.SerialFor:
                    result.append(op)
                    result.extend(serials(op.body))
                elif type(op) is M.If:
                    result.extend(serials(op.then_body))
                    result.extend(serials(op.else_body))
            return result

        expected_serials = [op for function in helpers for op in serials(function.body)]
        expected_serials.extend(serials(loop.body))
        loop_positions = []
        for serial in expected_serials:
            line = (f"for (int v_{serial.index.id.value} = 0; "
                    f"v_{serial.index.id.value} < {_temp(serial.count.id)}; "
                    f"++v_{serial.index.id.value}) {{")
            if emission.source.count(line) != 1:
                return False
            loop_positions.append(emission.source.index(line))
        if loop_positions != sorted(loop_positions):
            return False
    kernel_start = emission.source.find("kernel void main0")
    guard = emission.source.find("return;", kernel_start)
    first_access = emission.source.find(".data[", kernel_start)
    if first_access >= 0 and (guard < 0 or guard > first_access):
        return False
    # Every administrative temporary has exactly one typed declaration.  Later
    # references and short-circuit assignments are deliberately unrestricted.
    declarations = ("bool", "int", "uint", "float", "float2", "float3", "float4")
    source_lines = tuple(line.lstrip() for line in emission.source.splitlines())
    declaration_lines = []
    for temporary in temporaries:
        matches = tuple(index for index, line in enumerate(source_lines)
                        if any(line.startswith(f"{kind} {temporary} =") for kind in declarations))
        if len(matches) != 1:
            return False
        declaration_lines.append(matches[0])
    if declaration_lines != sorted(declaration_lines):
        return False
    return True


def compile_native_msl_v1(module, entry_selector) -> NativeMSLArtifactV1:
    """Compile the bounded NativeMSL source profile through Slice 6."""
    eligibility = check_native_msl_eligibility_v1(module, entry_selector)
    if eligibility.status != "ELIGIBLE":
        raise NativeMSLCompileErrorV1(eligibility.diagnostics)
    entry = next(item for item in module.entries if item.id.value == eligibility.selected_entry_id)
    try:
        helpers = _reachable_helpers_v1(module, entry)
    except Exception:
        _compile_error("NMSL110", "NativeMSL-v1 helper reconstruction failed closed", entry.id.value)
    scalar_shape = _scalar_copy_shape_v1(module, entry)
    uniform_shape = None if scalar_shape is not None else _uniform_store_shape_v1(module, entry)
    general_shape = None if scalar_shape is not None or uniform_shape is not None else _general_entry_shape_v1(module, entry)
    if scalar_shape is None and uniform_shape is None and general_shape is None:
        _compile_error("NMSL108", "unsupported NativeMSL-v1 source slice shape", entry.id.value)
    try:
        plan = _plan_scalar_copy_abi_v1(eligibility, entry)
        validate_native_msl_abi_v1(plan)
    except Exception:
        _compile_error("NMSL109", "NativeMSL-v1 ABI planning failed closed", entry.id.value)
    if scalar_shape is not None and not _valid_scalar_copy_abi_v1(plan):
        _compile_error("NMSL109", "NativeMSL-v1 ABI plan is inconsistent", entry.id.value)
    try:
        emitted_operations = ()
        if scalar_shape is not None:
            loop, op = scalar_shape
            source = _emit_scalar_copy_msl_v1(plan, loop, op)
        elif uniform_shape is not None:
            loop, stores = uniform_shape
            source = _render_uniform_store_msl_v1(plan, loop, stores)
        else:
            loop = general_shape
            emission = _emit_entry_msl_v1(plan, module, entry, loop, helpers)
            source = emission.source
            emitted_operations = emission.emitted_operations
    except Exception:
        _compile_error("NMSL110", "NativeMSL-v1 source emission failed closed", entry.id.value)
    if scalar_shape is not None:
        valid_source = _valid_scalar_copy_source_v1(source, plan, loop, op)
    elif uniform_shape is not None:
        valid_source = (type(source) is str and source.endswith("\n") and "\r" not in source and
                        source == _render_uniform_store_msl_v1(plan, loop, stores))
    else:
        valid_source = _valid_entry_emission_v1(emission, loop, helpers, module, entry)
    if not valid_source:
        _compile_error("NMSL110", "NativeMSL-v1 emitted source is inconsistent", entry.id.value)
    dumped = dump_module(module)
    encoded = source.encode("utf-8")
    return NativeMSLArtifactV1(
        "relativity.native-msl-source/v1", "typed-ir-direct-native-msl-v1",
        module.source_id, entry.id.value, dumped,
        hashlib.sha256(dumped.encode("utf-8")).hexdigest(), source, encoded,
        eligibility.logical_resource_order, plan.uniform_members,
        plan.uniform_total_size, plan.resources, plan.dispatch, plan.uniform_pads,
        emitted_operations,
    )


__all__ = (
    "NativeMSLDiagnosticV1", "NativeMSLResourceFactV1",
    "NativeMSLEligibilityV1", "check_native_msl_eligibility_v1",
    "NativeMSLUniformMemberV1", "NativeMSLUniformPaddingV1", "NativeMSLResourceBindingV1",
    "NativeMSLEmittedOperationV1",
    "NativeMSLDispatchMetadataV1", "NativeMSLABIPlanV1", "NativeMSLArtifactV1",
    "NativeMSLDispatchPlanV1", "NativeMSLCompileErrorV1",
    "compile_native_msl_v1", "plan_native_msl_dispatch_v1", "plan_native_msl_abi_v1",
    "validate_native_msl_abi_v1", "pack_native_msl_uniforms_v1", "dump_native_msl_abi_v1",
)
