"""Private stdlib-only interpreter for the eligible NativeMSL-v1 TypedIR subset.

This module intentionally imports no emitter, inspector, ABI planner, identifier
mapping, translated compiler, NumPy, or layout helper.  It executes validated IR
semantics in a bounded headless model; it does not execute MSL or claim native
parity.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct

from . import _ir_model as M
from . import _planetary_math_v1 as planetary_math
from ._ir_validation import validate_module

_U32 = 0xFFFFFFFF
_I32_SIGN = 0x80000000
_STRIDE = {M.I32: 4, M.U32: 4, M.F32: 4, M.VEC2: 8, M.VEC3: 16, M.VEC4: 16}
_LANES = {M.VEC2: 2, M.VEC3: 3, M.VEC4: 4}
_MAX_INVOCATIONS_V1 = 65536
_MAX_SERIAL_ITERATIONS_V1 = 65536
_MAX_EXECUTION_STEPS_V1 = 1_000_000


class TypedIRInterpreterErrorV1(ValueError):
    """Fail-closed error from the bounded interpreter."""


@dataclass(frozen=True, slots=True)
class TypedIRExecutionV1:
    schema: str
    entry_id: str
    local_size: tuple[int, int, int]
    groups: tuple[int, int, int]
    physical_invocations: tuple[int, ...]
    active_invocations: tuple[int, ...]
    padded_invocations: tuple[int, ...]
    resources: tuple[tuple[str, bytes], ...]
    claim: str = "interpreter/oracle parity only"
    direct_msl_executed: bool = False
    native_execution_verified: bool = False

    def __post_init__(self) -> None:
        if (self.schema != "relativity.typed-ir-interpreter/v1" or
                self.local_size not in ((64, 1, 1), (8, 8, 1)) or
                self.claim != "interpreter/oracle parity only" or
                self.direct_msl_executed is not False or self.native_execution_verified is not False):
            raise ValueError("invalid TypedIR interpreter result")


class _Return(Exception):
    def __init__(self, value):
        self.value = value


def _f32(value: float) -> float:
    """One explicit IEEE-754 binary32 round using only the stdlib."""
    try:
        result = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except (OverflowError, struct.error) as exc:
        raise TypedIRInterpreterErrorV1("f32 overflow") from exc
    if not math.isfinite(result):
        raise TypedIRInterpreterErrorV1("nonfinite f32 is outside the eligible subset")
    return result


def _i32_bits(value: int) -> int:
    word = int(value) & _U32
    return word - (1 << 32) if word & _I32_SIGN else word


def _normal(value, ir_type: M.IRType):
    if ir_type is M.BOOL:
        if type(value) is not bool:
            raise TypedIRInterpreterErrorV1("invalid bool value")
        return value
    if ir_type is M.U32:
        if type(value) is not int:
            raise TypedIRInterpreterErrorV1("invalid u32 value")
        return value & _U32
    if ir_type is M.I32:
        if type(value) is not int:
            raise TypedIRInterpreterErrorV1("invalid i32 value")
        return _i32_bits(value)
    if ir_type is M.F32:
        return _f32(value)
    if ir_type is M.IVEC2:
        if type(value) is not tuple or len(value) != 2 or any(type(item) is not int for item in value):
            raise TypedIRInterpreterErrorV1("invalid ivec2 value")
        return tuple(_i32_bits(item) for item in value)
    lanes = _LANES.get(ir_type)
    if lanes is not None:
        if type(value) is not tuple or len(value) != lanes:
            raise TypedIRInterpreterErrorV1("invalid vector value")
        return tuple(_f32(item) for item in value)
    raise TypedIRInterpreterErrorV1("type is outside interpreter subset")


def _literal(expr: M.Constant):
    text = expr.literal
    if expr.type is M.BOOL:
        return text == "true"
    if expr.type in (M.I32, M.U32):
        cleaned = text[:-1] if text.lower().endswith("u") else text
        return _normal(int(cleaned, 0), expr.type)
    if expr.type is M.F32:
        return _f32(float(text))
    raise TypedIRInterpreterErrorV1("constant type is outside interpreter subset")


def _select(module: M.IRModule, selector) -> M.Entry:
    if type(selector) is M.EntryId:
        matches = [entry for entry in module.entries if entry.id == selector]
    elif type(selector) is str:
        matches = [entry for entry in module.entries if entry.display_name == selector]
    else:
        raise TypedIRInterpreterErrorV1("entry selector must be exact EntryId or str")
    if len(matches) != 1:
        raise TypedIRInterpreterErrorV1("unknown or ambiguous entry")
    return matches[0]


def _children(expr):
    if type(expr) is M.Unary:
        return (expr.operand,)
    if type(expr) is M.Binary:
        return (expr.left, expr.right)
    if type(expr) is M.Cast:
        return (expr.value,)
    if type(expr) is M.Construct:
        return expr.values
    if type(expr) is M.Intrinsic:
        return expr.arguments
    if type(expr) is M.Swizzle:
        return (expr.base,)
    if type(expr) is M.Load:
        return (expr.index,)
    if type(expr) is M.Sample:
        # A sampled-texture read: its one sub-expression is the UV coordinate.
        # A texture is never a Store/AtomicAdd target (IR036), so this never adds
        # a written resource; it only lets the race-free prover walk the UV.
        return (expr.coordinate,)
    if type(expr) is M.Call:
        return expr.arguments
    return ()


def _written_resources(entry: M.Entry, functions: dict[M.FunctionId, M.Function]) -> set[M.ResourceId]:
    """Resources this entry can mutate: the target of any Store or AtomicAdd in the
    entry body or in a helper it transitively calls. A resource NOT in this set is
    read-only for the whole dispatch -- its buffer never changes while any invocation
    runs -- so reads from it at any index cannot race, whatever the lane order. The
    scope is this entry's reachable code, not the module: a resource written by a
    different entry (an earlier dispatch) is still read-only within this one."""
    written: set[M.ResourceId] = set()
    visited: set[M.FunctionId] = set()

    def scan_expr(expr) -> None:
        kind = type(expr)
        if kind is M.AtomicAdd:
            written.add(expr.resource)
            scan_expr(expr.index)
            scan_expr(expr.value)
        elif kind is M.Call:
            function = functions.get(expr.function)
            if function is not None and function.id not in visited:
                visited.add(function.id)
                scan_body(function.body)
        for child in _children(expr):
            scan_expr(child)

    def scan_body(body) -> None:
        for op in body:
            kind = type(op)
            if kind is M.Store:
                written.add(op.resource)
                scan_expr(op.value)
                scan_expr(op.index)
            elif kind in (M.Let, M.SetLocal, M.Evaluate, M.Return):
                scan_expr(op.value)
            elif kind is M.If:
                scan_expr(op.condition)
                scan_body(op.then_body)
                scan_body(op.else_body)
            elif kind is M.SerialFor:
                scan_expr(op.count)
                scan_body(op.body)
            elif kind is M.ParallelFor:
                scan_body(op.body)

    scan_body(entry.body)
    return written


def _prove_race_free(entry: M.Entry, functions: dict[M.FunctionId, M.Function]) -> None:
    """Conservatively prove every canonical buffer access is invocation-indexed."""
    if (entry.stage is not M.Stage.COMPUTE or type(entry.protocol) is not M.ComputeProtocol or
            len(entry.body) != 1 or type(entry.body[0]) is not M.ParallelFor):
        raise TypedIRInterpreterErrorV1("race-free proof requires one leading ParallelFor")
    grid = entry.protocol.dispatch_symbol_y is not None
    if grid:
        if entry.protocol.local_size != (8, 8, 1):
            raise TypedIRInterpreterErrorV1("race-free proof requires grid local size (8,8,1)")
    elif entry.protocol.local_size != (64, 1, 1):
        raise TypedIRInterpreterErrorV1("race-free proof requires one local64 ParallelFor")
    loop = entry.body[0]
    written = _written_resources(entry, functions)
    visiting: set[M.FunctionId] = set()

    def derived(expr, invocation_symbols: set[M.SymbolId]) -> bool:
        if type(expr) is M.ValueRef:
            return expr.symbol in invocation_symbols
        if type(expr) is M.Cast:
            return derived(expr.value, invocation_symbols)
        return False

    def expression(expr, invocation_symbols: set[M.SymbolId]) -> None:
        if type(expr) is M.Load:
            # A read-only resource is immutable for the whole dispatch, so a read from
            # it at any index is race-free. A written resource must still be read only
            # at the invocation index, or one invocation could observe another's write.
            if expr.resource in written and not derived(expr.index, invocation_symbols):
                raise TypedIRInterpreterErrorV1(
                    "race-free proof rejected non-invocation read of a written resource")
        if type(expr) is M.Call:
            function = functions.get(expr.function)
            if function is None or function.id in visiting:
                raise TypedIRInterpreterErrorV1("race-free proof rejected call graph")
            child_symbols = {
                parameter.id for parameter, argument in zip(function.parameters, expr.arguments)
                if derived(argument, invocation_symbols)
            }
            visiting.add(function.id)
            operations(function.body, child_symbols)
            visiting.remove(function.id)
        for child in _children(expr):
            expression(child, invocation_symbols)

    def operations(body, invocation_symbols: set[M.SymbolId]) -> None:
        for op in body:
            kind = type(op)
            if kind is M.Let:
                expression(op.value, invocation_symbols)
                if derived(op.value, invocation_symbols):
                    invocation_symbols.add(op.symbol.id)
                else:
                    invocation_symbols.discard(op.symbol.id)
            elif kind is M.SetLocal:
                expression(op.value, invocation_symbols)
                if op.operator is None and derived(op.value, invocation_symbols):
                    invocation_symbols.add(op.symbol)
                else:
                    invocation_symbols.discard(op.symbol)
            elif kind in (M.Evaluate, M.Return):
                expression(op.value, invocation_symbols)
            elif kind is M.Store:
                expression(op.value, invocation_symbols)  # frozen RHS-before-index order
                if not derived(op.index, invocation_symbols):
                    raise TypedIRInterpreterErrorV1("race-free proof rejected non-invocation store index")
                expression(op.index, invocation_symbols)
            elif kind is M.If:
                expression(op.condition, invocation_symbols)
                before = set(invocation_symbols)
                then_symbols = set(before)
                else_symbols = set(before)
                operations(op.then_body, then_symbols)
                operations(op.else_body, else_symbols)
                invocation_symbols.intersection_update(then_symbols & else_symbols)
            elif kind is M.SerialFor:
                expression(op.count, invocation_symbols)
                before = set(invocation_symbols)
                body_symbols = set(before)
                operations(op.body, body_symbols)
                # A SerialFor may execute zero times, so only provenance valid
                # before and after one-or-more iterations can escape the loop.
                invocation_symbols.intersection_update(body_symbols)
            else:
                raise TypedIRInterpreterErrorV1("race-free proof rejected operation subset")

    operations(loop.body, {loop.index.id})


class _Budget:
    def __init__(self):
        self.steps = 0
        self.serial_iterations = 0

    def tick(self) -> None:
        self.steps += 1
        if self.steps > _MAX_EXECUTION_STEPS_V1:
            raise TypedIRInterpreterErrorV1("execution step budget exhausted")

    def reserve_serial(self, count: int) -> None:
        self.serial_iterations += max(0, count)
        if self.serial_iterations > _MAX_SERIAL_ITERATIONS_V1:
            raise TypedIRInterpreterErrorV1("serial budget exhausted")


class _Machine:
    def __init__(self, module, entry, parameters, buffers, budget, texture_dims=None):
        self.module = module
        self.entry = entry
        self.functions = {item.id: item for item in module.functions}
        self.resources = {item.id: item for item in module.resources}
        self.parameters = parameters
        self.buffers = buffers
        self.budget = budget
        # Per-sampled-texture (width, height). Unlike a storage image, whose extent
        # is the 2D grid dispatch, a sampled texture is a side input of independent
        # size, so its dimensions are supplied explicitly rather than derived.
        self.texture_dims = dict(texture_dims or {})
        self.symbol_types = {
            declaration.id: declaration.type
            for callable_ in (*module.functions, *module.entries)
            for declaration in callable_.parameters
        }

        def collect(body):
            for op in body:
                if type(op) is M.Let:
                    self.symbol_types[op.symbol.id] = op.symbol.type
                elif type(op) is M.SerialFor:
                    self.symbol_types[op.index.id] = op.index.type
                    collect(op.body)
                elif type(op) is M.If:
                    collect(op.then_body)
                    collect(op.else_body)
                elif type(op) is M.ParallelFor:
                    self.symbol_types[op.index.id] = op.index.type
                    collect(op.body)
        for callable_ in (*module.functions, *module.entries):
            collect(callable_.body)

        # A storage image is a W x H texel grid; for a 2D grid dispatch its extent
        # is the dispatch grid, so an ivec2 (x, y) maps to the flat texel y*W + x.
        self.image_width = self.image_height = None
        protocol = entry.protocol
        if type(protocol) is M.ComputeProtocol and protocol.dispatch_symbol_y is not None:
            self.image_width = parameters[protocol.dispatch_symbol]
            self.image_height = parameters[protocol.dispatch_symbol_y]

    def _resource_index(self, rid: M.ResourceId, index):
        """Map an access index to the flat element index the buffer uses. A storage
        image takes an ivec2 (x, y) over its W x H grid; a buffer takes a scalar."""
        if self.resources[rid].kind is M.ResourceKind.STORAGE_IMAGE:
            if (self.image_width is None or type(index) is not tuple or len(index) != 2
                    or any(type(component) is not int for component in index)):
                raise TypedIRInterpreterErrorV1("image access requires an ivec2 coordinate on a grid dispatch")
            x, y = index
            if x < 0 or y < 0 or x >= self.image_width or y >= self.image_height:
                raise TypedIRInterpreterErrorV1("image coordinate out of bounds")
            return y * self.image_width + x
        return index

    def _load(self, rid: M.ResourceId, index: int):
        declaration = self.resources[rid]
        element = declaration.type.element
        stride = _STRIDE[element]
        data = self.buffers[rid]
        if type(index) is not int or index < 0 or index > (len(data) // stride) - 1:
            raise TypedIRInterpreterErrorV1("resource bounds check failed on load")
        offset = index * stride
        if element is M.I32:
            value = struct.unpack_from("<i", data, offset)[0]
        elif element is M.U32:
            value = struct.unpack_from("<I", data, offset)[0]
        elif element is M.F32:
            value = struct.unpack_from("<f", data, offset)[0]
        else:
            lanes = _LANES[element]
            value = tuple(struct.unpack_from(f"<{lanes}f", data, offset))
        return _normal(value, element)  # required round after load

    def _store(self, rid: M.ResourceId, index: int, value) -> None:
        declaration = self.resources[rid]
        element = declaration.type.element
        stride = _STRIDE[element]
        data = self.buffers[rid]
        if type(index) is not int or index < 0 or index > (len(data) // stride) - 1:
            raise TypedIRInterpreterErrorV1("resource bounds check failed on store")
        value = _normal(value, element)  # required round before store
        offset = index * stride
        if element is M.I32:
            struct.pack_into("<i", data, offset, value)
        elif element is M.U32:
            struct.pack_into("<I", data, offset, value)
        elif element is M.F32:
            struct.pack_into("<f", data, offset, value)
        else:
            struct.pack_into(f"<{_LANES[element]}f", data, offset, *value)

    @staticmethod
    def _wrap_index(index: int, size: int, wrap: str) -> int:
        """Wrap one integer tap index into [0, size - 1] under the wrap mode.
        CLAMP_TO_EDGE pins it to the edge; REPEAT takes it modulo size (Python `%`
        follows the positive divisor's sign, so a negative index wraps up into
        range, and size >= 1 is guaranteed by the extent preflight)."""
        if wrap == "repeat":
            return index % size
        if index < 0:
            return 0
        if index > size - 1:
            return size - 1
        return index

    @classmethod
    def _nearest_texel(cls, coordinate: float, size: int, wrap: str) -> int:
        """NEAREST-filter texel for one normalized axis: floor(f32(u * size)),
        wrapped by the mode. No half-texel offset (that is LINEAR's convention)."""
        return cls._wrap_index(math.floor(_f32(coordinate * size)), size, wrap)

    @staticmethod
    def _lerp4(a: tuple, b: tuple, t: float) -> tuple:
        """Per-lane a*(1 - t) + b*t for two vec4 texels, each step rounded to f32."""
        one_minus = _f32(1.0 - t)
        return tuple(_f32(_f32(lane_a * one_minus) + _f32(lane_b * t)) for lane_a, lane_b in zip(a, b))

    def _bilinear(self, rid, u, v, width, height, wrap, result_type):
        """LINEAR filter: GL's half-texel convention. Offset the coordinate by half
        a texel (c = f32(u*size) - 0.5), take the 2x2 texels around floor(c) with
        each tap wrapped independently, and blend by the fractional parts. This is
        where the filter and wrap modes interact: an edge tap (floor(c) = -1, say) is
        resolved by the wrap mode, not pinned by the filter."""
        cx = _f32(_f32(u * width) - 0.5)
        cy = _f32(_f32(v * height) - 0.5)
        x0, y0 = math.floor(cx), math.floor(cy)
        fx, fy = _f32(cx - x0), _f32(cy - y0)
        xa, xb = self._wrap_index(x0, width, wrap), self._wrap_index(x0 + 1, width, wrap)
        ya, yb = self._wrap_index(y0, height, wrap), self._wrap_index(y0 + 1, height, wrap)
        top = self._lerp4(self._load(rid, ya * width + xa), self._load(rid, ya * width + xb), fx)
        bottom = self._lerp4(self._load(rid, yb * width + xa), self._load(rid, yb * width + xb), fx)
        return _normal(self._lerp4(top, bottom, fy), result_type)

    def _sample(self, rid: M.ResourceId, coordinate, result_type: M.IRType):
        """Read one vec4 from a sampled texture at a normalized vec2 UV, under the
        sampler's filter (default NEAREST) and wrap (default CLAMP_TO_EDGE). The
        texture's extent is supplied, not derived from the dispatch, so a read never
        touches image_width/height."""
        declaration = self.resources[rid]
        dimensions = self.texture_dims.get(rid)
        if (dimensions is None or type(coordinate) is not tuple or len(coordinate) != 2):
            raise TypedIRInterpreterErrorV1("sampled-texture read requires a vec2 UV and known extent")
        wrap = declaration.sampler_wrap or "clamp_to_edge"
        width, height = dimensions
        if (declaration.sampler_filter or "nearest") == "linear":
            return self._bilinear(rid, coordinate[0], coordinate[1], width, height, wrap, result_type)
        x = self._nearest_texel(coordinate[0], width, wrap)
        y = self._nearest_texel(coordinate[1], height, wrap)
        return _normal(self._load(rid, y * width + x), result_type)

    @staticmethod
    def _binary(operator, left, right, ir_type):
        if type(left) is tuple or type(right) is tuple:
            if type(left) is tuple and type(right) is tuple:
                if len(left) != len(right):
                    raise TypedIRInterpreterErrorV1("vector binary width mismatch")
                pairs = zip(left, right)
            elif type(left) is tuple:
                pairs = ((item, right) for item in left)
            else:
                pairs = ((left, item) for item in right)
            if operator == "+": value = tuple(a + b for a, b in pairs)
            elif operator == "-": value = tuple(a - b for a, b in pairs)
            elif operator == "*": value = tuple(a * b for a, b in pairs)
            elif operator == "/":
                try: value = tuple(a / b for a, b in pairs)
                except ZeroDivisionError as exc: raise TypedIRInterpreterErrorV1("division by zero") from exc
            else: raise TypedIRInterpreterErrorV1("unsupported vector binary operation")
            return _normal(value, ir_type)
        if operator == "+": value = left + right
        elif operator == "-": value = left - right
        elif operator == "*": value = left * right
        elif operator == "/":
            try: value = left / right
            except ZeroDivisionError as exc: raise TypedIRInterpreterErrorV1("division by zero") from exc
        elif operator == "&": value = left & right
        elif operator == "|": value = left | right
        elif operator == "^": value = left ^ right
        elif operator == "<<": value = left << right
        elif operator == ">>": value = left >> right
        elif operator == "==": return left == right
        elif operator == "!=": return left != right
        elif operator == "<": return left < right
        elif operator == "<=": return left <= right
        elif operator == ">": return left > right
        elif operator == ">=": return left >= right
        else: raise TypedIRInterpreterErrorV1("unsupported binary operation")
        return _normal(value, ir_type)  # required round after op

    @staticmethod
    def _unary(operator, operand, ir_type):
        if operator == "+":
            value = operand
        elif operator == "-":
            value = tuple(-lane for lane in operand) if type(operand) is tuple else -operand
        elif operator == "~":
            if type(operand) is not int:
                raise TypedIRInterpreterErrorV1("invalid bitwise unary operand")
            value = ~operand
        elif operator == "not":
            if type(operand) is not bool:
                raise TypedIRInterpreterErrorV1("invalid logical unary operand")
            value = not operand
        else:
            raise TypedIRInterpreterErrorV1("unsupported unary operation")
        return _normal(value, ir_type)

    @staticmethod
    def _dot(left, right):
        if type(left) is not tuple or type(right) is not tuple or len(left) != len(right):
            raise TypedIRInterpreterErrorV1("invalid dot arguments")
        total = _f32(0.0)
        for a, b in zip(left, right):
            total = _f32(total + _f32(a * b))
        return total

    @classmethod
    def _intrinsic(cls, name, args, result_type):
        if name in planetary_math.NAMES:
            try:
                return planetary_math.evaluate(name, args, result_type, _f32)
            except (ValueError, OverflowError, ZeroDivisionError) as exc:
                raise TypedIRInterpreterErrorV1(str(exc)) from exc
        if name in {"min", "max", "clamp"}:
            width = next((len(arg) for arg in args if type(arg) is tuple), None)
            if width is None:
                lanes = (args,)
            else:
                if any(type(arg) is tuple and len(arg) != width for arg in args):
                    raise TypedIRInterpreterErrorV1("intrinsic vector width mismatch")
                lanes = tuple(tuple(arg[i] if type(arg) is tuple else arg for arg in args)
                              for i in range(width))
            def one(values):
                if name == "min": return min(values)
                if name == "max": return max(values)
                return min(max(values[0], values[1]), values[2])
            if result_type in (M.I32, M.U32):
                result = tuple(one(values) for values in lanes)
            elif result_type in (M.F32, M.VEC2, M.VEC3, M.VEC4):
                result = tuple(_f32(one(values)) for values in lanes)
            else:
                raise TypedIRInterpreterErrorV1("invalid min/max/clamp result type")
            return result[0] if width is None else result
        if name == "wrap_index":
            if len(args) != 2 or result_type is not M.I32:
                raise TypedIRInterpreterErrorV1("invalid wrap_index arguments")
            index, divisor = args
            if divisor <= 0:
                raise TypedIRInterpreterErrorV1("wrap_index requires a positive width")
            # INT_MIN-safe floor-modulo: never negate the index (which would
            # overflow at INT_MIN) and never add the width unconditionally.
            if index >= 0:
                return index % divisor
            return (divisor - 1) - ((-1 - index) % divisor)
        if name == "sqrt":
            if len(args) != 1:
                raise TypedIRInterpreterErrorV1("invalid sqrt arguments")
            values = args[0] if type(args[0]) is tuple else (args[0],)
            try:
                result = tuple(_f32(math.sqrt(value)) for value in values)
            except ValueError as exc:
                raise TypedIRInterpreterErrorV1("sqrt domain error") from exc
            return result if type(args[0]) is tuple else result[0]
        if name == "dot":
            return cls._dot(args[0], args[1])
        if name == "length":
            return _f32(math.sqrt(cls._dot(args[0], args[0])))
        if name == "normalize":
            vector = args[0]
            magnitude = _f32(math.sqrt(cls._dot(vector, vector)))
            if magnitude == 0.0:
                return tuple(_f32(0.0) for _ in vector)
            return tuple(_f32(lane / magnitude) for lane in vector)
        if name == "cross":
            left, right = args
            if type(left) is not tuple or type(right) is not tuple or len(left) != 3 or len(right) != 3:
                raise TypedIRInterpreterErrorV1("invalid cross arguments")
            return tuple(_f32(_f32(left[a] * right[b]) - _f32(left[b] * right[a]))
                         for a, b in ((1, 2), (2, 0), (0, 1)))
        raise TypedIRInterpreterErrorV1("unsupported intrinsic")

    def expr(self, expr, env):
        self.budget.tick()
        kind = type(expr)
        if kind is M.Constant:
            return _literal(expr)
        if kind is M.ValueRef:
            if expr.symbol not in env:
                raise TypedIRInterpreterErrorV1("undefined symbol")
            return _normal(env[expr.symbol], expr.type)
        if kind is M.Unary:
            operand = self.expr(expr.operand, env)
            return self._unary(expr.operator, operand, expr.type)
        if kind is M.Binary:
            left = self.expr(expr.left, env)
            if expr.operator == "and":
                return False if not left else bool(self.expr(expr.right, env))
            if expr.operator == "or":
                return True if left else bool(self.expr(expr.right, env))
            right = self.expr(expr.right, env)
            return self._binary(expr.operator, left, right, expr.type)
        if kind is M.Cast:
            value = self.expr(expr.value, env)
            if expr.type is M.U32:
                converted = (value & _U32) if type(value) is int else int(value)
            elif expr.type is M.I32:
                converted = _i32_bits(value) if type(value) is int else int(value)
            elif expr.type is M.F32:
                converted = value
            else:
                raise TypedIRInterpreterErrorV1("unsupported cast")
            return _normal(converted, expr.type)  # required round after cast
        if kind is M.Construct:
            lanes = []
            for item in expr.values:
                value = self.expr(item, env)
                lanes.extend(value if type(value) is tuple else (value,))
            if expr.type is M.IVEC2:
                # An integer coordinate: lanes come from i32 expressions and must
                # stay integers, not be rounded through f32 like a float vector.
                return _normal(tuple(lanes), expr.type)
            return _normal(tuple(_f32(lane) for lane in lanes), expr.type)
        if kind is M.Intrinsic:
            args = tuple(self.expr(item, env) for item in expr.arguments)
            value = self._intrinsic(expr.name, args, expr.type)
            return _normal(value, expr.type)
        if kind is M.Swizzle:
            base = self.expr(expr.base, env)
            indices = tuple("xyzw".index(ch) for ch in expr.components)
            value = base[indices[0]] if len(indices) == 1 else tuple(base[i] for i in indices)
            return _normal(value, expr.type)
        if kind is M.Load:
            index = self._resource_index(expr.resource, self.expr(expr.index, env))
            return _normal(self._load(expr.resource, index), expr.type)
        if kind is M.Sample:
            return self._sample(expr.resource, self.expr(expr.coordinate, env), expr.type)
        if kind is M.Call:
            args = tuple(self.expr(item, env) for item in expr.arguments)  # frozen left-to-right
            function = self.functions.get(expr.function)
            if function is None or len(args) != len(function.parameters):
                raise TypedIRInterpreterErrorV1("invalid helper call")
            child = {parameter.id: _normal(value, parameter.type) for parameter, value in zip(function.parameters, args)}
            try:
                self.body(function.body, child, helper=True)
            except _Return as returned:
                return _normal(returned.value, function.return_type)  # required round after return
            raise TypedIRInterpreterErrorV1("helper did not return")
        raise TypedIRInterpreterErrorV1("expression is outside interpreter subset")

    def body(self, body, env, *, helper=False):
        for op in body:
            self.budget.tick()
            kind = type(op)
            if kind is M.Let:
                env[op.symbol.id] = _normal(self.expr(op.value, env), op.symbol.type)
            elif kind is M.SetLocal:
                right = self.expr(op.value, env)
                if op.symbol not in env:
                    raise TypedIRInterpreterErrorV1("set of undefined local")
                if op.operator is None:
                    env[op.symbol] = _normal(right, self.symbol_types[op.symbol])
                else:
                    operator = op.operator[:-1]
                    current = env[op.symbol]
                    env[op.symbol] = self._binary(operator, current, right, self.symbol_types[op.symbol])
            elif kind is M.Store:
                value = self.expr(op.value, env)  # frozen RHS-before-index
                index = self._resource_index(op.resource, self.expr(op.index, env))
                if op.operator is not None:
                    current = self._load(op.resource, index)
                    value = self._binary(op.operator[:-1], current, value, self.resources[op.resource].type.element)
                self._store(op.resource, index, value)
            elif kind is M.Evaluate:
                self.expr(op.value, env)
            elif kind is M.If:
                branch = op.then_body if self.expr(op.condition, env) else op.else_body
                self.body(branch, env, helper=helper)
            elif kind is M.SerialFor:
                count = self.expr(op.count, env)
                if type(count) is not int:
                    raise TypedIRInterpreterErrorV1("serial count is not integer")
                self.budget.reserve_serial(count)
                for index in range(max(0, count)):
                    env[op.index.id] = _i32_bits(index)
                    self.body(op.body, env, helper=helper)
            elif kind is M.Return and helper:
                raise _Return(_normal(self.expr(op.value, env), op.value.type))
            else:
                raise TypedIRInterpreterErrorV1("operation is outside interpreter subset")


def execute_typed_ir_entry_v1(module, entry_selector, parameter_values, resources,
                              texture_dimensions=None) -> TypedIRExecutionV1:
    """Execute one proven-race-free eligible compute entry in ascending lane order.

    `texture_dimensions` maps each sampled-texture ResourceId to its (width, height)
    in texels. It is required exactly for a module's sampled textures and rejected
    for any other resource; buffer and storage-image kernels leave it unset."""
    if type(module) is not M.IRModule:
        raise TypedIRInterpreterErrorV1("module must be exact IRModule")
    entry = _select(module, entry_selector)
    _prove_race_free(entry, {item.id: item for item in module.functions})
    diagnostics = validate_module(module)
    if diagnostics:
        raise TypedIRInterpreterErrorV1("invalid TypedIR module")
    if type(parameter_values) is not tuple or len(parameter_values) != len(entry.parameters):
        raise TypedIRInterpreterErrorV1("parameter values must match entry parameters")
    parameters = {}
    for declaration, value in zip(entry.parameters, parameter_values):
        parameters[declaration.id] = _normal(value, declaration.type)
    loop = entry.body[0]
    grid = entry.protocol.dispatch_symbol_y is not None
    if grid:
        width = parameters.get(entry.protocol.dispatch_symbol)
        height = parameters.get(entry.protocol.dispatch_symbol_y)
        if type(width) is not int or width < 0 or type(height) is not int or height < 0:
            raise TypedIRInterpreterErrorV1("grid dimensions must be nonnegative integers")
        count = width * height
    else:
        count = parameters.get(entry.protocol.dispatch_symbol)
        if type(count) is not int or count < 0:
            raise TypedIRInterpreterErrorV1("dispatch count must be nonnegative integer")

    if type(resources) is not tuple or any(type(item) is not tuple or len(item) != 2 for item in resources):
        raise TypedIRInterpreterErrorV1("resources must be exact tuple pairs")
    expected = set(entry.resource_order)
    supplied = [rid for rid, _ in resources]
    if any(type(rid) is not M.ResourceId or type(data) is not bytes for rid, data in resources):
        raise TypedIRInterpreterErrorV1("resource identities and bytes must be exact")
    if set(supplied) != expected or len(supplied) != len(expected):
        raise TypedIRInterpreterErrorV1("resource set does not match selected entry")
    declarations = {item.id: item for item in module.resources}
    # A sampled texture holds W x H texels, independent of the dispatch count, and
    # needs its extent supplied; every other resource holds one element per lane.
    texture_rids = [rid for rid in expected
                    if declarations[rid].kind is M.ResourceKind.SAMPLED_TEXTURE]
    texture_dims: dict[M.ResourceId, tuple[int, int]] = {}
    if texture_dimensions is not None:
        if type(texture_dimensions) is not dict:
            raise TypedIRInterpreterErrorV1("texture_dimensions must be a dict or None")
        if set(texture_dimensions) != set(texture_rids):
            raise TypedIRInterpreterErrorV1("texture_dimensions must cover exactly the sampled textures")
        for rid, extent in texture_dimensions.items():
            if (type(extent) is not tuple or len(extent) != 2
                    or any(type(side) is not int for side in extent)
                    or extent[0] < 1 or extent[1] < 1):
                raise TypedIRInterpreterErrorV1("each texture extent must be a positive (width, height)")
            texture_dims[rid] = extent
    elif texture_rids:
        raise TypedIRInterpreterErrorV1("texture_dimensions is required for a sampled-texture kernel")
    for rid, data in resources:
        stride = _STRIDE[declarations[rid].type.element]
        if len(data) % stride:
            raise TypedIRInterpreterErrorV1("resource bounds preflight failed")
        count_elements = len(data) // stride
        if rid in texture_dims:
            width, height = texture_dims[rid]
            if count_elements != width * height:
                raise TypedIRInterpreterErrorV1("sampled-texture byte length does not match its extent")
        elif count_elements < count:
            raise TypedIRInterpreterErrorV1("resource bounds preflight failed")
    buffers = {rid: bytearray(data) for rid, data in resources}

    local_size = entry.protocol.local_size
    budget = _Budget()
    machine = _Machine(module, entry, parameters, buffers, budget, texture_dims)
    # Ascending execution is permitted only after _prove_race_free succeeds.
    if grid:
        # Tile the w x h grid into local_size[0] x local_size[1] workgroups; a lane
        # is active iff its (x, y) lands inside the grid, exactly as the emitted
        # shader's `if (xy.x >= w || xy.y >= h) return;` guard decides.
        tile_w, tile_h = local_size[0], local_size[1]
        padded_w = ((width + tile_w - 1) // tile_w) * tile_w
        padded_h = ((height + tile_h - 1) // tile_h) * tile_h
        groups = (padded_w // tile_w, padded_h // tile_h, 1)
        physical_count = padded_w * padded_h
        if physical_count > _MAX_INVOCATIONS_V1:
            raise TypedIRInterpreterErrorV1("invocation budget exhausted")
        physical = tuple(range(physical_count))
        active = tuple(i for i in physical if (i % padded_w) < width and (i // padded_w) < height)
        padded = tuple(i for i in physical if (i % padded_w) >= width or (i // padded_w) >= height)
        for invocation in physical:
            budget.tick()
            x, y = invocation % padded_w, invocation // padded_w
            if x >= width or y >= height:  # exact pre-access guard
                continue
            env = dict(parameters)
            env[loop.index.id] = _normal((x, y), loop.index.type)
            machine.body(loop.body, env)
    else:
        groups = ((count + local_size[0] - 1) // local_size[0], 1, 1)
        physical_count = groups[0] * local_size[0]
        if physical_count > _MAX_INVOCATIONS_V1:
            raise TypedIRInterpreterErrorV1("invocation budget exhausted")
        physical = tuple(range(physical_count))
        active = tuple(range(count))
        padded = tuple(range(count, physical_count))
        for invocation in physical:
            budget.tick()
            if invocation >= count:  # exact pre-access guard
                continue
            env = dict(parameters)
            env[loop.index.id] = _normal(invocation, loop.index.type)
            machine.body(loop.body, env)

    output = tuple((rid.value, bytes(buffers[rid])) for rid, _ in resources)
    return TypedIRExecutionV1(
        "relativity.typed-ir-interpreter/v1", entry.id.value, local_size, groups,
        physical, active, padded, output,
    )


__all__ = ("TypedIRInterpreterErrorV1", "TypedIRExecutionV1", "execute_typed_ir_entry_v1")
