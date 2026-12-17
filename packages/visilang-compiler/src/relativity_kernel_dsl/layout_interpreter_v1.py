"""Independent physical-byte interpreter for LayoutIR-v1 headless Slice 6.

The interpreter consumes public logical sidecar and physical plan records, but
imports neither the host packer nor the independent decoder.  It evaluates the
selected TypedIR operations directly and resolves every Load/Store through the
physical access metadata.  It makes no backend or native-execution claim.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import struct
from types import MappingProxyType

from . import _ir_model as M
from ._ir_validation import validate_module
from .layout_ir_v1 import (
    LayoutIRDiagnosticV1,
    LayoutIRModuleV1,
    ResolvedLayoutDomainsV1,
    validate_layout_ir_v1,
)
from .layout_physical_plan_v1 import (
    BundleLayoutRequestV1,
    PhysicalAccessPlanV1,
    PhysicalLayoutPlanV1,
    StandaloneLayoutRequestV1,
    validate_physical_layout_v1,
)

_MAX_INVOCATIONS_V1 = 65536
_MAX_STEPS_V1 = 1_000_000
_LANES = {M.TypeKind.VEC2: 2, M.TypeKind.VEC3: 3, M.TypeKind.VEC4: 4}


@dataclass(frozen=True, slots=True)
class ExecutionEvidenceV1:
    schema: str
    entry_id: str
    typed_ir_sha256: str
    layout_ir_sha256: str
    resolution_sha256: str
    layout_id: str
    active_invocations: tuple[int, ...]
    steps: int
    input_buffer_sha256: tuple[tuple[str, str], ...]
    output_buffer_sha256: tuple[tuple[str, str], ...]
    input_sha256: str
    output_sha256: str
    canaries_preserved: bool
    padding_zero_before: bool
    padding_zero_after: bool
    claim: str = "headless LayoutIR interpreter parity only"
    direct_native_executed: bool = False
    native_execution_verified: bool = False

    def __post_init__(self) -> None:
        if (self.schema != "relativity.layout-execution-evidence/v1" or
                self.claim != "headless LayoutIR interpreter parity only" or
                self.direct_native_executed is not False or
                self.native_execution_verified is not False or
                type(self.steps) is not int or self.steps < 0 or
                type(self.canaries_preserved) is not bool or
                type(self.padding_zero_before) is not bool or
                type(self.padding_zero_after) is not bool):
            raise ValueError("invalid LayoutIR execution evidence")


class LayoutInterpreterErrorV1(ValueError):
    """Fail-closed interpreter error carrying one LayoutIR diagnostic."""

    def __init__(self, diagnostics: tuple[LayoutIRDiagnosticV1, ...]):
        self.diagnostics = diagnostics
        first = diagnostics[0]
        super().__init__(f"{first.code}: {first.message}")


def _diag(code: str, message: str) -> LayoutIRDiagnosticV1:
    return LayoutIRDiagnosticV1(code, message)


def _fail(message: str, code: str = "LAY011") -> None:
    raise LayoutInterpreterErrorV1((_diag(code, message),))


def _round_f32_v1(value: object) -> float:
    """Round exactly once to finite IEEE-754 binary32."""
    try:
        result = struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except (TypeError, ValueError, OverflowError, struct.error) as exc:
        _fail("binary32 conversion failed")
        raise AssertionError from exc
    if not math.isfinite(result):
        _fail("nonfinite binary32 is outside the headless subset")
    return result


def _hashes(plan: PhysicalLayoutPlanV1, values: dict[str, bytes]) -> tuple[tuple[str, str], ...]:
    return tuple((item.id, hashlib.sha256(values[item.id]).hexdigest()) for item in plan.buffers)


def _aggregate_hash(items: tuple[tuple[str, str], ...]) -> str:
    digest = hashlib.sha256()
    for buffer_id, value_hash in items:
        encoded = buffer_id.encode("utf-8")
        digest.update(struct.pack("<Q", len(encoded)))
        digest.update(encoded)
        digest.update(bytes.fromhex(value_hash))
    return digest.hexdigest()


def _select_entry(module: M.IRModule, selector: object) -> M.Entry:
    if type(selector) is M.EntryId:
        matches = tuple(item for item in module.entries if item.id == selector)
    elif type(selector) is str:
        matches = tuple(item for item in module.entries if item.display_name == selector)
    else:
        _fail("entry selector must be exact EntryId or str")
    if len(matches) != 1:
        _fail("selected entry is missing or ambiguous")
    return matches[0]


def _requests_from_public_plan(layout: LayoutIRModuleV1,
                               plan: PhysicalLayoutPlanV1) -> tuple[object, ...]:
    by_access = {item.resource_id: item for item in plan.accesses}
    by_buffer = {item.id: item for item in plan.buffers}
    requests: list[object] = []
    for bundle in layout.bundles:
        ids = tuple(resource_id for _, resource_id in bundle.members)
        if any(rid not in by_access for rid in ids):
            _fail("physical plan omits a bundle member access")
        buffer_ids = tuple(by_access[rid].buffer_id for rid in ids)
        if any(buffer_id not in by_buffer for buffer_id in buffer_ids):
            _fail("physical access names an unknown buffer")
        layouts = tuple(by_buffer[buffer_id].layout for buffer_id in buffer_ids)
        if len(set(buffer_ids)) == 1 and len(set(layouts)) == 1 and layouts[0] in (
                "AOS", "MORTON_AOS"):
            name = layouts[0]
        elif (len(set(buffer_ids)) == len(ids) and len(set(layouts)) == 1 and
              layouts[0] in ("SOA", "MORTON_SOA")):
            name = layouts[0]
        else:
            _fail("physical bundle mapping is not canonical")
        requests.append(BundleLayoutRequestV1(bundle.id, name))
    requests.extend(StandaloneLayoutRequestV1(item.resource_id, "DENSE")
                    for item in layout.standalone_fields)
    return tuple(requests)


def _layout_id(plan: PhysicalLayoutPlanV1) -> str:
    names = tuple(item.layout for item in plan.buffers if item.layout != "PERMUTATION_U32")
    unique = set(names)
    if len(unique) != 1:
        _fail("execution requires one selected physical layout")
    value = next(iter(unique))
    if value not in {"DENSE", "SOA", "AOS", "MORTON_SOA", "MORTON_AOS"}:
        _fail("execution layout is unsupported")
    return value


def _validate_padding(plan: PhysicalLayoutPlanV1, data: dict[str, bytes]) -> bool:
    for buffer_plan in plan.buffers:
        record = buffer_plan.record_layout
        if record is None:
            continue
        raw = data[buffer_plan.id]
        for index in range(buffer_plan.extent):
            base = index * record.stride
            for span in record.padding:
                start = base + span.offset
                end = start + span.size
                if start < base or end > base + record.stride or end > len(raw) or any(raw[start:end]):
                    return False
    for access in plan.accesses:
        raw = data[access.buffer_id]
        for physical in range(access.logical_extent):
            start = access.base_offset + physical * access.element_stride + access.payload_size
            end = access.base_offset + physical * access.element_stride + access.slot_size
            if start < 0 or end < start or end > len(raw) or any(raw[start:end]):
                return False
    return True


def _logical_to_physical_v1(access: PhysicalAccessPlanV1, logical_index: int,
                            buffers: dict[str, bytes], keys: object) -> int:
    permutation = access.permutation
    if permutation is None:
        return logical_index
    n = access.logical_extent
    if (type(keys) is not tuple or len(keys) != n or any(
            type(item) is not int or item < 0 or item > 0xFFFFFFFF for item in keys)):
        _fail("Morton execution requires exact bound u32 keys")
    raw_l2p = buffers.get(permutation.logical_to_physical_buffer_id)
    raw_p2l = buffers.get(permutation.physical_to_logical_buffer_id)
    if raw_l2p is None or raw_p2l is None or len(raw_l2p) != 4 * n or len(raw_p2l) != 4 * n:
        _fail("Morton permutation metadata is missing")
    l2p = struct.unpack("<" + "I" * n, raw_l2p) if n else ()
    p2l = struct.unpack("<" + "I" * n, raw_p2l) if n else ()
    expected_p2l = tuple(sorted(range(n), key=lambda i: (keys[i], i)))
    inverse = [0] * n
    for physical, logical in enumerate(expected_p2l):
        inverse[logical] = physical
    expected_l2p = tuple(inverse)
    if (tuple(l2p) != expected_l2p or tuple(p2l) != expected_p2l or
            tuple(l2p) != permutation.logical_to_physical or
            tuple(p2l) != permutation.physical_to_logical):
        _fail("Morton permutation metadata is malformed or stale")
    return l2p[logical_index]


def _physical_address_v1(access: PhysicalAccessPlanV1, logical_index: object,
                         buffers: dict[str, bytes], keys: object) -> int:
    if type(access) is not PhysicalAccessPlanV1 or type(logical_index) is not int:
        _fail("physical access and logical index must have exact types")
    if logical_index < 0 or logical_index >= access.logical_extent:
        _fail("logical resource bounds check failed")
    physical = _logical_to_physical_v1(access, logical_index, buffers, keys)
    if type(physical) is not int or physical < 0 or physical >= access.logical_extent:
        _fail("physical permutation index is out of bounds")
    offset = access.base_offset + physical * access.element_stride
    raw = buffers.get(access.buffer_id)
    if (raw is None or offset < 0 or offset + access.payload_size > len(raw) or
            offset + access.slot_size > len(raw)):
        _fail("physical payload address exceeds exact buffer capacity")
    return offset


def _decode_value(kind: M.TypeKind, raw: bytes) -> object:
    if kind is M.TypeKind.I32 and len(raw) == 4:
        return struct.unpack("<i", raw)[0]
    if kind is M.TypeKind.U32 and len(raw) == 4:
        return struct.unpack("<I", raw)[0]
    width = {M.TypeKind.F32: 1, **_LANES}.get(kind)
    if width is None or len(raw) != 4 * width:
        _fail("physical payload type or size is noncanonical")
    values = tuple(_round_f32_v1(item) for item in struct.unpack("<" + "f" * width, raw))
    return values[0] if width == 1 else values


def _encode_value(kind: M.TypeKind, value: object) -> bytes:
    if kind is M.TypeKind.I32:
        if type(value) is not int or value < -(2**31) or value > 2**31 - 1:
            _fail("invalid i32 store value")
        return struct.pack("<i", value)
    if kind is M.TypeKind.U32:
        if type(value) is not int or value < 0 or value > 0xFFFFFFFF:
            _fail("invalid u32 store value")
        return struct.pack("<I", value)
    width = {M.TypeKind.F32: 1, **_LANES}.get(kind)
    parts = (value,) if width == 1 else value
    if width is None or type(parts) is not tuple or len(parts) != width:
        _fail("invalid floating store value")
    rounded = tuple(_round_f32_v1(item) for item in parts)
    return struct.pack("<" + "f" * width, *rounded)


class _Budget:
    def __init__(self, maximum: int):
        self.maximum = maximum
        self.steps = 0

    def tick(self) -> None:
        self.steps += 1
        if self.steps > self.maximum:
            _fail("execution step budget exhausted")


class _Machine:
    def __init__(self, module: M.IRModule, plan: PhysicalLayoutPlanV1,
                 buffers: dict[str, bytearray], immutable_buffers: dict[str, bytes],
                 keys: object, budget: _Budget):
        self.resources = {item.id: item for item in module.resources}
        self.accesses = {item.resource_id: item for item in plan.accesses}
        self.buffers = buffers
        self.address_view = immutable_buffers
        self.keys = keys
        self.budget = budget
        self.write_counts: dict[tuple[M.ResourceId, int], int] = {}

    def load(self, resource_id: M.ResourceId, index: int):
        access = self.accesses.get(resource_id)
        declaration = self.resources.get(resource_id)
        if access is None or declaration is None or declaration.type.element is None:
            _fail("Load has no projected physical access")
        current = {key: bytes(value) for key, value in self.buffers.items()}
        offset = _physical_address_v1(access, index, current, self.keys)
        raw = bytes(self.buffers[access.buffer_id][offset:offset + access.payload_size])
        return _decode_value(declaration.type.element.kind, raw)

    def store(self, resource_id: M.ResourceId, index: int, value: object) -> None:
        access = self.accesses.get(resource_id)
        declaration = self.resources.get(resource_id)
        if access is None or declaration is None or declaration.type.element is None:
            _fail("Store has no projected physical access")
        current = {key: bytes(item) for key, item in self.buffers.items()}
        offset = _physical_address_v1(access, index, current, self.keys)
        payload = _encode_value(declaration.type.element.kind, value)
        if len(payload) != access.payload_size:
            _fail("Store payload does not match projected access")
        self.buffers[access.buffer_id][offset:offset + len(payload)] = payload
        key = (resource_id, index)
        self.write_counts[key] = self.write_counts.get(key, 0) + 1

    def expr(self, expr: object, env: dict[M.SymbolId, object]):
        self.budget.tick()
        kind = type(expr)
        if kind is M.Constant:
            if expr.type is M.F32:
                return _round_f32_v1(float(expr.literal))
            if expr.type in (M.I32, M.U32):
                return int(expr.literal.rstrip("uU"), 0)
            _fail("constant type is outside Slice 6 subset")
        if kind is M.ValueRef:
            if expr.symbol not in env:
                _fail("undefined TypedIR symbol")
            value = env[expr.symbol]
            if expr.type is M.F32:
                return _round_f32_v1(value)
            if expr.type in (M.VEC2, M.VEC3, M.VEC4):
                return tuple(_round_f32_v1(item) for item in value)
            return value
        if kind is M.Load:
            index = self.expr(expr.index, env)
            return self.load(expr.resource, index)
        if kind is M.Binary:
            left = self.expr(expr.left, env)
            right = self.expr(expr.right, env)
            if expr.operator != "+":
                _fail("binary operation is outside Slice 6 subset")
            if type(left) is tuple and type(right) is tuple and len(left) == len(right):
                return tuple(_round_f32_v1(a + b) for a, b in zip(left, right))
            if type(left) in (int, float) and type(right) in (int, float):
                value = left + right
                return _round_f32_v1(value) if expr.type is M.F32 else value
            _fail("binary operands are outside Slice 6 subset")
        if kind is M.Construct:
            lanes: list[float] = []
            for child in expr.values:
                value = self.expr(child, env)
                lanes.extend(value if type(value) is tuple else (value,))
            width = _LANES.get(expr.type.kind)
            if width is None or len(lanes) != width:
                _fail("vector constructor width is invalid")
            return tuple(_round_f32_v1(item) for item in lanes)
        if kind is M.Cast:
            value = self.expr(expr.value, env)
            if expr.type is M.I32:
                return int(value)
            if expr.type is M.U32:
                return int(value) & 0xFFFFFFFF
            if expr.type is M.F32:
                return _round_f32_v1(value)
            _fail("cast is outside Slice 6 subset")
        _fail("expression is outside Slice 6 subset")

    def body(self, body: tuple[object, ...], env: dict[M.SymbolId, object]) -> None:
        for operation in body:
            self.budget.tick()
            if type(operation) is M.Store:
                value = self.expr(operation.value, env)
                index = self.expr(operation.index, env)
                if operation.operator is not None:
                    _fail("compound Store is outside Slice 6 subset")
                self.store(operation.resource, index, value)
            elif type(operation) is M.Let:
                env[operation.symbol.id] = self.expr(operation.value, env)
            elif type(operation) is M.Evaluate:
                self.expr(operation.value, env)
            else:
                _fail("operation is outside Slice 6 subset")


def _store_resources(body: tuple[object, ...]) -> tuple[M.ResourceId, ...]:
    result: list[M.ResourceId] = []
    for operation in body:
        if type(operation) is M.Store:
            result.append(operation.resource)
        elif type(operation) in (M.If, M.SerialFor, M.ParallelFor):
            children = operation.body if hasattr(operation, "body") else operation.then_body + operation.else_body
            result.extend(_store_resources(children))
    return tuple(result)


def _preflight(module: object, layout: object, resolved: object, plan: object,
               selector: object, parameters: object, buffers: object, keys: object,
               max_steps: object):
    if (type(module) is not M.IRModule or type(layout) is not LayoutIRModuleV1 or
            type(resolved) is not ResolvedLayoutDomainsV1 or
            type(plan) is not PhysicalLayoutPlanV1):
        _fail("interpreter inputs must be exact canonical records")
    diagnostics = validate_layout_ir_v1(layout, module)
    if diagnostics:
        _fail("logical sidecar or TypedIR binding is stale")
    if validate_module(module):
        _fail("TypedIR module is invalid")
    requests = _requests_from_public_plan(layout, plan)
    diagnostics = validate_physical_layout_v1(plan, module, layout, resolved, requests, keys)
    if diagnostics:
        _fail("physical plan, sidecar, module, or resolution mapping is stale")
    entry = _select_entry(module, selector)
    if (entry.id != resolved.entry_id or type(entry.protocol) is not M.ComputeProtocol or
            entry.protocol.local_size != (64, 1, 1) or len(entry.body) != 1 or
            type(entry.body[0]) is not M.ParallelFor):
        _fail("entry is not the canonical race-free compute shape")
    loop = entry.body[0]
    if (type(parameters) is not tuple or len(parameters) != len(entry.parameters) or
            type(parameters[0]) is not int or parameters[0] < 0):
        _fail("runtime parameters do not match the selected entry")
    n = parameters[0]
    if (len(resolved.extents) != 1 or resolved.extents[0] != n or n > _MAX_INVOCATIONS_V1 or
            any(access.logical_extent != n for access in plan.accesses)):
        _fail("runtime extent is stale, inconsistent, or over budget")
    if type(max_steps) is not int or max_steps < 0 or max_steps > _MAX_STEPS_V1:
        _fail("max_steps must be an exact bounded integer")
    if type(buffers) is not MappingProxyType:
        _fail("physical buffers must be an immutable mapping proxy")
    try:
        supplied_keys = tuple(buffers.keys())
    except Exception:
        _fail("physical buffer mapping failed closed")
    expected_keys = tuple(item.id for item in plan.buffers)
    if (len(supplied_keys) != len(expected_keys) or set(supplied_keys) != set(expected_keys) or
            any(type(key) is not str for key in supplied_keys)):
        _fail("physical buffers are missing, extra, or malformed")
    copied: dict[str, bytes] = {}
    for buffer_plan in plan.buffers:
        raw = buffers[buffer_plan.id]
        if type(raw) is not bytes or len(raw) != buffer_plan.capacity_bytes:
            _fail("physical buffer type or capacity is malformed")
        copied[buffer_plan.id] = raw
    if not _validate_padding(plan, copied):
        _fail("nonzero or malformed physical padding before execution")
    accesses = {item.resource_id: item for item in plan.accesses}
    if len(accesses) != len(plan.accesses) or tuple(plan.logical_resource_order) != tuple(entry.resource_order):
        _fail("projected physical access mapping is missing, duplicate, or stale")
    stores = _store_resources(loop.body)
    if len(stores) != 1 or stores[0] not in accesses:
        _fail("race-free proof requires one physically projected Store")
    # Conservative proof for this vertical slice: every direct access index must be
    # exactly the ParallelFor invocation symbol (casts are not needed by the fixture).
    def check_expr(expr: object) -> None:
        if type(expr) is M.Load and not (type(expr.index) is M.ValueRef and expr.index.symbol == loop.index.id):
            _fail("race-free proof rejected Load index")
        for name in ("operand", "left", "right", "value", "base", "index"):
            child = getattr(expr, name, None)
            if child is not None and child is not expr:
                check_expr(child)
        for child in getattr(expr, "values", ()):
            check_expr(child)
    for operation in loop.body:
        if type(operation) is not M.Store or not (
                type(operation.index) is M.ValueRef and operation.index.symbol == loop.index.id):
            _fail("race-free proof rejected operation or Store index")
        check_expr(operation.value)
    return entry, loop, n, copied, stores[0], _layout_id(plan)


def execute_layout_ir_entry_v1(
    module: object,
    layout_ir: object,
    resolved: object,
    plan: object,
    entry_selector: object,
    parameter_values: object,
    buffers: object,
    u32_morton_keys: object = None,
    *,
    max_steps: int = _MAX_STEPS_V1,
) -> tuple[MappingProxyType, ExecutionEvidenceV1]:
    """Execute one race-free entry over physical bytes in ascending logical order."""
    try:
        entry, loop, n, copied, store_resource, layout_id = _preflight(
            module, layout_ir, resolved, plan, entry_selector, parameter_values,
            buffers, u32_morton_keys, max_steps,
        )
        assert type(module) is M.IRModule and type(plan) is PhysicalLayoutPlanV1
        input_hashes = _hashes(plan, copied)
        working = {key: bytearray(value) for key, value in copied.items()}
        budget = _Budget(max_steps)
        machine = _Machine(module, plan, working, copied, u32_morton_keys, budget)
        env_parameters: dict[M.SymbolId, object] = {}
        for declaration, value in zip(entry.parameters, parameter_values):
            if declaration.type is M.I32:
                if type(value) is not int or value < -(2**31) or value > 2**31 - 1:
                    _fail("invalid i32 entry parameter")
                env_parameters[declaration.id] = value
            elif declaration.type in (M.VEC2, M.VEC3, M.VEC4):
                width = _LANES[declaration.type.kind]
                if type(value) is not tuple or len(value) != width:
                    _fail("invalid vector entry parameter")
                env_parameters[declaration.id] = tuple(_round_f32_v1(item) for item in value)
            else:
                _fail("entry parameter type is outside Slice 6 subset")
        for invocation in range(n):
            budget.tick()
            env = dict(env_parameters)
            env[loop.index.id] = invocation
            machine.body(loop.body, env)
        if any(machine.write_counts.get((store_resource, index), 0) != 1 for index in range(n)):
            _fail("every in-range destination element must be written exactly once")
        if len(machine.write_counts) != n:
            _fail("out-of-range or duplicate destination write detected")
        frozen = {item.id: bytes(working[item.id]) for item in plan.buffers}
        if not _validate_padding(plan, frozen):
            _fail("physical padding changed during execution")
        writable: dict[str, set[int]] = {}
        access = next(item for item in plan.accesses if item.resource_id == store_resource)
        for logical_index in range(n):
            offset = _physical_address_v1(access, logical_index, frozen, u32_morton_keys)
            writable.setdefault(access.buffer_id, set()).update(
                range(offset, offset + access.payload_size))
        for buffer_id, before in copied.items():
            after = frozen[buffer_id]
            allowed = writable.get(buffer_id, set())
            if any(a != b and index not in allowed for index, (a, b) in enumerate(zip(before, after))):
                _fail("buffer canary, source, metadata, or padding byte changed")
        output_hashes = _hashes(plan, frozen)
        evidence = ExecutionEvidenceV1(
            "relativity.layout-execution-evidence/v1", entry.id.value,
            plan.typed_ir_sha256, plan.layout_ir_sha256, plan.resolution_sha256,
            layout_id, tuple(range(n)), budget.steps, input_hashes, output_hashes,
            _aggregate_hash(input_hashes), _aggregate_hash(output_hashes),
            True, True, True,
        )
        return MappingProxyType(frozen), evidence
    except LayoutInterpreterErrorV1:
        raise
    except Exception:
        _fail("unexpected layout interpreter failure", "LAY999")


__all__ = (
    "ExecutionEvidenceV1", "LayoutInterpreterErrorV1", "execute_layout_ir_entry_v1",
)
