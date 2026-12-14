"""Private immutable logical LayoutIR-v1 sidecar and domain resolver.

Slices 1-2 contain logical identity, bounded domains, resolved extents, zero
payload semantics, and checked u64 arithmetic only.  They deliberately contain
no storage, mapping, physical-buffer, layout-request, execution, ResourceModel,
or backend concepts.  Field element types remain authoritative in TypedIR.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass

from . import _ir_model as M
from ._ir_dump import dump_module as dump_typed_ir_module
from ._ir_validation import validate_module as validate_typed_ir_module

_SCHEMA = "relativity.layout-ir/v1"
_U64_MAX = 2**64 - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_SUPPORTED_FIELD_ELEMENTS = (M.I32, M.U32, M.F32, M.VEC2, M.VEC3, M.VEC4)


@dataclass(frozen=True, slots=True)
class StaticExtentV1:
    value: int


@dataclass(frozen=True, slots=True)
class EntryParameterExtentV1:
    entry_id: M.EntryId
    parameter_id: M.SymbolId


@dataclass(frozen=True, slots=True)
class IndexDomainV1:
    id: str
    extent_source: StaticExtentV1 | EntryParameterExtentV1
    upper_bound: int


@dataclass(frozen=True, slots=True)
class FieldBundleV1:
    id: str
    domain_id: str
    members: tuple[tuple[str, M.ResourceId], ...]


@dataclass(frozen=True, slots=True)
class StandaloneFieldV1:
    resource_id: M.ResourceId
    domain_id: str


@dataclass(frozen=True, slots=True)
class LayoutIRModuleV1:
    schema: str
    typed_ir_sha256: str
    domains: tuple[IndexDomainV1, ...]
    bundles: tuple[FieldBundleV1, ...]
    standalone_fields: tuple[StandaloneFieldV1, ...]
    hierarchy_schemas: tuple[()]  # Slice 1 requires the exact empty tuple.


@dataclass(frozen=True, slots=True)
class LayoutIRDiagnosticV1:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class ZeroExtentSemanticsV1:
    """Logical zero-payload fact plus requirements on deferred operations."""

    domain_id: str
    logical_field_resource_ids: tuple[M.ResourceId, ...]
    logical_payload_bytes: int
    allocation_noop_required: bool
    pack_noop_required: bool
    compute_noop_required: bool
    reorder_noop_required: bool
    unpack_noop_required: bool
    runtime_identity_claimed: bool
    dispatch_claimed: bool


@dataclass(frozen=True, slots=True)
class ResolvedLayoutDomainsV1:
    """Immutable logical domain resolution; it is not a physical layout plan."""

    schema: str
    entry_id: M.EntryId
    domain_ids: tuple[str, ...]
    extents: tuple[int, ...]
    typed_ir_sha256: str
    layout_ir_sha256: str
    runtime_parameters_sha256: str
    resolution_sha256: str
    zero_extent_semantics: tuple[ZeroExtentSemanticsV1, ...]


class LayoutIRDumpError(ValueError):
    """Raised when an invalid LayoutIR sidecar is requested for dumping."""


class LayoutIRResolutionErrorV1(ValueError):
    """Fail-closed structured resolver failure with no partial result."""

    def __init__(self, diagnostics: tuple[LayoutIRDiagnosticV1, ...]):
        self.diagnostics = diagnostics
        first = diagnostics[0]
        super().__init__(f"{first.code}: {first.message}")


_LAYOUT_RECORDS = (
    StaticExtentV1,
    EntryParameterExtentV1,
    IndexDomainV1,
    FieldBundleV1,
    StandaloneFieldV1,
    LayoutIRModuleV1,
)
_REFERENCE_RECORDS = (M.ResourceId, M.EntryId, M.SymbolId)
_GRAPH_RECORDS = _LAYOUT_RECORDS + _REFERENCE_RECORDS


def _diagnostic(code: str, message: str) -> LayoutIRDiagnosticV1:
    return LayoutIRDiagnosticV1(code, message)


def _stable_name(value: object) -> bool:
    return type(value) is str and bool(value) and "\x00" not in value


def _u64(value: object) -> bool:
    return type(value) is int and 0 <= value <= _U64_MAX


def _check_exact_graph(root: object) -> tuple[LayoutIRDiagnosticV1, ...]:
    """Reject non-exact, mutable, cyclic, or record-aliased sidecar trees."""
    diagnostics: list[LayoutIRDiagnosticV1] = []
    active: set[int] = set()
    owned_records: set[int] = set()

    def walk(value: object, path: str) -> None:
        if diagnostics:
            return
        if type(value) in (str, int, type(None)):
            return
        if type(value) is tuple:
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]")
            return
        if type(value) in _GRAPH_RECORDS:
            identity = id(value)
            if identity in active:
                diagnostics.append(_diagnostic("LAY001", f"cyclic record at {path}"))
                return
            if identity in owned_records:
                diagnostics.append(_diagnostic("LAY001", f"aliased record at {path}"))
                return
            params = getattr(type(value), "__dataclass_params__", None)
            if params is None or not params.frozen or not hasattr(type(value), "__slots__"):
                diagnostics.append(_diagnostic("LAY001", f"mutable record at {path}"))
                return
            active.add(identity)
            owned_records.add(identity)
            for field in dataclasses.fields(value):
                walk(getattr(value, field.name), f"{path}.{field.name}")
            active.remove(identity)
            return
        diagnostics.append(_diagnostic(
            "LAY001", f"unsupported or mutable object at {path}: {type(value).__name__}"))

    try:
        if type(root) is not LayoutIRModuleV1:
            return (_diagnostic("LAY001", "root must be exact LayoutIRModuleV1"),)
        walk(root, "$")
    except Exception as exc:  # hostile values must fail closed, including throwing accessors
        return (_diagnostic("LAY001", f"sidecar validation failed closed: {type(exc).__name__}"),)
    return tuple(diagnostics)


def _typed_ir_identity(typed_ir: object) -> tuple[str | None, tuple[LayoutIRDiagnosticV1, ...]]:
    if type(typed_ir) is not M.IRModule:
        return None, (_diagnostic("LAY004", "TypedIR must be an exact separately validated IRModule"),)
    try:
        typed_diagnostics = validate_typed_ir_module(typed_ir)
        if typed_diagnostics:
            return None, (_diagnostic("LAY004", "TypedIR must validate independently before LayoutIR"),)
        canonical = dump_typed_ir_module(typed_ir)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest(), ()
    except Exception as exc:
        return None, (_diagnostic(
            "LAY004", f"TypedIR identity failed closed: {type(exc).__name__}"),)


def validate_layout_ir_v1(
    module: object, typed_ir: object
) -> tuple[LayoutIRDiagnosticV1, ...]:
    """Validate a Slice-1 sidecar against a separate exact validated TypedIR."""
    graph_diagnostics = _check_exact_graph(module)
    if graph_diagnostics:
        return graph_diagnostics

    # The exact-root check above narrows this without trusting duck typing.
    assert type(module) is LayoutIRModuleV1
    typed_digest, typed_diagnostics = _typed_ir_identity(typed_ir)
    if typed_diagnostics:
        return typed_diagnostics
    assert type(typed_ir) is M.IRModule and typed_digest is not None

    if type(module.schema) is not str or module.schema != _SCHEMA:
        return (_diagnostic("LAY001", "unsupported LayoutIR schema"),)
    if type(module.hierarchy_schemas) is not tuple or module.hierarchy_schemas != ():
        return (_diagnostic("LAY001", "hierarchy_schemas must be empty in Slice 1"),)
    if type(module.typed_ir_sha256) is not str or not _SHA256_RE.fullmatch(module.typed_ir_sha256):
        return (_diagnostic("LAY001", "typed_ir_sha256 must be exact lowercase SHA-256"),)
    if module.typed_ir_sha256 != typed_digest:
        return (_diagnostic("LAY002", "TypedIR canonical dump SHA-256 mismatch"),)

    diagnostics: list[LayoutIRDiagnosticV1] = []

    domain_ids: list[str] = []
    for domain in module.domains:
        if not _stable_name(domain.id):
            diagnostics.append(_diagnostic("LAY004", "domain id must be stable, nonempty, and NUL-free"))
        domain_ids.append(domain.id)
        if not _u64(domain.upper_bound):
            diagnostics.append(_diagnostic("LAY001", "domain upper_bound must be an exact nonnegative u64"))
            continue
        source = domain.extent_source
        if type(source) is StaticExtentV1:
            if not _u64(source.value) or source.value > domain.upper_bound:
                diagnostics.append(_diagnostic("LAY004", "static extent must be a nonnegative u64 within upper_bound"))
        elif type(source) is EntryParameterExtentV1:
            entry = next((item for item in typed_ir.entries if item.id == source.entry_id), None)
            parameter = (next((item for item in entry.parameters if item.id == source.parameter_id), None)
                         if entry is not None else None)
            if domain.upper_bound > 2**31 - 1:
                diagnostics.append(_diagnostic(
                    "LAY004", "i32 entry extent upper_bound cannot exceed 2147483647"))
            if (entry is None or parameter is None or parameter.kind is not M.SymbolKind.PARAMETER or
                    parameter.type != M.I32 or source.parameter_id not in {item.id for item in entry.parameters}):
                diagnostics.append(_diagnostic(
                    "LAY004", "entry extent must reference an exact i32 parameter of the selected entry"))
        else:  # exact graph normally makes this unreachable
            diagnostics.append(_diagnostic("LAY004", "unsupported extent source"))
    if len(domain_ids) != len(set(domain_ids)):
        diagnostics.append(_diagnostic("LAY004", "duplicate domain id"))
    known_domains = set(domain_ids)

    bundle_ids: list[str] = []
    selected: list[M.ResourceId] = []
    for bundle in module.bundles:
        if not _stable_name(bundle.id):
            diagnostics.append(_diagnostic("LAY001", "bundle id must be stable, nonempty, and NUL-free"))
        bundle_ids.append(bundle.id)
        if bundle.domain_id not in known_domains:
            diagnostics.append(_diagnostic("LAY004", "bundle references an unknown domain"))
        member_names: list[str] = []
        if type(bundle.members) is not tuple or not bundle.members:
            diagnostics.append(_diagnostic("LAY001", "bundle members must be a nonempty exact tuple"))
        for member in bundle.members:
            if (type(member) is not tuple or len(member) != 2 or
                    type(member[0]) is not str or type(member[1]) is not M.ResourceId):
                diagnostics.append(_diagnostic("LAY001", "bundle member must be exact (name, ResourceId) tuple"))
                continue
            name, resource_id = member
            if not _stable_name(name):
                diagnostics.append(_diagnostic("LAY001", "bundle member name must be stable, nonempty, and NUL-free"))
            member_names.append(name)
            selected.append(resource_id)
        if len(member_names) != len(set(member_names)):
            diagnostics.append(_diagnostic("LAY001", "bundle member names must be unique within the bundle"))
    if len(bundle_ids) != len(set(bundle_ids)):
        diagnostics.append(_diagnostic("LAY001", "duplicate bundle id"))

    for standalone in module.standalone_fields:
        if standalone.domain_id not in known_domains:
            diagnostics.append(_diagnostic("LAY004", "standalone field references an unknown domain"))
        selected.append(standalone.resource_id)

    resources = {resource.id: resource for resource in typed_ir.resources}
    for resource_id in selected:
        resource = resources.get(resource_id)
        if resource is None or resource.kind is not M.ResourceKind.FIELD:
            diagnostics.append(_diagnostic("LAY003", "unknown or non-FIELD selected resource"))
        elif (resource.type.kind is not M.TypeKind.BUFFER or resource.type.rank != 1 or
              resource.type.element not in _SUPPORTED_FIELD_ELEMENTS):
            diagnostics.append(_diagnostic("LAY004", "unsupported logical FIELD element type"))

    field_ids = tuple(resource.id for resource in typed_ir.resources
                      if resource.kind is M.ResourceKind.FIELD)
    if len(selected) != len(set(selected)):
        diagnostics.append(_diagnostic("LAY003", "FIELD resource is assigned more than once"))
    if set(selected) != set(field_ids):
        diagnostics.append(_diagnostic("LAY003", "every TypedIR FIELD must be assigned exactly once"))

    return tuple(diagnostics)


def _plain(value: object) -> object:
    if dataclasses.is_dataclass(value) and type(value) in _GRAPH_RECORDS:
        result: dict[str, object] = {"kind": type(value).__name__}
        for field in dataclasses.fields(value):
            result[field.name] = _plain(getattr(value, field.name))
        return result
    if type(value) is tuple:
        return [_plain(child) for child in value]
    if type(value) in (str, int, type(None)):
        return value
    raise TypeError(f"noncanonical LayoutIR dump value: {type(value).__name__}")


def dump_layout_ir_v1(module: object, typed_ir: object) -> str:
    """Return canonical sorted ASCII JSON plus one LF for a valid sidecar."""
    diagnostics = validate_layout_ir_v1(module, typed_ir)
    if diagnostics:
        first = diagnostics[0]
        raise LayoutIRDumpError(f"{first.code}: {first.message}")
    text = json.dumps(_plain(module), ensure_ascii=True, allow_nan=False,
                      sort_keys=True, separators=(",", ":"))
    return text + "\n"


def _resolution_failure(code: str, message: str) -> None:
    raise LayoutIRResolutionErrorV1((_diagnostic(code, message),))


def _checked_u64_operand_v1(value: object, field: str) -> int:
    if type(value) is not int:
        _resolution_failure("LAY001", f"{field} must be an exact int")
    if value < 0 or value > _U64_MAX:
        _resolution_failure("LAY005", f"{field} is outside nonnegative u64")
    return value


def _checked_u64_add_v1(left: object, right: object) -> int:
    """Add exact u64 operands, rejecting overflow before constructing a result."""
    a = _checked_u64_operand_v1(left, "left add operand")
    b = _checked_u64_operand_v1(right, "right add operand")
    if b > _U64_MAX - a:
        _resolution_failure("LAY005", "u64 addition overflow")
    return a + b


def _checked_u64_mul_v1(left: object, right: object) -> int:
    """Multiply exact u64 operands, rejecting overflow before multiplication."""
    a = _checked_u64_operand_v1(left, "left multiply operand")
    b = _checked_u64_operand_v1(right, "right multiply operand")
    if a != 0 and b > _U64_MAX // a:
        _resolution_failure("LAY005", "u64 multiplication overflow")
    return a * b


def _checked_u64_align_up_v1(value: object, alignment: object) -> int:
    """Align an exact u64 to an exact positive power of two without overflow."""
    number = _checked_u64_operand_v1(value, "alignment value")
    boundary = _checked_u64_operand_v1(alignment, "alignment")
    if boundary == 0 or boundary & (boundary - 1):
        _resolution_failure("LAY005", "alignment must be a positive power of two")
    remainder = number % boundary
    return number if remainder == 0 else _checked_u64_add_v1(number, boundary - remainder)


def _select_owned_entry(module: M.IRModule, selector: object) -> M.Entry:
    if type(selector) is M.Entry:
        matches = tuple(entry for entry in module.entries if entry is selector)
    elif type(selector) is M.EntryId:
        matches = tuple(entry for entry in module.entries if entry.id == selector)
    elif type(selector) is str:
        matches = tuple(entry for entry in module.entries if entry.display_name == selector)
    else:
        matches = ()
    if len(matches) != 1:
        _resolution_failure("LAY004", "entry selector must identify one exact owned entry")
    return matches[0]


def _runtime_parameter_bytes(
    runtime_parameters: object, required: tuple[M.SymbolId, ...]
) -> tuple[dict[M.SymbolId, int], bytes]:
    if type(runtime_parameters) is not tuple:
        _resolution_failure("LAY001", "runtime_parameters must be an exact immutable tuple")
    values: dict[M.SymbolId, int] = {}
    plain: list[dict[str, object]] = []
    for item in runtime_parameters:
        if (type(item) is not tuple or len(item) != 2 or
                type(item[0]) is not M.SymbolId or type(item[1]) is not int):
            _resolution_failure("LAY001", "runtime parameter must be exact (SymbolId, int)")
        parameter_id, value = item
        if parameter_id in values:
            _resolution_failure("LAY004", "duplicate runtime parameter")
        values[parameter_id] = value
        plain.append({"parameter_id": parameter_id.value, "value": value})
    if tuple(values) != required:
        _resolution_failure("LAY004", "runtime parameters are missing, extra, unknown, or out of order")
    canonical = json.dumps(plain, ensure_ascii=True, allow_nan=False,
                           sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"
    return values, canonical


def resolve_layout_domains_v1(
    layout_ir: object,
    module: object,
    entry_selector: object,
    runtime_parameters: object,
) -> ResolvedLayoutDomainsV1:
    """Purely resolve logical extents for one exact selected TypedIR entry."""
    try:
        diagnostics = validate_layout_ir_v1(layout_ir, module)
        if diagnostics:
            first = diagnostics[0]
            if (first.code == "LAY004" and
                    ("static extent" in first.message or "upper_bound" in first.message)):
                _resolution_failure("LAY005", first.message)
            raise LayoutIRResolutionErrorV1(diagnostics)
        assert type(layout_ir) is LayoutIRModuleV1 and type(module) is M.IRModule
        entry = _select_owned_entry(module, entry_selector)
        required = tuple(dict.fromkeys(
            domain.extent_source.parameter_id
            for domain in layout_ir.domains
            if type(domain.extent_source) is EntryParameterExtentV1
        ))
        values, runtime_bytes = _runtime_parameter_bytes(runtime_parameters, required)
        extents: list[int] = []
        for domain in layout_ir.domains:
            source = domain.extent_source
            if type(source) is StaticExtentV1:
                extent = source.value
            else:
                assert type(source) is EntryParameterExtentV1
                if source.entry_id != entry.id:
                    _resolution_failure("LAY004", "extent parameter is not owned by selected entry")
                extent = values[source.parameter_id]
                if type(extent) is not int:
                    _resolution_failure("LAY001", "runtime extent must be an exact int")
                if extent < 0 or extent > domain.upper_bound or extent > 2**31 - 1:
                    _resolution_failure("LAY005", "runtime extent is negative or exceeds its declared bound")
            extents.append(extent)

        typed_bytes = dump_typed_ir_module(module).encode("utf-8")
        layout_bytes = dump_layout_ir_v1(layout_ir, module).encode("ascii")
        typed_sha = hashlib.sha256(typed_bytes).hexdigest()
        layout_sha = hashlib.sha256(layout_bytes).hexdigest()
        runtime_sha = hashlib.sha256(runtime_bytes).hexdigest()
        resolution_bytes = json.dumps({
            "domain_ids": [domain.id for domain in layout_ir.domains],
            "entry_id": entry.id.value,
            "extents": extents,
            "layout_ir_sha256": layout_sha,
            "runtime_parameters_sha256": runtime_sha,
            "schema": "relativity.layout-domains/v1",
            "typed_ir_sha256": typed_sha,
        }, ensure_ascii=True, allow_nan=False, sort_keys=True,
            separators=(",", ":")).encode("ascii") + b"\n"
        resources_by_domain: dict[str, list[M.ResourceId]] = {
            domain.id: [] for domain in layout_ir.domains
        }
        for bundle in layout_ir.bundles:
            resources_by_domain[bundle.domain_id].extend(
                resource_id for _, resource_id in bundle.members
            )
        for standalone in layout_ir.standalone_fields:
            resources_by_domain[standalone.domain_id].append(standalone.resource_id)
        zero_semantics = tuple(
            ZeroExtentSemanticsV1(
                domain.id,
                tuple(M.ResourceId(item.value) for item in resources_by_domain[domain.id]),
                0,
                True, True, True, True, True,
                False, False,
            )
            for domain, extent in zip(layout_ir.domains, extents)
            if extent == 0
        )
        return ResolvedLayoutDomainsV1(
            "relativity.layout-domains/v1", entry.id,
            tuple(domain.id for domain in layout_ir.domains), tuple(extents),
            typed_sha, layout_sha, runtime_sha,
            hashlib.sha256(resolution_bytes).hexdigest(),
            zero_semantics,
        )
    except LayoutIRResolutionErrorV1:
        raise
    except Exception:
        _resolution_failure("LAY001", "domain resolution failed closed")


__all__ = (
    "EntryParameterExtentV1",
    "FieldBundleV1",
    "IndexDomainV1",
    "LayoutIRDiagnosticV1",
    "LayoutIRDumpError",
    "LayoutIRModuleV1",
    "LayoutIRResolutionErrorV1",
    "ResolvedLayoutDomainsV1",
    "StandaloneFieldV1",
    "StaticExtentV1",
    "ZeroExtentSemanticsV1",
    "dump_layout_ir_v1",
    "resolve_layout_domains_v1",
    "validate_layout_ir_v1",
)
