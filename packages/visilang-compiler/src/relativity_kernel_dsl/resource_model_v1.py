"""Private ResourceModel-v1 immutable logical descriptor contract.

Slice 1 deliberately contains no physical bindings, allocation/handle data,
storage or visibility claims, runtime state, writer state, arenas, or adapters.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
from enum import Enum
import json


U64_MAX = (1 << 64) - 1
SCHEMA_V1 = "relativity.resource-model.logical-descriptor/v1"
RESOURCE_MODEL_DIAGNOSTIC_CODES_V1 = (
    "RM001", "RM002", "RM003", "RM004", "RM005", "RM006", "RM007",
    "RM008", "RM009", "RM010", "RM011", "RM012", "RM013", "RM014",
    "RM015", "RM016", "RM017", "RM018",
)


class DTypeV1(Enum):
    U8 = "U8"
    U32 = "U32"
    I32 = "I32"
    F32 = "F32"
    F64 = "F64"

    @property
    def byte_width(self) -> int:
        return {
            DTypeV1.U8: 1,
            DTypeV1.U32: 4,
            DTypeV1.I32: 4,
            DTypeV1.F32: 4,
            DTypeV1.F64: 8,
        }[self]


class LayoutV1(Enum):
    DENSE_ROW_MAJOR_CONTIGUOUS_V1 = "DENSE_ROW_MAJOR_CONTIGUOUS_V1"


class AccessCapabilityV1(Enum):
    READ = "READ"
    WRITE = "WRITE"
    READ_WRITE = "READ_WRITE"


class MemoryDomainV1(Enum):
    HOST = "HOST"
    GPU = "GPU"
    COPY = "COPY"


class LifetimeV1(Enum):
    TRANSIENT_NODE = "TRANSIENT_NODE"
    GRAPH = "GRAPH"
    ARENA = "ARENA"
    EXTERNAL = "EXTERNAL"


@dataclass(frozen=True, slots=True)
class ResourceModelDiagnosticV1:
    code: str
    path: str
    message: str

    def __post_init__(self) -> None:
        if type(self.code) is not str or self.code not in RESOURCE_MODEL_DIAGNOSTIC_CODES_V1:
            raise TypeError("diagnostic code must be an exact ResourceModel-v1 code")
        if type(self.path) is not str or not self.path:
            raise TypeError("diagnostic path must be an exact nonempty string")
        if type(self.message) is not str or not self.message:
            raise TypeError("diagnostic message must be an exact nonempty string")


class ResourceModelValidationErrorV1(ValueError):
    """Immutable carrier for one deterministic ResourceModel-v1 diagnostic."""

    __slots__ = ("diagnostic", "_locked")

    def __init__(self, diagnostic: ResourceModelDiagnosticV1) -> None:
        if type(diagnostic) is not ResourceModelDiagnosticV1:
            raise TypeError("diagnostic must be an exact ResourceModelDiagnosticV1")
        object.__setattr__(self, "diagnostic", diagnostic)
        ValueError.__init__(self, f"{diagnostic.code}: {diagnostic.path}: {diagnostic.message}")
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"__traceback__", "__context__", "__cause__", "__suppress_context__"}:
            ValueError.__setattr__(self, name, value)
            return
        if getattr(self, "_locked", False):
            raise FrozenInstanceError("cannot assign to frozen validation error")
        object.__setattr__(self, name, value)

    def __getattribute__(self, name: str) -> object:
        if name == "__dict__":
            raise AttributeError(name)
        return ValueError.__getattribute__(self, name)


@dataclass(frozen=True, slots=True)
class DeclarationOriginV1:
    kind: str
    source_id: str
    line: int
    column: int | None

    def __post_init__(self) -> None:
        _validate_origin(self, "origin", set(), set())


@dataclass(frozen=True, slots=True)
class ProvenanceReferenceV1:
    kind: str
    reference: str

    def __post_init__(self) -> None:
        _validate_provenance(self, "provenance", set(), set())


@dataclass(frozen=True, slots=True)
class LogicalResourceDescriptorV1:
    resource_id: str
    debug_name: str
    dtype: DTypeV1
    shape: tuple[int, ...]
    layout: LayoutV1
    access_capability: AccessCapabilityV1
    permitted_domains: tuple[MemoryDomainV1, ...]
    lifetime: LifetimeV1
    origin: DeclarationOriginV1
    provenance: ProvenanceReferenceV1

    def __post_init__(self) -> None:
        _validate_descriptor(self)

    @property
    def element_count(self) -> int:
        count, _ = _derive_size(self.shape, self.dtype)
        return count

    @property
    def logical_byte_length(self) -> int:
        _, byte_length = _derive_size(self.shape, self.dtype)
        return byte_length


def _fail(code: str, path: str, message: str) -> None:
    raise ResourceModelValidationErrorV1(ResourceModelDiagnosticV1(code, path, message))


def _exact_string(
    value: object,
    path: str,
    *,
    nonempty: bool,
    nul_free: bool,
    code: str = "RM001",
) -> None:
    if type(value) is not str:
        _fail(code, path, "must be an exact string")
    if nonempty and not value:
        _fail(code, path, "must be nonempty")
    if nul_free and "\x00" in value:
        _fail(code, path, "must be NUL-free")


def _enter_exact_record(
    value: object,
    expected: type[object],
    path: str,
    seen: set[int],
    active: set[int],
) -> int:
    if type(value) is not expected:
        _fail("RM001", path, f"must be an exact {expected.__name__}")
    identity = id(value)
    if identity in active:
        _fail("RM001", path, "record cycle is not allowed")
    if identity in seen:
        _fail("RM001", path, "record alias is not allowed")
    seen.add(identity)
    active.add(identity)
    return identity


def _validate_origin(
    value: object,
    path: str,
    seen: set[int],
    active: set[int],
) -> None:
    identity = _enter_exact_record(value, DeclarationOriginV1, path, seen, active)
    origin = value
    _exact_string(origin.kind, f"{path}.kind", nonempty=True, nul_free=True)
    _exact_string(origin.source_id, f"{path}.source_id", nonempty=True, nul_free=True)
    if type(origin.line) is not int or not 1 <= origin.line <= U64_MAX:
        _fail("RM001", f"{path}.line", "must be an exact positive u64 integer")
    if origin.column is not None and (
        type(origin.column) is not int or not 1 <= origin.column <= U64_MAX
    ):
        _fail("RM001", f"{path}.column", "must be None or an exact positive u64 integer")
    active.remove(identity)


def _validate_provenance(
    value: object,
    path: str,
    seen: set[int],
    active: set[int],
) -> None:
    identity = _enter_exact_record(value, ProvenanceReferenceV1, path, seen, active)
    provenance = value
    _exact_string(provenance.kind, f"{path}.kind", nonempty=True, nul_free=True)
    _exact_string(provenance.reference, f"{path}.reference", nonempty=True, nul_free=True)
    active.remove(identity)


def _validate_shape(shape: object) -> tuple[int, ...]:
    if type(shape) is not tuple:
        _fail("RM003", "shape", "must be an exact tuple")
    for index, extent in enumerate(shape):
        if type(extent) is not int:
            _fail("RM003", f"shape[{index}]", "extent must be an exact integer")
        if not 0 <= extent <= U64_MAX:
            _fail("RM003", f"shape[{index}]", "extent must be a nonnegative u64")
    return shape


def _derive_size(shape: object, dtype: object) -> tuple[int, int]:
    if type(dtype) is not DTypeV1:
        _fail("RM003", "dtype", "must be an exact DTypeV1 member")
    exact_shape = _validate_shape(shape)
    if any(extent == 0 for extent in exact_shape):
        return 0, 0
    count = 1
    for index, extent in enumerate(exact_shape):
        if extent != 0 and count > U64_MAX // extent:
            _fail("RM003", f"shape[{index}]", "element-count product exceeds u64")
        count *= extent
    width = dtype.byte_width
    if count > U64_MAX // width:
        _fail("RM003", "logical_byte_length", "logical byte length exceeds u64")
    return count, count * width


def _validate_domains(domains: object) -> None:
    if type(domains) is not tuple:
        _fail("RM001", "permitted_domains", "must be an exact tuple")
    if not domains:
        _fail("RM001", "permitted_domains", "must be nonempty")
    canonical = (MemoryDomainV1.HOST, MemoryDomainV1.GPU, MemoryDomainV1.COPY)
    previous = -1
    for index, domain in enumerate(domains):
        if type(domain) is not MemoryDomainV1:
            _fail("RM001", f"permitted_domains[{index}]", "must be an exact MemoryDomainV1 member")
        position = canonical.index(domain)
        if position <= previous:
            _fail("RM001", "permitted_domains", "must be a duplicate-free canonical subset")
        previous = position


def _validate_descriptor(value: object) -> LogicalResourceDescriptorV1:
    seen: set[int] = set()
    active: set[int] = set()
    identity = _enter_exact_record(
        value, LogicalResourceDescriptorV1, "descriptor", seen, active
    )
    descriptor = value
    _exact_string(
        descriptor.resource_id,
        "resource_id",
        nonempty=True,
        nul_free=True,
        code="RM002",
    )
    _exact_string(descriptor.debug_name, "debug_name", nonempty=False, nul_free=False)
    _derive_size(descriptor.shape, descriptor.dtype)
    if type(descriptor.layout) is not LayoutV1:
        _fail("RM004", "layout", "only DENSE_ROW_MAJOR_CONTIGUOUS_V1 is supported")
    if descriptor.layout is not LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1:
        _fail("RM004", "layout", "only DENSE_ROW_MAJOR_CONTIGUOUS_V1 is supported")
    if type(descriptor.access_capability) is not AccessCapabilityV1:
        _fail("RM001", "access_capability", "must be an exact AccessCapabilityV1 member")
    _validate_domains(descriptor.permitted_domains)
    if type(descriptor.lifetime) is not LifetimeV1:
        _fail("RM001", "lifetime", "must be an exact LifetimeV1 member")
    _validate_origin(descriptor.origin, "origin", seen, active)
    _validate_provenance(descriptor.provenance, "provenance", seen, active)
    active.remove(identity)
    return descriptor


def dump_logical_resource_descriptor_v1(value: LogicalResourceDescriptorV1) -> str:
    """Return deterministic, whitespace-free, UTF-8-safe canonical JSON."""

    descriptor = _validate_descriptor(value)
    payload = {
        "schema": SCHEMA_V1,
        "resource_id": descriptor.resource_id,
        "debug_name": descriptor.debug_name,
        "dtype": descriptor.dtype.value,
        "shape": list(descriptor.shape),
        "layout": descriptor.layout.value,
        "access_capability": descriptor.access_capability.value,
        "permitted_domains": [domain.value for domain in descriptor.permitted_domains],
        "lifetime": descriptor.lifetime.value,
        "origin": {
            "kind": descriptor.origin.kind,
            "source_id": descriptor.origin.source_id,
            "line": descriptor.origin.line,
            "column": descriptor.origin.column,
        },
        "provenance": {
            "kind": descriptor.provenance.kind,
            "reference": descriptor.provenance.reference,
        },
        "element_count": descriptor.element_count,
        "logical_byte_length": descriptor.logical_byte_length,
    }
    return json.dumps(
        payload,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ) + "\n"


__all__ = (
    "AccessCapabilityV1",
    "DeclarationOriginV1",
    "DTypeV1",
    "LayoutV1",
    "LifetimeV1",
    "LogicalResourceDescriptorV1",
    "MemoryDomainV1",
    "ProvenanceReferenceV1",
    "RESOURCE_MODEL_DIAGNOSTIC_CODES_V1",
    "ResourceModelDiagnosticV1",
    "ResourceModelValidationErrorV1",
    "SCHEMA_V1",
    "U64_MAX",
    "dump_logical_resource_descriptor_v1",
)
