"""Exact private ADR-0020 Synchronization-v1 source parser (Slice 1 only).

This module recognizes one bounded source capability.  It deliberately produces
syntax facts and profile placeholders only: no shared IR, proof, model checker,
backend lowering, artifact inspection, or runtime claim is performed here.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


_PROFILE = ("poc0", "synchronization_workgroup_histogram_u32x256_v1")
CANONICAL_SYNCHRONIZATION_SOURCE_V1 = """\
field hist: u32[]
field morton: u32[]

kernel radix_histogram_cooperative_v1(
    lanes: u32, n: u32, shift: u32
):
    scratch bins: u32[256]
    @dispatch
    for lane in range(lanes):
        @serial
        for stripe in range(4):
            bin = lane + stripe * 64u
            bins[bin] = 0u

        workgroup_barrier()

        @serial
        for stripe in range(4):
            item = lane + stripe * 64u
            if item < n:
                key = (morton[item] >> shift) & 0xFFu
                atomic_add(bins[key], 1u)

        workgroup_barrier()

        @serial
        for stripe in range(4):
            bin = lane + stripe * 64u
            hist[bin] = bins[bin]
"""


@dataclass(frozen=True, slots=True)
class SynchronizationOriginV1:
    kind: str
    source_id: str
    line: int
    column: None = None

    def as_tuple(self) -> tuple[str, str, int, None]:
        return (self.kind, self.source_id, self.line, self.column)


@dataclass(frozen=True, slots=True)
class SynchronizationDiagnosticV1:
    code: str
    message: str
    line: int | None = None
    column: None = None


class SynchronizationFrontendErrorV1(ValueError):
    def __init__(self, diagnostics: tuple[SynchronizationDiagnosticV1, ...]):
        if (
            type(diagnostics) is not tuple
            or len(diagnostics) != 1
            or type(diagnostics[0]) is not SynchronizationDiagnosticV1
        ):
            raise TypeError("diagnostics must be an exact one-item tuple of SynchronizationDiagnosticV1")
        self.diagnostics = diagnostics
        diagnostic = diagnostics[0]
        location = f"line {diagnostic.line}: " if diagnostic.line is not None else ""
        super().__init__(f"{diagnostic.code}: {location}{diagnostic.message}")


@dataclass(frozen=True, slots=True)
class SynchronizationFieldV1:
    name: str
    type: str
    binding: int
    origin: SynchronizationOriginV1


@dataclass(frozen=True, slots=True)
class SynchronizationParameterV1:
    name: str
    type: str
    origin: SynchronizationOriginV1


@dataclass(frozen=True, slots=True)
class SynchronizationScratchV1:
    name: str
    element_type: str
    extent: int
    address_space: str
    atomic_object: bool
    atomic_rmw_capable: bool
    origin: SynchronizationOriginV1


@dataclass(frozen=True, slots=True)
class SynchronizationExecutionProfileV1:
    dispatch_symbol: str
    required_dispatch_value: int
    local_size: tuple[int, int, int]
    workgroups: tuple[int, int, int]
    logical_lane_mapping: str
    n_symbol: str
    n_min: int
    n_max: int
    shift_symbol: str
    shift_values: tuple[int, ...]
    morton_minimum: str
    hist_minimum: int
    origin: SynchronizationOriginV1


@dataclass(frozen=True, slots=True)
class SynchronizationPhaseV1:
    id: str
    kind: str
    index_name: str
    count: int
    access: str
    origin: SynchronizationOriginV1
    loop_origin: SynchronizationOriginV1


@dataclass(frozen=True, slots=True)
class SynchronizationBarrierV1:
    id: str
    after_phase: str
    before_phase: str
    spelling: str
    arguments: tuple[()]
    result_used: bool
    convergent: bool
    execution_scope: str
    memory_domain: tuple[str, ...]
    participants: str
    origin: SynchronizationOriginV1


@dataclass(frozen=True, slots=True)
class SynchronizationAtomicV1:
    phase_id: str
    operation: str
    target: str
    element_type: str
    delta: str
    result_used: bool
    pointer_origin: str
    origin: SynchronizationOriginV1


@dataclass(frozen=True, slots=True)
class SynchronizationEntryV1:
    name: str
    stage: str
    parameters: tuple[SynchronizationParameterV1, ...]
    scratch: SynchronizationScratchV1
    execution_profile: SynchronizationExecutionProfileV1
    phases: tuple[SynchronizationPhaseV1, ...]
    barriers: tuple[SynchronizationBarrierV1, ...]
    atomic: SynchronizationAtomicV1
    origin: SynchronizationOriginV1


@dataclass(frozen=True, slots=True)
class SynchronizationSyntaxV1:
    source_id: str
    profile: tuple[str, str]
    fields: tuple[SynchronizationFieldV1, ...]
    entry: SynchronizationEntryV1
    identities: tuple[()]
    origins: tuple[()]
    effect_summary: tuple[()]
    origin: SynchronizationOriginV1


def _stable_source_id(value: object) -> bool:
    return (
        type(value) is str
        and bool(value)
        and "\x00" not in value
        and not value.startswith(("/", "\\"))
        and re.match(r"^[A-Za-z]:", value) is None
        and ".." not in value.replace("\\", "/").split("/")
    )


def _line(source: str, needle: str) -> int | None:
    return next((number for number, text in enumerate(source.splitlines(), 1) if needle in text), None)


def _fail(code: str, message: str, line: int | None = None) -> None:
    raise SynchronizationFrontendErrorV1((SynchronizationDiagnosticV1(code, message, line),))


def _reject_noncanonical(source: str) -> None:
    """Classify bounded source mutations in deterministic SYNC order."""
    lines = source.splitlines()

    # Claims belong to later slices or external artifact gates, never source.
    overclaims = (
        "native_compilation_verified", "native_execution_verified", "runtime_verified",
        "cooperative_hardware_verified", "performance_verified", "exhaustive_full_size", "public_cutover",
    )
    for token in overclaims:
        if token in source:
            _fail("SYNC018", "source cannot make native, runtime, exhaustive, performance, or public claims", _line(source, token))
    for token in ("msl ", "metal ", "simdgroup_barrier", "threadgroup atomic_uint"):
        if token in source:
            _fail("SYNC017", "translated MSL and native Metal claims are outside the source seam", _line(source, token.strip()))
    for token in ("spirv ", "OpAtomicIAdd", "OpControlBarrier", "backend ", "glsl450"):
        if token in source:
            _fail("SYNC016", "backend and SPIR-V artifact claims are outside the source seam", _line(source, token.strip()))
    for token in ("identities ", "origins ", "effect_summary ", "phase_edges ", "convergence ", "unique_writer"):
        if token in source:
            _fail("SYNC015", "IR identities, origins, effects, and proof summaries are parser placeholders", _line(source, token.strip()))

    scratch_lines = [(number, text) for number, text in enumerate(lines, 1) if text.lstrip().startswith("scratch ")]
    if len(scratch_lines) != 1 or scratch_lines[0][1] != "    scratch bins: u32[256]":
        line = scratch_lines[0][0] if scratch_lines else _line(source, "kernel ")
        _fail("SYNC002", "scratch declaration must be exactly 'scratch bins: u32[256]'", line)

    parameter_line = _line(source, "lanes:")
    dispatch_line = next((number for number, text in enumerate(lines, 1) if "range(" in text and text.startswith("    for ")), None)
    if "lanes: u32" not in source and "lanes:" in source:
        _fail("SYNC003", "lanes must be the exact direct u32 dispatch parameter required to equal 64", parameter_line)
    if "    for lane in range(lanes):" not in lines:
        _fail("SYNC003", "dispatch must use the direct lanes symbol and logical lane name", dispatch_line)

    if any("profile " in text for text in lines):
        _fail("SYNC004", "local64/groups1/bijective lane mapping are frozen profile facts", _line(source, "profile "))

    # Bypassable control has precedence over the resulting noncanonical barrier placement.
    for token in ("return", "break", "continue", "trap()"):
        for number, text in enumerate(lines, 1):
            if re.search(rf"\b{re.escape(token)}(?:\b|$)", text.strip()):
                _fail("SYNC007", "early exit can prevent workgroup convergence", number)

    barrier_like = ("workgroup_barrier", "memory_fence", "barrier()")
    for number, text in enumerate(lines, 1):
        if not any(token in text for token in barrier_like):
            continue
        stripped = text.strip()
        if stripped != "workgroup_barrier()" and (
            "memory_fence" in stripped or stripped == "barrier()"
            or "workgroup_barrier(" in stripped and not stripped.endswith("workgroup_barrier()")
            or "=" in stripped
        ):
            _fail("SYNC005", "barrier must be a result-free workgroup_barrier() with no arguments", number)

    barrier_lines = [(number, text) for number, text in enumerate(lines, 1) if "workgroup_barrier()" in text]
    if "sync_helper()" in source or "func sync_helper" in source:
        _fail("SYNC006", "helper-contained synchronization is forbidden", _line(source, "sync_helper"))
    if len(barrier_lines) != 2:
        line = barrier_lines[2][0] if len(barrier_lines) > 2 else (_line(source, "@serial") or 1)
        _fail("SYNC006", "exactly two direct phase barriers are required", line)
    if any(text != "        workgroup_barrier()" for _, text in barrier_lines):
        _fail("SYNC006", "barriers must be direct, unconditional, and outside loops", next(n for n, t in barrier_lines if t != "        workgroup_barrier()"))
    if "        workgroup_barrier()\n        workgroup_barrier()" in source:
        _fail("SYNC006", "barriers cannot be duplicated or moved to one phase boundary", barrier_lines[1][0])
    first_barrier = source.find("        workgroup_barrier()")
    second_barrier = source.find("        workgroup_barrier()", first_barrier + 1)

    phase_positions = tuple(source.find(token) for token in (
        "bins[bin] = 0u", "item = lane + stripe * 64u", "hist[bin] = bins[bin]",
    ))
    if all(position >= 0 for position in phase_positions) and phase_positions != tuple(sorted(phase_positions)):
        _fail("SYNC012", "phase order must be INIT, B0, COUNT, B1, PUBLISH", _line(source, "@serial"))

    atomic_lines = [(number, text.strip()) for number, text in enumerate(lines, 1) if "atomic_" in text]
    if any(not (barrier_lines[0][0] < number < barrier_lines[1][0]) for number, _ in atomic_lines):
        _fail("SYNC010", "atomic scratch access is confined to COUNT", next(number for number, _ in atomic_lines if not (barrier_lines[0][0] < number < barrier_lines[1][0])))
    if atomic_lines:
        number, atomic_text = atomic_lines[0]
        if "atomic_add(" in atomic_text and "bins[key]" not in atomic_text:
            _fail("SYNC008", "atomic target must have bins[key] workgroup provenance", number)
        if atomic_text != "atomic_add(bins[key], 1u)":
            _fail("SYNC009", "atomic must be u32 add of 1u with discarded result", number)

    count_region = source[first_barrier + len("        workgroup_barrier()"):second_barrier]
    if "atomic_add(bins[key], 1u)" not in count_region:
        _fail("SYNC010", "COUNT requires exactly one atomic add and forbids ordinary scratch access", _line(source, "bins[key]"))
    if "bins[item]" in count_region or "bins[key] +=" in count_region or "bins[key] = bins[key]" in count_region:
        _fail("SYNC010", "ordinary scratch access during COUNT is forbidden", _line(source, "bins["))

    expected_init = (
        "        @serial\n        for stripe in range(4):\n"
        "            bin = lane + stripe * 64u\n            bins[bin] = 0u"
    )
    if expected_init not in source:
        _fail("SYNC011", "INIT must uniquely zero all four lane+stripe*64 bins", _line(source, "for stripe") or 10)

    expected_count = (
        "        @serial\n        for stripe in range(4):\n"
        "            item = lane + stripe * 64u\n            if item < n:\n"
        "                key = (morton[item] >> shift) & 0xFFu\n"
        "                atomic_add(bins[key], 1u)"
    )
    expected_publish = (
        "        @serial\n        for stripe in range(4):\n"
        "            bin = lane + stripe * 64u\n            hist[bin] = bins[bin]"
    )
    if expected_count not in source:
        _fail("SYNC013", "COUNT item/key bounds and exact four-stripe coverage are required", _line(source, "item =") or 17)
    if expected_publish not in source:
        _fail("SYNC013", "PUBLISH requires one unique writer per hist bin", _line(source, "hist[") or 26)

    if (
        lines[:2] != ["field hist: u32[]", "field morton: u32[]"]
        or "kernel radix_histogram_cooperative_v1(" not in lines
        or "lanes: u32, n: u32, shift: u32" not in source
    ):
        _fail("SYNC014", "exact u32 resources, kernel, n/shift declarations, and capacity preconditions are required", 1)

    # A structurally phase-shaped source that differs only in phase sequencing.
    serial_lines = [number for number, text in enumerate(lines, 1) if text == "        @serial"]
    if not (0 <= source.find("bins[bin] = 0u") < source.find("item = lane + stripe * 64u") < source.find("hist[bin] = bins[bin]")):
        _fail("SYNC012", "phase order must be INIT, B0, COUNT, B1, PUBLISH", serial_lines[0] if serial_lines else 1)

    _fail("SYNC001", "source is not the exact Synchronization-v1 canonical capability")


def parse_synchronization_contract_v1(source: str, *, source_id: str) -> SynchronizationSyntaxV1:
    """Parse exactly ADR-0020's source and return immutable syntax/profile facts."""
    if type(source) is not str or not source:
        _fail("SYNC001", "source must be an exact non-empty str")
    if not _stable_source_id(source_id):
        _fail("SYNC001", "source_id must be a stable relative identifier")
    if source != CANONICAL_SYNCHRONIZATION_SOURCE_V1:
        _reject_noncanonical(source)

    origin = lambda line: SynchronizationOriginV1("source", source_id, line)
    fields = (
        SynchronizationFieldV1("hist", "u32[]", 0, origin(1)),
        SynchronizationFieldV1("morton", "u32[]", 1, origin(2)),
    )
    parameters = tuple(SynchronizationParameterV1(name, "u32", origin(5)) for name in ("lanes", "n", "shift"))
    scratch = SynchronizationScratchV1("bins", "u32", 256, "workgroup", False, True, origin(7))
    profile = SynchronizationExecutionProfileV1(
        "lanes", 64, (64, 1, 1), (1, 1, 1), "local_invocation_index_bijection",
        "n", 0, 256, "shift", (0, 8, 16, 24), "n", 256, origin(9),
    )
    phases = (
        SynchronizationPhaseV1("p0_init", "init", "stripe", 4, "ordinary_write_zero", origin(10), origin(11)),
        SynchronizationPhaseV1("p1_count", "count", "stripe", 4, "atomic_rmw", origin(17), origin(18)),
        SynchronizationPhaseV1("p2_publish", "publish", "stripe", 4, "ordinary_read_external_write", origin(26), origin(27)),
    )
    barriers = (
        SynchronizationBarrierV1("b0", "p0_init", "p1_count", "workgroup_barrier", (), False, True, "workgroup", ("bins",), "lanes[0:64]", origin(15)),
        SynchronizationBarrierV1("b1", "p1_count", "p2_publish", "workgroup_barrier", (), False, True, "workgroup", ("bins",), "lanes[0:64]", origin(24)),
    )
    atomic = SynchronizationAtomicV1("p1_count", "add", "bins[key]", "u32", "1u", False, "workgroup", origin(22))
    entry = SynchronizationEntryV1(
        "radix_histogram_cooperative_v1", "compute", parameters, scratch, profile,
        phases, barriers, atomic, origin(4),
    )
    return SynchronizationSyntaxV1(source_id, _PROFILE, fields, entry, (), (), (), origin(1))
