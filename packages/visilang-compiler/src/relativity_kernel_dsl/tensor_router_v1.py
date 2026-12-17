"""TensorIR-v1 Slice 10 explicit pre-import routing and fallback boundary.

This module decides from an exact caller-supplied capability catalog.  It performs
no platform discovery, backend import, generated-source work, or MLX execution.
Injected adapters are optional test/runtime boundaries and are observed at most
once, only after their route has been selected explicitly.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from enum import Enum

from . import tensor_oracle_v1 as _oracle
from .tensor_ir_v1 import (
    TensorIRDiagnosticV1, TensorModuleV1, TensorOpcodeV1,
    dump_tensor_module_v1, validate_tensor_module_v1,
)
from .tensor_oracle_v1 import (
    TensorOracleErrorV1, TensorOracleResultV1, validate_tensor_oracle_result_v1,
)
from .tensor_shapes_v1 import (
    BoundTensorProgramV1, dump_bound_tensor_program_v1,
    validate_bound_tensor_program_v1,
)


CATALOG_SCHEMA_V1 = "relativity.tensor-capability-catalog/v1"


class TensorExecutionModeV1(str, Enum):
    STDLIB_REFERENCE_ONLY = "STDLIB_REFERENCE_ONLY"
    MLX_ONLY = "MLX_ONLY"
    MLX_THEN_STDLIB_REFERENCE = "MLX_THEN_STDLIB_REFERENCE"


class TensorPlatformV1(str, Enum):
    WINDOWS = "WINDOWS"
    MACOS = "MACOS"
    LINUX = "LINUX"


class TensorProfileV1(str, Enum):
    F32_DENSE_RANK_0_4 = "F32_DENSE_RANK_0_4"


class TensorRoutePhaseV1(str, Enum):
    PRE_IMPORT = "PRE_IMPORT"
    IMPORT = "IMPORT"
    COMPILE = "COMPILE"
    INVOCATION = "INVOCATION"
    EVAL = "EVAL"
    EXPORT = "EXPORT"
    INTEGRITY = "INTEGRITY"
    DTYPE = "DTYPE"
    SHAPE = "SHAPE"
    PARITY = "PARITY"


_PHASE_CODES = {
    TensorRoutePhaseV1.IMPORT: "TMLX102",
    TensorRoutePhaseV1.COMPILE: "TMLX103",
    TensorRoutePhaseV1.INVOCATION: "TMLX104",
    TensorRoutePhaseV1.EVAL: "TMLX105",
    TensorRoutePhaseV1.EXPORT: "TMLX106",
    TensorRoutePhaseV1.INTEGRITY: "TMLX107",
    TensorRoutePhaseV1.DTYPE: "TMLX108",
    TensorRoutePhaseV1.SHAPE: "TMLX109",
    TensorRoutePhaseV1.PARITY: "TMLX110",
}


@dataclass(frozen=True, slots=True)
class TensorCapabilityCatalogV1:
    schema: str
    platform: TensorPlatformV1
    target_available: bool
    module_sha256: str
    program_sha256: str
    supported_opcode_profiles: tuple[tuple[TensorOpcodeV1, TensorProfileV1], ...]
    phases: tuple[TensorRoutePhaseV1, ...]


@dataclass(frozen=True, slots=True)
class TensorAdapterObservationFactsV1:
    mlx_adapter_invoked: bool
    stdlib_adapter_invoked: bool
    mlx_import_observed: bool
    source_emitter_observed: bool
    adapter_invocation_count: int

    def __post_init__(self) -> None:
        if type(self) is not TensorAdapterObservationFactsV1:
            raise TypeError("observation subclasses are unsupported")
        if any(type(getattr(self, name)) is not bool for name in (
                "mlx_adapter_invoked", "stdlib_adapter_invoked",
                "mlx_import_observed", "source_emitter_observed")):
            raise TypeError("observation flags must be exact bools")
        if type(self.adapter_invocation_count) is not int or self.adapter_invocation_count not in (0, 1):
            raise ValueError("an adapter may be observed at most once")
        if self.mlx_adapter_invoked and self.stdlib_adapter_invoked:
            raise ValueError("only the selected adapter may be observed")
        if self.adapter_invocation_count != int(self.mlx_adapter_invoked or self.stdlib_adapter_invoked):
            raise ValueError("adapter count does not match observations")
        if self.mlx_import_observed and not self.mlx_adapter_invoked:
            raise ValueError("MLX import observation requires the MLX adapter")
        if self.source_emitter_observed:
            raise ValueError("Slice 10 cannot observe a source generator")


@dataclass(frozen=True, slots=True)
class TensorRouteClaimsV1:
    stdlib_reference_executed: bool
    mlx_gate_satisfied: bool
    mlx_imported: bool
    mlx_executed: bool
    generated_source_emitted: bool
    generated_source_executed: bool
    native_execution: bool
    performance: bool
    zero_copy: bool

    def __post_init__(self) -> None:
        if type(self) is not TensorRouteClaimsV1:
            raise TypeError("claim subclasses are unsupported")
        if any(type(getattr(self, field.name)) is not bool for field in dataclasses.fields(self)):
            raise TypeError("claims must be exact bools")
        if (self.mlx_gate_satisfied or self.mlx_imported or self.mlx_executed
                or self.generated_source_emitted or self.generated_source_executed
                or self.native_execution or self.performance or self.zero_copy):
            raise ValueError("Slice 10 cannot publish MLX/source/native/performance claims")


@dataclass(frozen=True, slots=True)
class SupportedTensorRouteV1:
    requested_mode: TensorExecutionModeV1
    selected_route: str
    decision_code: str
    reason_code: str
    module_sha256: str
    program_sha256: str
    catalog_sha256: str
    fallback_used: bool
    observations: TensorAdapterObservationFactsV1
    phase_transcript: tuple[TensorRoutePhaseV1, ...]
    claims: TensorRouteClaimsV1
    artifact: TensorOracleResultV1 | None

    def __post_init__(self) -> None:
        _validate_result_common(self)
        if type(self) is not SupportedTensorRouteV1:
            raise TypeError("route result subclasses are unsupported")
        if self.decision_code != "TENSOR_ROUTE_SUPPORTED":
            raise ValueError("invalid supported decision code")
        allowed = {
            "STDLIB_REFERENCE": ("STDLIB_REFERENCE_EXPLICIT", False),
            "MLX": ("MLX_CAPABILITY_SUPPORTED", False),
            "STDLIB_REFERENCE_FALLBACK": (("TMLX100", "TMLX101"), True),
        }
        if self.selected_route not in allowed:
            raise ValueError("invalid supported selected route")
        reason, fallback = allowed[self.selected_route]
        if ((self.reason_code not in reason) if type(reason) is tuple else self.reason_code != reason):
            raise ValueError("invalid supported reason")
        if self.fallback_used is not fallback:
            raise ValueError("fallback fact contradicts selected route")
        if self.artifact is not None and type(self.artifact) is not TensorOracleResultV1:
            raise TypeError("artifact must be an exact oracle result")
        if self.selected_route == "STDLIB_REFERENCE":
            if self.requested_mode is not TensorExecutionModeV1.STDLIB_REFERENCE_ONLY:
                raise ValueError("stdlib direct route contradicts requested mode")
        elif self.selected_route == "MLX":
            if self.requested_mode not in (
                    TensorExecutionModeV1.MLX_ONLY,
                    TensorExecutionModeV1.MLX_THEN_STDLIB_REFERENCE):
                raise ValueError("MLX route contradicts requested mode")
        elif self.requested_mode is not TensorExecutionModeV1.MLX_THEN_STDLIB_REFERENCE:
            raise ValueError("fallback route requires the explicit fallback mode")

        stdlib_transcript = (
            TensorRoutePhaseV1.PRE_IMPORT, TensorRoutePhaseV1.INVOCATION,
            TensorRoutePhaseV1.EVAL, TensorRoutePhaseV1.EXPORT,
            TensorRoutePhaseV1.INTEGRITY, TensorRoutePhaseV1.DTYPE,
            TensorRoutePhaseV1.SHAPE, TensorRoutePhaseV1.PARITY,
        )
        if self.artifact is None:
            if (self.observations.adapter_invocation_count != 0
                    or self.phase_transcript != (TensorRoutePhaseV1.PRE_IMPORT,)
                    or self.claims.stdlib_reference_executed):
                raise ValueError("decision-only result has execution observations")
        elif self.selected_route in ("STDLIB_REFERENCE", "STDLIB_REFERENCE_FALLBACK"):
            if (not self.observations.stdlib_adapter_invoked
                    or not self.claims.stdlib_reference_executed
                    or self.phase_transcript != stdlib_transcript):
                raise ValueError("stdlib artifact lacks its exact execution facts")
        elif (not self.observations.mlx_adapter_invoked
              or self.claims.stdlib_reference_executed
              or self.phase_transcript != tuple(TensorRoutePhaseV1)):
            raise ValueError("MLX adapter artifact lacks its exact observation transcript")


@dataclass(frozen=True, slots=True)
class UnsupportedTensorRouteV1:
    requested_mode: TensorExecutionModeV1
    selected_route: str
    decision_code: str
    reason_code: str
    module_sha256: str
    program_sha256: str
    catalog_sha256: str
    fallback_used: bool
    observations: TensorAdapterObservationFactsV1
    phase_transcript: tuple[TensorRoutePhaseV1, ...]
    claims: TensorRouteClaimsV1
    artifact: None

    def __post_init__(self) -> None:
        _validate_result_common(self)
        if type(self) is not UnsupportedTensorRouteV1:
            raise TypeError("route result subclasses are unsupported")
        if (self.selected_route != "NONE" or self.decision_code != "TENSOR_ROUTE_UNSUPPORTED"
                or self.reason_code not in {"TMLX100", "TMLX101", *tuple(_PHASE_CODES.values())}
                or self.fallback_used is not False or self.artifact is not None):
            raise ValueError("invalid unsupported route result")
        if self.claims.stdlib_reference_executed:
            raise ValueError("failed route cannot claim standard-library execution")
        if self.reason_code in ("TMLX100", "TMLX101"):
            if (self.requested_mode is TensorExecutionModeV1.STDLIB_REFERENCE_ONLY
                    or self.observations.adapter_invocation_count != 0
                    or self.phase_transcript != (TensorRoutePhaseV1.PRE_IMPORT,)):
                raise ValueError("pre-import unsupported result has post-observation facts")
        else:
            expected_phase = next(
                phase for phase, code in _PHASE_CODES.items() if code == self.reason_code)
            if (self.observations.adapter_invocation_count != 1
                    or self.phase_transcript != (TensorRoutePhaseV1.PRE_IMPORT, expected_phase)):
                raise ValueError("phase failure has an inexact transcript")


class TensorRouteInvalidErrorV1(ValueError):
    """Invalid TensorIR/catalog input; this is never an unsupported capability."""

    def __init__(self, diagnostics: tuple[TensorIRDiagnosticV1, ...]):
        if (type(diagnostics) is not tuple or not diagnostics
                or any(type(item) is not TensorIRDiagnosticV1 for item in diagnostics)
                or any(item.code not in {f"TIR{i:03d}" for i in range(1, 15)} for item in diagnostics)):
            raise ValueError("invalid TensorIR route diagnostics")
        self.diagnostics = diagnostics
        first = diagnostics[0]
        super().__init__(f"{first.code}: {first.message}")


class TensorRoutePhaseErrorV1(RuntimeError):
    """Canonical injected adapter failure at one post-preflight phase."""

    def __init__(self, phase: TensorRoutePhaseV1):
        if type(phase) is not TensorRoutePhaseV1 or phase is TensorRoutePhaseV1.PRE_IMPORT:
            raise ValueError("phase failure must be an exact post-preflight phase")
        self.phase = phase
        self.code = _PHASE_CODES[phase]
        super().__init__(f"{self.code}: {phase.value} failed closed")


def _sha_text(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _plain(value: object) -> object:
    value_type = type(value)
    if value_type is bytes:
        return {"bytes_le_hex": value.hex()}
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: _plain(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if value_type is tuple:
        return [_plain(item) for item in value]
    if value_type in (str, int, bool, float) or value is None:
        return value
    raise TypeError(f"noncanonical route value: {value_type.__name__}")


def _json(value: object) -> bytes:
    return json.dumps(_plain(value), ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii") + b"\n"


def _program_sha256(program: BoundTensorProgramV1) -> str:
    return hashlib.sha256(dump_bound_tensor_program_v1(program)).hexdigest()


def _invalid(code: str, message: str) -> None:
    raise TensorRouteInvalidErrorV1((TensorIRDiagnosticV1(code, message),))


def _validate_catalog(catalog: object, module_sha: str, program_sha: str) -> TensorCapabilityCatalogV1:
    if type(catalog) is not TensorCapabilityCatalogV1:
        _invalid("TIR001", "capability catalog must be exact TensorCapabilityCatalogV1")
    assert type(catalog) is TensorCapabilityCatalogV1
    if (type(catalog.schema) is not str or catalog.schema != CATALOG_SCHEMA_V1
            or type(catalog.platform) is not TensorPlatformV1
            or type(catalog.target_available) is not bool
            or not _sha_text(catalog.module_sha256) or not _sha_text(catalog.program_sha256)
            or type(catalog.supported_opcode_profiles) is not tuple
            or type(catalog.phases) is not tuple
            or len(catalog.supported_opcode_profiles) != len(catalog.phases)):
        _invalid("TIR005", "capability catalog fields are nonexact or incomplete")
    if catalog.module_sha256 != module_sha or catalog.program_sha256 != program_sha:
        _invalid("TIR005", "capability catalog module/program identity is stale")
    order = {opcode: index for index, opcode in enumerate(TensorOpcodeV1)}
    previous = -1
    for item, phase in zip(catalog.supported_opcode_profiles, catalog.phases):
        if (type(item) is not tuple or len(item) != 2
                or type(item[0]) is not TensorOpcodeV1
                or type(item[1]) is not TensorProfileV1
                or type(phase) is not TensorRoutePhaseV1
                or phase is not TensorRoutePhaseV1.PRE_IMPORT):
            _invalid("TIR005", "capabilities must be exact PRE_IMPORT opcode/profile rows")
        current = order[item[0]]
        if current <= previous:
            _invalid("TIR005", "capability opcodes must be duplicate-free canonical order")
        previous = current
    return catalog


def dump_tensor_capability_catalog_v1(catalog: object) -> bytes:
    """Canonical bytes for an exact, internally ordered caller catalog."""
    if type(catalog) is not TensorCapabilityCatalogV1:
        _invalid("TIR001", "capability catalog must be exact TensorCapabilityCatalogV1")
    # Identity matching belongs to routing; use its structural checks here with the
    # catalog's own declared identities.
    checked = _validate_catalog(catalog, catalog.module_sha256, catalog.program_sha256)
    return _json(checked)


def _validate_result_common(result: object) -> None:
    if (type(result.requested_mode) is not TensorExecutionModeV1
            or type(result.selected_route) is not str
            or type(result.decision_code) is not str or type(result.reason_code) is not str
            or not _sha_text(result.module_sha256) or not _sha_text(result.program_sha256)
            or not _sha_text(result.catalog_sha256) or type(result.fallback_used) is not bool
            or type(result.observations) is not TensorAdapterObservationFactsV1
            or type(result.phase_transcript) is not tuple
            or not result.phase_transcript
            or result.phase_transcript[0] is not TensorRoutePhaseV1.PRE_IMPORT
            or any(type(item) is not TensorRoutePhaseV1 for item in result.phase_transcript)
            or type(result.claims) is not TensorRouteClaimsV1):
        raise TypeError("route result is incomplete or nonexact")


def dump_tensor_route_result_v1(result: object) -> bytes:
    if type(result) not in (SupportedTensorRouteV1, UnsupportedTensorRouteV1):
        _invalid("TIR005", "route result must be an exact immutable result")
    # Reconstruct to force every post-init invariant before canonicalization.
    rebuilt = type(result)(*(getattr(result, field.name) for field in dataclasses.fields(type(result))))
    if rebuilt != result:
        _invalid("TIR005", "route result does not round-trip exactly")
    return _json(rebuilt)


def _observations(route: str | None = None, phase: TensorRoutePhaseV1 | None = None):
    mlx = route == "MLX"
    stdlib = route == "STDLIB"
    imported = mlx and phase is not None and phase in tuple(TensorRoutePhaseV1)[1:]
    return TensorAdapterObservationFactsV1(mlx, stdlib, imported, False, int(mlx or stdlib))


def _claims(stdlib_executed: bool = False):
    return TensorRouteClaimsV1(stdlib_executed, False, False, False, False, False,
                               False, False, False)


def _unsupported(mode, reason, module_sha, program_sha, catalog_sha,
                 observations=None, transcript=(TensorRoutePhaseV1.PRE_IMPORT,)):
    return UnsupportedTensorRouteV1(
        mode, "NONE", "TENSOR_ROUTE_UNSUPPORTED", reason, module_sha, program_sha,
        catalog_sha, False, observations or _observations(), transcript, _claims(), None)


def _invoke_adapter(adapter, program, inputs, route_name):
    observed = _observations(route_name)
    try:
        if not callable(adapter):
            raise TypeError("selected adapter is not callable")
        artifact = adapter(program, inputs)
        if type(artifact) is not TensorOracleResultV1:
            raise TypeError("adapter returned a nonexact result")
        diagnostics = validate_tensor_oracle_result_v1(program, inputs, artifact)
        if diagnostics:
            raise ValueError("adapter result is malformed, stale, mutable, or aliased")
        # All nested records are frozen/exactly validated. Rebuilding through the
        # independent validator closes stale and alias-bearing candidates.
        return artifact, observed
    except TensorRoutePhaseErrorV1 as exc:
        if type(exc) is TensorRoutePhaseErrorV1:
            raise
        raise TensorRoutePhaseErrorV1(TensorRoutePhaseV1.PARITY) from None
    except Exception:
        raise TensorRoutePhaseErrorV1(TensorRoutePhaseV1.PARITY) from None


def route_tensor_program_v1(
    module: object,
    program: object,
    catalog: object,
    requested_mode: object,
    *,
    execute_selected: bool = False,
    adapter_inputs: object = (),
    mlx_adapter=None,
    stdlib_adapter=None,
    source_emitter=None,
) -> SupportedTensorRouteV1 | UnsupportedTensorRouteV1:
    """Select one explicit route; execute only a selected injected adapter on request."""
    diagnostics = validate_tensor_module_v1(module)
    if diagnostics:
        raise TensorRouteInvalidErrorV1(diagnostics)
    if type(module) is not TensorModuleV1 or type(program) is not BoundTensorProgramV1:
        _invalid("TIR005", "route requires exact module and bound program")
    diagnostics = validate_bound_tensor_program_v1(module, program.bindings, program)
    if diagnostics:
        raise TensorRouteInvalidErrorV1(diagnostics)
    # Routing consumes an already closed bound program.  Reuse the independent
    # whole-program oracle's validation-only preflight so malformed operation
    # arity/attributes/types remain TIR diagnostics rather than capabilities.
    try:
        _oracle._validate_bound_program(program)
    except TensorOracleErrorV1 as exc:
        raise TensorRouteInvalidErrorV1((TensorIRDiagnosticV1(exc.code, exc.message),)) from None
    except Exception as exc:
        _invalid("TIR001", f"bound program semantic prevalidation failed closed: {type(exc).__name__}")
    if type(requested_mode) is not TensorExecutionModeV1:
        _invalid("TIR001", "requested mode must be exact TensorExecutionModeV1")
    if type(execute_selected) is not bool:
        _invalid("TIR001", "execute_selected must be exact bool")

    module_sha = hashlib.sha256(dump_tensor_module_v1(module)).hexdigest()
    program_sha = _program_sha256(program)
    checked_catalog = _validate_catalog(catalog, module_sha, program_sha)
    catalog_sha = hashlib.sha256(dump_tensor_capability_catalog_v1(checked_catalog)).hexdigest()
    preflight = (TensorRoutePhaseV1.PRE_IMPORT,)

    capabilities = set(checked_catalog.supported_opcode_profiles)
    unsupported_profile = any((operation.opcode, TensorProfileV1.F32_DENSE_RANK_0_4)
                              not in capabilities for operation in module.operations)
    preflight_reason = "TMLX100" if unsupported_profile else None
    if (not unsupported_profile
            and (checked_catalog.platform is TensorPlatformV1.WINDOWS
                 or not checked_catalog.target_available)):
        preflight_reason = "TMLX101"

    if requested_mode is TensorExecutionModeV1.STDLIB_REFERENCE_ONLY:
        artifact = None
        observations = _observations()
        transcript = preflight
        claims = _claims()
        if execute_selected:
            try:
                artifact, observations = _invoke_adapter(
                    stdlib_adapter, program, adapter_inputs, "STDLIB")
                transcript = (TensorRoutePhaseV1.PRE_IMPORT, TensorRoutePhaseV1.INVOCATION,
                              TensorRoutePhaseV1.EVAL, TensorRoutePhaseV1.EXPORT,
                              TensorRoutePhaseV1.INTEGRITY, TensorRoutePhaseV1.DTYPE,
                              TensorRoutePhaseV1.SHAPE, TensorRoutePhaseV1.PARITY)
                claims = _claims(True)
            except TensorRoutePhaseErrorV1 as exc:
                return _unsupported(requested_mode, exc.code, module_sha, program_sha,
                                    catalog_sha, _observations("STDLIB"),
                                    (TensorRoutePhaseV1.PRE_IMPORT, exc.phase))
        return SupportedTensorRouteV1(
            requested_mode, "STDLIB_REFERENCE", "TENSOR_ROUTE_SUPPORTED",
            "STDLIB_REFERENCE_EXPLICIT", module_sha, program_sha, catalog_sha, False,
            observations, transcript, claims, artifact)

    if preflight_reason is not None:
        if requested_mode is TensorExecutionModeV1.MLX_ONLY:
            return _unsupported(requested_mode, preflight_reason, module_sha, program_sha,
                                catalog_sha)
        # The fallback decision is complete before any backend or adapter fact is
        # observed. It remains a standard-library result and never an MLX gate.
        artifact = None
        observations = _observations()
        transcript = preflight
        claims = _claims()
        if execute_selected:
            try:
                artifact, observations = _invoke_adapter(
                    stdlib_adapter, program, adapter_inputs, "STDLIB")
                transcript = (TensorRoutePhaseV1.PRE_IMPORT, TensorRoutePhaseV1.INVOCATION,
                              TensorRoutePhaseV1.EVAL, TensorRoutePhaseV1.EXPORT,
                              TensorRoutePhaseV1.INTEGRITY, TensorRoutePhaseV1.DTYPE,
                              TensorRoutePhaseV1.SHAPE, TensorRoutePhaseV1.PARITY)
                claims = _claims(True)
            except TensorRoutePhaseErrorV1 as exc:
                return _unsupported(requested_mode, exc.code, module_sha, program_sha,
                                    catalog_sha, _observations("STDLIB"),
                                    (TensorRoutePhaseV1.PRE_IMPORT, exc.phase))
        return SupportedTensorRouteV1(
            requested_mode, "STDLIB_REFERENCE_FALLBACK", "TENSOR_ROUTE_SUPPORTED",
            preflight_reason, module_sha, program_sha, catalog_sha, True,
            observations, transcript, claims, artifact)

    artifact = None
    observations = _observations()
    transcript = preflight
    if execute_selected:
        try:
            artifact, observations = _invoke_adapter(
                mlx_adapter, program, adapter_inputs, "MLX")
            transcript = tuple(TensorRoutePhaseV1)
        except TensorRoutePhaseErrorV1 as exc:
            return _unsupported(requested_mode, exc.code, module_sha, program_sha,
                                catalog_sha, _observations("MLX", exc.phase),
                                (TensorRoutePhaseV1.PRE_IMPORT, exc.phase))
    return SupportedTensorRouteV1(
        requested_mode, "MLX", "TENSOR_ROUTE_SUPPORTED", "MLX_CAPABILITY_SUPPORTED",
        module_sha, program_sha, catalog_sha, False, observations, transcript,
        _claims(), artifact)


__all__ = (
    "CATALOG_SCHEMA_V1", "SupportedTensorRouteV1", "TensorAdapterObservationFactsV1",
    "TensorCapabilityCatalogV1", "TensorExecutionModeV1", "TensorPlatformV1",
    "TensorProfileV1", "TensorRouteClaimsV1", "TensorRouteInvalidErrorV1",
    "TensorRoutePhaseErrorV1", "TensorRoutePhaseV1", "UnsupportedTensorRouteV1",
    "dump_tensor_capability_catalog_v1", "dump_tensor_route_result_v1",
    "route_tensor_program_v1",
)
