"""ModelRuntime-v1 Slice 7 deterministic command transaction records.

The records in this module are injected controls and immutable facts.  They use
no clocks, threads, environment probes, or provider discovery.  Runtime code
owns all state transitions and derives telemetry solely from resolution facts.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class CancellationObservationV1(str, Enum):
    NONE = "NONE"
    BEFORE_PROVIDER = "BEFORE_PROVIDER"
    BEFORE_COMMIT = "BEFORE_COMMIT"
    AFTER_COMMIT = "AFTER_COMMIT"


class ProviderOutcomeV1(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED_CLEAN = "FAILED_CLEAN"
    FAILED_MUTATION_POSSIBLE = "FAILED_MUTATION_POSSIBLE"
    UNEXPECTED = "UNEXPECTED"


class CommandNameV1(str, Enum):
    OPEN = "OPEN"
    PREFILL = "PREFILL"
    DECODE = "DECODE"
    CLOSE = "CLOSE"


class CommandStageV1(str, Enum):
    OPEN_VALIDATION = "OPEN_VALIDATION"
    OPEN_PROVIDER = "OPEN_PROVIDER"
    OPEN_STAGING = "OPEN_STAGING"
    OPEN_EVIDENCE = "OPEN_EVIDENCE"
    OPEN_COMMIT = "OPEN_COMMIT"
    PREFILL_VALIDATION = "PREFILL_VALIDATION"
    PREFILL_PROVIDER = "PREFILL_PROVIDER"
    PREFILL_STAGING = "PREFILL_STAGING"
    PREFILL_EVIDENCE = "PREFILL_EVIDENCE"
    PREFILL_COMMIT = "PREFILL_COMMIT"
    DECODE_VALIDATION = "DECODE_VALIDATION"
    DECODE_PROVIDER = "DECODE_PROVIDER"
    DECODE_STAGING = "DECODE_STAGING"
    DECODE_EVIDENCE = "DECODE_EVIDENCE"
    DECODE_COMMIT = "DECODE_COMMIT"
    CLOSE_PROVIDER = "CLOSE_PROVIDER"


@dataclass(frozen=True, slots=True)
class CommandControlV1:
    command: CommandNameV1
    stage: CommandStageV1
    cancellation: CancellationObservationV1
    provider_outcome: ProviderOutcomeV1
    partial_layers: int

    def __post_init__(self) -> None:
        if (type(self.command) is not CommandNameV1 or type(self.stage) is not CommandStageV1
                or type(self.cancellation) is not CancellationObservationV1
                or type(self.provider_outcome) is not ProviderOutcomeV1
                or type(self.partial_layers) is not int or not 0 <= self.partial_layers <= 2):
            raise TypeError("MR010: command control fields require exact closed types")
        if not self.stage.value.startswith(self.command.value + "_"):
            raise ValueError("MR010: command control stage does not belong to command")
        if self.partial_layers and self.provider_outcome is not ProviderOutcomeV1.FAILED_MUTATION_POSSIBLE:
            raise ValueError("MR011: partial layers require mutation-possible provider outcome")


@dataclass(frozen=True, slots=True)
class CommandAttemptFactV1:
    fact_sequence: int
    command: CommandNameV1
    stage: CommandStageV1
    runtime_epoch: int
    model_id: int
    session_id: int | None
    revision_before: int | None


@dataclass(frozen=True, slots=True)
class CommandResolutionFactV1:
    fact_sequence: int
    attempt_sequence: int
    command: CommandNameV1
    stage: CommandStageV1
    outcome: str
    diagnostic_code: str | None
    cancellation: CancellationObservationV1
    provider_outcome: ProviderOutcomeV1
    provider_observed: bool
    partial_layers: int
    revision_before: int | None
    revision_after: int | None
    authoritative_state: bool
    thread_safe: bool
    rollback_proven: bool
    native_execution: bool


@dataclass(frozen=True, slots=True)
class SessionEvidenceV1:
    capability: Any
    snapshot: Any
    quarantined_snapshot: Any
    authoritative_state: bool


from .model_runtime_session_v1 import SessionCommandResultV1 as CommandSuccessV1


@dataclass(frozen=True, slots=True)
class CommandCancelledV1:
    outcome: str
    command: CommandNameV1
    capability_before: Any
    capability_after: Any
    snapshot: Any
    next_logits: None
    fact: CommandResolutionFactV1
    success: bool


@dataclass(frozen=True, slots=True)
class CommandFailedCleanV1:
    outcome: str
    command: CommandNameV1
    capability_before: Any
    capability_after: Any
    snapshot: Any
    next_logits: None
    fact: CommandResolutionFactV1
    success: bool


@dataclass(frozen=True, slots=True)
class CommandPoisonedV1:
    outcome: str
    command: CommandNameV1
    capability_before: Any
    capability_after: Any
    snapshot: Any
    next_logits: None
    fact: CommandResolutionFactV1
    success: bool


CommandResultV1 = CommandSuccessV1 | CommandCancelledV1 | CommandFailedCleanV1 | CommandPoisonedV1


@dataclass(frozen=True, slots=True)
class ProviderCommandFailureV1:
    outcome: ProviderOutcomeV1
    provider_observed: bool
    partial_layers: int


@dataclass(frozen=True, slots=True)
class SessionTransactionTelemetryV1:
    successes: int
    cancelled: int
    failed_clean: int
    poisoned: int
    closed: int
    thread_safe: bool
    rollback_proven: bool
    native_execution: bool


def validate_control_v1(value: object, command: CommandNameV1,
                        default_stage: CommandStageV1) -> CommandControlV1:
    if value is None:
        return CommandControlV1(command, default_stage, CancellationObservationV1.NONE,
                                ProviderOutcomeV1.SUCCESS, 0)
    if type(value) is not CommandControlV1 or value.command is not command:
        raise ValueError("MR010: command control must be exact and command-bound")
    return value


def append_resolution_v1(runtime: Any, control: CommandControlV1, *, outcome: str,
                         model_id: int, session_id: int | None,
                         revision_before: int | None, revision_after: int | None,
                         provider_observed: bool, authoritative_state: bool) -> CommandResolutionFactV1:
    start = len(runtime._transaction_ledger) + 1
    attempt = CommandAttemptFactV1(start, control.command, control.stage,
                                   runtime.runtime_epoch, model_id, session_id,
                                   revision_before)
    resolution = CommandResolutionFactV1(
        start + 1, start, control.command, control.stage, outcome,
        (None if outcome == "SUCCESS" else "MR010" if outcome == "CANCELLED"
         or not provider_observed else "MR011"),
        control.cancellation, control.provider_outcome, provider_observed,
        control.partial_layers, revision_before, revision_after,
        authoritative_state, False, False, False,
    )
    runtime._transaction_ledger = runtime._transaction_ledger + (attempt, resolution)
    return resolution


def telemetry_v1(ledger: tuple[object, ...]) -> SessionTransactionTelemetryV1:
    resolutions = tuple(item for item in ledger if type(item) is CommandResolutionFactV1)
    return SessionTransactionTelemetryV1(
        sum(item.outcome == "SUCCESS" for item in resolutions),
        sum(item.outcome == "CANCELLED" for item in resolutions),
        sum(item.outcome == "FAILED_CLEAN" for item in resolutions),
        sum(item.outcome == "POISONED" for item in resolutions),
        sum(item.outcome == "SUCCESS" and item.command is CommandNameV1.CLOSE
            for item in resolutions),
        False, False, False,
    )


__all__ = (
    "CancellationObservationV1", "CommandAttemptFactV1", "CommandCancelledV1",
    "CommandControlV1", "CommandFailedCleanV1", "CommandNameV1", "CommandPoisonedV1",
    "CommandResolutionFactV1", "CommandResultV1", "CommandStageV1", "CommandSuccessV1",
    "ProviderCommandFailureV1", "ProviderOutcomeV1", "SessionEvidenceV1",
    "SessionTransactionTelemetryV1",
)
