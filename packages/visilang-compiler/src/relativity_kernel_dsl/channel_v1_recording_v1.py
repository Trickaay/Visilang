"""Private serial ChannelV1 recording machine through Slice 10 zero-size channels.

The machine directly owns one exact RecordingResourceArenaV1 and the issued object
identity registries needed to authenticate producer/consumer leases, submissions,
ResourceModel completion tokens, read-map identities, and immutable publication
history. Uniformly EMPTY channels settle entirely through semantic facts and never
create ResourceModel runtime identities.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass, fields, replace
from enum import Enum
import hashlib
import json
from typing import Callable

from .channel_v1 import ChannelBindingSetV1, _validate_channel_binding_set
from .channel_v1_state_v1 import (
    ChannelLifecycleV1,
    ChannelSnapshotV1,
    SlotSnapshotV1,
    SlotStateV1,
    initial_channel_snapshot_v1,
)
from .channel_v1_transitions_v1 import (
    ProducerAbortResultV1,
    ProducerIssuedLeaseRegistryV1,
    ProducerLeaseV1,
    ProducerReserveResultV1,
    ProducerTransitionValidationErrorV1,
    ProducerWaitPredicateV1,
    ProducerWaitTicketV1,
    _lease_digest,
    producer_abort_v1,
    producer_reserve_v1,
)
from .resource_model_recording_arena_v1 import (
    AccessIntentV1,
    ArenaStatusV1,
    ArenaTransitionKindV1,
    ByteRangeV1,
    CompletionStatusV1,
    CompletionTokenV1,
    GpuAccessModeV1,
    GpuCompletionResultV1,
    GpuSubmissionResultV1,
    GpuTransitionKindV1,
    MapLeaseV1,
    MapModeV1,
    MapReadinessV1,
    MapResultV1,
    MappedByteViewV1,
    PoisonedIntervalV1,
    RecordingResourceArenaV1,
    UnmapResultV1,
    ZeroResourceOperationKindV1,
    ZeroResourceTransitionFactV1,
    plan_zero_resource_v1,
)
from .resource_model_v1 import MemoryDomainV1, ResourceModelValidationErrorV1, U64_MAX

CHANNEL_SUBMIT_DIAGNOSTIC_CODES_V1 = ("CH004", "CH006", "CH007", "CH008", "CH014")
CHANNEL_COMPLETION_DIAGNOSTIC_CODES_V1 = ("CH004", "CH008", "CH013", "CH014")
CHANNEL_CONSUMER_DIAGNOSTIC_CODES_V1 = ("CH004", "CH010", "CH011", "CH013", "CH014")
CHANNEL_HISTORY_DIAGNOSTIC_CODES_V1 = ("CH015",)
CHANNEL_IDENTITY_DIAGNOSTIC_CODES_V1 = ("CH012", "CH014")
CHANNEL_ZERO_DIAGNOSTIC_CODES_V1 = ("CH017",)
CHANNEL_WAIT_CLOSE_DIAGNOSTIC_CODES_V1 = ("CH004", "CH012", "CH013", "CH016")


@dataclass(frozen=True, slots=True)
class ChannelSubmitDiagnosticV1:
    code: str
    path: str
    message: str

    def __post_init__(self) -> None:
        if type(self.code) is not str or self.code not in set(
            CHANNEL_SUBMIT_DIAGNOSTIC_CODES_V1 + CHANNEL_COMPLETION_DIAGNOSTIC_CODES_V1
            + CHANNEL_CONSUMER_DIAGNOSTIC_CODES_V1 + CHANNEL_HISTORY_DIAGNOSTIC_CODES_V1
            + CHANNEL_IDENTITY_DIAGNOSTIC_CODES_V1 + CHANNEL_ZERO_DIAGNOSTIC_CODES_V1
            + CHANNEL_WAIT_CLOSE_DIAGNOSTIC_CODES_V1
        ):
            raise TypeError("diagnostic code must be an exact ChannelV1 recording code")
        if type(self.path) is not str or not self.path:
            raise TypeError("diagnostic path must be an exact nonempty string")
        if type(self.message) is not str or not self.message:
            raise TypeError("diagnostic message must be an exact nonempty string")


class ChannelSubmitValidationErrorV1(ValueError):
    """Frozen carrier for one closed ChannelV1 Slice 4 diagnostic."""

    __slots__ = ("diagnostic", "_locked")

    def __init__(self, diagnostic: ChannelSubmitDiagnosticV1) -> None:
        if type(diagnostic) is not ChannelSubmitDiagnosticV1:
            raise TypeError("diagnostic must be an exact ChannelSubmitDiagnosticV1")
        object.__setattr__(self, "diagnostic", diagnostic)
        ValueError.__init__(self, f"{diagnostic.code}: {diagnostic.path}: {diagnostic.message}")
        object.__setattr__(self, "_locked", True)

    def __setattr__(self, name: str, value: object) -> None:
        if name in {"__traceback__", "__context__", "__cause__", "__suppress_context__"}:
            ValueError.__setattr__(self, name, value)
            return
        if getattr(self, "_locked", False):
            raise FrozenInstanceError("cannot assign to frozen submit validation error")
        object.__setattr__(self, name, value)

    def __getattribute__(self, name: str) -> object:
        if name == "__dict__":
            raise AttributeError(name)
        return ValueError.__getattribute__(self, name)


@dataclass(frozen=True, slots=True)
class ChannelProducerSubmissionV1:
    channel_id: str
    channel_epoch: int
    slot_index: int
    resource_id: str
    allocation_id: str
    allocation_generation: int
    slot_epoch: int
    frame_sequence: int
    lease_id: str
    lease_digest: str
    completion_token: CompletionTokenV1
    token_digest: str
    submission_digest: str

    def __post_init__(self) -> None:
        _validate_submission_shape(self)


@dataclass(frozen=True, slots=True)
class ChannelSubmitFactV1:
    kind: str
    channel_id: str
    channel_epoch: int
    slot_index: int
    allocation_generation: int
    slot_epoch: int
    frame_sequence: int
    lease_id: str
    operation_id: str
    token_digest: str
    submission_digest: str

    def __post_init__(self) -> None:
        if self.kind != "SUBMIT" or type(self.kind) is not str:
            raise TypeError("kind must be exact SUBMIT")
        _text(self.channel_id, "channel_id")
        for name in ("channel_epoch", "allocation_generation", "slot_epoch", "frame_sequence"):
            _positive_u64(getattr(self, name), name)
        if type(self.slot_index) is not int or not 0 <= self.slot_index < 3:
            raise TypeError("slot_index must be an exact slot index")
        for name in ("lease_id", "operation_id"):
            _text(getattr(self, name), name)
        _sha256(self.token_digest, "token_digest")
        _sha256(self.submission_digest, "submission_digest")


@dataclass(frozen=True, slots=True)
class EmptyPayloadV1:
    """Semantic zero-byte payload with no map, handle, or adapter identity."""

    resource_id: str
    byte_count: int

    def __post_init__(self) -> None:
        _text(self.resource_id, "resource_id")
        if type(self.byte_count) is not int or self.byte_count != 0:
            raise TypeError("byte_count must be exact zero")


@dataclass(frozen=True, slots=True)
class ChannelSubmitResultV1:
    snapshot: ChannelSnapshotV1
    submission: ChannelProducerSubmissionV1 | None
    token: CompletionTokenV1 | None
    facts: tuple[object, ...]

    def __post_init__(self) -> None:
        if type(self.snapshot) is not ChannelSnapshotV1:
            raise TypeError("snapshot must be an exact ChannelSnapshotV1")
        if self.submission is None or self.token is None:
            if self.submission is not None or self.token is not None:
                raise TypeError("semantic zero submission identity must be exact EMPTY")
            if (
                type(self.facts) is not tuple or len(self.facts) < 3
                or type(self.facts[0]) is not ZeroResourceTransitionFactV1
                or type(self.facts[1]) is not ChannelZeroCompletedFactV1
                or type(self.facts[-1]) not in {ChannelPublicationFactV1, ChannelZeroCompletedFactV1}
            ):
                raise TypeError("semantic zero submit result has one exact settled shape")
            return
        if type(self.submission) is not ChannelProducerSubmissionV1:
            raise TypeError("submission must be an exact ChannelProducerSubmissionV1")
        if type(self.token) is not CompletionTokenV1 or self.token is not self.submission.completion_token:
            raise TypeError("token must be the exact submission completion token")
        if type(self.facts) is not tuple or len(self.facts) != 1 or type(self.facts[0]) is not ChannelSubmitFactV1:
            raise TypeError("facts must be an exact one-fact tuple")


@dataclass(frozen=True, slots=True)
class ChannelCompletionResultV1:
    snapshot: ChannelSnapshotV1
    backing_result: GpuCompletionResultV1
    facts: tuple[object, ...]

    def __post_init__(self) -> None:
        if type(self.snapshot) is not ChannelSnapshotV1:
            raise TypeError("snapshot must be an exact ChannelSnapshotV1")
        if type(self.backing_result) is not GpuCompletionResultV1:
            raise TypeError("backing_result must be an exact GpuCompletionResultV1")
        if type(self.facts) is not tuple:
            raise TypeError("facts must be an exact tuple")


class ChannelCompletionDispositionV1(Enum):
    PUBLISHED = "PUBLISHED"
    SUCCEEDED_STALE = "SUCCEEDED_STALE"
    FAILED_CLEAN = "FAILED_CLEAN"
    FAILED_POISONED = "FAILED_POISONED"


@dataclass(frozen=True, slots=True)
class ChannelZeroCompletedFactV1:
    """Successful semantic completion with no ResourceModel completion identity."""

    kind: str
    channel_id: str
    channel_epoch: int
    slot_index: int
    slot_epoch: int
    frame_sequence: int
    completion_sequence: int
    disposition: ChannelCompletionDispositionV1

    def __post_init__(self) -> None:
        if type(self.kind) is not str or self.kind != "ZERO_COMPLETED":
            raise TypeError("kind must be exact ZERO_COMPLETED")
        _text(self.channel_id, "channel_id")
        _positive_u64(self.channel_epoch, "channel_epoch")
        _fact_slot(self.slot_index)
        for name in ("slot_epoch", "frame_sequence", "completion_sequence"):
            _positive_u64(getattr(self, name), name)
        if self.disposition not in {
            ChannelCompletionDispositionV1.PUBLISHED,
            ChannelCompletionDispositionV1.SUCCEEDED_STALE,
        }:
            raise TypeError("zero completion disposition must be PUBLISHED or SUCCEEDED_STALE")


@dataclass(frozen=True, slots=True)
class ChannelTerminalFailureEvidenceV1:
    diagnostic_code: str
    mutation_possible: bool | None
    mutation_known: bool
    backing_status: CompletionStatusV1
    allocation_status: ArenaStatusV1
    poison_start: int | None
    poison_end: int | None
    poison_reason: str | None

    def __post_init__(self) -> None:
        if self.diagnostic_code != "CH009" or type(self.diagnostic_code) is not str:
            raise TypeError("diagnostic_code must be exact CH009")
        if self.mutation_possible is not None and type(self.mutation_possible) is not bool:
            raise TypeError("mutation_possible must be None or an exact bool")
        if type(self.mutation_known) is not bool:
            raise TypeError("mutation_known must be an exact bool")
        if self.backing_status is not CompletionStatusV1.FAILED:
            raise TypeError("backing_status must be exact FAILED")
        poisoned = self.allocation_status is ArenaStatusV1.POISONED
        if not poisoned and self.allocation_status is not ArenaStatusV1.IDLE:
            raise TypeError("allocation_status must be exact IDLE or POISONED")
        poison_fields = (self.poison_start, self.poison_end, self.poison_reason)
        if poisoned:
            if (
                type(self.poison_start) is not int or self.poison_start != 0
                or type(self.poison_end) is not int or self.poison_end <= 0
                or self.poison_reason != "GPU_COMPLETION_FAILURE"
            ):
                raise TypeError("poison evidence must bind the exact full-range RM poison")
        elif any(value is not None for value in poison_fields):
            raise TypeError("clean failure cannot carry poison evidence")


@dataclass(frozen=True, slots=True)
class ChannelProducerFailedFactV1:
    kind: str
    disposition: ChannelCompletionDispositionV1
    channel_id: str
    channel_epoch: int
    slot_index: int
    allocation_generation: int
    slot_epoch: int
    frame_sequence: int
    completion_sequence: int
    submission_digest: str
    token_digest: str
    evidence: ChannelTerminalFailureEvidenceV1

    def __post_init__(self) -> None:
        if self.kind != "PRODUCER_FAILED" or type(self.kind) is not str:
            raise TypeError("kind must be exact PRODUCER_FAILED")
        if self.disposition not in {
            ChannelCompletionDispositionV1.FAILED_CLEAN,
            ChannelCompletionDispositionV1.FAILED_POISONED,
        }:
            raise TypeError("disposition must be an exact failed disposition")
        _completion_fact_common(self)
        if type(self.evidence) is not ChannelTerminalFailureEvidenceV1:
            raise TypeError("evidence must be exact ChannelTerminalFailureEvidenceV1")
        expected = (
            ChannelCompletionDispositionV1.FAILED_POISONED
            if self.evidence.allocation_status is ArenaStatusV1.POISONED
            else ChannelCompletionDispositionV1.FAILED_CLEAN
        )
        if self.disposition is not expected:
            raise TypeError("failure disposition and terminal evidence disagree")


@dataclass(frozen=True, slots=True)
class ChannelSlotPoisonedFactV1:
    kind: str
    channel_id: str
    channel_epoch: int
    slot_index: int
    allocation_generation: int
    slot_epoch: int
    frame_sequence: int
    completion_sequence: int
    start: int
    end: int
    reason: str
    backing_status: ArenaStatusV1

    def __post_init__(self) -> None:
        if self.kind != "SLOT_POISONED" or type(self.kind) is not str:
            raise TypeError("kind must be exact SLOT_POISONED")
        _text(self.channel_id, "channel_id")
        for name in (
            "channel_epoch", "allocation_generation", "slot_epoch",
            "frame_sequence", "completion_sequence",
        ):
            _positive_u64(getattr(self, name), name)
        _fact_slot(self.slot_index)
        if type(self.start) is not int or self.start != 0:
            raise TypeError("start must be exact zero")
        _positive_u64(self.end, "end")
        if self.reason != "GPU_COMPLETION_FAILURE" or type(self.reason) is not str:
            raise TypeError("reason must be exact GPU_COMPLETION_FAILURE")
        if self.backing_status is not ArenaStatusV1.POISONED:
            raise TypeError("backing_status must be exact POISONED")


class ChannelPublicationDropReasonV1(Enum):
    SUPERSEDED_UNACQUIRED = "SUPERSEDED_UNACQUIRED"


@dataclass(frozen=True, slots=True)
class ChannelProducerCompletedFactV1:
    kind: str
    disposition: ChannelCompletionDispositionV1
    channel_id: str
    channel_epoch: int
    slot_index: int
    allocation_generation: int
    slot_epoch: int
    frame_sequence: int
    completion_sequence: int
    submission_digest: str
    token_digest: str
    backing_publication_sequence: int

    def __post_init__(self) -> None:
        if self.kind != "PRODUCER_COMPLETED" or type(self.kind) is not str:
            raise TypeError("kind must be exact PRODUCER_COMPLETED")
        if type(self.disposition) is not ChannelCompletionDispositionV1:
            raise TypeError("disposition must be exact")
        _completion_fact_common(self)
        _positive_u64(self.backing_publication_sequence, "backing_publication_sequence")


@dataclass(frozen=True, slots=True)
class ChannelPublicationFactV1:
    kind: str
    channel_id: str
    channel_epoch: int
    slot_index: int
    frame_sequence: int
    completion_sequence: int
    publication_sequence: int

    def __post_init__(self) -> None:
        if self.kind != "PUBLICATION" or type(self.kind) is not str:
            raise TypeError("kind must be exact PUBLICATION")
        _publication_fact_common(self)


@dataclass(frozen=True, slots=True)
class ChannelPublicationHistoryEntryV1:
    channel_id: str
    channel_epoch: int
    slot_index: int
    resource_id: str
    allocation_id: str | None
    allocation_generation: int | None
    slot_epoch: int
    frame_sequence: int
    completion_sequence: int
    publication_sequence: int

    def __post_init__(self) -> None:
        _text(self.channel_id, "channel_id")
        _positive_u64(self.channel_epoch, "channel_epoch")
        _fact_slot(self.slot_index)
        _text(self.resource_id, "resource_id")
        if self.allocation_id is None or self.allocation_generation is None:
            if self.allocation_id is not None or self.allocation_generation is not None:
                raise TypeError("allocation identity must be wholly present or exact EMPTY")
        else:
            _text(self.allocation_id, "allocation_id")
            _positive_u64(self.allocation_generation, "allocation_generation")
        for name in ("slot_epoch", "frame_sequence", "completion_sequence", "publication_sequence"):
            _positive_u64(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class ChannelSucceededStaleFactV1:
    kind: str
    channel_id: str
    channel_epoch: int
    slot_index: int
    frame_sequence: int
    completion_sequence: int

    def __post_init__(self) -> None:
        if self.kind != "SUCCEEDED_STALE" or type(self.kind) is not str:
            raise TypeError("kind must be exact SUCCEEDED_STALE")
        _text(self.channel_id, "channel_id")
        _positive_u64(self.channel_epoch, "channel_epoch")
        _fact_slot(self.slot_index)
        _positive_u64(self.frame_sequence, "frame_sequence")
        _positive_u64(self.completion_sequence, "completion_sequence")


@dataclass(frozen=True, slots=True)
class ChannelPublicationDroppedFactV1:
    kind: str
    reason: ChannelPublicationDropReasonV1
    channel_id: str
    channel_epoch: int
    slot_index: int
    frame_sequence: int
    completion_sequence: int
    publication_sequence: int
    superseding_frame_sequence: int
    superseding_publication_sequence: int

    def __post_init__(self) -> None:
        if self.kind != "PUBLICATION_DROPPED" or type(self.kind) is not str:
            raise TypeError("kind must be exact PUBLICATION_DROPPED")
        if self.reason is not ChannelPublicationDropReasonV1.SUPERSEDED_UNACQUIRED:
            raise TypeError("reason must be exact SUPERSEDED_UNACQUIRED")
        _publication_fact_common(self)
        _positive_u64(self.superseding_frame_sequence, "superseding_frame_sequence")
        _positive_u64(self.superseding_publication_sequence, "superseding_publication_sequence")


class ChannelPollStatusV1(Enum):
    EMPTY = "EMPTY"
    UNCHANGED = "UNCHANGED"
    AVAILABLE = "AVAILABLE"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass(frozen=True, slots=True)
class ChannelCurrentMetadataV1:
    channel_id: str
    channel_epoch: int
    slot_index: int
    resource_id: str
    allocation_id: str | None
    allocation_generation: int | None
    slot_epoch: int
    frame_sequence: int
    completion_sequence: int
    publication_sequence: int

    def __post_init__(self) -> None:
        _text(self.channel_id, "channel_id")
        _positive_u64(self.channel_epoch, "channel_epoch")
        _fact_slot(self.slot_index)
        _text(self.resource_id, "resource_id")
        if self.allocation_id is None or self.allocation_generation is None:
            if self.allocation_id is not None or self.allocation_generation is not None:
                raise TypeError("allocation identity must be wholly present or exact EMPTY")
        else:
            _text(self.allocation_id, "allocation_id")
            _positive_u64(self.allocation_generation, "allocation_generation")
        for name in ("slot_epoch", "frame_sequence", "completion_sequence", "publication_sequence"):
            _positive_u64(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class ChannelPollResultV1:
    status: ChannelPollStatusV1
    metadata: ChannelCurrentMetadataV1 | None

    def __post_init__(self) -> None:
        if type(self.status) is not ChannelPollStatusV1:
            raise TypeError("status must be an exact ChannelPollStatusV1")
        if self.metadata is not None and type(self.metadata) is not ChannelCurrentMetadataV1:
            raise TypeError("metadata must be None or exact ChannelCurrentMetadataV1")
        if self.status in {ChannelPollStatusV1.EMPTY, ChannelPollStatusV1.UNAVAILABLE}:
            if self.metadata is not None:
                raise TypeError("EMPTY/UNAVAILABLE cannot carry current metadata")
        elif self.metadata is None:
            raise TypeError("UNCHANGED/AVAILABLE require current metadata")


class ConsumerAcquireCategoryV1(Enum):
    READY = "READY"
    NOT_READY = "NOT_READY"


class ConsumerWaitPredicateV1(Enum):
    NEW_CURRENT_PUBLICATION = "NEW_CURRENT_PUBLICATION"


@dataclass(frozen=True, slots=True)
class ConsumerWaitTicketV1:
    channel_id: str
    channel_epoch: int
    slot_index: None
    resource_id: None
    allocation_id: None
    allocation_generation: None
    slot_epoch: None
    frame_sequence: None
    completion_sequence: None
    publication_sequence: None
    predicate: ConsumerWaitPredicateV1
    after_publication_sequence: int
    attempt_id: str
    diagnostic_code: str

    def __post_init__(self) -> None:
        _text(self.channel_id, "channel_id")
        _positive_u64(self.channel_epoch, "channel_epoch")
        if any(getattr(self, name) is not None for name in (
            "slot_index", "resource_id", "allocation_id", "allocation_generation",
            "slot_epoch", "frame_sequence", "completion_sequence", "publication_sequence",
        )):
            raise TypeError("unselected consumer wait publication identity must be exact EMPTY")
        if self.predicate is not ConsumerWaitPredicateV1.NEW_CURRENT_PUBLICATION:
            raise TypeError("predicate must be exact NEW_CURRENT_PUBLICATION")
        if type(self.after_publication_sequence) is not int or not 0 <= self.after_publication_sequence <= U64_MAX:
            raise TypeError("after_publication_sequence must be an exact u64")
        _text(self.attempt_id, "attempt_id")
        if self.diagnostic_code != "CH010" or type(self.diagnostic_code) is not str:
            raise TypeError("diagnostic_code must be exact CH010")


@dataclass(frozen=True, slots=True)
class ConsumerLeaseV1:
    channel_id: str
    channel_epoch: int
    slot_index: int
    resource_id: str
    allocation_id: str | None
    allocation_generation: int | None
    slot_epoch: int
    frame_sequence: int
    completion_sequence: int
    publication_sequence: int
    map_lease_id: str | None
    map_lease_digest: str | None
    lease_id: str
    lease_digest: str

    def __post_init__(self) -> None:
        _validate_consumer_lease_shape(self)


@dataclass(frozen=True, slots=True)
class ChannelConsumerAcquireFactV1:
    kind: str
    channel_id: str
    channel_epoch: int
    slot_index: int
    allocation_generation: int | None
    slot_epoch: int
    frame_sequence: int
    completion_sequence: int
    publication_sequence: int
    map_lease_id: str | None
    lease_id: str
    lease_digest: str

    def __post_init__(self) -> None:
        if self.kind != "CONSUMER_ACQUIRE" or type(self.kind) is not str:
            raise TypeError("kind must be exact CONSUMER_ACQUIRE")
        _consumer_fact_common(self)
        _sha256(self.lease_digest, "lease_digest")


@dataclass(frozen=True, slots=True)
class ChannelAcquireNotReadyFactV1:
    """Retained observation evidence for one unsuccessful consumer acquire."""

    kind: str
    channel_id: str
    channel_epoch: int
    predicate: ConsumerWaitPredicateV1
    observed_state_revision: str
    after_publication_sequence: int
    observed_publication_sequence: int
    attempt_id: str
    diagnostic_code: str
    reason: str

    def __post_init__(self) -> None:
        if type(self.kind) is not str or self.kind != "ACQUIRE_NOT_READY":
            raise TypeError("kind must be exact ACQUIRE_NOT_READY")
        _text(self.channel_id, "channel_id")
        _positive_u64(self.channel_epoch, "channel_epoch")
        if self.predicate is not ConsumerWaitPredicateV1.NEW_CURRENT_PUBLICATION:
            raise TypeError("predicate must be exact NEW_CURRENT_PUBLICATION")
        _sha256(self.observed_state_revision, "observed_state_revision")
        for name in ("after_publication_sequence", "observed_publication_sequence"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value <= U64_MAX:
                raise TypeError(f"{name} must be an exact u64")
        if self.after_publication_sequence > self.observed_publication_sequence:
            raise TypeError("observed publication cannot precede the consumer cursor")
        _text(self.attempt_id, "attempt_id")
        if type(self.diagnostic_code) is not str or self.diagnostic_code != "CH010":
            raise TypeError("diagnostic_code must be exact CH010")
        if type(self.reason) is not str or self.reason not in {
            "NO_CURRENT_PUBLICATION", "ACTIVE_CONSUMER_HOLD",
            "CURRENT_ALREADY_ACQUIRED", "MAP_NOT_READY",
        }:
            raise TypeError("reason must be one exact acquire-not-ready reason")


@dataclass(frozen=True, slots=True)
class ChannelCursorSkippedPublicationFactV1:
    kind: str
    channel_id: str
    channel_epoch: int
    slot_index: int
    allocation_generation: int | None
    slot_epoch: int
    frame_sequence: int
    completion_sequence: int
    publication_sequence: int
    previous_consumer_cursor: int
    acquired_publication_sequence: int

    def __post_init__(self) -> None:
        if self.kind != "CURSOR_SKIPPED_PUBLICATION" or type(self.kind) is not str:
            raise TypeError("kind must be exact CURSOR_SKIPPED_PUBLICATION")
        _text(self.channel_id, "channel_id")
        _positive_u64(self.channel_epoch, "channel_epoch")
        _fact_slot(self.slot_index)
        if self.allocation_generation is not None:
            _positive_u64(self.allocation_generation, "allocation_generation")
        for name in (
            "slot_epoch", "frame_sequence", "completion_sequence", "publication_sequence",
            "acquired_publication_sequence",
        ):
            _positive_u64(getattr(self, name), name)
        if type(self.previous_consumer_cursor) is not int or not 0 <= self.previous_consumer_cursor <= U64_MAX:
            raise TypeError("previous_consumer_cursor must be an exact u64")
        if not self.previous_consumer_cursor < self.publication_sequence < self.acquired_publication_sequence:
            raise TypeError("skipped publication must be strictly inside the acquired cursor jump")


@dataclass(frozen=True, slots=True)
class ChannelConsumerReleaseFactV1:
    kind: str
    channel_id: str
    channel_epoch: int
    slot_index: int
    allocation_generation: int | None
    slot_epoch: int
    frame_sequence: int
    completion_sequence: int
    publication_sequence: int
    map_lease_id: str | None
    lease_id: str
    released_state: SlotStateV1

    def __post_init__(self) -> None:
        if self.kind != "CONSUMER_RELEASE" or type(self.kind) is not str:
            raise TypeError("kind must be exact CONSUMER_RELEASE")
        _consumer_fact_common(self)
        if self.released_state not in {SlotStateV1.CURRENT, SlotStateV1.FREE}:
            raise TypeError("released_state must be exact CURRENT or FREE")


@dataclass(frozen=True, slots=True)
class ChannelConsumerAcquireResultV1:
    category: ConsumerAcquireCategoryV1
    snapshot: ChannelSnapshotV1
    lease: ConsumerLeaseV1 | None
    map_lease: MapLeaseV1 | None
    view: MappedByteViewV1 | EmptyPayloadV1 | None
    map_result: MapResultV1 | None
    wait_ticket: ConsumerWaitTicketV1 | None
    facts: tuple[object, ...]

    def __post_init__(self) -> None:
        if type(self.category) is not ConsumerAcquireCategoryV1:
            raise TypeError("category must be exact ConsumerAcquireCategoryV1")
        if type(self.snapshot) is not ChannelSnapshotV1:
            raise TypeError("snapshot must be exact ChannelSnapshotV1")
        if self.category is ConsumerAcquireCategoryV1.NOT_READY:
            if any(value is not None for value in (self.lease, self.map_lease, self.view, self.map_result)):
                raise TypeError("NOT_READY cannot carry mapped consumer data")
            if (
                type(self.wait_ticket) is not ConsumerWaitTicketV1
                or type(self.facts) is not tuple or len(self.facts) != 1
                or type(self.facts[0]) is not ChannelAcquireNotReadyFactV1
            ):
                raise TypeError("NOT_READY requires one wait ticket and one exact observation fact")
        elif type(self.view) is EmptyPayloadV1:
            if (
                type(self.lease) is not ConsumerLeaseV1
                or self.map_lease is not None or self.map_result is not None
                or self.wait_ticket is not None
                or type(self.facts) is not tuple or not self.facts
                or type(self.facts[-1]) is not ChannelConsumerAcquireFactV1
                or any(type(fact) is not ChannelCursorSkippedPublicationFactV1 for fact in self.facts[:-1])
            ):
                raise TypeError("READY semantic EMPTY acquire has one exact shape")
        elif (
            type(self.lease) is not ConsumerLeaseV1
            or type(self.map_lease) is not MapLeaseV1
            or type(self.view) is not MappedByteViewV1
            or type(self.map_result) is not MapResultV1
            or self.map_result.lease is not self.map_lease
            or self.map_result.view is not self.view
            or self.wait_ticket is not None
            or type(self.facts) is not tuple or not self.facts
            or type(self.facts[-1]) is not ChannelConsumerAcquireFactV1
            or any(type(fact) is not ChannelCursorSkippedPublicationFactV1 for fact in self.facts[:-1])
        ):
            raise TypeError("READY acquire result has one exact mapped shape")

    @property
    def payload(self) -> EmptyPayloadV1 | None:
        return self.view if type(self.view) is EmptyPayloadV1 else None


@dataclass(frozen=True, slots=True)
class ChannelConsumerReleaseResultV1:
    snapshot: ChannelSnapshotV1
    backing_result: UnmapResultV1 | None
    facts: tuple[ChannelConsumerReleaseFactV1, ...]

    def __post_init__(self) -> None:
        if type(self.snapshot) is not ChannelSnapshotV1:
            raise TypeError("snapshot must be exact ChannelSnapshotV1")
        if self.backing_result is not None and type(self.backing_result) is not UnmapResultV1:
            raise TypeError("backing_result must be None or an exact UnmapResultV1")
        if type(self.facts) is not tuple or len(self.facts) != 1 or type(self.facts[0]) is not ChannelConsumerReleaseFactV1:
            raise TypeError("facts must be an exact one-fact tuple")
        if (self.backing_result is None) != (self.facts[0].map_lease_id is None):
            raise TypeError("semantic release and backing result identities disagree")


class ChannelWaitPredicateV1(Enum):
    FREE_SLOT = "FREE_SLOT"
    NEW_PUBLICATION = "NEW_PUBLICATION"
    DRAINED = "DRAINED"


class ChannelWaitOutcomeV1(Enum):
    READY = "READY"
    NOT_READY = "NOT_READY"
    TIMED_OUT = "TIMED_OUT"


@dataclass(frozen=True, slots=True)
class ChannelWaitResolvedFactV1:
    """Retained evidence for one accepted injected wait observation."""

    kind: str
    channel_id: str
    channel_epoch: int
    ticket_type: str
    ticket_id: str
    ticket_digest: str
    predicate: ChannelWaitPredicateV1
    observed_state_revision: str
    result: ChannelWaitOutcomeV1
    duration_ns: None
    duration_unavailable_reason: str

    def __post_init__(self) -> None:
        if type(self.kind) is not str or self.kind != "WAIT_RESOLVED":
            raise TypeError("kind must be exact WAIT_RESOLVED")
        _text(self.channel_id, "channel_id")
        _positive_u64(self.channel_epoch, "channel_epoch")
        _text(self.ticket_type, "ticket_type")
        _text(self.ticket_id, "ticket_id")
        _sha256(self.ticket_digest, "ticket_digest")
        if type(self.predicate) is not ChannelWaitPredicateV1:
            raise TypeError("predicate must be exact ChannelWaitPredicateV1")
        _sha256(self.observed_state_revision, "observed_state_revision")
        if type(self.result) is not ChannelWaitOutcomeV1:
            raise TypeError("result must be exact ChannelWaitOutcomeV1")
        if self.duration_ns is not None:
            raise TypeError("injected wait fact has no measured duration")
        if self.duration_unavailable_reason != "INJECTED_OUTCOME_NO_CLOCK":
            raise TypeError("duration reason must be exact INJECTED_OUTCOME_NO_CLOCK")


@dataclass(frozen=True, slots=True)
class ChannelWaitResolutionV1:
    outcome: ChannelWaitOutcomeV1
    predicate: ChannelWaitPredicateV1
    duration_ns: None
    duration_unavailable_reason: str
    facts: tuple[ChannelWaitResolvedFactV1, ...]

    def __post_init__(self) -> None:
        if type(self.outcome) is not ChannelWaitOutcomeV1:
            raise TypeError("outcome must be an exact ChannelWaitOutcomeV1")
        if type(self.predicate) is not ChannelWaitPredicateV1:
            raise TypeError("predicate must be an exact ChannelWaitPredicateV1")
        if self.duration_ns is not None:
            raise TypeError("injected waits have no measured duration")
        if self.duration_unavailable_reason != "INJECTED_OUTCOME_NO_CLOCK":
            raise TypeError("duration reason must be exact INJECTED_OUTCOME_NO_CLOCK")
        if type(self.facts) is not tuple or len(self.facts) != 1 or type(self.facts[0]) is not ChannelWaitResolvedFactV1:
            raise TypeError("wait resolution requires one exact retained fact")


@dataclass(frozen=True, slots=True)
class CloseWaitTicketV1:
    channel_id: str
    channel_epoch: int
    predicate: ChannelWaitPredicateV1
    observed_state_revision: str
    observed_publication_sequence: int
    observed_producer_cursor: int
    observed_consumer_cursor: int
    discard_unacquired: bool
    ticket_id: str
    ticket_digest: str

    def __post_init__(self) -> None:
        _text(self.channel_id, "channel_id")
        _positive_u64(self.channel_epoch, "channel_epoch")
        if self.predicate is not ChannelWaitPredicateV1.DRAINED:
            raise TypeError("close wait predicate must be exact DRAINED")
        _sha256(self.observed_state_revision, "observed_state_revision")
        if type(self.observed_publication_sequence) is not int or not 0 <= self.observed_publication_sequence <= U64_MAX:
            raise TypeError("observed publication must be an exact u64")
        if type(self.observed_producer_cursor) is not int or not 0 <= self.observed_producer_cursor < 3:
            raise TypeError("observed producer cursor must be an exact slot cursor")
        if type(self.observed_consumer_cursor) is not int or not 0 <= self.observed_consumer_cursor <= U64_MAX:
            raise TypeError("observed consumer cursor must be an exact u64")
        if type(self.discard_unacquired) is not bool:
            raise TypeError("discard_unacquired must be an exact bool")
        _text(self.ticket_id, "ticket_id")
        _sha256(self.ticket_digest, "ticket_digest")


class ChannelCloseCategoryV1(Enum):
    DRAINING = "DRAINING"
    NOT_READY = "NOT_READY"
    CLOSED = "CLOSED"


@dataclass(frozen=True, slots=True)
class ChannelLifecycleFactV1:
    kind: str
    channel_id: str
    channel_epoch: int
    previous: ChannelLifecycleV1
    current: ChannelLifecycleV1

    def __post_init__(self) -> None:
        if self.kind not in {"BEGIN_CLOSE", "CLOSED"} or type(self.kind) is not str:
            raise TypeError("kind must be exact BEGIN_CLOSE or CLOSED")
        _text(self.channel_id, "channel_id")
        _positive_u64(self.channel_epoch, "channel_epoch")
        expected = (
            (ChannelLifecycleV1.OPEN, ChannelLifecycleV1.DRAINING)
            if self.kind == "BEGIN_CLOSE"
            else (ChannelLifecycleV1.DRAINING, ChannelLifecycleV1.CLOSED)
        )
        if (self.previous, self.current) != expected:
            raise TypeError("lifecycle fact transition is invalid")


@dataclass(frozen=True, slots=True)
class ChannelShutdownDroppedFactV1:
    kind: str
    reason: str
    channel_id: str
    channel_epoch: int
    slot_index: int
    frame_sequence: int
    completion_sequence: int
    publication_sequence: int

    def __post_init__(self) -> None:
        if self.kind != "SHUTDOWN_DROPPED" or self.reason != "SHUTDOWN_DROPPED":
            raise TypeError("shutdown drop kind/reason must be exact SHUTDOWN_DROPPED")
        _text(self.channel_id, "channel_id")
        _positive_u64(self.channel_epoch, "channel_epoch")
        _fact_slot(self.slot_index)
        for name in ("frame_sequence", "completion_sequence", "publication_sequence"):
            _positive_u64(getattr(self, name), name)


@dataclass(frozen=True, slots=True)
class ChannelCloseResultV1:
    category: ChannelCloseCategoryV1
    snapshot: ChannelSnapshotV1
    wait_ticket: CloseWaitTicketV1 | None
    facts: tuple[object, ...]

    def __post_init__(self) -> None:
        if type(self.category) is not ChannelCloseCategoryV1:
            raise TypeError("category must be an exact ChannelCloseCategoryV1")
        if type(self.snapshot) is not ChannelSnapshotV1 or type(self.facts) is not tuple:
            raise TypeError("close result snapshot/facts have exact record types")
        if self.category is ChannelCloseCategoryV1.NOT_READY:
            if type(self.wait_ticket) is not CloseWaitTicketV1 or self.facts:
                raise TypeError("NOT_READY close requires one ticket and no facts")
        elif self.wait_ticket is not None or not self.facts:
            raise TypeError("lifecycle transition requires facts and no wait ticket")


def _fail(code: str, path: str, message: str) -> None:
    raise ChannelSubmitValidationErrorV1(ChannelSubmitDiagnosticV1(code, path, message))


def _text(value: object, path: str) -> str:
    if type(value) is not str or not value or "\x00" in value:
        raise TypeError(f"{path} must be an exact nonempty NUL-free string")
    return value


def _positive_u64(value: object, path: str) -> int:
    if type(value) is not int or not 1 <= value <= U64_MAX:
        raise TypeError(f"{path} must be an exact positive u64 integer")
    return value


def _sha256(value: object, path: str) -> str:
    if type(value) is not str or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise TypeError(f"{path} must be an exact lowercase SHA-256")
    return value


def _fact_slot(value: object) -> int:
    if type(value) is not int or not 0 <= value < 3:
        raise TypeError("slot_index must be an exact slot index")
    return value


def _completion_fact_common(value: object) -> None:
    _text(getattr(value, "channel_id"), "channel_id")
    _positive_u64(getattr(value, "channel_epoch"), "channel_epoch")
    _fact_slot(getattr(value, "slot_index"))
    for name in ("allocation_generation", "slot_epoch", "frame_sequence", "completion_sequence"):
        _positive_u64(getattr(value, name), name)
    _sha256(getattr(value, "submission_digest"), "submission_digest")
    _sha256(getattr(value, "token_digest"), "token_digest")


def _publication_fact_common(value: object) -> None:
    _text(getattr(value, "channel_id"), "channel_id")
    _positive_u64(getattr(value, "channel_epoch"), "channel_epoch")
    _fact_slot(getattr(value, "slot_index"))
    for name in ("frame_sequence", "completion_sequence", "publication_sequence"):
        _positive_u64(getattr(value, name), name)


def _consumer_fact_common(value: object) -> None:
    _text(getattr(value, "channel_id"), "channel_id")
    _positive_u64(getattr(value, "channel_epoch"), "channel_epoch")
    _fact_slot(getattr(value, "slot_index"))
    allocation_generation = getattr(value, "allocation_generation")
    map_lease_id = getattr(value, "map_lease_id")
    if allocation_generation is None or map_lease_id is None:
        if allocation_generation is not None or map_lease_id is not None:
            raise TypeError("allocation/map identity must be wholly present or exact EMPTY")
    else:
        _positive_u64(allocation_generation, "allocation_generation")
        _text(map_lease_id, "map_lease_id")
    for name in ("slot_epoch", "frame_sequence", "completion_sequence", "publication_sequence"):
        _positive_u64(getattr(value, name), name)
    _text(getattr(value, "lease_id"), "lease_id")


def _consumer_lease_payload(value: ConsumerLeaseV1) -> dict[str, object]:
    return {
        field.name: getattr(value, field.name)
        for field in fields(ConsumerLeaseV1)
        if field.name != "lease_digest"
    }


def _consumer_lease_digest(value: ConsumerLeaseV1) -> str:
    canonical = json.dumps(
        _consumer_lease_payload(value), ensure_ascii=True, allow_nan=False,
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_consumer_lease_shape(value: object) -> ConsumerLeaseV1:
    if type(value) is not ConsumerLeaseV1:
        raise TypeError("lease must be an exact ConsumerLeaseV1")
    lease = value
    _text(lease.channel_id, "channel_id")
    _positive_u64(lease.channel_epoch, "channel_epoch")
    _fact_slot(lease.slot_index)
    _text(lease.resource_id, "resource_id")
    if lease.allocation_id is None or lease.allocation_generation is None:
        if lease.allocation_id is not None or lease.allocation_generation is not None:
            raise TypeError("allocation identity must be wholly present or exact EMPTY")
    else:
        _text(lease.allocation_id, "allocation_id")
        _positive_u64(lease.allocation_generation, "allocation_generation")
    if lease.map_lease_id is None or lease.map_lease_digest is None:
        if lease.map_lease_id is not None or lease.map_lease_digest is not None:
            raise TypeError("map identity must be wholly present or exact EMPTY")
    else:
        _text(lease.map_lease_id, "map_lease_id")
        _sha256(lease.map_lease_digest, "map_lease_digest")
    _text(lease.lease_id, "lease_id")
    for name in ("slot_epoch", "frame_sequence", "completion_sequence", "publication_sequence"):
        _positive_u64(getattr(lease, name), name)
    _sha256(lease.lease_digest, "lease_digest")
    return lease


def _token_payload(token: CompletionTokenV1) -> dict[str, object]:
    return {
        "adapter_id": token.adapter_id,
        "allocation_generations": [list(item) for item in token.allocation_generations],
        "arena_id": token.arena_id,
        "digest": token.digest,
        "operation_id": token.operation_id,
    }


def _submission_payload(value: ChannelProducerSubmissionV1) -> dict[str, object]:
    return {
        "allocation_generation": value.allocation_generation,
        "allocation_id": value.allocation_id,
        "channel_epoch": value.channel_epoch,
        "channel_id": value.channel_id,
        "completion_token": _token_payload(value.completion_token),
        "frame_sequence": value.frame_sequence,
        "lease_digest": value.lease_digest,
        "lease_id": value.lease_id,
        "resource_id": value.resource_id,
        "slot_epoch": value.slot_epoch,
        "slot_index": value.slot_index,
        "token_digest": value.token_digest,
    }


def _submission_digest(value: ChannelProducerSubmissionV1) -> str:
    canonical = json.dumps(
        _submission_payload(value), ensure_ascii=True, allow_nan=False,
        sort_keys=True, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _validate_token_shape(token: object) -> CompletionTokenV1:
    if type(token) is not CompletionTokenV1:
        raise TypeError("completion token must be exact")
    for name in ("arena_id", "adapter_id", "operation_id"):
        _text(getattr(token, name), f"completion_token.{name}")
    if type(token.allocation_generations) is not tuple or not token.allocation_generations:
        raise TypeError("completion token generations must be an exact nonempty tuple")
    for item in token.allocation_generations:
        if type(item) is not tuple or len(item) != 2:
            raise TypeError("completion token generation must be an exact pair")
        _text(item[0], "completion_token.allocation_id")
        _positive_u64(item[1], "completion_token.generation")
    if len(set(token.allocation_generations)) != len(token.allocation_generations):
        raise TypeError("completion token generations must be unique")
    _sha256(token.digest, "completion_token.digest")
    return token


def _validate_submission_shape(value: object) -> ChannelProducerSubmissionV1:
    if type(value) is not ChannelProducerSubmissionV1:
        raise TypeError("submission must be an exact ChannelProducerSubmissionV1")
    submission = value
    _text(submission.channel_id, "channel_id")
    _positive_u64(submission.channel_epoch, "channel_epoch")
    if type(submission.slot_index) is not int or not 0 <= submission.slot_index < 3:
        raise TypeError("slot_index must be an exact slot index")
    for name in ("resource_id", "allocation_id", "lease_id"):
        _text(getattr(submission, name), name)
    for name in ("allocation_generation", "slot_epoch", "frame_sequence"):
        _positive_u64(getattr(submission, name), name)
    _sha256(submission.lease_digest, "lease_digest")
    token = _validate_token_shape(submission.completion_token)
    _sha256(submission.token_digest, "token_digest")
    _sha256(submission.submission_digest, "submission_digest")
    if submission.token_digest != token.digest:
        raise TypeError("token digest binding mismatch")
    if submission.submission_digest != _submission_digest(submission):
        raise TypeError("submission digest mismatch")
    return submission


def _slot_copy(slot: SlotSnapshotV1, **changes: object) -> SlotSnapshotV1:
    values = {field.name: getattr(slot, field.name) for field in fields(SlotSnapshotV1)}
    values.update(changes)
    return SlotSnapshotV1(**values)


def _snapshot_copy(snapshot: ChannelSnapshotV1, **changes: object) -> ChannelSnapshotV1:
    values = {field.name: getattr(snapshot, field.name) for field in fields(ChannelSnapshotV1)}
    values.update(changes)
    return ChannelSnapshotV1(**values)


def _unchecked_lifecycle(snapshot: ChannelSnapshotV1, lifecycle: ChannelLifecycleV1) -> ChannelSnapshotV1:
    copied = object.__new__(ChannelSnapshotV1)
    for field in fields(ChannelSnapshotV1):
        object.__setattr__(copied, field.name, lifecycle if field.name == "lifecycle" else getattr(snapshot, field.name))
    return copied


class ChannelRecordingMachineV1:
    """Serial recording seam owning exact issued identities and one ResourceModel arena."""

    __slots__ = (
        "binding_set", "_arena", "_snapshot", "_active_lease", "_lease_registry",
        "_submissions", "_cleanup_tokens", "_ledger", "_failure_injector",
        "_fixed_bindings", "_latest_successful_frame", "_active_consumer_lease",
        "_active_consumer_map_lease", "_active_consumer_view", "_publication_history",
        "_issued_current_metadata", "_issued_producer_wait_ticket",
        "_issued_consumer_wait_ticket", "_issued_close_wait_ticket", "_wait_issues",
        "_consumed_wait_ids", "_closed_by_machine", "_zero_size",
    )

    def __init__(
        self,
        binding_set: ChannelBindingSetV1,
        arena: RecordingResourceArenaV1,
        *,
        failure_injector: Callable[[str, object], None] | None = None,
    ) -> None:
        if type(binding_set) is not ChannelBindingSetV1:
            _fail("CH014", "binding_set", "must be an exact ChannelBindingSetV1")
        try:
            joined = _validate_channel_binding_set(binding_set)
        except Exception:
            _fail("CH014", "binding_set", "must satisfy the exact fixed binding contract")
        if type(arena) is not RecordingResourceArenaV1:
            _fail("CH014", "arena", "must be an exact RecordingResourceArenaV1")
        if failure_injector is not None and not callable(failure_injector):
            _fail("CH014", "failure_injector", "must be None or callable")
        fixed = tuple(
            (
                physical.allocation_id, physical.generation, physical.adapter_id,
                physical.bindings[0].resource_id, physical.bindings[0].length_bytes,
            )
            for physical in joined.physical_snapshots
        )
        zero_size = joined.logical_descriptors[0].logical_byte_length == 0
        if not zero_size:
            try:
                for index, resource_id in enumerate(joined.descriptor.slot_resource_ids):
                    handle = arena.handle_for(resource_id)
                    physical = joined.physical_snapshots[index]
                    observed = (
                        handle.arena_id, handle.adapter_id, handle.resource_id,
                        handle.allocation_id, handle.generation,
                    )
                    expected = (
                        joined.arena_id, joined.adapter_id, resource_id,
                        physical.allocation_id, physical.generation,
                    )
                    if observed != expected:
                        _fail("CH014", f"slots[{index}]", "arena handle does not match fixed channel binding")
            except ResourceModelValidationErrorV1:
                _fail("CH014", "arena", "does not own every exact channel slot handle")
        self.binding_set = joined
        self._arena = arena
        self._snapshot = initial_channel_snapshot_v1(joined)
        self._active_lease: ProducerLeaseV1 | None = None
        self._lease_registry = ProducerIssuedLeaseRegistryV1(None, ())
        self._submissions: tuple[ChannelProducerSubmissionV1, ...] = ()
        self._cleanup_tokens: tuple[CompletionTokenV1, ...] = ()
        self._ledger: tuple[object, ...] = ()
        self._failure_injector = failure_injector
        self._fixed_bindings = fixed
        self._latest_successful_frame = 0
        self._active_consumer_lease: ConsumerLeaseV1 | None = None
        self._active_consumer_map_lease: MapLeaseV1 | None = None
        self._active_consumer_view: MappedByteViewV1 | None = None
        self._publication_history: tuple[ChannelPublicationHistoryEntryV1, ...] = ()
        self._issued_current_metadata: ChannelCurrentMetadataV1 | None = None
        self._issued_producer_wait_ticket: ProducerWaitTicketV1 | None = None
        self._issued_consumer_wait_ticket: ConsumerWaitTicketV1 | None = None
        self._issued_close_wait_ticket: CloseWaitTicketV1 | None = None
        self._wait_issues: dict[int, tuple[object, ChannelWaitPredicateV1, tuple[object, ...]]] = {}
        self._consumed_wait_ids: set[int] = set()
        self._closed_by_machine = False
        self._zero_size = zero_size

    @property
    def snapshot(self) -> ChannelSnapshotV1:
        return self._snapshot

    @property
    def lifecycle(self) -> ChannelLifecycleV1:
        return self._snapshot.lifecycle

    @property
    def active_lease(self) -> ProducerLeaseV1 | None:
        return self._active_lease

    @property
    def submissions(self) -> tuple[ChannelProducerSubmissionV1, ...]:
        return self._submissions

    @property
    def cleanup_tokens(self) -> tuple[CompletionTokenV1, ...]:
        return self._cleanup_tokens

    @property
    def ledger(self) -> tuple[object, ...]:
        return self._ledger

    @property
    def latest_successful_frame(self) -> int:
        return self._latest_successful_frame

    @property
    def active_consumer_lease(self) -> ConsumerLeaseV1 | None:
        return self._active_consumer_lease

    @property
    def publication_history(self) -> tuple[ChannelPublicationHistoryEntryV1, ...]:
        return self._publication_history

    def _validate_publication_history(self) -> None:
        history = self._publication_history
        if type(history) is not tuple or len(history) != self._snapshot.publication_watermark:
            _fail("CH015", "publication_history", "must contain every publication exactly once")
        for sequence, entry in enumerate(history, 1):
            if type(entry) is not ChannelPublicationHistoryEntryV1:
                _fail("CH015", "publication_history", "entries must be exact immutable publication identities")
            if (
                entry.publication_sequence != sequence
                or entry.channel_id != self._snapshot.descriptor_sha256
                or entry.channel_epoch != self._snapshot.channel_epoch
            ):
                _fail("CH015", "publication_history", "publication identities must be contiguous and channel-bound")

        publications = tuple(fact for fact in self._ledger if type(fact) is ChannelPublicationFactV1)
        if len(publications) != len(history):
            _fail("CH015", "publication_history", "history and PUBLICATION facts must be one-to-one")
        for entry, fact in zip(history, publications):
            if (
                entry.channel_id, entry.channel_epoch, entry.slot_index,
                entry.frame_sequence, entry.completion_sequence, entry.publication_sequence,
            ) != (
                fact.channel_id, fact.channel_epoch, fact.slot_index,
                fact.frame_sequence, fact.completion_sequence, fact.publication_sequence,
            ):
                _fail("CH015", "publication_history", "history identity disagrees with its PUBLICATION fact")

        acquired = tuple(fact for fact in self._ledger if type(fact) is ChannelConsumerAcquireFactV1)
        acquired_sequences = tuple(fact.publication_sequence for fact in acquired)
        if len(acquired_sequences) != len(set(acquired_sequences)) or any(
            sequence < 1 or sequence > len(history) for sequence in acquired_sequences
        ):
            _fail("CH015", "publication_history", "consumer acquisition identities must be unique publications")

        drops = tuple(fact for fact in self._ledger if type(fact) is ChannelPublicationDroppedFactV1)
        drop_sequences = tuple(fact.publication_sequence for fact in drops)
        expected_drops = {
            entry.publication_sequence for entry in history[:-1]
            if entry.publication_sequence not in set(acquired_sequences)
        }
        if (
            len(drop_sequences) != len(set(drop_sequences))
            or set(drop_sequences) != expected_drops
            or len(drops) != self._snapshot.dropped_count
        ):
            _fail("CH015", "publication_history", "drop facts/counter do not exactly classify superseded publications")
        for fact in drops:
            entry = history[fact.publication_sequence - 1]
            if (fact.slot_index, fact.frame_sequence, fact.completion_sequence) != (
                entry.slot_index, entry.frame_sequence, entry.completion_sequence,
            ):
                _fail("CH015", "publication_history", "drop fact carries the wrong publication identity")

        skips = tuple(fact for fact in self._ledger if type(fact) is ChannelCursorSkippedPublicationFactV1)
        skip_sequences = tuple(fact.publication_sequence for fact in skips)
        expected_skips: set[int] = set()
        cursor = 0
        acquired_so_far: set[int] = set()
        for acquire in acquired:
            expected_skips.update(
                entry.publication_sequence for entry in history
                if cursor < entry.publication_sequence < acquire.publication_sequence
                and entry.publication_sequence not in acquired_so_far
            )
            acquired_so_far.add(acquire.publication_sequence)
            cursor = acquire.publication_sequence
        if (
            len(skip_sequences) != len(set(skip_sequences))
            or set(skip_sequences) != expected_skips
            or len(skips) != self._snapshot.skipped_count
        ):
            _fail("CH015", "publication_history", "skip facts/counter do not exactly classify cursor jumps")
        for fact in skips:
            entry = history[fact.publication_sequence - 1]
            if (
                fact.slot_index, fact.allocation_generation, fact.slot_epoch,
                fact.frame_sequence, fact.completion_sequence,
            ) != (
                entry.slot_index, entry.allocation_generation, entry.slot_epoch,
                entry.frame_sequence, entry.completion_sequence,
            ):
                _fail("CH015", "publication_history", "skip fact carries the wrong publication identity")

    def _inject(self, phase: str, context: object) -> None:
        if self._failure_injector is not None:
            self._failure_injector(phase, context)

    def _validate_fixed_binding(self) -> None:
        try:
            observed = tuple(
                (
                    physical.allocation_id, physical.generation, physical.adapter_id,
                    physical.bindings[0].resource_id, physical.bindings[0].length_bytes,
                )
                for physical in self.binding_set.physical_snapshots
            )
        except Exception:
            _fail("CH014", "binding_set", "fixed physical binding shape was mutated")
        if observed != self._fixed_bindings:
            _fail("CH014", "binding_set", "fixed physical binding identity or generation drifted")

    def producer_reserve(self) -> ProducerReserveResultV1:
        if type(self._snapshot.lifecycle) is not ChannelLifecycleV1 or self._snapshot.lifecycle is not ChannelLifecycleV1.OPEN:
            _fail("CH004", "lifecycle", "producer reserve is permitted only while OPEN")
        try:
            result = producer_reserve_v1(self._snapshot)
        except ProducerTransitionValidationErrorV1:
            raise
        if result.lease is not None:
            self._snapshot = result.snapshot
            self._active_lease = result.lease
            self._lease_registry = result.registry
            self._issued_producer_wait_ticket = None
        else:
            if self._issued_producer_wait_ticket is not None:
                self._consumed_wait_ids.add(id(self._issued_producer_wait_ticket))
            self._issued_producer_wait_ticket = result.wait_ticket
            assert result.wait_ticket is not None
            self._register_wait(result.wait_ticket, ChannelWaitPredicateV1.FREE_SLOT)
        self._ledger = self._ledger + result.facts
        return result

    def _state_revision(self) -> str:
        snapshot = self._snapshot
        for name in (
            "producer_frame_watermark", "completion_watermark", "publication_watermark",
            "consumer_cursor", "dropped_count", "skipped_count",
        ):
            value = getattr(snapshot, name, None)
            if type(value) is not int or not 0 <= value <= U64_MAX:
                _fail("CH013", name, "state revision requires exact u64 counters")
        payload = tuple(getattr(snapshot, field.name) for field in fields(ChannelSnapshotV1))
        return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()

    @staticmethod
    def _ticket_signature(ticket: object) -> tuple[object, ...]:
        try:
            return tuple(getattr(ticket, field.name) for field in fields(type(ticket)))
        except (AttributeError, TypeError):
            _fail("CH012", "wait_ticket", "ticket shape is not an exact issued record")

    def _register_wait(self, ticket: object, predicate: ChannelWaitPredicateV1) -> None:
        self._wait_issues[id(ticket)] = (ticket, predicate, self._ticket_signature(ticket))

    def _wait_predicate_true(self, ticket: object, predicate: ChannelWaitPredicateV1) -> bool:
        if predicate is ChannelWaitPredicateV1.FREE_SLOT:
            return self._snapshot.lifecycle is ChannelLifecycleV1.OPEN and any(
                slot.state is SlotStateV1.FREE for slot in self._snapshot.slots
            )
        if predicate is ChannelWaitPredicateV1.NEW_PUBLICATION:
            try:
                observed = ticket.after_publication_sequence
            except AttributeError:
                _fail("CH012", "wait_ticket", "consumer ticket lost its observed cursor")
            return (
                self._snapshot.lifecycle in {ChannelLifecycleV1.OPEN, ChannelLifecycleV1.DRAINING}
                and self._snapshot.publication_watermark > observed
                and self._current_metadata(issue=False) is not None
            )
        if predicate is ChannelWaitPredicateV1.DRAINED:
            busy = any(slot.state in {
                SlotStateV1.PRODUCER_RESERVED, SlotStateV1.IN_FLIGHT,
                SlotStateV1.CONSUMER_HELD_CURRENT, SlotStateV1.CONSUMER_HELD_SUPERSEDED,
            } for slot in self._snapshot.slots)
            if busy:
                return False
            assert type(ticket) is CloseWaitTicketV1
            current = self._snapshot.current_slot_index
            if current is not None:
                slot = self._snapshot.slots[current]
                if not slot.acquired_once and not ticket.discard_unacquired:
                    return False
            return True
        return False

    def resolve_wait(self, ticket: object, outcome: object) -> ChannelWaitResolutionV1:
        """Resolve one machine-issued wait using only an injected terminal observation."""
        observed_state_revision = self._state_revision()
        if type(outcome) is not ChannelWaitOutcomeV1:
            _fail("CH016", "outcome", "must be an exact injected ChannelWaitOutcomeV1")
        issue = self._wait_issues.get(id(ticket))
        if issue is None or issue[0] is not ticket or id(ticket) in self._consumed_wait_ids:
            _fail("CH012", "wait_ticket", "must be an unused identical machine-issued wait ticket")
        issued, predicate, signature = issue
        if self._ticket_signature(issued) != signature:
            _fail("CH012", "wait_ticket", "issued ticket predicate, identity, revision or digest was mutated")
        try:
            if getattr(issued, "channel_id") != self._snapshot.descriptor_sha256 or getattr(issued, "channel_epoch") != self._snapshot.channel_epoch:
                _fail("CH012", "wait_ticket", "ticket is foreign to this channel epoch")
        except AttributeError:
            _fail("CH012", "wait_ticket", "ticket channel binding is malformed")
        if outcome is ChannelWaitOutcomeV1.READY and not self._wait_predicate_true(issued, predicate):
            _fail("CH016", "outcome", "READY contradicts the rechecked wait predicate")
        ticket_id = getattr(issued, "ticket_id", getattr(issued, "attempt_id", None))
        if type(ticket_id) is not str or not ticket_id:
            _fail("CH012", "wait_ticket", "ticket lacks one exact retained identity")
        ticket_digest = hashlib.sha256(repr(signature).encode("utf-8")).hexdigest()
        fact = ChannelWaitResolvedFactV1(
            "WAIT_RESOLVED", self._snapshot.descriptor_sha256, self._snapshot.channel_epoch,
            type(issued).__name__, ticket_id, ticket_digest, predicate,
            observed_state_revision, outcome, None, "INJECTED_OUTCOME_NO_CLOCK",
        )
        result = ChannelWaitResolutionV1(
            outcome, predicate, None, "INJECTED_OUTCOME_NO_CLOCK", (fact,),
        )
        self._consumed_wait_ids.add(id(ticket))
        self._ledger = self._ledger + (fact,)
        return result

    def validate_producer_wait_ticket(self, value: object) -> ProducerWaitTicketV1:
        if type(value) is not ProducerWaitTicketV1 or value is not self._issued_producer_wait_ticket:
            _fail("CH012", "producer_wait_ticket", "must be the identical issued ProducerWaitTicketV1")
        expected_attempt = (
            f"attempt:{self._snapshot.descriptor_sha256}:{self._snapshot.channel_epoch}:"
            f"cursor:{self._snapshot.producer_cursor}:frame:{self._snapshot.producer_frame_watermark + 1}"
        )
        expected = (
            self._snapshot.descriptor_sha256, self._snapshot.channel_epoch,
            None, None, None, None, None,
            self._snapshot.producer_frame_watermark + 1,
            ProducerWaitPredicateV1.FREE_SLOT, self._snapshot.producer_cursor,
            expected_attempt,
        )
        try:
            observed = (
                value.channel_id, value.channel_epoch, value.slot_index,
                value.resource_id, value.allocation_id, value.allocation_generation,
                value.slot_epoch, value.frame_sequence, value.predicate,
                value.cursor, value.attempt_id,
            )
        except AttributeError:
            _fail("CH014", "producer_wait_ticket", "issued wait ticket shape was mutated")
        if expected != observed:
            _fail("CH014", "producer_wait_ticket", "wait ticket no longer matches current snapshot")
        return value

    def producer_abort(self, lease: object) -> ProducerAbortResultV1:
        result = producer_abort_v1(self._snapshot, lease, self._lease_registry)
        self._snapshot = result.snapshot
        self._active_lease = None
        self._lease_registry = result.registry
        self._ledger = self._ledger + result.facts
        return result

    def _validate_lease(self, lease: object) -> ProducerLeaseV1:
        if type(lease) is not ProducerLeaseV1 or lease is not self._active_lease or self._lease_registry.issued_lease is not lease:
            _fail("CH006", "lease", "must be the identical active issued ProducerLeaseV1")
        try:
            if lease.lease_digest != _lease_digest(lease):
                _fail("CH006", "lease_digest", "active lease signature was mutated")
            slot = self._snapshot.slots[lease.slot_index]
            expected = (
                self._snapshot.descriptor_sha256, self._snapshot.channel_epoch,
                lease.slot_index, slot.resource_id, slot.allocation_id,
                slot.allocation_generation, slot.slot_epoch, slot.frame_sequence,
                self._snapshot.active_producer_slot_index,
            )
            observed = (
                lease.channel_id, lease.channel_epoch, lease.slot_index,
                lease.resource_id, lease.allocation_id, lease.allocation_generation,
                lease.slot_epoch, lease.frame_sequence, lease.slot_index,
            )
        except (AttributeError, TypeError, IndexError):
            _fail("CH006", "lease", "active lease shape is invalid")
        if slot.state is not SlotStateV1.PRODUCER_RESERVED or expected != observed:
            _fail("CH006", "lease", "active lease is stale or does not bind the reserved slot")
        if self._zero_size:
            if lease.allocation_id is not None or lease.allocation_generation is not None:
                _fail("CH017", "lease", "EMPTY submission cannot carry allocation identity")
        elif lease.allocation_id is None or lease.allocation_generation is None:
            _fail("CH014", "lease", "nonzero submission requires an allocation identity")
        return lease

    def _validate_dependencies(self, dependencies: object) -> tuple[CompletionTokenV1, ...]:
        if type(dependencies) is not tuple:
            _fail("CH008", "dependencies", "must be an exact tuple")
        checked: list[CompletionTokenV1] = []
        for index, dependency in enumerate(dependencies):
            if type(dependency) is not CompletionTokenV1:
                _fail("CH008", f"dependencies[{index}]", "must be an exact CompletionTokenV1")
            try:
                status = self._arena.poll(dependency)
            except (ResourceModelValidationErrorV1, AttributeError, TypeError):
                _fail("CH008", f"dependencies[{index}]", "must be an exact live token from this arena")
            if status is not CompletionStatusV1.SUCCEEDED:
                _fail("CH008", f"dependencies[{index}]", "dependency must have succeeded")
            checked.append(dependency)
        if len({id(item) for item in checked}) != len(checked):
            _fail("CH008", "dependencies", "dependency token identities must be unique")
        return tuple(checked)

    def _mark_failed_after_submission(self, lease: ProducerLeaseV1) -> None:
        slot = self._snapshot.slots[lease.slot_index]
        slots = list(self._snapshot.slots)
        slots[lease.slot_index] = _slot_copy(slot, state=SlotStateV1.IN_FLIGHT)
        self._snapshot = _snapshot_copy(
            self._snapshot, slots=tuple(slots), active_producer_slot_index=None,
            lifecycle=ChannelLifecycleV1.FAILED,
        )
        self._active_lease = None
        self._lease_registry = ProducerIssuedLeaseRegistryV1(None, ())

    def _validate_returned_token(self, token: object, lease: ProducerLeaseV1) -> CompletionTokenV1:
        try:
            exact = _validate_token_shape(token)
            if self._arena.poll(exact) is not CompletionStatusV1.PENDING:
                _fail("CH007", "completion_token", "new ResourceModel token must be pending")
        except ChannelSubmitValidationErrorV1:
            raise
        except (ResourceModelValidationErrorV1, AttributeError, TypeError):
            _fail("CH007", "completion_token", "arena returned a foreign, copied, or malformed token")
        expected = (
            self.binding_set.arena_id, self.binding_set.adapter_id,
            ((lease.allocation_id, lease.allocation_generation),),
        )
        observed = (exact.arena_id, exact.adapter_id, exact.allocation_generations)
        if observed != expected:
            _fail("CH007", "completion_token", "token does not bind the exact slot allocation generation")
        return exact

    def _producer_submit_zero(
        self, lease: ProducerLeaseV1, dependencies: object,
    ) -> ChannelSubmitResultV1:
        """Plan and settle one EMPTY frame atomically without touching the arena."""
        if type(dependencies) is not tuple or dependencies != ():
            _fail("CH008", "dependencies", "semantic zero submission requires exact EMPTY dependencies")
        if self._snapshot.completion_watermark == U64_MAX:
            _fail("CH013", "completion_watermark", "completion sequence would overflow u64")
        fresh = lease.frame_sequence > self._latest_successful_frame
        if fresh and self._snapshot.publication_watermark == U64_MAX:
            _fail("CH013", "publication_watermark", "publication sequence would overflow u64")
        completion_sequence = self._snapshot.completion_watermark + 1
        publication_sequence = self._snapshot.publication_watermark + 1 if fresh else None
        previous_index = self._snapshot.current_slot_index if fresh else None
        will_drop = (
            previous_index is not None
            and self._snapshot.slots[previous_index].state is SlotStateV1.CURRENT
            and not self._snapshot.slots[previous_index].acquired_once
        )
        if will_drop and self._snapshot.dropped_count == U64_MAX:
            _fail("CH013", "dropped_count", "drop counter would overflow u64")
        self._validate_publication_history()

        descriptor = self.binding_set.logical_descriptors[lease.slot_index]
        physical = self.binding_set.physical_snapshots[lease.slot_index]
        try:
            zero_fact = plan_zero_resource_v1(
                descriptor, physical, ZeroResourceOperationKindV1.SUBMIT,
            )
        except ResourceModelValidationErrorV1 as error:
            _fail("CH017", error.diagnostic.path, error.diagnostic.message)
        if zero_fact != ZeroResourceTransitionFactV1(
            "ZERO_NOOP", lease.resource_id, 0, ZeroResourceOperationKindV1.SUBMIT,
        ):
            _fail("CH017", "zero_fact", "ResourceModel zero planner returned impossible evidence")

        slots = list(self._snapshot.slots)
        disposition = (
            ChannelCompletionDispositionV1.PUBLISHED
            if fresh else ChannelCompletionDispositionV1.SUCCEEDED_STALE
        )
        completed = ChannelZeroCompletedFactV1(
            "ZERO_COMPLETED", lease.channel_id, lease.channel_epoch,
            lease.slot_index, lease.slot_epoch, lease.frame_sequence,
            completion_sequence, disposition,
        )
        facts: tuple[object, ...] = (zero_fact, completed)
        publication_entry: ChannelPublicationHistoryEntryV1 | None = None
        if fresh:
            assert publication_sequence is not None
            dropped_count = self._snapshot.dropped_count
            if previous_index is not None:
                previous = slots[previous_index]
                if previous.state is SlotStateV1.CURRENT:
                    if not previous.acquired_once:
                        dropped_count += 1
                        facts += (ChannelPublicationDroppedFactV1(
                            "PUBLICATION_DROPPED",
                            ChannelPublicationDropReasonV1.SUPERSEDED_UNACQUIRED,
                            lease.channel_id, lease.channel_epoch, previous_index,
                            previous.frame_sequence, previous.completion_sequence,
                            previous.publication_sequence, lease.frame_sequence,
                            publication_sequence,
                        ),)
                    slots[previous_index] = _slot_copy(
                        previous, state=SlotStateV1.FREE, frame_sequence=None,
                        completion_sequence=None, publication_sequence=None,
                        acquired_once=False,
                    )
                elif previous.state is SlotStateV1.CONSUMER_HELD_CURRENT:
                    slots[previous_index] = _slot_copy(
                        previous, state=SlotStateV1.CONSUMER_HELD_SUPERSEDED,
                    )
                else:
                    _fail("CH014", "current_slot_index", "current slot state is impossible")
            slots[lease.slot_index] = _slot_copy(
                self._snapshot.slots[lease.slot_index], state=SlotStateV1.CURRENT,
                completion_sequence=completion_sequence,
                publication_sequence=publication_sequence,
            )
            publication_fact = ChannelPublicationFactV1(
                "PUBLICATION", lease.channel_id, lease.channel_epoch,
                lease.slot_index, lease.frame_sequence, completion_sequence,
                publication_sequence,
            )
            facts += (publication_fact,)
            publication_entry = ChannelPublicationHistoryEntryV1(
                lease.channel_id, lease.channel_epoch, lease.slot_index,
                lease.resource_id, None, None, lease.slot_epoch,
                lease.frame_sequence, completion_sequence, publication_sequence,
            )
            updated = _snapshot_copy(
                self._snapshot, slots=tuple(slots), active_producer_slot_index=None,
                completion_watermark=completion_sequence,
                publication_watermark=publication_sequence,
                dropped_count=dropped_count, current_slot_index=lease.slot_index,
            )
        else:
            slots[lease.slot_index] = _slot_copy(
                self._snapshot.slots[lease.slot_index], state=SlotStateV1.FREE,
                frame_sequence=None, completion_sequence=None,
                publication_sequence=None, acquired_once=False,
            )
            updated = _snapshot_copy(
                self._snapshot, slots=tuple(slots), active_producer_slot_index=None,
                completion_watermark=completion_sequence,
            )
        result = ChannelSubmitResultV1(updated, None, None, facts)

        self._snapshot = updated
        self._active_lease = None
        self._lease_registry = ProducerIssuedLeaseRegistryV1(None, ())
        if fresh:
            self._latest_successful_frame = lease.frame_sequence
            assert publication_entry is not None
            self._publication_history = self._publication_history + (publication_entry,)
        self._ledger = self._ledger + facts
        return result

    def producer_submit(self, lease: object, dependencies: object) -> ChannelSubmitResultV1:
        if type(self._snapshot.lifecycle) is not ChannelLifecycleV1 or self._snapshot.lifecycle is not ChannelLifecycleV1.OPEN:
            _fail("CH004", "lifecycle", "producer submit is permitted only while OPEN")
        exact_lease = self._validate_lease(lease)
        if self._zero_size:
            return self._producer_submit_zero(exact_lease, dependencies)
        self._validate_fixed_binding()
        exact_dependencies = self._validate_dependencies(dependencies)
        self._inject("submit_before_intent", exact_lease)
        try:
            handle = self._arena.handle_for(exact_lease.resource_id)
        except ResourceModelValidationErrorV1:
            _fail("CH014", "arena_handle", "slot arena handle is stale or foreign")
        length = self.binding_set.logical_descriptors[exact_lease.slot_index].logical_byte_length
        intent = AccessIntentV1(handle, ByteRangeV1(0, length), GpuAccessModeV1.WRITE)
        node_id = f"channel-submit:{exact_lease.lease_id}"
        self._inject("submit_before_arena", (node_id, intent, exact_dependencies))

        # ResourceModel failures here are pre-observation/validation failures by its contract.
        arena_result = self._arena.submit_gpu_use(node_id, (intent,), exact_dependencies)
        token: CompletionTokenV1 | None = None
        try:
            if type(arena_result) is not GpuSubmissionResultV1:
                _fail("CH007", "arena_result", "must be an exact GpuSubmissionResultV1")
            token = arena_result.token
            exact_token = self._validate_returned_token(token, exact_lease)
            # Retain immediately after ResourceModel authenticity is proven: from this
            # point a channel-side failure cannot lose exact pending cleanup work.
            self._cleanup_tokens = self._cleanup_tokens + (exact_token,)
            self._inject("submit_after_arena", arena_result)

            self._inject("submit_before_submission", exact_token)
            digest_payload = {
                "allocation_generation": exact_lease.allocation_generation,
                "allocation_id": exact_lease.allocation_id,
                "channel_epoch": exact_lease.channel_epoch,
                "channel_id": exact_lease.channel_id,
                "completion_token": _token_payload(exact_token),
                "frame_sequence": exact_lease.frame_sequence,
                "lease_digest": exact_lease.lease_digest,
                "lease_id": exact_lease.lease_id,
                "resource_id": exact_lease.resource_id,
                "slot_epoch": exact_lease.slot_epoch,
                "slot_index": exact_lease.slot_index,
                "token_digest": exact_token.digest,
            }
            digest = hashlib.sha256(json.dumps(
                digest_payload, ensure_ascii=True, allow_nan=False,
                sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")).hexdigest()
            submission = ChannelProducerSubmissionV1(
                exact_lease.channel_id, exact_lease.channel_epoch, exact_lease.slot_index,
                exact_lease.resource_id, exact_lease.allocation_id, exact_lease.allocation_generation,
                exact_lease.slot_epoch, exact_lease.frame_sequence, exact_lease.lease_id,
                exact_lease.lease_digest, exact_token, exact_token.digest, digest,
            )
        except Exception:
            self._mark_failed_after_submission(exact_lease)
            raise

        try:
            self._inject("submit_before_snapshot", submission)
            slots = list(self._snapshot.slots)
            slots[exact_lease.slot_index] = _slot_copy(
                self._snapshot.slots[exact_lease.slot_index], state=SlotStateV1.IN_FLIGHT,
            )
            updated = _snapshot_copy(
                self._snapshot, slots=tuple(slots), active_producer_slot_index=None,
            )
            self._inject("submit_before_fact", updated)
            fact = ChannelSubmitFactV1(
                "SUBMIT", submission.channel_id, submission.channel_epoch,
                submission.slot_index, submission.allocation_generation,
                submission.slot_epoch, submission.frame_sequence, submission.lease_id,
                exact_token.operation_id, exact_token.digest, submission.submission_digest,
            )
            result = ChannelSubmitResultV1(updated, submission, exact_token, (fact,))
            self._inject("submit_before_commit", result)
        except Exception:
            self._mark_failed_after_submission(exact_lease)
            raise

        self._snapshot = updated
        self._active_lease = None
        self._lease_registry = ProducerIssuedLeaseRegistryV1(None, ())
        self._submissions = self._submissions + (submission,)
        self._ledger = self._ledger + (fact,)
        return result

    def validate_submission(self, value: object) -> ChannelProducerSubmissionV1:
        if type(value) is not ChannelProducerSubmissionV1 or not any(item is value for item in self._submissions):
            _fail("CH007", "submission", "must be an identical issued ChannelProducerSubmissionV1")
        try:
            _validate_submission_shape(value)
            self._validate_returned_token(value.completion_token, self._lease_from_submission(value))
        except ChannelSubmitValidationErrorV1:
            raise
        except (TypeError, AttributeError):
            _fail("CH007", "submission", "issued submission or token signature was mutated")
        return value

    def complete_producer(
        self,
        submission: object,
        outcome: object,
        mutation_possible: bool | None = None,
        mutation_known: bool = False,
    ) -> ChannelCompletionResultV1:
        """Accept one exact authoritative ResourceModel terminal callback."""
        if type(self._snapshot.lifecycle) is not ChannelLifecycleV1 or self._snapshot.lifecycle not in {
            ChannelLifecycleV1.OPEN, ChannelLifecycleV1.DRAINING,
        }:
            _fail("CH004", "lifecycle", "producer completion requires OPEN or DRAINING")
        if outcome is not CompletionStatusV1.SUCCEEDED and outcome is not CompletionStatusV1.FAILED:
            _fail("CH008", "outcome", "must be exact SUCCEEDED or FAILED")
        if mutation_possible is not None and type(mutation_possible) is not bool:
            _fail("CH008", "mutation_possible", "must be None or an exact bool")
        if type(mutation_known) is not bool:
            _fail("CH008", "mutation_known", "must be an exact bool")
        if outcome is CompletionStatusV1.SUCCEEDED and (
            mutation_possible is not None or mutation_known
        ):
            _fail("CH008", "mutation_evidence", "successful completion cannot carry failure mutation evidence")
        if type(submission) is not ChannelProducerSubmissionV1 or not any(
            item is submission for item in self._submissions
        ):
            _fail("CH008", "submission", "must be an identical issued in-flight submission")
        exact = submission
        try:
            _validate_submission_shape(exact)
            self._validate_fixed_binding()
            slot = self._snapshot.slots[exact.slot_index]
        except ChannelSubmitValidationErrorV1:
            raise
        except (AttributeError, IndexError, TypeError):
            _fail("CH014", "submission", "issued submission shape or binding was mutated")
        if slot.state is not SlotStateV1.IN_FLIGHT:
            _fail("CH008", "submission", "submission is not pending in its exact IN_FLIGHT slot")
        expected_slot = (
            slot.resource_id, slot.allocation_id, slot.allocation_generation,
            slot.slot_epoch, slot.frame_sequence, self._snapshot.channel_epoch,
        )
        observed_slot = (
            exact.resource_id, exact.allocation_id, exact.allocation_generation,
            exact.slot_epoch, exact.frame_sequence, exact.channel_epoch,
        )
        if expected_slot != observed_slot or exact.channel_id != self._snapshot.descriptor_sha256:
            _fail("CH014", "submission", "issued submission no longer binds the exact channel slot generation/epoch/frame")
        if not any(token is exact.completion_token for token in self._cleanup_tokens):
            _fail("CH014", "completion_token", "issued submission token identity was copied or mutated")

        # Counter arithmetic is channel-local and must reject before ResourceArena
        # poll/snapshot/complete observation.
        if self._snapshot.completion_watermark == U64_MAX:
            _fail("CH013", "completion_watermark", "completion sequence would overflow u64")
        fresh = (
            outcome is CompletionStatusV1.SUCCEEDED
            and exact.frame_sequence > self._latest_successful_frame
        )
        if fresh and self._snapshot.publication_watermark == U64_MAX:
            _fail("CH013", "publication_watermark", "publication sequence would overflow u64")
        completion_sequence = self._snapshot.completion_watermark + 1
        publication_sequence = self._snapshot.publication_watermark + 1 if fresh else None
        previous_index = self._snapshot.current_slot_index if fresh else None
        will_drop = (
            previous_index is not None
            and self._snapshot.slots[previous_index].state is SlotStateV1.CURRENT
            and not self._snapshot.slots[previous_index].acquired_once
        )
        if will_drop and self._snapshot.dropped_count == U64_MAX:
            _fail("CH013", "dropped_count", "drop counter would overflow u64")
        self._validate_publication_history()

        try:
            if self._arena.poll(exact.completion_token) is not CompletionStatusV1.PENDING:
                _fail("CH008", "completion_token", "completion callback is duplicate or stale")
            handle = self._arena.handle_for(exact.resource_id)
            backing_before = self._arena.snapshot_for(handle)
        except ChannelSubmitValidationErrorV1:
            raise
        except (ResourceModelValidationErrorV1, AttributeError, TypeError):
            _fail("CH014", "completion_token", "token is copied, foreign, stale, or mutated")
        backing_publication_sequence = backing_before.sync_snapshot.publication_sequence + 1
        length = self.binding_set.logical_descriptors[exact.slot_index].logical_byte_length

        if outcome is CompletionStatusV1.FAILED:
            # Unknown mutation is conservatively possible. Implementation-known
            # mutation is authoritative and can never be cancelled by a false hint.
            poisoned = mutation_known or mutation_possible is not False
            allocation_status = ArenaStatusV1.POISONED if poisoned else ArenaStatusV1.IDLE
            disposition = (
                ChannelCompletionDispositionV1.FAILED_POISONED
                if poisoned else ChannelCompletionDispositionV1.FAILED_CLEAN
            )
            poison_start = 0 if poisoned else None
            poison_end = length if poisoned else None
            poison_reason = "GPU_COMPLETION_FAILURE" if poisoned else None
            evidence = ChannelTerminalFailureEvidenceV1(
                "CH009", mutation_possible, mutation_known,
                CompletionStatusV1.FAILED, allocation_status,
                poison_start, poison_end, poison_reason,
            )
            failed_fact = ChannelProducerFailedFactV1(
                "PRODUCER_FAILED", disposition, exact.channel_id,
                exact.channel_epoch, exact.slot_index, exact.allocation_generation,
                exact.slot_epoch, exact.frame_sequence, completion_sequence,
                exact.submission_digest, exact.token_digest, evidence,
            )
            callback_facts = (failed_fact,)
            if poisoned:
                callback_facts += (ChannelSlotPoisonedFactV1(
                    "SLOT_POISONED", exact.channel_id, exact.channel_epoch,
                    exact.slot_index, exact.allocation_generation, exact.slot_epoch,
                    exact.frame_sequence, completion_sequence, 0, length,
                    "GPU_COMPLETION_FAILURE", ArenaStatusV1.POISONED,
                ),)
            slots = list(self._snapshot.slots)
            slots[exact.slot_index] = _slot_copy(
                slot,
                state=SlotStateV1.POISONED if poisoned else SlotStateV1.FREE,
                frame_sequence=None, completion_sequence=None,
                publication_sequence=None, acquired_once=False,
            )
            updated = _snapshot_copy(
                self._snapshot, slots=tuple(slots),
                completion_watermark=completion_sequence,
            )
            backing = self._arena.complete(
                exact.completion_token, CompletionStatusV1.FAILED, poisoned,
            )
            try:
                expected_publications = ((
                    exact.allocation_id, exact.allocation_generation,
                    backing_before.sync_snapshot.publication_sequence,
                ),)
                expected_poison = (
                    (PoisonedIntervalV1(0, length, "GPU_COMPLETION_FAILURE"),)
                    if poisoned else ()
                )
                if (
                    type(backing) is not GpuCompletionResultV1
                    or backing.token is not exact.completion_token
                    or backing.status is not CompletionStatusV1.FAILED
                    or backing.fact.kind is not GpuTransitionKindV1.COMPLETED_FAILED
                    or backing.fact.status is not CompletionStatusV1.FAILED
                    or backing.fact.allocation_generations != exact.completion_token.allocation_generations
                    or backing.fact.publication_sequences != expected_publications
                    or len(backing.snapshots) != 1
                    or backing.transition_facts != ()
                    or backing.snapshots[0].status is not allocation_status
                    or backing.snapshots[0].poisoned_intervals != expected_poison
                    or backing.snapshots[0].sync_snapshot is not backing_before.sync_snapshot
                ):
                    raise RuntimeError("backing failed-completion result mismatch")
                result = ChannelCompletionResultV1(updated, backing, callback_facts)
            except Exception:
                self._snapshot = _snapshot_copy(
                    self._snapshot, lifecycle=ChannelLifecycleV1.FAILED,
                )
                _fail("CH014", "backing_result", "failed backing completion returned impossible evidence")

            self._snapshot = updated
            self._cleanup_tokens = tuple(
                token for token in self._cleanup_tokens
                if token is not exact.completion_token
            )
            self._ledger = self._ledger + callback_facts
            return result

        # Precompute the complete channel-side commit before authoritative backing
        # completion. No injection point or expected fallible construction follows it.
        slots = list(self._snapshot.slots)
        completion_fact = ChannelProducerCompletedFactV1(
            "PRODUCER_COMPLETED",
            ChannelCompletionDispositionV1.PUBLISHED if fresh else ChannelCompletionDispositionV1.SUCCEEDED_STALE,
            exact.channel_id, exact.channel_epoch, exact.slot_index,
            exact.allocation_generation, exact.slot_epoch, exact.frame_sequence,
            completion_sequence, exact.submission_digest, exact.token_digest,
            backing_publication_sequence,
        )
        if fresh:
            assert publication_sequence is not None
            callback_facts: tuple[object, ...] = (completion_fact,)
            dropped_count = self._snapshot.dropped_count
            if previous_index is not None:
                previous = slots[previous_index]
                if previous.state is SlotStateV1.CURRENT:
                    if not previous.acquired_once:
                        dropped_count += 1
                        callback_facts += (ChannelPublicationDroppedFactV1(
                            "PUBLICATION_DROPPED",
                            ChannelPublicationDropReasonV1.SUPERSEDED_UNACQUIRED,
                            exact.channel_id, exact.channel_epoch, previous_index,
                            previous.frame_sequence, previous.completion_sequence,
                            previous.publication_sequence, exact.frame_sequence,
                            publication_sequence,
                        ),)
                    slots[previous_index] = _slot_copy(
                        previous, state=SlotStateV1.FREE, frame_sequence=None,
                        completion_sequence=None, publication_sequence=None,
                        acquired_once=False,
                    )
                elif previous.state is SlotStateV1.CONSUMER_HELD_CURRENT:
                    slots[previous_index] = _slot_copy(
                        previous, state=SlotStateV1.CONSUMER_HELD_SUPERSEDED,
                    )
                else:
                    _fail("CH014", "current_slot_index", "current slot state is impossible")
            slots[exact.slot_index] = _slot_copy(
                slot, state=SlotStateV1.CURRENT,
                completion_sequence=completion_sequence,
                publication_sequence=publication_sequence,
            )
            publication_fact = ChannelPublicationFactV1(
                "PUBLICATION", exact.channel_id, exact.channel_epoch,
                exact.slot_index, exact.frame_sequence, completion_sequence,
                publication_sequence,
            )
            publication_entry = ChannelPublicationHistoryEntryV1(
                exact.channel_id, exact.channel_epoch, exact.slot_index,
                exact.resource_id, exact.allocation_id, exact.allocation_generation,
                exact.slot_epoch, exact.frame_sequence, completion_sequence,
                publication_sequence,
            )
            callback_facts += (publication_fact,)
            updated = _snapshot_copy(
                self._snapshot, slots=tuple(slots),
                completion_watermark=completion_sequence,
                publication_watermark=publication_sequence,
                dropped_count=dropped_count,
                current_slot_index=exact.slot_index,
            )
        else:
            stale_fact = ChannelSucceededStaleFactV1(
                "SUCCEEDED_STALE", exact.channel_id, exact.channel_epoch,
                exact.slot_index, exact.frame_sequence, completion_sequence,
            )
            callback_facts = (completion_fact, stale_fact)
            slots[exact.slot_index] = _slot_copy(
                slot, state=SlotStateV1.FREE, frame_sequence=None,
                completion_sequence=None, publication_sequence=None,
                acquired_once=False,
            )
            updated = _snapshot_copy(
                self._snapshot, slots=tuple(slots),
                completion_watermark=completion_sequence,
            )

        backing = self._arena.complete(
            exact.completion_token, CompletionStatusV1.SUCCEEDED, False,
        )
        try:
            expected_publications = ((
                exact.allocation_id, exact.allocation_generation,
                backing_publication_sequence,
            ),)
            if (
                type(backing) is not GpuCompletionResultV1
                or backing.token is not exact.completion_token
                or backing.status is not CompletionStatusV1.SUCCEEDED
                or backing.fact.kind is not GpuTransitionKindV1.COMPLETED_SUCCEEDED
                or backing.fact.status is not CompletionStatusV1.SUCCEEDED
                or backing.fact.allocation_generations != exact.completion_token.allocation_generations
                or backing.fact.publication_sequences != expected_publications
                or len(backing.snapshots) != 1
            ):
                raise RuntimeError("backing completion result mismatch")
            sync = backing.snapshots[0].sync_snapshot
            writer = next(
                stamp for stamp in sync.writer_versions
                if stamp.start == 0 and stamp.end == length
                and stamp.last_writer_domain is MemoryDomainV1.GPU
                and stamp.writer_node_id == f"channel-submit:{exact.lease_id}"
                and stamp.publication_sequence == backing_publication_sequence
            )
            if writer.version != backing_publication_sequence:
                raise RuntimeError("backing writer/version mismatch")
            result = ChannelCompletionResultV1(updated, backing, callback_facts)
        except Exception:
            self._snapshot = _snapshot_copy(self._snapshot, lifecycle=ChannelLifecycleV1.FAILED)
            _fail("CH014", "backing_result", "successful backing completion returned impossible evidence")

        self._snapshot = updated
        if fresh:
            self._latest_successful_frame = exact.frame_sequence
            self._publication_history = self._publication_history + (publication_entry,)
        self._cleanup_tokens = tuple(
            token for token in self._cleanup_tokens if token is not exact.completion_token
        )
        self._ledger = self._ledger + callback_facts
        return result

    def _current_metadata(self, *, issue: bool = True) -> ChannelCurrentMetadataV1 | None:
        index = self._snapshot.current_slot_index
        if index is None or type(index) is not int or not 0 <= index < 3:
            return None
        slot = self._snapshot.slots[index]
        if slot.state not in {SlotStateV1.CURRENT, SlotStateV1.CONSUMER_HELD_CURRENT}:
            return None
        values = (
            slot.slot_epoch, slot.frame_sequence, slot.completion_sequence,
            slot.publication_sequence,
        )
        allocation_valid = (
            slot.allocation_id is None and slot.allocation_generation is None
            if self._zero_size
            else type(slot.allocation_id) is str
            and type(slot.allocation_generation) is int
            and 1 <= slot.allocation_generation <= U64_MAX
        )
        if (
            not allocation_valid
            or any(type(value) is not int or not 1 <= value <= U64_MAX for value in values)
            or slot.publication_sequence != self._snapshot.publication_watermark
        ):
            return None
        metadata = ChannelCurrentMetadataV1(
            self._snapshot.descriptor_sha256, self._snapshot.channel_epoch,
            index, slot.resource_id, slot.allocation_id, slot.allocation_generation,
            slot.slot_epoch, slot.frame_sequence, slot.completion_sequence,
            slot.publication_sequence,
        )
        if issue:
            self._issued_current_metadata = metadata
        return metadata

    def validate_current_metadata(self, value: object) -> ChannelCurrentMetadataV1:
        """Authenticate one exact currently issued publication metadata capability."""
        if type(value) is not ChannelCurrentMetadataV1 or value is not self._issued_current_metadata:
            _fail("CH012", "metadata", "must be the identical issued ChannelCurrentMetadataV1")
        try:
            current = self._current_metadata(issue=False)
            if current is None:
                raise TypeError("no current publication")
            expected = tuple(getattr(current, field.name) for field in fields(ChannelCurrentMetadataV1))
            observed = tuple(getattr(value, field.name) for field in fields(ChannelCurrentMetadataV1))
        except (AttributeError, TypeError):
            _fail("CH014", "metadata", "issued publication metadata shape was mutated")
        # _current_metadata issued a fresh record while checking; retain the caller's
        # exact capability only when its complete signature still matches snapshot.
        if expected != observed:
            _fail("CH014", "metadata", "publication metadata no longer matches current snapshot")
        self._issued_current_metadata = value
        return value

    def poll_latest(self, after_publication_sequence: object) -> ChannelPollResultV1:
        """Observe latest publication metadata without mapping or recording a fact."""
        if self._closed_by_machine:
            _fail("CH004", "lifecycle", "poll is not permitted after CLOSED")
        if type(after_publication_sequence) is not int or not 0 <= after_publication_sequence <= U64_MAX:
            _fail("CH013", "after_publication_sequence", "must be an exact u64 integer")
        if self._snapshot.publication_watermark == 0:
            return ChannelPollResultV1(ChannelPollStatusV1.EMPTY, None)
        metadata = self._current_metadata()
        if metadata is None:
            return ChannelPollResultV1(ChannelPollStatusV1.UNAVAILABLE, None)
        status = (
            ChannelPollStatusV1.AVAILABLE
            if metadata.publication_sequence > after_publication_sequence
            else ChannelPollStatusV1.UNCHANGED
        )
        return ChannelPollResultV1(status, metadata)

    def _consumer_wait(self, reason: str) -> ChannelConsumerAcquireResultV1:
        after = self._snapshot.consumer_cursor
        revision = self._state_revision()
        attempt_id = (
            f"consumer-attempt:{self._snapshot.descriptor_sha256}:"
            f"{self._snapshot.channel_epoch}:after:{after}:publication:"
            f"{self._snapshot.publication_watermark}"
        )
        ticket = ConsumerWaitTicketV1(
            self._snapshot.descriptor_sha256, self._snapshot.channel_epoch,
            None, None, None, None, None, None, None, None,
            ConsumerWaitPredicateV1.NEW_CURRENT_PUBLICATION, after,
            attempt_id, "CH010",
        )
        self._issued_consumer_wait_ticket = ticket
        self._register_wait(ticket, ChannelWaitPredicateV1.NEW_PUBLICATION)
        fact = ChannelAcquireNotReadyFactV1(
            "ACQUIRE_NOT_READY", self._snapshot.descriptor_sha256,
            self._snapshot.channel_epoch, ConsumerWaitPredicateV1.NEW_CURRENT_PUBLICATION,
            revision, after, self._snapshot.publication_watermark, attempt_id, "CH010", reason,
        )
        result = ChannelConsumerAcquireResultV1(
            ConsumerAcquireCategoryV1.NOT_READY, self._snapshot,
            None, None, None, None, ticket, (fact,),
        )
        self._ledger = self._ledger + (fact,)
        return result

    def validate_consumer_wait_ticket(self, value: object) -> ConsumerWaitTicketV1:
        if type(value) is not ConsumerWaitTicketV1 or value is not self._issued_consumer_wait_ticket:
            _fail("CH012", "consumer_wait_ticket", "must be the identical issued ConsumerWaitTicketV1")
        expected_attempt = (
            f"consumer-attempt:{self._snapshot.descriptor_sha256}:"
            f"{self._snapshot.channel_epoch}:after:{self._snapshot.consumer_cursor}:publication:"
            f"{self._snapshot.publication_watermark}"
        )
        expected = (
            self._snapshot.descriptor_sha256, self._snapshot.channel_epoch,
            None, None, None, None, None, None, None, None,
            ConsumerWaitPredicateV1.NEW_CURRENT_PUBLICATION,
            self._snapshot.consumer_cursor, expected_attempt, "CH010",
        )
        try:
            observed = (
                value.channel_id, value.channel_epoch, value.slot_index,
                value.resource_id, value.allocation_id, value.allocation_generation,
                value.slot_epoch, value.frame_sequence, value.completion_sequence,
                value.publication_sequence, value.predicate,
                value.after_publication_sequence, value.attempt_id, value.diagnostic_code,
            )
        except AttributeError:
            _fail("CH014", "consumer_wait_ticket", "issued wait ticket shape was mutated")
        if expected != observed:
            _fail("CH014", "consumer_wait_ticket", "wait ticket no longer matches current snapshot")
        return value

    def consumer_acquire(self) -> ChannelConsumerAcquireResultV1:
        if type(self._snapshot.lifecycle) is not ChannelLifecycleV1 or self._snapshot.lifecycle not in {
            ChannelLifecycleV1.OPEN, ChannelLifecycleV1.DRAINING,
        }:
            _fail("CH004", "lifecycle", "consumer acquire requires OPEN or DRAINING")
        if not self._zero_size:
            self._validate_fixed_binding()
        if self._active_consumer_lease is not None or self._snapshot.active_consumer_slot_index is not None:
            return self._consumer_wait("ACTIVE_CONSUMER_HOLD")
        metadata = self._current_metadata()
        if metadata is None:
            return self._consumer_wait("NO_CURRENT_PUBLICATION")
        slot = self._snapshot.slots[metadata.slot_index]
        if (
            slot.state is not SlotStateV1.CURRENT
            or slot.acquired_once
            or metadata.publication_sequence <= self._snapshot.consumer_cursor
        ):
            return self._consumer_wait("CURRENT_ALREADY_ACQUIRED")
        acquired_sequences = {
            fact.publication_sequence
            for fact in self._ledger
            if type(fact) is ChannelConsumerAcquireFactV1
        }
        skipped_entries = tuple(
            entry for entry in self._publication_history
            if self._snapshot.consumer_cursor < entry.publication_sequence < metadata.publication_sequence
            and entry.publication_sequence not in acquired_sequences
        )
        if skipped_entries and self._snapshot.skipped_count > U64_MAX - len(skipped_entries):
            _fail("CH013", "skipped_count", "skip counter would overflow u64")
        self._validate_publication_history()
        if self._zero_size:
            lease_id = (
                f"consumer-lease:{self._snapshot.descriptor_sha256}:{self._snapshot.channel_epoch}:"
                f"slot:{metadata.slot_index}:epoch:{metadata.slot_epoch}:"
                f"publication:{metadata.publication_sequence}:semantic-empty"
            )
            provisional = ConsumerLeaseV1(
                self._snapshot.descriptor_sha256, self._snapshot.channel_epoch,
                metadata.slot_index, metadata.resource_id, None, None,
                metadata.slot_epoch, metadata.frame_sequence,
                metadata.completion_sequence, metadata.publication_sequence,
                None, None, lease_id, "0" * 64,
            )
            lease = replace(provisional, lease_digest=_consumer_lease_digest(provisional))
            fact = ChannelConsumerAcquireFactV1(
                "CONSUMER_ACQUIRE", lease.channel_id, lease.channel_epoch,
                lease.slot_index, None, lease.slot_epoch, lease.frame_sequence,
                lease.completion_sequence, lease.publication_sequence, None,
                lease.lease_id, lease.lease_digest,
            )
            skip_facts = tuple(
                ChannelCursorSkippedPublicationFactV1(
                    "CURSOR_SKIPPED_PUBLICATION", entry.channel_id, entry.channel_epoch,
                    entry.slot_index, None, entry.slot_epoch, entry.frame_sequence,
                    entry.completion_sequence, entry.publication_sequence,
                    self._snapshot.consumer_cursor, metadata.publication_sequence,
                )
                for entry in skipped_entries
            )
            acquire_facts: tuple[object, ...] = skip_facts + (fact,)
            slots = list(self._snapshot.slots)
            slots[metadata.slot_index] = _slot_copy(
                slot, state=SlotStateV1.CONSUMER_HELD_CURRENT, acquired_once=True,
            )
            updated = _snapshot_copy(
                self._snapshot, slots=tuple(slots),
                active_consumer_slot_index=metadata.slot_index,
                consumer_cursor=metadata.publication_sequence,
                skipped_count=self._snapshot.skipped_count + len(skip_facts),
            )
            payload = EmptyPayloadV1(metadata.resource_id, 0)
            result = ChannelConsumerAcquireResultV1(
                ConsumerAcquireCategoryV1.READY, updated, lease, None,
                payload, None, None, acquire_facts,
            )
            self._snapshot = updated
            self._active_consumer_lease = lease
            self._active_consumer_map_lease = None
            self._active_consumer_view = None
            self._ledger = self._ledger + acquire_facts
            return result
        try:
            handle = self._arena.handle_for(metadata.resource_id)
            length = self.binding_set.logical_descriptors[metadata.slot_index].logical_byte_length
            mapped = self._arena.map(handle, ByteRangeV1(0, length), MapModeV1.READ)
        except Exception:
            # ResourceArena map validation, conflict, poison, readiness, or adapter
            # exposure failure occurs before any channel-side hold/cursor commit.
            return self._consumer_wait("MAP_NOT_READY")
        if type(mapped) is MapResultV1 and mapped.readiness is MapReadinessV1.NOT_READY:
            if (
                mapped.lease is not None or mapped.view is not None
                or mapped.fact is not None or mapped.snapshot.active_lease_id is not None
            ):
                _fail("CH014", "map_result", "NOT_READY map evidence cannot expose a lease or view")
            return self._consumer_wait("MAP_NOT_READY")
        try:
            arena_state = self._arena._allocations[(metadata.allocation_id, metadata.allocation_generation)]
            exact_map_identity = arena_state.active_lease is mapped.lease
        except (AttributeError, KeyError, TypeError):
            exact_map_identity = False
        if (
            type(mapped) is not MapResultV1
            or mapped.readiness is not MapReadinessV1.READY
            or type(mapped.lease) is not MapLeaseV1
            or type(mapped.view) is not MappedByteViewV1
            or not exact_map_identity
            or mapped.wait_token is not None
            or mapped.snapshot.active_lease_id != mapped.lease.lease_id
            or mapped.fact.kind is not ArenaTransitionKindV1.MAP_READY
            or mapped.fact.lease_id != mapped.lease.lease_id
        ):
            if exact_map_identity is False:
                try:
                    active = arena_state.active_lease
                    if type(active) is MapLeaseV1:
                        self._arena.unmap(active)
                except Exception:
                    pass
            _fail("CH014", "map_result", "ResourceArena returned impossible map evidence")
        map_lease = mapped.lease
        expected_map = (
            self.binding_set.arena_id, self.binding_set.adapter_id, metadata.resource_id,
            metadata.allocation_id, metadata.allocation_generation, 0, length,
            MapModeV1.READ, handle.digest,
        )
        observed_map = (
            map_lease.arena_id, map_lease.adapter_id, map_lease.resource_id,
            map_lease.allocation_id, map_lease.generation, map_lease.start,
            map_lease.length, map_lease.mode, map_lease.handle_digest,
        )
        if observed_map != expected_map:
            _fail("CH014", "map_lease", "ResourceArena map lease does not bind the exact current slot")

        lease_id = (
            f"consumer-lease:{self._snapshot.descriptor_sha256}:{self._snapshot.channel_epoch}:"
            f"slot:{metadata.slot_index}:epoch:{metadata.slot_epoch}:"
            f"publication:{metadata.publication_sequence}:map:{map_lease.lease_id}"
        )
        provisional = ConsumerLeaseV1(
            self._snapshot.descriptor_sha256, self._snapshot.channel_epoch,
            metadata.slot_index, metadata.resource_id, metadata.allocation_id,
            metadata.allocation_generation, metadata.slot_epoch,
            metadata.frame_sequence, metadata.completion_sequence,
            metadata.publication_sequence, map_lease.lease_id,
            map_lease.handle_digest, lease_id, "0" * 64,
        )
        lease = replace(provisional, lease_digest=_consumer_lease_digest(provisional))
        fact = ChannelConsumerAcquireFactV1(
            "CONSUMER_ACQUIRE", lease.channel_id, lease.channel_epoch,
            lease.slot_index, lease.allocation_generation, lease.slot_epoch,
            lease.frame_sequence, lease.completion_sequence,
            lease.publication_sequence, lease.map_lease_id, lease.lease_id,
            lease.lease_digest,
        )
        skip_facts = tuple(
            ChannelCursorSkippedPublicationFactV1(
                "CURSOR_SKIPPED_PUBLICATION", entry.channel_id, entry.channel_epoch,
                entry.slot_index, entry.allocation_generation, entry.slot_epoch,
                entry.frame_sequence, entry.completion_sequence,
                entry.publication_sequence, self._snapshot.consumer_cursor,
                metadata.publication_sequence,
            )
            for entry in skipped_entries
        )
        acquire_facts: tuple[object, ...] = skip_facts + (fact,)
        slots = list(self._snapshot.slots)
        slots[metadata.slot_index] = _slot_copy(
            slot, state=SlotStateV1.CONSUMER_HELD_CURRENT, acquired_once=True,
        )
        updated = _snapshot_copy(
            self._snapshot, slots=tuple(slots),
            active_consumer_slot_index=metadata.slot_index,
            consumer_cursor=metadata.publication_sequence,
            skipped_count=self._snapshot.skipped_count + len(skip_facts),
        )
        result = ChannelConsumerAcquireResultV1(
            ConsumerAcquireCategoryV1.READY, updated, lease, map_lease,
            mapped.view, mapped, None, acquire_facts,
        )
        self._snapshot = updated
        self._active_consumer_lease = lease
        self._active_consumer_map_lease = map_lease
        self._active_consumer_view = mapped.view
        self._ledger = self._ledger + acquire_facts
        return result

    def _invalidate_consumer_hold(self, slot_index: int) -> None:
        slot = self._snapshot.slots[slot_index]
        held_current = slot.state is SlotStateV1.CONSUMER_HELD_CURRENT
        slots = list(self._snapshot.slots)
        slots[slot_index] = _slot_copy(
            slot, state=SlotStateV1.POISONED, frame_sequence=None,
            completion_sequence=None, publication_sequence=None, acquired_once=False,
        )
        self._snapshot = _snapshot_copy(
            self._snapshot, slots=tuple(slots), active_consumer_slot_index=None,
            current_slot_index=None if held_current else self._snapshot.current_slot_index,
        )
        self._active_consumer_lease = None
        self._active_consumer_map_lease = None
        self._active_consumer_view = None

    def consumer_release(self, lease: object) -> ChannelConsumerReleaseResultV1:
        if type(self._snapshot.lifecycle) is not ChannelLifecycleV1 or self._snapshot.lifecycle not in {
            ChannelLifecycleV1.OPEN, ChannelLifecycleV1.DRAINING,
        }:
            _fail("CH004", "lifecycle", "consumer release requires OPEN or DRAINING")
        if type(lease) is not ConsumerLeaseV1 or lease is not self._active_consumer_lease:
            _fail("CH011", "lease", "must be the identical active issued ConsumerLeaseV1")
        exact = lease
        try:
            _validate_consumer_lease_shape(exact)
            if exact.lease_digest != _consumer_lease_digest(exact):
                _fail("CH011", "lease_digest", "consumer lease digest was altered")
            index = exact.slot_index
            slot = self._snapshot.slots[index]
            map_lease = self._active_consumer_map_lease
            expected = (
                self._snapshot.descriptor_sha256, self._snapshot.channel_epoch,
                index, slot.resource_id, slot.allocation_id,
                slot.allocation_generation, slot.slot_epoch, slot.frame_sequence,
                slot.completion_sequence, slot.publication_sequence,
                map_lease.lease_id if map_lease is not None else None,
                map_lease.handle_digest if map_lease is not None else None,
                self._snapshot.active_consumer_slot_index,
            )
            observed = (
                exact.channel_id, exact.channel_epoch, exact.slot_index,
                exact.resource_id, exact.allocation_id, exact.allocation_generation,
                exact.slot_epoch, exact.frame_sequence, exact.completion_sequence,
                exact.publication_sequence, exact.map_lease_id,
                exact.map_lease_digest, exact.slot_index,
            )
        except ChannelSubmitValidationErrorV1:
            raise
        except (AttributeError, IndexError, TypeError):
            _fail("CH011", "lease", "active consumer lease shape is invalid")
        map_identity_valid = (
            map_lease is None and exact.map_lease_id is None and exact.map_lease_digest is None
            if self._zero_size
            else type(map_lease) is MapLeaseV1
        )
        if (
            slot.state not in {SlotStateV1.CONSUMER_HELD_CURRENT, SlotStateV1.CONSUMER_HELD_SUPERSEDED}
            or expected != observed
            or not map_identity_valid
        ):
            _fail("CH011", "lease", "consumer lease is stale or does not bind the active hold/map")

        backing: UnmapResultV1 | None = None
        if not self._zero_size:
            assert type(map_lease) is MapLeaseV1
            try:
                backing = self._arena.unmap(map_lease)
            except Exception:
                # RM normally poison-invalidates post-observation unmap failures. If
                # an injected/malformed seam failed before doing so, close the exact
                # still-active full-range read lease here before dropping channel auth.
                try:
                    arena_state = self._arena._allocations[(exact.allocation_id, exact.allocation_generation)]
                    active = arena_state.active_lease
                    if type(active) is MapLeaseV1:
                        self._arena._poison(arena_state, active)
                except Exception:
                    pass
                self._invalidate_consumer_hold(index)
                raise
            if (
                type(backing) is not UnmapResultV1
                or backing.transition_fact is not None
                or backing.fact.kind is not ArenaTransitionKindV1.UNMAP_READ
                or backing.fact.lease_id != map_lease.lease_id
                or backing.snapshot.active_lease_id is not None
            ):
                self._invalidate_consumer_hold(index)
                _fail("CH014", "unmap_result", "ResourceArena returned impossible read-unmap evidence")

        was_current = slot.state is SlotStateV1.CONSUMER_HELD_CURRENT
        released_state = SlotStateV1.CURRENT if was_current else SlotStateV1.FREE
        slots = list(self._snapshot.slots)
        slots[index] = _slot_copy(
            slot, state=released_state,
            frame_sequence=slot.frame_sequence if was_current else None,
            completion_sequence=slot.completion_sequence if was_current else None,
            publication_sequence=slot.publication_sequence if was_current else None,
            acquired_once=True if was_current else False,
        )
        updated = _snapshot_copy(
            self._snapshot, slots=tuple(slots), active_consumer_slot_index=None,
        )
        fact = ChannelConsumerReleaseFactV1(
            "CONSUMER_RELEASE", exact.channel_id, exact.channel_epoch,
            exact.slot_index, exact.allocation_generation, exact.slot_epoch,
            exact.frame_sequence, exact.completion_sequence,
            exact.publication_sequence, exact.map_lease_id, exact.lease_id,
            released_state,
        )
        result = ChannelConsumerReleaseResultV1(updated, backing, (fact,))
        self._snapshot = updated
        self._active_consumer_lease = None
        self._active_consumer_map_lease = None
        self._active_consumer_view = None
        self._ledger = self._ledger + (fact,)
        return result

    def begin_close(self) -> ChannelCloseResultV1:
        """Record the unique OPEN to DRAINING transition without blocking."""
        if type(self._snapshot.lifecycle) is not ChannelLifecycleV1 or self._snapshot.lifecycle is not ChannelLifecycleV1.OPEN:
            _fail("CH004", "lifecycle", "begin_close requires exact OPEN and is not idempotent")
        before = self._snapshot
        # A live reservation remains valid only for abort while draining.
        draining = _snapshot_copy(before, lifecycle=ChannelLifecycleV1.DRAINING)
        fact = ChannelLifecycleFactV1(
            "BEGIN_CLOSE", before.descriptor_sha256, before.channel_epoch,
            ChannelLifecycleV1.OPEN, ChannelLifecycleV1.DRAINING,
        )
        result = ChannelCloseResultV1(
            ChannelCloseCategoryV1.DRAINING, draining, None, (fact,),
        )
        self._snapshot = draining
        self._ledger = self._ledger + (fact,)
        self._issued_producer_wait_ticket = None
        return result

    @staticmethod
    def _close_ticket_digest(ticket: CloseWaitTicketV1) -> str:
        values = tuple(
            getattr(ticket, field.name) for field in fields(CloseWaitTicketV1)
            if field.name != "ticket_digest"
        )
        return hashlib.sha256(repr(values).encode("utf-8")).hexdigest()

    def _close_wait(self, discard_unacquired: bool) -> ChannelCloseResultV1:
        revision = self._state_revision()
        ticket_id = (
            f"close-wait:{self._snapshot.descriptor_sha256}:{self._snapshot.channel_epoch}:"
            f"revision:{revision}:discard:{int(discard_unacquired)}"
        )
        provisional = CloseWaitTicketV1(
            self._snapshot.descriptor_sha256, self._snapshot.channel_epoch,
            ChannelWaitPredicateV1.DRAINED, revision,
            self._snapshot.publication_watermark, self._snapshot.producer_cursor,
            self._snapshot.consumer_cursor, discard_unacquired, ticket_id, "0" * 64,
        )
        ticket = replace(provisional, ticket_digest=self._close_ticket_digest(provisional))
        self._issued_close_wait_ticket = ticket
        self._register_wait(ticket, ChannelWaitPredicateV1.DRAINED)
        return ChannelCloseResultV1(
            ChannelCloseCategoryV1.NOT_READY, self._snapshot, ticket, (),
        )

    def try_finish_close(self, discard_unacquired: bool = False) -> ChannelCloseResultV1:
        """Retire drained slots and close, or return one exact DRAINED wait ticket."""
        if type(discard_unacquired) is not bool:
            _fail("CH016", "discard_unacquired", "must be an exact bool")
        if type(self._snapshot.lifecycle) is not ChannelLifecycleV1 or self._snapshot.lifecycle is not ChannelLifecycleV1.DRAINING:
            _fail("CH004", "lifecycle", "try_finish_close requires exact DRAINING")
        self._state_revision()
        busy_states = {
            SlotStateV1.PRODUCER_RESERVED, SlotStateV1.IN_FLIGHT,
            SlotStateV1.CONSUMER_HELD_CURRENT, SlotStateV1.CONSUMER_HELD_SUPERSEDED,
        }
        if any(slot.state in busy_states for slot in self._snapshot.slots):
            return self._close_wait(discard_unacquired)
        current_index = self._snapshot.current_slot_index
        shutdown_fact: ChannelShutdownDroppedFactV1 | None = None
        if current_index is not None:
            current = self._snapshot.slots[current_index]
            if not current.acquired_once:
                if not discard_unacquired:
                    return self._close_wait(False)
                assert current.frame_sequence is not None
                assert current.completion_sequence is not None
                assert current.publication_sequence is not None
                shutdown_fact = ChannelShutdownDroppedFactV1(
                    "SHUTDOWN_DROPPED", "SHUTDOWN_DROPPED",
                    self._snapshot.descriptor_sha256, self._snapshot.channel_epoch,
                    current_index, current.frame_sequence,
                    current.completion_sequence, current.publication_sequence,
                )
        retired = tuple(
            _slot_copy(
                slot, state=SlotStateV1.RETIRED, frame_sequence=None,
                completion_sequence=None, publication_sequence=None, acquired_once=False,
            )
            for slot in self._snapshot.slots
        )
        closed = _snapshot_copy(
            self._snapshot, slots=retired, current_slot_index=None,
            active_producer_slot_index=None, active_consumer_slot_index=None,
            lifecycle=ChannelLifecycleV1.CLOSED,
        )
        lifecycle_fact = ChannelLifecycleFactV1(
            "CLOSED", closed.descriptor_sha256, closed.channel_epoch,
            ChannelLifecycleV1.DRAINING, ChannelLifecycleV1.CLOSED,
        )
        facts: tuple[object, ...] = (
            (shutdown_fact, lifecycle_fact) if shutdown_fact is not None else (lifecycle_fact,)
        )
        result = ChannelCloseResultV1(ChannelCloseCategoryV1.CLOSED, closed, None, facts)
        self._snapshot = closed
        self._ledger = self._ledger + facts
        self._closed_by_machine = True
        self._issued_current_metadata = None
        self._issued_producer_wait_ticket = None
        self._issued_consumer_wait_ticket = None
        self._issued_close_wait_ticket = None
        return result

    @staticmethod
    def _lease_from_submission(value: ChannelProducerSubmissionV1) -> ProducerLeaseV1:
        return ProducerLeaseV1(
            value.channel_id, value.channel_epoch, value.slot_index, value.resource_id,
            value.allocation_id, value.allocation_generation, value.slot_epoch,
            value.frame_sequence, value.lease_id, value.lease_digest,
        )

    def _set_lifecycle_for_testing(self, lifecycle: ChannelLifecycleV1) -> None:
        if type(lifecycle) is not ChannelLifecycleV1:
            raise TypeError("lifecycle must be exact")
        self._snapshot = _unchecked_lifecycle(self._snapshot, lifecycle)


__all__ = (
    "CHANNEL_CONSUMER_DIAGNOSTIC_CODES_V1",
    "CHANNEL_IDENTITY_DIAGNOSTIC_CODES_V1",
    "CHANNEL_COMPLETION_DIAGNOSTIC_CODES_V1",
    "CHANNEL_SUBMIT_DIAGNOSTIC_CODES_V1",
    "CHANNEL_ZERO_DIAGNOSTIC_CODES_V1",
    "CHANNEL_WAIT_CLOSE_DIAGNOSTIC_CODES_V1",
    "ChannelCloseCategoryV1",
    "ChannelCloseResultV1",
    "ChannelAcquireNotReadyFactV1",
    "ChannelCompletionDispositionV1",
    "ChannelCompletionResultV1",
    "ChannelConsumerAcquireFactV1",
    "ChannelConsumerAcquireResultV1",
    "ChannelConsumerReleaseFactV1",
    "ChannelConsumerReleaseResultV1",
    "ChannelCurrentMetadataV1",
    "ChannelCursorSkippedPublicationFactV1",
    "ChannelProducerCompletedFactV1",
    "ChannelProducerFailedFactV1",
    "ChannelProducerSubmissionV1",
    "ChannelPublicationDropReasonV1",
    "ChannelPublicationDroppedFactV1",
    "ChannelPublicationFactV1",
    "ChannelPublicationHistoryEntryV1",
    "ChannelPollResultV1",
    "ChannelPollStatusV1",
    "ChannelLifecycleFactV1",
    "ChannelRecordingMachineV1",
    "ChannelSlotPoisonedFactV1",
    "ChannelShutdownDroppedFactV1",
    "ChannelSubmitDiagnosticV1",
    "ChannelSubmitFactV1",
    "ChannelSubmitResultV1",
    "ChannelSubmitValidationErrorV1",
    "ChannelSucceededStaleFactV1",
    "ChannelTerminalFailureEvidenceV1",
    "ChannelZeroCompletedFactV1",
    "ChannelWaitOutcomeV1",
    "ChannelWaitPredicateV1",
    "ChannelWaitResolvedFactV1",
    "ChannelWaitResolutionV1",
    "CloseWaitTicketV1",
    "ConsumerAcquireCategoryV1",
    "ConsumerLeaseV1",
    "ConsumerWaitPredicateV1",
    "ConsumerWaitTicketV1",
    "EmptyPayloadV1",
)
