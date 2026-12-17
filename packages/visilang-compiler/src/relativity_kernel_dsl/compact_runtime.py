"""Private completion-based runtime and exact count readback for Compact-v1."""
from __future__ import annotations

from dataclasses import dataclass
import json
import struct
from typing import Any

from .compact_v1 import (
    CompactArtifactIntegrity,
    CompactV1Artifact,
    validate_compact_v1_artifact,
)


class CompactRuntimeError(RuntimeError):
    """A Compact-v1 runtime precondition or adapter operation failed closed."""


@dataclass(frozen=True, slots=True)
class CompactBuffer:
    handle: Any
    byte_length: int
    allocation_id: str

    def __post_init__(self) -> None:
        if type(self) is not CompactBuffer:
            raise TypeError("CompactBuffer subclasses are unsupported")


@dataclass(frozen=True, slots=True)
class CompactV1Plan:
    storage_slots: tuple[tuple[str, int], ...]
    uniform_slot: int
    uniform_bytes: bytes
    count: int
    required_bytes: int
    count_bytes: int
    scratch_bytes: int
    predicate: str
    order: str
    implementation: str
    groups: tuple[int, int, int]

    def __post_init__(self) -> None:
        if type(self) is not CompactV1Plan:
            raise TypeError("CompactV1Plan subclasses are unsupported")
        if self.storage_slots != (
            ("occupancy", 1),
            ("active_cell_ids", 2),
            ("candidate_cell_ids", 3),
            ("active_count", 4),
        ):
            raise TypeError("storage_slots must be the exact immutable Compact-v1 mapping")
        if type(self.uniform_slot) is not int or self.uniform_slot != 0:
            raise TypeError("uniform_slot must be exact zero")
        if type(self.count) is not int or not 0 <= self.count <= 0xFFFFFFFF:
            raise TypeError("plan count must be an exact u32 int")
        if type(self.uniform_bytes) is not bytes or self.uniform_bytes != struct.pack("<I", self.count):
            raise TypeError("uniform_bytes must be the exact little-endian u32 count")
        if type(self.required_bytes) is not int or self.required_bytes != self.count * 4:
            raise TypeError("required_bytes must be the exact checked count times four")
        if type(self.count_bytes) is not int or self.count_bytes != 4:
            raise TypeError("count_bytes must be exact four")
        if type(self.scratch_bytes) is not int or self.scratch_bytes != 0:
            raise TypeError("scratch_bytes must be exact zero")
        if type(self.predicate) is not str or self.predicate != "nonzero_u32":
            raise TypeError("predicate must be exact nonzero_u32")
        if type(self.order) is not str or self.order != "source":
            raise TypeError("order must be exact source")
        if (type(self.implementation) is not str
                or self.implementation != "serial-single-invocation"):
            raise TypeError("implementation must be the exact serial Compact-v1 tracer")
        if type(self.groups) is not tuple or self.groups != (1, 1, 1):
            raise TypeError("groups must be the exact one-workgroup Compact-v1 tuple")


@dataclass(frozen=True, slots=True)
class CompactV1Execution:
    plan: CompactV1Plan
    result_count: int
    dispatched: bool
    readback_count: int

    def __post_init__(self) -> None:
        if type(self) is not CompactV1Execution:
            raise TypeError("CompactV1Execution subclasses are unsupported")
        if type(self.plan) is not CompactV1Plan:
            raise TypeError("execution plan must be an exact CompactV1Plan")
        if (type(self.result_count) is not int
                or not 0 <= self.result_count <= self.plan.count):
            raise TypeError("result_count must be an exact int within the planned count")
        if type(self.dispatched) is not bool or self.dispatched is not True:
            raise TypeError("Compact-v1 execution must record one dispatch")
        if type(self.readback_count) is not int or self.readback_count != 1:
            raise TypeError("Compact-v1 execution must record one exact count readback")


def _handles_alias(left_handle: object, right_handle: object) -> bool:
    if left_handle is right_handle:
        return True
    try:
        forward = left_handle == right_handle
        reverse = right_handle == left_handle
    except Exception as exc:
        raise CompactRuntimeError(
            "handle equality failed closed during alias validation"
        ) from exc
    if type(forward) is not bool or type(reverse) is not bool:
        raise CompactRuntimeError(
            "handle equality must return exact bool for alias validation"
        )
    return forward or reverse


def execute_compact_v1(
    artifact: CompactV1Artifact,
    count: int,
    candidate_buffer: CompactBuffer,
    selector_buffer: CompactBuffer,
    output_buffer: CompactBuffer,
    count_buffer: CompactBuffer,
    adapter: object,
    *,
    integrity: CompactArtifactIntegrity,
) -> CompactV1Execution:
    """Validate, dispatch once to completion, and read one exact u32 result count."""
    # Artifact and separately trusted integrity are deliberately validated before
    # any count, buffer, handle, or adapter observation.
    validate_compact_v1_artifact(artifact, integrity)

    if type(count) is not int:
        raise TypeError("count must be an exact int")
    if count < 0:
        raise ValueError("count must be nonnegative")
    if count > 0xFFFFFFFF:
        raise OverflowError("count overflows u32")

    buffers = (candidate_buffer, selector_buffer, output_buffer, count_buffer)
    if any(type(buffer) is not CompactBuffer for buffer in buffers):
        raise TypeError("buffers must be exact CompactBuffer records")
    required_bytes = count * 4
    for buffer in buffers[:3]:
        if type(buffer.byte_length) is not int:
            raise TypeError("CompactBuffer byte_length must be an exact int")
        if buffer.byte_length < 0:
            raise ValueError("CompactBuffer byte_length must be nonnegative")
        if buffer.byte_length < required_bytes:
            raise ValueError("CompactBuffer capacity is insufficient")
    if type(count_buffer.byte_length) is not int:
        raise TypeError("CompactBuffer byte_length must be an exact int")
    if count_buffer.byte_length != 4:
        raise ValueError("Compact-v1 count buffer must be exactly four bytes")
    for buffer in buffers:
        if type(buffer.allocation_id) is not str:
            raise TypeError("allocation_id must be an exact non-empty str")
        if not buffer.allocation_id or "\x00" in buffer.allocation_id:
            raise ValueError("allocation_id must be non-empty and contain no NUL")
    if len({buffer.allocation_id for buffer in buffers}) != 4:
        raise CompactRuntimeError("Compact-v1 allocation IDs alias")
    handles = tuple(buffer.handle for buffer in buffers)
    if any(_handles_alias(handles[left], handles[right])
           for left in range(4) for right in range(left + 1, 4)):
        raise CompactRuntimeError("Compact-v1 handles alias")

    try:
        dispatch = getattr(adapter, "dispatch", None)
        read_u32 = getattr(adapter, "read_u32", None)
    except Exception as exc:
        raise CompactRuntimeError("Compact-v1 adapter lookup failed") from exc
    if not callable(dispatch) or not callable(read_u32):
        raise CompactRuntimeError("adapter must provide callable dispatch and read_u32")

    metadata = json.loads(artifact.metadata_json)
    observed = metadata["externally_observed_msl_slots"]
    storage_slots = tuple(
        (binding["name"], binding["slot"])
        for binding in sorted(observed["bindings"], key=lambda binding: binding["slot"])
    )
    uniform_slot = observed["uniforms"][0]["slot"]
    uniform_bytes = struct.pack("<I", count)
    groups = (1, 1, 1)
    plan = CompactV1Plan(
        storage_slots=storage_slots,
        uniform_slot=uniform_slot,
        uniform_bytes=uniform_bytes,
        count=count,
        required_bytes=required_bytes,
        count_bytes=4,
        scratch_bytes=metadata["scratch_bytes"],
        predicate=metadata["predicate"],
        order=metadata["order"],
        implementation=metadata["implementation"],
        groups=groups,
    )

    logical_handles = {
        "candidate_cell_ids": candidate_buffer.handle,
        "occupancy": selector_buffer.handle,
        "active_cell_ids": output_buffer.handle,
        "active_count": count_buffer.handle,
    }
    ordered_handles = tuple(logical_handles[name] for name, _ in storage_slots)
    try:
        dispatch(ordered_handles, uniform_bytes, groups)
    except Exception as exc:
        raise CompactRuntimeError("Compact-v1 dispatch failed") from exc
    try:
        result_count = read_u32(count_buffer.handle)
    except Exception as exc:
        raise CompactRuntimeError("Compact-v1 count readback failed") from exc
    if type(result_count) is not int:
        raise CompactRuntimeError("Compact-v1 read_u32 must return an exact int")
    if not 0 <= result_count <= 0xFFFFFFFF:
        raise CompactRuntimeError("Compact-v1 read_u32 returned a non-u32 value")
    if result_count > count:
        raise CompactRuntimeError("Compact-v1 result count exceeds input count")
    return CompactV1Execution(
        plan=plan,
        result_count=result_count,
        dispatched=True,
        readback_count=1,
    )


__all__ = (
    "CompactBuffer", "CompactRuntimeError", "CompactV1Execution", "CompactV1Plan",
    "execute_compact_v1",
)
