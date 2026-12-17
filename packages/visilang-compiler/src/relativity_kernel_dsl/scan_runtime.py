"""Private completion-based runtime for exclusive/inclusive Scan-v1."""
from __future__ import annotations

from dataclasses import dataclass
import json
import struct
from typing import Any

from .scan_v1 import (
    ScanArtifactIntegrity,
    ScanV1Artifact,
    validate_scan_v1_artifact,
)


class ScanRuntimeError(RuntimeError):
    """A Scan-v1 runtime precondition or adapter operation failed closed."""


@dataclass(frozen=True, slots=True)
class ScanBuffer:
    handle: Any
    byte_length: int
    allocation_id: str

    def __post_init__(self) -> None:
        if type(self) is not ScanBuffer:
            raise TypeError("ScanBuffer subclasses are unsupported")


@dataclass(frozen=True, slots=True)
class ScanV1Plan:
    storage_slots: tuple[tuple[str, int], ...]
    uniform_slot: int
    uniform_bytes: bytes
    count: int
    required_bytes: int
    scratch_bytes: int
    mode: str
    implementation: str
    groups: tuple[int, int, int]

    def __post_init__(self) -> None:
        if type(self) is not ScanV1Plan:
            raise TypeError("ScanV1Plan subclasses are unsupported")
        if self.storage_slots != (("hist", 1), ("prefix", 2)):
            raise TypeError("storage_slots must be the exact immutable Scan-v1 mapping")
        if type(self.uniform_slot) is not int or self.uniform_slot != 0:
            raise TypeError("uniform_slot must be exact zero")
        if type(self.count) is not int or not 0 <= self.count <= 0xFFFFFFFF:
            raise TypeError("plan count must be an exact u32 int")
        if type(self.uniform_bytes) is not bytes or self.uniform_bytes != struct.pack("<I", self.count):
            raise TypeError("uniform_bytes must be the exact little-endian u32 count")
        if type(self.required_bytes) is not int or self.required_bytes != self.count * 4:
            raise TypeError("required_bytes must be the exact checked count times four")
        if type(self.scratch_bytes) is not int or self.scratch_bytes != 0:
            raise TypeError("scratch_bytes must be exact zero")
        if type(self.mode) is not str or self.mode not in ("exclusive", "inclusive"):
            raise TypeError("mode must be exact exclusive or inclusive")
        if (self.implementation != "serial-single-invocation"
                or type(self.implementation) is not str):
            raise TypeError("implementation must be the exact serial Scan-v1 tracer")
        expected_groups = ((1 if self.count else 0), 1, 1)
        if type(self.groups) is not tuple or self.groups != expected_groups:
            raise TypeError("groups must be the exact zero-or-one Scan-v1 dispatch tuple")


@dataclass(frozen=True, slots=True)
class ScanV1Execution:
    plan: ScanV1Plan
    dispatched: bool

    def __post_init__(self) -> None:
        if type(self) is not ScanV1Execution:
            raise TypeError("ScanV1Execution subclasses are unsupported")
        if type(self.plan) is not ScanV1Plan:
            raise TypeError("execution plan must be an exact ScanV1Plan")
        if type(self.dispatched) is not bool or self.dispatched is not bool(self.plan.count):
            raise TypeError("dispatched must exactly match the plan count")


def _handles_alias(input_handle: object, output_handle: object) -> bool:
    if input_handle is output_handle:
        return True
    try:
        forward = input_handle == output_handle
        reverse = output_handle == input_handle
    except Exception as exc:
        raise ScanRuntimeError("handle equality failed closed during alias validation") from exc
    if type(forward) is not bool or type(reverse) is not bool:
        raise ScanRuntimeError("handle equality must return exact bool for alias validation")
    return forward or reverse


def execute_scan_v1(
    artifact: ScanV1Artifact,
    count: int,
    input_buffer: ScanBuffer,
    output_buffer: ScanBuffer,
    adapter: object,
    *,
    integrity: ScanArtifactIntegrity,
) -> ScanV1Execution:
    """Validate, plan, and complete zero or one Scan dispatch."""
    # Artifact and caller-supplied integrity are deliberately validated before
    # any buffer or adapter observation.
    validate_scan_v1_artifact(artifact, integrity)

    if type(count) is not int:
        raise TypeError("count must be an exact int")
    if count < 0:
        raise ValueError("count must be nonnegative")
    if count > 0xFFFFFFFF:
        raise OverflowError("count overflows u32")
    if type(input_buffer) is not ScanBuffer or type(output_buffer) is not ScanBuffer:
        raise TypeError("buffers must be exact ScanBuffer records")
    required_bytes = count * 4
    for buffer in (input_buffer, output_buffer):
        if type(buffer.byte_length) is not int:
            raise TypeError("ScanBuffer byte_length must be an exact int")
        if buffer.byte_length < 0:
            raise ValueError("ScanBuffer byte_length must be nonnegative")
        if buffer.byte_length < required_bytes:
            raise ValueError("ScanBuffer capacity is insufficient")
        if type(buffer.allocation_id) is not str:
            raise TypeError("allocation_id must be an exact non-empty str")
        if not buffer.allocation_id or "\x00" in buffer.allocation_id:
            raise ValueError("allocation_id must be non-empty and contain no NUL")
    if input_buffer.allocation_id == output_buffer.allocation_id:
        raise ScanRuntimeError("input and output allocation IDs alias")
    if _handles_alias(input_buffer.handle, output_buffer.handle):
        raise ScanRuntimeError("input and output handles alias")
    try:
        dispatch = getattr(adapter, "dispatch", None)
    except Exception as exc:
        raise ScanRuntimeError("adapter dispatch lookup failed") from exc
    if not callable(dispatch):
        raise ScanRuntimeError("adapter must provide callable dispatch")

    metadata = json.loads(artifact.metadata_json)
    observed = metadata["externally_observed_msl_slots"]
    storage_slots = tuple(
        (binding["name"], binding["slot"])
        for binding in sorted(observed["bindings"], key=lambda binding: binding["slot"])
    )
    uniform_slot = observed["uniforms"][0]["slot"]
    uniform_bytes = struct.pack("<I", count)
    groups = ((1 if count else 0), 1, 1)
    plan = ScanV1Plan(
        storage_slots=storage_slots,
        uniform_slot=uniform_slot,
        uniform_bytes=uniform_bytes,
        count=count,
        required_bytes=required_bytes,
        scratch_bytes=metadata["scratch_bytes"],
        mode=metadata["mode"],
        implementation=metadata["implementation"],
        groups=groups,
    )

    if count:
        logical_handles = {
            "hist": input_buffer.handle,
            "prefix": output_buffer.handle,
        }
        ordered_handles = tuple(logical_handles[name] for name, _ in storage_slots)
        try:
            dispatch(ordered_handles, uniform_bytes, groups)
        except Exception as exc:
            raise ScanRuntimeError("Scan-v1 dispatch failed") from exc
    return ScanV1Execution(plan=plan, dispatched=bool(count))


__all__ = (
    "ScanBuffer", "ScanRuntimeError", "ScanV1Execution", "ScanV1Plan", "execute_scan_v1",
)
