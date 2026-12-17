"""Standalone finite F32 greedy selection for ModelRuntime-v1 Slice 3."""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass

_LOGIT_COUNT = 258
_LOGIT_BYTES = _LOGIT_COUNT * 4
_EOS_TOKEN_ID = 257


@dataclass(frozen=True, slots=True)
class ModelGreedyDiagnosticV1:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class GreedySelectionV1:
    logits_bytes: bytes
    logits_sha256: str
    logits_shape: tuple[int]
    selected_token_id: int
    selected_value: float
    selected_value_bits: int
    tie_token_ids: tuple[int, ...]
    emitted_token_id: int
    stop_after_emit: bool
    no_rng: bool


class ModelGreedyErrorV1(ValueError):
    """Fail-closed numerical selection rejection with no partial selection."""

    def __init__(self, code: str, message: str):
        self.diagnostics = (ModelGreedyDiagnosticV1(code, message),)
        self.selection = None
        super().__init__(f"{code}: {message}")


def _fail(code: str, message: str) -> None:
    raise ModelGreedyErrorV1(code, message)


def select_finite_greedy_v1(logits_bytes: object, *, shape: object,
                             byte_order: object) -> GreedySelectionV1:
    """Select the largest finite little-endian F32, breaking exact ties by ID."""
    if type(logits_bytes) is not bytes:
        _fail("MR001", "logits must be exact immutable bytes")
    if (type(shape) is not tuple or shape != (_LOGIT_COUNT,)
            or type(shape[0]) is not int):
        _fail("MR001", "logits shape must be exact (258,)")
    if type(byte_order) is not str or byte_order != "little":
        _fail("MR001", "logits byte order must be explicitly little")
    assert type(logits_bytes) is bytes
    if len(logits_bytes) != _LOGIT_BYTES:
        _fail("MR001", "logits byte length must be exactly 258 F32 rows")

    owned = bytes(bytearray(logits_bytes))
    values = tuple(item[0] for item in struct.iter_unpack("<f", owned))
    if len(values) != _LOGIT_COUNT:
        _fail("MR001", "logits row count mismatch")
    if any(not math.isfinite(value) for value in values):
        _fail("MR009", "all logits must be finite F32 values")

    maximum = max(values)
    ties = tuple(token_id for token_id, value in enumerate(values) if value == maximum)
    selected_id = ties[0]
    selected_value = values[selected_id]
    selected_bits = int.from_bytes(
        owned[selected_id * 4:selected_id * 4 + 4], "little", signed=False)
    return GreedySelectionV1(
        owned, hashlib.sha256(owned).hexdigest(), (_LOGIT_COUNT,), selected_id,
        selected_value, selected_bits, ties, selected_id,
        selected_id == _EOS_TOKEN_ID, True,
    )
