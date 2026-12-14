"""Canonical deterministic JSON serialization for validated TypedIR."""
from __future__ import annotations

import dataclasses
import json
from enum import Enum

from ._ir_model import IRModule
from ._ir_validation import validate_module


class IRDumpError(ValueError):
    pass


def _plain(value):
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value):
        result = {"kind": type(value).__name__}
        for field in dataclasses.fields(value):
            result[field.name] = _plain(getattr(value, field.name))
        return result
    if type(value) is tuple:
        return [_plain(x) for x in value]
    if type(value) in (str, int, bool, type(None)):
        return value
    raise TypeError(f"noncanonical dump value: {type(value).__name__}")


def dump_module(module: IRModule) -> str:
    diagnostics = validate_module(module)
    if diagnostics:
        first = diagnostics[0]
        raise IRDumpError(f"{first.code}: {first.message}")
    text = json.dumps(_plain(module), ensure_ascii=True, allow_nan=False,
                      sort_keys=True, separators=(",", ":"))
    return text + "\n"
