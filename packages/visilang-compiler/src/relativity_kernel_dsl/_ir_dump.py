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
            member = getattr(value, field.name)
            # `ComputeProtocol.dispatch_symbol_y` is an optional field added for
            # 2D grid dispatch; a 1D compute kernel leaves it None. Omit it when
            # absent so existing 1D compute dumps stay byte-identical to the
            # reviewed goldens (it appears only for a `range2` kernel).
            if (type(value).__name__ == "ComputeProtocol"
                    and field.name == "dispatch_symbol_y" and member is None):
                continue
            # `ResourceDecl.sampler_wrap` is an optional field added for selectable
            # sampler wrap modes; only a sampled texture with a non-default wrap sets
            # it. Omit it when None so every existing resource dump stays byte-
            # identical to the reviewed goldens (it appears only on a `wrap`-clause
            # sampler).
            if (type(value).__name__ == "ResourceDecl"
                    and field.name in ("sampler_wrap", "sampler_filter") and member is None):
                continue
            result[field.name] = _plain(member)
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
