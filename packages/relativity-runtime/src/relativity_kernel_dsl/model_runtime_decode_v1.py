"""True cached one-token candidate for ModelRuntime-v1 Slice 6.

This private stdlib module evaluates only the newly appended position.  It reads
committed fixed-capacity K/V prefixes and never calls or delegates to full
prefill; independent full causal recomputation remains a runtime parity oracle.
"""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass

from .model_runtime_package_v1 import ValidatedModelPackageV1
from .model_runtime_prefill_v1 import _add, _f, _layer_norm, _linear, _mul, _pack, _unpack

_CAPACITY = 8
_HEADS = 2
_HEAD_DIM = 4
_SCALE = _f(1.0 / math.sqrt(4.0))
_GELU_C = _f(math.sqrt(2.0 / math.pi))
_GELU_K = _f(0.044715)


@dataclass(frozen=True, slots=True)
class CachedDecodeCandidateV1:
    package_sha256: str
    token_id: int
    position: int
    layer_key_rows: tuple[bytes, bytes]
    layer_value_rows: tuple[bytes, bytes]
    next_logits: bytes
    used_cache_positions: int
    delegated_full_prefill: bool
    physical_single_copy: bool
    uma: bool
    zero_copy: bool


def _cached(cache: bytes | bytearray, head: int, position: int, lane: int) -> float:
    offset = ((head * _CAPACITY + position) * _HEAD_DIM + lane) * 4
    return struct.unpack_from("<f", cache, offset)[0]


def compute_cached_decode_one_v1(package: ValidatedModelPackageV1, token_id: int,
                                 position: int,
                                 kv_buffers: tuple[bytes | bytearray, ...]) -> CachedDecodeCandidateV1:
    """Evaluate exactly one current position against committed cache rows."""
    if (type(package) is not ValidatedModelPackageV1 or type(token_id) is not int
            or not 0 <= token_id <= 257 or type(position) is not int
            or not 1 <= position < _CAPACITY or type(kv_buffers) is not tuple
            or len(kv_buffers) != 4
            or any(type(blob) not in (bytes, bytearray) or len(blob) != 256 for blob in kv_buffers)):
        raise ValueError("MR011: cached decode received noncanonical committed state")
    tensors = {tensor.name: _unpack(tensor.data) for tensor in package.tensors if tensor.alias_of is None}
    wte = tensors["transformer.wte.weight"]
    wpe = tensors["transformer.wpe.weight"]
    hidden = [_add(wte[token_id * 8 + feature], wpe[position * 8 + feature])
              for feature in range(8)]
    new_keys: list[bytes] = []
    new_values: list[bytes] = []
    for layer in (0, 1):
        prefix = f"transformer.h.{layer}"
        ln1 = _layer_norm(hidden, 1, tensors[f"{prefix}.ln_1.weight"],
                          tensors[f"{prefix}.ln_1.bias"])
        fused = _linear(ln1, 1, 8, 24, tensors[f"{prefix}.attn.c_attn.weight"],
                        tensors[f"{prefix}.attn.c_attn.bias"])
        query = [fused[head * 4 + lane] for head in range(2) for lane in range(4)]
        key = [fused[8 + head * 4 + lane] for head in range(2) for lane in range(4)]
        value = [fused[16 + head * 4 + lane] for head in range(2) for lane in range(4)]
        new_keys.append(_pack(key)); new_values.append(_pack(value))
        context = [0.0] * 8
        committed_key = kv_buffers[layer * 2]
        committed_value = kv_buffers[layer * 2 + 1]
        for head in range(2):
            scores: list[float] = []
            for source in range(position + 1):
                dot = _f(0.0)
                for lane in range(4):
                    kval = key[head * 4 + lane] if source == position else _cached(committed_key, head, source, lane)
                    dot = _add(dot, _mul(query[head * 4 + lane], kval))
                scores.append(_mul(dot, _SCALE))
            maximum = max(scores)
            exponentials: list[float] = []
            denominator = _f(0.0)
            for score in scores:
                exp = _f(math.exp(_add(score, _f(-maximum))))
                exponentials.append(exp); denominator = _add(denominator, exp)
            inverse = _f(1.0 / denominator)
            for lane in range(4):
                total = _f(0.0)
                for source, exponential in enumerate(exponentials):
                    vval = value[head * 4 + lane] if source == position else _cached(committed_value, head, source, lane)
                    total = _add(total, _mul(_mul(exponential, inverse), vval))
                context[head * 4 + lane] = total
        attn_out = _linear(context, 1, 8, 8, tensors[f"{prefix}.attn.c_proj.weight"],
                           tensors[f"{prefix}.attn.c_proj.bias"])
        residual_attn = [_add(hidden[index], attn_out[index]) for index in range(8)]
        ln2 = _layer_norm(residual_attn, 1, tensors[f"{prefix}.ln_2.weight"],
                          tensors[f"{prefix}.ln_2.bias"])
        mlp_pre = _linear(ln2, 1, 8, 32, tensors[f"{prefix}.mlp.c_fc.weight"],
                          tensors[f"{prefix}.mlp.c_fc.bias"])
        activated: list[float] = []
        for number in mlp_pre:
            cubic = _mul(_mul(number, number), number)
            gate = _add(_f(1.0), _f(math.tanh(_mul(_GELU_C, _add(number, _mul(_GELU_K, cubic))))))
            activated.append(_mul(_mul(_f(0.5), number), gate))
        mlp_out = _linear(activated, 1, 32, 8, tensors[f"{prefix}.mlp.c_proj.weight"],
                          tensors[f"{prefix}.mlp.c_proj.bias"])
        hidden = [_add(residual_attn[index], mlp_out[index]) for index in range(8)]
    final = _layer_norm(hidden, 1, tensors["transformer.ln_f.weight"],
                        tensors["transformer.ln_f.bias"])
    logits: list[float] = []
    for token in range(258):
        total = _f(0.0)
        for feature in range(8):
            total = _add(total, _mul(final[feature], wte[token * 8 + feature]))
        logits.append(total)
    return CachedDecodeCandidateV1(
        package.package_sha256, token_id, position, tuple(new_keys), tuple(new_values),
        _pack(logits), position, False, False, False, False,
    )


__all__ = ("CachedDecodeCandidateV1", "compute_cached_decode_one_v1")
