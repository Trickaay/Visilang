"""Independent stdlib oracle for ModelRuntime-v1 Slice 5 full prefill.

This module intentionally owns its validation, F32 arithmetic, layout conversion,
causal normalization and checkpoint serialization.  It imports no candidate code.
"""
from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass

from .model_runtime_package_v1 import (
    ValidatedModelPackageV1,
    build_tiny_model_package_trust_v1,
    parse_model_package_v1,
)
from .model_runtime_registry_v1 import build_model_registry_v1

_BINARY32 = struct.Struct("<f")
_ORACLE_EPSILON = _BINARY32.unpack(_BINARY32.pack(0.00001))[0]
_ORACLE_SCALE = _BINARY32.unpack(_BINARY32.pack(0.5))[0]
_ORACLE_GELU_ROOT = _BINARY32.unpack(_BINARY32.pack(math.sqrt(2.0 / math.pi)))[0]
_ORACLE_GELU_CUBIC = _BINARY32.unpack(_BINARY32.pack(0.044715))[0]


@dataclass(frozen=True, slots=True)
class ReferencePrefillDiagnosticV1:
    code: str
    message: str


class ReferencePrefillErrorV1(ValueError):
    __slots__ = ("diagnostics", "computation")

    def __init__(self, code: str, message: str):
        self.diagnostics = (ReferencePrefillDiagnosticV1(code, message),)
        self.computation = None
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True, slots=True)
class ReferencePrefillCheckpointV1:
    name: str
    shape: tuple[int, ...]
    data: bytes
    byte_count: int
    sha256: str
    finite: bool


@dataclass(frozen=True, slots=True)
class ReferenceProviderStagingKVV1:
    layer_index: int
    key_shape: tuple[int, int, int]
    key_rows: bytes
    value_shape: tuple[int, int, int]
    value_rows: bytes
    key_sha256: str
    value_sha256: str


@dataclass(frozen=True, slots=True)
class ReferencePrefillComputationV1:
    package_sha256: str
    profile_config_sha256: str
    token_ids: tuple[int, ...]
    scalar_steps: int
    total_checkpoint_bytes: int
    checkpoints: tuple[ReferencePrefillCheckpointV1, ...]
    provider_kv: tuple[ReferenceProviderStagingKVV1, ...]
    next_logits: bytes


def _reject(code: str, message: str) -> None:
    raise ReferencePrefillErrorV1(code, message)


def _round32(number: float) -> float:
    try:
        result = _BINARY32.unpack(_BINARY32.pack(number))[0]
    except (OverflowError, struct.error):
        _reject("MR009", "oracle F32 overflow")
    if not math.isfinite(result):
        _reject("MR009", "oracle produced nonfinite F32")
    return result


def _sum32(first: float, second: float) -> float:
    return _round32(first + second)


def _product32(first: float, second: float) -> float:
    return _round32(first * second)


def _tensor_values(blob: bytes) -> tuple[float, ...]:
    numbers = tuple(record[0] for record in struct.iter_unpack("<f", blob))
    if any(not math.isfinite(number) for number in numbers):
        _reject("MR006", "oracle input tensor is nonfinite")
    return numbers


def _flatten(tree: object) -> list[float]:
    if type(tree) is float:
        return [tree]
    output: list[float] = []
    if type(tree) is list:
        for branch in tree:
            output.extend(_flatten(branch))
        return output
    _reject("MR009", "oracle checkpoint tree is malformed")


def _serialize(tree: object) -> bytes:
    numbers = _flatten(tree)
    blocks = []
    for number in numbers:
        if not math.isfinite(number):
            _reject("MR009", "oracle checkpoint is nonfinite")
        blocks.append(_BINARY32.pack(number))
    return b"".join(blocks)


def _freeze(name: str, shape: tuple[int, ...], tree: object) -> ReferencePrefillCheckpointV1:
    blob = _serialize(tree)
    elements = 1
    for extent in shape:
        elements *= extent
    if len(blob) != elements * 4:
        _reject("MR009", "oracle checkpoint shape disagrees with bytes")
    return ReferencePrefillCheckpointV1(name, shape, blob, len(blob),
                                        hashlib.sha256(blob).hexdigest(), True)


def _rows(values: tuple[float, ...], outer: int, inner: int) -> list[list[float]]:
    return [list(values[index * inner:(index + 1) * inner]) for index in range(outer)]


def _affine(inputs: list[list[float]], weights: tuple[float, ...], biases: tuple[float, ...],
            output_width: int) -> list[list[float]]:
    input_width = len(inputs[0])
    result: list[list[float]] = []
    for vector in inputs:
        produced: list[float] = []
        for destination in range(output_width):
            accumulation = biases[destination]
            for source, number in enumerate(vector):
                accumulation = _sum32(accumulation,
                                      _product32(number, weights[source * output_width + destination]))
            produced.append(accumulation)
        result.append(produced)
    return result


def _normalize(vectors: list[list[float]], gains: tuple[float, ...],
               offsets: tuple[float, ...]) -> list[list[float]]:
    answer: list[list[float]] = []
    one_eighth = _round32(0.125)
    for vector in vectors:
        running = _round32(0.0)
        for number in vector:
            running = _sum32(running, number)
        average = _product32(running, one_eighth)
        centered = [_sum32(number, _round32(-average)) for number in vector]
        squared_total = _round32(0.0)
        for number in centered:
            squared_total = _sum32(squared_total, _product32(number, number))
        variance = _product32(squared_total, one_eighth)
        multiplier = _round32(1.0 / math.sqrt(_sum32(variance, _ORACLE_EPSILON)))
        answer.append([_sum32(_product32(_product32(centered[index], multiplier), gains[index]),
                                offsets[index]) for index in range(8)])
    return answer


def _check_inputs(package: object, token_ids: object,
                  step_limit: object | None) -> tuple[ValidatedModelPackageV1, tuple[int, ...], int]:
    if type(token_ids) is not tuple or len(token_ids) < 1 or len(token_ids) > 8:
        _reject("MR006", "oracle requires exact token tuple length 1..8")
    for token in token_ids:
        if type(token) is not int or token < 0 or token >= 258:
            _reject("MR006", "oracle token is outside exact vocabulary")
    if type(package) is not ValidatedModelPackageV1:
        _reject("MR006", "oracle requires exact validated package")
    authority_registry = build_model_registry_v1()
    authority_trust = build_tiny_model_package_trust_v1(authority_registry)
    try:
        rebuilt = parse_model_package_v1(package.package_bytes, authority_trust, authority_registry)
    except Exception:
        _reject("MR006", "oracle package reconstruction failed")
    if rebuilt != package:
        _reject("MR006", "oracle rejected stale package/config/hash/tensor record")
    final_alias = package.tensors[-1]
    first_embedding = package.tensors[0]
    if (final_alias.name != "lm_head.weight" or final_alias.alias_of != "transformer.wte.weight"
            or final_alias.sha256 != first_embedding.sha256 or final_alias.data or final_alias.length != 0):
        _reject("MR006", "oracle rejected tied alias mutation")
    for descriptor in package.tensors:
        if descriptor.name.endswith("attn.c_attn.weight"):
            if descriptor.shape != (8, 24) or descriptor.orientation != "IN_OUT" or descriptor.qkv_order != "Q_K_V":
                _reject("MR006", "oracle rejected QKV contract")
        if descriptor.name.endswith(("attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")):
            if descriptor.orientation != "IN_OUT":
                _reject("MR006", "oracle rejected Conv1D orientation")
    length = len(token_ids)
    operations = 100 + length * 2072 + 2 * (length * (1600 + 16 * length))
    configured_limit = authority_registry.entries[0].config.max_scalar_reference_steps
    actual_limit = configured_limit if step_limit is None else step_limit
    if type(actual_limit) is not int or actual_limit < operations or actual_limit > configured_limit:
        _reject("MR007", "oracle scalar budget failed before execution")
    expected_elements = length * 8 + 2 * (144 * length + 4 * length * length)
    expected_elements += length * 8 + length * 258 + 258
    if expected_elements * 4 > configured_limit:
        _reject("MR007", "oracle checkpoint bytes exceed bound")
    return rebuilt, token_ids, operations


def compute_reference_prefill_v1(package: object, token_ids: object, *,
                                 scalar_step_budget: object | None = None) -> ReferencePrefillComputationV1:
    """Recompute the whole prefix through a nested-list, head-major oracle."""
    model, tokens, operation_count = _check_inputs(package, token_ids, scalar_step_budget)
    weights = {tensor.name: _tensor_values(tensor.data)
               for tensor in model.tensors if tensor.alias_of is None}
    length = len(tokens)
    token_table = _rows(weights["transformer.wte.weight"], 258, 8)
    position_table = _rows(weights["transformer.wpe.weight"], 8, 8)
    state = [[_sum32(token_table[token][coordinate], position_table[position][coordinate])
              for coordinate in range(8)] for position, token in enumerate(tokens)]
    frozen: list[ReferencePrefillCheckpointV1] = [_freeze("embeddings", (length, 8), state)]
    caches: list[ReferenceProviderStagingKVV1] = []
    for layer_number in range(2):
        base = f"transformer.h.{layer_number}"
        normalized_one = _normalize(state, weights[f"{base}.ln_1.weight"],
                                    weights[f"{base}.ln_1.bias"])
        frozen.append(_freeze(f"layer.{layer_number}.ln1", (length, 8), normalized_one))
        combined = _affine(normalized_one, weights[f"{base}.attn.c_attn.weight"],
                           weights[f"{base}.attn.c_attn.bias"], 24)
        queries = [[[combined[position][head * 4 + lane] for lane in range(4)]
                    for head in range(2)] for position in range(length)]
        keys = [[[combined[position][8 + head * 4 + lane] for lane in range(4)]
                 for head in range(2)] for position in range(length)]
        values = [[[combined[position][16 + head * 4 + lane] for lane in range(4)]
                   for head in range(2)] for position in range(length)]
        frozen.extend((_freeze(f"layer.{layer_number}.q", (length, 2, 4), queries),
                       _freeze(f"layer.{layer_number}.k", (length, 2, 4), keys),
                       _freeze(f"layer.{layer_number}.v", (length, 2, 4), values)))
        score_cube = [[[0.0 for _ in range(length)] for _ in range(length)] for _ in range(2)]
        probability_cube = [[[0.0 for _ in range(length)] for _ in range(length)] for _ in range(2)]
        for head in range(2):
            for query_position in range(length):
                for key_position in range(query_position + 1):
                    dot_product = _round32(0.0)
                    for coordinate in range(4):
                        dot_product = _sum32(dot_product, _product32(
                            queries[query_position][head][coordinate],
                            keys[key_position][head][coordinate]))
                    score_cube[head][query_position][key_position] = _product32(dot_product, _ORACLE_SCALE)
                row_maximum = max(score_cube[head][query_position][:query_position + 1])
                shifted_exponentials = []
                normalizer = _round32(0.0)
                for score in score_cube[head][query_position][:query_position + 1]:
                    exponential = _round32(math.exp(_sum32(score, _round32(-row_maximum))))
                    shifted_exponentials.append(exponential)
                    normalizer = _sum32(normalizer, exponential)
                normalizer_reciprocal = _round32(1.0 / normalizer)
                for key_position, exponential in enumerate(shifted_exponentials):
                    probability_cube[head][query_position][key_position] = _product32(
                        exponential, normalizer_reciprocal)
        frozen.extend((_freeze(f"layer.{layer_number}.scores", (2, length, length), score_cube),
                       _freeze(f"layer.{layer_number}.probabilities", (2, length, length), probability_cube)))
        attended = [[[0.0 for _ in range(4)] for _ in range(2)] for _ in range(length)]
        for position in range(length):
            for head in range(2):
                for coordinate in range(4):
                    weighted_sum = _round32(0.0)
                    for source_position in range(position + 1):
                        weighted_sum = _sum32(weighted_sum, _product32(
                            probability_cube[head][position][source_position],
                            values[source_position][head][coordinate]))
                    attended[position][head][coordinate] = weighted_sum
        frozen.append(_freeze(f"layer.{layer_number}.context", (length, 2, 4), attended))
        attended_rows = [[attended[position][head][coordinate]
                          for head in range(2) for coordinate in range(4)]
                         for position in range(length)]
        projected_attention = _affine(attended_rows, weights[f"{base}.attn.c_proj.weight"],
                                      weights[f"{base}.attn.c_proj.bias"], 8)
        after_attention = [[_sum32(state[row][column], projected_attention[row][column])
                            for column in range(8)] for row in range(length)]
        frozen.extend((_freeze(f"layer.{layer_number}.attn_out", (length, 8), projected_attention),
                       _freeze(f"layer.{layer_number}.residual_attn", (length, 8), after_attention)))
        normalized_two = _normalize(after_attention, weights[f"{base}.ln_2.weight"],
                                    weights[f"{base}.ln_2.bias"])
        frozen.append(_freeze(f"layer.{layer_number}.ln2", (length, 8), normalized_two))
        feed_forward = _affine(normalized_two, weights[f"{base}.mlp.c_fc.weight"],
                               weights[f"{base}.mlp.c_fc.bias"], 32)
        activated: list[list[float]] = []
        for row in feed_forward:
            activated_row = []
            for number in row:
                squared = _product32(number, number)
                cubed = _product32(squared, number)
                correction = _product32(_ORACLE_GELU_CUBIC, cubed)
                argument = _product32(_ORACLE_GELU_ROOT, _sum32(number, correction))
                gate = _sum32(_round32(1.0), _round32(math.tanh(argument)))
                activated_row.append(_product32(_product32(_round32(0.5), number), gate))
            activated.append(activated_row)
        projected_mlp = _affine(activated, weights[f"{base}.mlp.c_proj.weight"],
                                weights[f"{base}.mlp.c_proj.bias"], 8)
        after_mlp = [[_sum32(after_attention[row][column], projected_mlp[row][column])
                      for column in range(8)] for row in range(length)]
        frozen.extend((_freeze(f"layer.{layer_number}.mlp_pre", (length, 32), feed_forward),
                       _freeze(f"layer.{layer_number}.mlp_gelu", (length, 32), activated),
                       _freeze(f"layer.{layer_number}.mlp_out", (length, 8), projected_mlp),
                       _freeze(f"layer.{layer_number}.residual_mlp", (length, 8), after_mlp)))
        head_major_keys = [[[keys[position][head][coordinate] for coordinate in range(4)]
                            for position in range(length)] for head in range(2)]
        head_major_values = [[[values[position][head][coordinate] for coordinate in range(4)]
                              for position in range(length)] for head in range(2)]
        key_blob, value_blob = _serialize(head_major_keys), _serialize(head_major_values)
        caches.append(ReferenceProviderStagingKVV1(
            layer_number, (2, length, 4), key_blob, (2, length, 4), value_blob,
            hashlib.sha256(key_blob).hexdigest(), hashlib.sha256(value_blob).hexdigest(),
        ))
        state = after_mlp
    final_state = _normalize(state, weights["transformer.ln_f.weight"],
                             weights["transformer.ln_f.bias"])
    frozen.append(_freeze("final_norm", (length, 8), final_state))
    all_logits: list[list[float]] = []
    for vector in final_state:
        logit_row: list[float] = []
        for vocabulary_row in token_table:
            dot = _round32(0.0)
            for coordinate in range(8):
                dot = _sum32(dot, _product32(vector[coordinate], vocabulary_row[coordinate]))
            logit_row.append(dot)
        all_logits.append(logit_row)
    frozen.append(_freeze("full_logits", (length, 258), all_logits))
    frozen.append(_freeze("next_logits", (258,), all_logits[-1]))
    total = sum(checkpoint.byte_count for checkpoint in frozen)
    expected = (length * 8 + 2 * (144 * length + 4 * length * length)
                + length * 8 + length * 258 + 258) * 4
    if total != expected:
        _reject("MR009", "oracle byte accounting mismatch")
    return ReferencePrefillComputationV1(
        model.package_sha256, model.profile_config_sha256, tokens, operation_count,
        total, tuple(frozen), tuple(caches), frozen[-1].data,
    )


__all__ = (
    "ReferencePrefillCheckpointV1", "ReferencePrefillComputationV1",
    "ReferencePrefillDiagnosticV1", "ReferencePrefillErrorV1",
    "ReferenceProviderStagingKVV1", "compute_reference_prefill_v1",
)
