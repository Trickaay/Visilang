"""Pure stdlib ModelRuntime-v1 Slice 5 causal prefill candidate."""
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

_F32 = struct.Struct("<f")
_LN_EPSILON = _F32.unpack(_F32.pack(1.0e-5))[0]
_ATTN_SCALE = _F32.unpack(_F32.pack(1.0 / math.sqrt(4.0)))[0]
_GELU_C = _F32.unpack(_F32.pack(math.sqrt(2.0 / math.pi)))[0]
_GELU_K = _F32.unpack(_F32.pack(0.044715))[0]
_ATOL = 1.0e-5
_RTOL = 1.0e-4


@dataclass(frozen=True, slots=True)
class PrefillDiagnosticV1:
    code: str
    message: str


class PrefillErrorV1(ValueError):
    __slots__ = ("diagnostics", "computation")

    def __init__(self, code: str, message: str):
        self.diagnostics = (PrefillDiagnosticV1(code, message),)
        self.computation = None
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True, slots=True)
class PrefillCheckpointV1:
    name: str
    shape: tuple[int, ...]
    data: bytes
    byte_count: int
    sha256: str
    finite: bool


@dataclass(frozen=True, slots=True)
class ProviderStagingKVV1:
    layer_index: int
    key_shape: tuple[int, int, int]
    key_rows: bytes
    value_shape: tuple[int, int, int]
    value_rows: bytes
    key_sha256: str
    value_sha256: str


@dataclass(frozen=True, slots=True)
class PrefillComputationV1:
    package_sha256: str
    profile_config_sha256: str
    token_ids: tuple[int, ...]
    scalar_steps: int
    total_checkpoint_bytes: int
    checkpoints: tuple[PrefillCheckpointV1, ...]
    provider_kv: tuple[ProviderStagingKVV1, ...]
    next_logits: bytes


@dataclass(frozen=True, slots=True)
class PrefillCheckpointComparisonV1:
    name: str
    shape: tuple[int, ...]
    byte_count: int
    candidate_sha256: str
    reference_sha256: str
    max_abs_error: float
    max_relative_error: float
    first_failure_index: int | None
    passed: bool


@dataclass(frozen=True, slots=True)
class PrefillParityEvidenceV1:
    package_sha256: str
    token_ids: tuple[int, ...]
    absolute_tolerance: float
    relative_tolerance: float
    comparisons: tuple[PrefillCheckpointComparisonV1, ...]
    compared_scalars: int
    passed: bool


def _fail(code: str, message: str) -> None:
    raise PrefillErrorV1(code, message)


def _f(value: float) -> float:
    try:
        narrowed = _F32.unpack(_F32.pack(value))[0]
    except (OverflowError, struct.error):
        _fail("MR009", "F32 operation overflowed")
    if not math.isfinite(narrowed):
        _fail("MR009", "nonfinite numerical result")
    return narrowed


def _add(left: float, right: float) -> float:
    return _f(left + right)


def _mul(left: float, right: float) -> float:
    return _f(left * right)


def _unpack(data: bytes) -> list[float]:
    values = [item[0] for item in struct.iter_unpack("<f", data)]
    if any(not math.isfinite(value) for value in values):
        _fail("MR006", "validated weight record contains nonfinite values")
    return values


def _pack(values: list[float]) -> bytes:
    output = bytearray(len(values) * 4)
    for index, value in enumerate(values):
        if not math.isfinite(value):
            _fail("MR009", "checkpoint contains nonfinite value")
        _F32.pack_into(output, index * 4, value)
    return bytes(output)


def _checkpoint(name: str, shape: tuple[int, ...], values: list[float]) -> PrefillCheckpointV1:
    count = 1
    for extent in shape:
        count *= extent
    if count != len(values):
        _fail("MR009", f"checkpoint {name} shape/count mismatch")
    data = _pack(values)
    return PrefillCheckpointV1(name, shape, data, len(data), hashlib.sha256(data).hexdigest(), True)


def _linear(rows: list[float], sequence: int, width_in: int, width_out: int,
            weight: list[float], bias: list[float]) -> list[float]:
    output = [0.0] * (sequence * width_out)
    for row in range(sequence):
        for column in range(width_out):
            total = bias[column]
            for inner in range(width_in):
                total = _add(total, _mul(rows[row * width_in + inner],
                                         weight[inner * width_out + column]))
            output[row * width_out + column] = total
    return output


def _layer_norm(rows: list[float], sequence: int, weight: list[float],
                bias: list[float]) -> list[float]:
    output = [0.0] * (sequence * 8)
    reciprocal_width = _f(1.0 / 8.0)
    for row in range(sequence):
        total = _f(0.0)
        for feature in range(8):
            total = _add(total, rows[row * 8 + feature])
        mean = _mul(total, reciprocal_width)
        variance_sum = _f(0.0)
        differences = [0.0] * 8
        for feature in range(8):
            difference = _add(rows[row * 8 + feature], _f(-mean))
            differences[feature] = difference
            variance_sum = _add(variance_sum, _mul(difference, difference))
        variance = _mul(variance_sum, reciprocal_width)
        inverse = _f(1.0 / math.sqrt(_add(variance, _LN_EPSILON)))
        for feature in range(8):
            normalized = _mul(differences[feature], inverse)
            output[row * 8 + feature] = _add(_mul(normalized, weight[feature]), bias[feature])
    return output


def _required_steps(sequence: int) -> int:
    # Frozen preflight accounting unit: scalar F32 arithmetic/transcendental evaluations.
    per_layer = sequence * (1600 + 16 * sequence)
    return 100 + sequence * 2072 + 2 * per_layer


def _expected_checkpoint_bytes(sequence: int) -> int:
    elements = sequence * 8
    elements += 2 * (144 * sequence + 4 * sequence * sequence)
    elements += sequence * 8 + sequence * 258 + 258
    return elements * 4


def _validated_inputs(package: object, token_ids: object,
                      scalar_step_budget: object | None) -> tuple[ValidatedModelPackageV1, tuple[int, ...], int]:
    if type(token_ids) is not tuple or not 1 <= len(token_ids) <= 8:
        _fail("MR006", "token_ids must be an exact nonempty tuple of length 1..8")
    if any(type(token) is not int or not 0 <= token <= 257 for token in token_ids):
        _fail("MR006", "token IDs must be exact integers in 0..257; bool is rejected")
    if type(package) is not ValidatedModelPackageV1:
        _fail("MR006", "exact ValidatedModelPackageV1 required")
    registry = build_model_registry_v1()
    trust = build_tiny_model_package_trust_v1(registry)
    try:
        reconstructed = parse_model_package_v1(package.package_bytes, trust, registry)
    except Exception:
        _fail("MR006", "package failed exact reconstruction")
    if reconstructed != package:
        _fail("MR006", "validated package/config/hash/tensor record is stale or forged")
    expected_names = (
        "transformer.wte.weight", "transformer.wpe.weight", "transformer.ln_f.weight",
        "transformer.ln_f.bias",
    ) + tuple(name for layer in (0, 1) for name in (
        f"transformer.h.{layer}.ln_1.weight", f"transformer.h.{layer}.ln_1.bias",
        f"transformer.h.{layer}.attn.c_attn.weight", f"transformer.h.{layer}.attn.c_attn.bias",
        f"transformer.h.{layer}.attn.c_proj.weight", f"transformer.h.{layer}.attn.c_proj.bias",
        f"transformer.h.{layer}.ln_2.weight", f"transformer.h.{layer}.ln_2.bias",
        f"transformer.h.{layer}.mlp.c_fc.weight", f"transformer.h.{layer}.mlp.c_fc.bias",
        f"transformer.h.{layer}.mlp.c_proj.weight", f"transformer.h.{layer}.mlp.c_proj.bias",
    )) + ("lm_head.weight",)
    if tuple(tensor.name for tensor in package.tensors) != expected_names:
        _fail("MR006", "tensor layer/order closure mismatch")
    for tensor in package.tensors:
        if tensor.name.endswith("c_attn.weight") and (tensor.orientation != "IN_OUT" or tensor.qkv_order != "Q_K_V"):
            _fail("MR006", "fused QKV orientation/order mismatch")
        if ".c_" in tensor.name and tensor.name.endswith("weight") and tensor.orientation != "IN_OUT":
            _fail("MR006", "Conv1D orientation mismatch")
    alias, embedding = package.tensors[-1], package.tensors[0]
    if (alias.alias_of != embedding.name or alias.sha256 != embedding.sha256
            or alias.shape != embedding.shape or alias.data != b"" or alias.length != 0):
        _fail("MR006", "tied embedding alias was mutated")
    required = _required_steps(len(token_ids))
    maximum = registry.entries[0].config.max_scalar_reference_steps
    budget = maximum if scalar_step_budget is None else scalar_step_budget
    if type(budget) is not int or budget < 0 or budget > maximum or required > budget:
        _fail("MR007", "prefill scalar-step budget rejected before execution")
    if _expected_checkpoint_bytes(len(token_ids)) > maximum:
        _fail("MR007", "prefill byte accounting exceeds frozen bound")
    return reconstructed, token_ids, required


def compute_prefill_v1(package: object, token_ids: object, *,
                       scalar_step_budget: object | None = None) -> PrefillComputationV1:
    """Compute full batch-one two-layer prefill without publishing mutable state."""
    package, tokens, required = _validated_inputs(package, token_ids, scalar_step_budget)
    tensors = {tensor.name: _unpack(tensor.data) for tensor in package.tensors if tensor.alias_of is None}
    sequence = len(tokens)
    wte = tensors["transformer.wte.weight"]
    wpe = tensors["transformer.wpe.weight"]
    hidden = [0.0] * (sequence * 8)
    for position, token in enumerate(tokens):
        for feature in range(8):
            hidden[position * 8 + feature] = _add(wte[token * 8 + feature],
                                                  wpe[position * 8 + feature])
    checkpoints: list[PrefillCheckpointV1] = [_checkpoint("embeddings", (sequence, 8), hidden)]
    staging: list[ProviderStagingKVV1] = []
    for layer in (0, 1):
        prefix = f"transformer.h.{layer}"
        ln1 = _layer_norm(hidden, sequence, tensors[f"{prefix}.ln_1.weight"],
                          tensors[f"{prefix}.ln_1.bias"])
        checkpoints.append(_checkpoint(f"layer.{layer}.ln1", (sequence, 8), ln1))
        fused = _linear(ln1, sequence, 8, 24, tensors[f"{prefix}.attn.c_attn.weight"],
                        tensors[f"{prefix}.attn.c_attn.bias"])
        q = [0.0] * (sequence * 8); k = [0.0] * (sequence * 8); v = [0.0] * (sequence * 8)
        for position in range(sequence):
            for head in range(2):
                for lane in range(4):
                    target = (position * 2 + head) * 4 + lane
                    q[target] = fused[position * 24 + head * 4 + lane]
                    k[target] = fused[position * 24 + 8 + head * 4 + lane]
                    v[target] = fused[position * 24 + 16 + head * 4 + lane]
        checkpoints.extend((_checkpoint(f"layer.{layer}.q", (sequence, 2, 4), q),
                            _checkpoint(f"layer.{layer}.k", (sequence, 2, 4), k),
                            _checkpoint(f"layer.{layer}.v", (sequence, 2, 4), v)))
        scores = [0.0] * (2 * sequence * sequence)
        probabilities = [0.0] * (2 * sequence * sequence)
        for head in range(2):
            for query in range(sequence):
                row = (head * sequence + query) * sequence
                maximum = None
                for key_position in range(query + 1):
                    dot = _f(0.0)
                    for lane in range(4):
                        qi = (query * 2 + head) * 4 + lane
                        ki = (key_position * 2 + head) * 4 + lane
                        dot = _add(dot, _mul(q[qi], k[ki]))
                    score = _mul(dot, _ATTN_SCALE)
                    scores[row + key_position] = score
                    maximum = score if maximum is None or score > maximum else maximum
                assert maximum is not None
                denominator = _f(0.0)
                exponentials = [0.0] * (query + 1)
                for key_position in range(query + 1):
                    value = _f(math.exp(_add(scores[row + key_position], _f(-maximum))))
                    exponentials[key_position] = value
                    denominator = _add(denominator, value)
                inverse = _f(1.0 / denominator)
                for key_position in range(query + 1):
                    probabilities[row + key_position] = _mul(exponentials[key_position], inverse)
                # Future entries remain exact +0.0 and never enter exp or denominator.
        checkpoints.extend((_checkpoint(f"layer.{layer}.scores", (2, sequence, sequence), scores),
                            _checkpoint(f"layer.{layer}.probabilities", (2, sequence, sequence), probabilities)))
        context = [0.0] * (sequence * 8)
        for position in range(sequence):
            for head in range(2):
                for lane in range(4):
                    total = _f(0.0)
                    for key_position in range(position + 1):
                        probability = probabilities[(head * sequence + position) * sequence + key_position]
                        value = v[(key_position * 2 + head) * 4 + lane]
                        total = _add(total, _mul(probability, value))
                    context[(position * 2 + head) * 4 + lane] = total
        checkpoints.append(_checkpoint(f"layer.{layer}.context", (sequence, 2, 4), context))
        attn_out = _linear(context, sequence, 8, 8, tensors[f"{prefix}.attn.c_proj.weight"],
                           tensors[f"{prefix}.attn.c_proj.bias"])
        residual_attn = [_add(hidden[index], attn_out[index]) for index in range(sequence * 8)]
        checkpoints.extend((_checkpoint(f"layer.{layer}.attn_out", (sequence, 8), attn_out),
                            _checkpoint(f"layer.{layer}.residual_attn", (sequence, 8), residual_attn)))
        ln2 = _layer_norm(residual_attn, sequence, tensors[f"{prefix}.ln_2.weight"],
                          tensors[f"{prefix}.ln_2.bias"])
        checkpoints.append(_checkpoint(f"layer.{layer}.ln2", (sequence, 8), ln2))
        mlp_pre = _linear(ln2, sequence, 8, 32, tensors[f"{prefix}.mlp.c_fc.weight"],
                          tensors[f"{prefix}.mlp.c_fc.bias"])
        mlp_gelu: list[float] = []
        for value in mlp_pre:
            square = _mul(value, value)
            cube = _mul(square, value)
            inner = _add(value, _mul(_GELU_K, cube))
            tanh_value = _f(math.tanh(_mul(_GELU_C, inner)))
            mlp_gelu.append(_mul(_mul(_f(0.5), value), _add(_f(1.0), tanh_value)))
        mlp_out = _linear(mlp_gelu, sequence, 32, 8, tensors[f"{prefix}.mlp.c_proj.weight"],
                          tensors[f"{prefix}.mlp.c_proj.bias"])
        residual_mlp = [_add(residual_attn[index], mlp_out[index]) for index in range(sequence * 8)]
        checkpoints.extend((_checkpoint(f"layer.{layer}.mlp_pre", (sequence, 32), mlp_pre),
                            _checkpoint(f"layer.{layer}.mlp_gelu", (sequence, 32), mlp_gelu),
                            _checkpoint(f"layer.{layer}.mlp_out", (sequence, 8), mlp_out),
                            _checkpoint(f"layer.{layer}.residual_mlp", (sequence, 8), residual_mlp)))
        key_rows = [k[(position * 2 + head) * 4 + lane]
                    for head in range(2) for position in range(sequence) for lane in range(4)]
        value_rows = [v[(position * 2 + head) * 4 + lane]
                      for head in range(2) for position in range(sequence) for lane in range(4)]
        key_bytes, value_bytes = _pack(key_rows), _pack(value_rows)
        staging.append(ProviderStagingKVV1(layer, (2, sequence, 4), key_bytes,
                                            (2, sequence, 4), value_bytes,
                                            hashlib.sha256(key_bytes).hexdigest(),
                                            hashlib.sha256(value_bytes).hexdigest()))
        hidden = residual_mlp
    final_norm = _layer_norm(hidden, sequence, tensors["transformer.ln_f.weight"],
                             tensors["transformer.ln_f.bias"])
    checkpoints.append(_checkpoint("final_norm", (sequence, 8), final_norm))
    logits = [0.0] * (sequence * 258)
    for position in range(sequence):
        for token in range(258):
            total = _f(0.0)
            for feature in range(8):
                total = _add(total, _mul(final_norm[position * 8 + feature],
                                         wte[token * 8 + feature]))
            logits[position * 258 + token] = total
    checkpoints.append(_checkpoint("full_logits", (sequence, 258), logits))
    next_values = logits[(sequence - 1) * 258:sequence * 258]
    checkpoints.append(_checkpoint("next_logits", (258,), next_values))
    total_bytes = sum(item.byte_count for item in checkpoints)
    if total_bytes != _expected_checkpoint_bytes(sequence):
        _fail("MR009", "checkpoint byte preflight disagreed with result")
    return PrefillComputationV1(package.package_sha256, package.profile_config_sha256,
                                tokens, required, total_bytes, tuple(checkpoints),
                                tuple(staging), checkpoints[-1].data)


def _validate_computation(value: object, package: ValidatedModelPackageV1,
                          tokens: tuple[int, ...], computation_type: type,
                          checkpoint_type: type, staging_type: type) -> object:
    if type(value) is not computation_type:
        _fail("MR011", "provider/reference returned nonexact computation")
    if (value.package_sha256 != package.package_sha256 or value.profile_config_sha256 != package.profile_config_sha256
            or value.token_ids != tokens or type(value.checkpoints) is not tuple
            or type(value.provider_kv) is not tuple or value.next_logits != value.checkpoints[-1].data
            or value.total_checkpoint_bytes != sum(item.byte_count for item in value.checkpoints)):
        _fail("MR011", "provider/reference computation bindings are inconsistent")
    for item in value.checkpoints:
        if (type(item) is not checkpoint_type or type(item.data) is not bytes
                or item.byte_count != len(item.data) or item.sha256 != hashlib.sha256(item.data).hexdigest()
                or not item.finite or any(not math.isfinite(number) for number in _unpack(item.data))):
            _fail("MR011", "provider/reference checkpoint metadata is forged")
    sequence = len(tokens)
    if len(value.provider_kv) != 2:
        _fail("MR011", "provider/reference staging layer closure differs")
    checkpoints_by_name = {item.name: item for item in value.checkpoints}
    for layer, staged in enumerate(value.provider_kv):
        expected_shape = (2, sequence, 4)
        if (type(staged) is not staging_type or staged.layer_index != layer
                or staged.key_shape != expected_shape or staged.value_shape != expected_shape
                or type(staged.key_rows) is not bytes or type(staged.value_rows) is not bytes
                or len(staged.key_rows) != 2 * sequence * 4 * 4
                or len(staged.value_rows) != 2 * sequence * 4 * 4
                or staged.key_sha256 != hashlib.sha256(staged.key_rows).hexdigest()
                or staged.value_sha256 != hashlib.sha256(staged.value_rows).hexdigest()):
            _fail("MR011", "provider/reference staging metadata is forged")
        for kind, blob in (("k", staged.key_rows), ("v", staged.value_rows)):
            checkpoint = checkpoints_by_name.get(f"layer.{layer}.{kind}")
            if checkpoint is None:
                _fail("MR011", "provider/reference staging lacks named source checkpoint")
            position_major = _unpack(checkpoint.data)
            expected = [position_major[(position * 2 + head) * 4 + lane]
                        for head in range(2) for position in range(sequence) for lane in range(4)]
            if blob != _pack(expected):
                _fail("MR011", "provider/reference staging rows differ from named K/V checkpoint")
    return value


def build_prefill_parity_evidence_v1(package: object, token_ids: object, *,
                                     scalar_step_budget: object | None = None,
                                     candidate: object | None = None,
                                     reference: object | None = None) -> PrefillParityEvidenceV1:
    validated, tokens, _ = _validated_inputs(package, token_ids, scalar_step_budget)
    actual = compute_prefill_v1(validated, tokens, scalar_step_budget=scalar_step_budget) if candidate is None else candidate
    actual_type = PrefillComputationV1
    actual_checkpoint_type = PrefillCheckpointV1
    if reference is None:
        from .model_runtime_reference_v1 import (
            ReferencePrefillCheckpointV1, ReferencePrefillComputationV1,
            ReferenceProviderStagingKVV1, compute_reference_prefill_v1,
        )
        oracle = compute_reference_prefill_v1(validated, tokens, scalar_step_budget=scalar_step_budget)
    else:
        from .model_runtime_reference_v1 import (
            ReferencePrefillCheckpointV1, ReferencePrefillComputationV1,
            ReferenceProviderStagingKVV1,
        )
        oracle = reference
    actual = _validate_computation(actual, validated, tokens, actual_type,
                                   actual_checkpoint_type, ProviderStagingKVV1)
    oracle = _validate_computation(oracle, validated, tokens,
                                   ReferencePrefillComputationV1, ReferencePrefillCheckpointV1,
                                   ReferenceProviderStagingKVV1)
    if len(actual.checkpoints) != len(oracle.checkpoints):
        _fail("MR011", "provider/reference checkpoint closure differs")
    comparisons: list[PrefillCheckpointComparisonV1] = []
    compared = 0
    for left, right in zip(actual.checkpoints, oracle.checkpoints):
        if left.name != right.name or left.shape != right.shape or left.byte_count != right.byte_count:
            _fail("MR011", "provider/reference named checkpoint shape differs")
        left_values, right_values = _unpack(left.data), _unpack(right.data)
        first = None; maximum_abs = 0.0; maximum_relative = 0.0
        for index, (candidate_value, reference_value) in enumerate(zip(left_values, right_values)):
            difference = abs(candidate_value - reference_value)
            relative = difference / max(abs(reference_value), 1.1754943508222875e-38)
            maximum_abs = max(maximum_abs, difference)
            maximum_relative = max(maximum_relative, relative)
            if first is None and difference > _ATOL + _RTOL * abs(reference_value):
                first = index
        comparisons.append(PrefillCheckpointComparisonV1(
            left.name, left.shape, left.byte_count, left.sha256, right.sha256,
            maximum_abs, maximum_relative, first, first is None,
        ))
        compared += len(left_values)
    evidence = PrefillParityEvidenceV1(validated.package_sha256, tokens, _ATOL, _RTOL,
                                       tuple(comparisons), compared,
                                       all(item.passed for item in comparisons))
    if not evidence.passed:
        failed = next(item for item in evidence.comparisons if not item.passed)
        _fail("MR011", f"provider/reference mismatch at {failed.name}[{failed.first_failure_index}]")
    return evidence


__all__ = (
    "PrefillCheckpointComparisonV1", "PrefillCheckpointV1", "PrefillComputationV1",
    "PrefillDiagnosticV1", "PrefillErrorV1", "PrefillParityEvidenceV1",
    "ProviderStagingKVV1", "build_prefill_parity_evidence_v1", "compute_prefill_v1",
)
