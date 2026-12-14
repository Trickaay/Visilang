from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import math
from pathlib import Path
import struct

import pytest

from relativity_kernel_dsl.model_runtime_package_v1 import (
    build_tiny_model_package_trust_v1,
    generate_tiny_model_package_v1,
    parse_model_package_v1,
)
from relativity_kernel_dsl.model_runtime_prefill_v1 import (
    PrefillComputationV1,
    PrefillErrorV1,
    PrefillParityEvidenceV1,
    build_prefill_parity_evidence_v1,
    compute_prefill_v1,
)
from relativity_kernel_dsl.model_runtime_reference_v1 import compute_reference_prefill_v1
from relativity_kernel_dsl.model_runtime_registry_v1 import build_model_registry_v1


def fixture():
    registry = build_model_registry_v1()
    trust = build_tiny_model_package_trust_v1(registry)
    package = parse_model_package_v1(generate_tiny_model_package_v1(registry), trust, registry)
    return package


def code(call) -> str:
    with pytest.raises(PrefillErrorV1) as caught:
        call()
    assert caught.value.computation is None and caught.value.diagnostics
    return caught.value.diagnostics[0].code


def floats(data: bytes) -> tuple[float, ...]:
    return tuple(value for (value,) in struct.iter_unpack("<f", data))


EXPECTED_LAYER_NAMES = (
    "ln1", "q", "k", "v", "scores", "probabilities", "context", "attn_out",
    "residual_attn", "ln2", "mlp_pre", "mlp_gelu", "mlp_out", "residual_mlp",
)


@pytest.mark.parametrize("tokens", ((256,), (0, 257), (256, 17, 3, 255, 1, 0, 257),
                                    (256, 65, 0, 200, 7, 9, 10, 257)))
def test_slice5_candidate_and_independent_reference_have_full_named_parity(tokens):
    package = fixture()
    candidate = compute_prefill_v1(package, tokens)
    reference = compute_reference_prefill_v1(package, tokens)
    evidence = build_prefill_parity_evidence_v1(package, tokens)
    assert type(candidate) is PrefillComputationV1
    assert type(evidence) is PrefillParityEvidenceV1 and evidence.passed
    expected = ("embeddings",) + tuple(
        f"layer.{layer}.{name}" for layer in (0, 1) for name in EXPECTED_LAYER_NAMES
    ) + ("final_norm", "full_logits", "next_logits")
    assert tuple(item.name for item in candidate.checkpoints) == expected
    assert tuple(item.name for item in reference.checkpoints) == expected
    assert tuple(item.name for item in evidence.comparisons) == expected
    assert all(item.passed and item.first_failure_index is None for item in evidence.comparisons)
    assert candidate.next_logits == reference.next_logits
    assert len(candidate.next_logits) == 258 * 4
    assert floats(candidate.next_logits) == floats(candidate.checkpoints[-1].data)


def test_slice5_checkpoint_shapes_bytes_hashes_finiteness_and_provider_staging():
    tokens = (256, 2, 9, 257, 1, 255, 7, 0)
    result = compute_prefill_v1(fixture(), tokens)
    shapes = {item.name: item.shape for item in result.checkpoints}
    assert shapes["embeddings"] == (8, 8)
    for layer in (0, 1):
        prefix = f"layer.{layer}."
        for name in ("ln1", "attn_out", "residual_attn", "ln2", "mlp_out", "residual_mlp"):
            assert shapes[prefix + name] == (8, 8)
        for name in ("q", "k", "v", "context"):
            assert shapes[prefix + name] == (8, 2, 4)
        for name in ("scores", "probabilities"):
            assert shapes[prefix + name] == (2, 8, 8)
        for name in ("mlp_pre", "mlp_gelu"):
            assert shapes[prefix + name] == (8, 32)
    assert shapes["final_norm"] == (8, 8)
    assert shapes["full_logits"] == (8, 258)
    assert shapes["next_logits"] == (258,)
    assert result.total_checkpoint_bytes == sum(item.byte_count for item in result.checkpoints)
    for item in result.checkpoints:
        assert type(item.data) is bytes
        assert item.byte_count == len(item.data) == math.prod(item.shape) * 4
        assert item.sha256 == hashlib.sha256(item.data).hexdigest()
        assert item.finite and all(math.isfinite(x) for x in floats(item.data))
    assert len(result.provider_kv) == 2
    for layer, staged in enumerate(result.provider_kv):
        assert staged.layer_index == layer
        assert staged.key_shape == staged.value_shape == (2, 8, 4)
        assert len(staged.key_rows) == len(staged.value_rows) == 2 * 8 * 4 * 4
        assert all(math.isfinite(x) for x in floats(staged.key_rows + staged.value_rows))


def test_slice5_causal_future_mutation_preserves_every_prefix_row_logit_and_kv_position():
    package = fixture()
    prefix = (256, 19, 2)
    left = compute_prefill_v1(package, prefix + (7, 8, 257, 1))
    right = compute_prefill_v1(package, prefix + (201, 4, 0, 255))
    assert left.token_ids[:3] == right.token_ids[:3] == prefix
    for a, b in zip(left.checkpoints, right.checkpoints):
        assert a.name == b.name and a.shape[0] == b.shape[0]
        if a.name == "next_logits":
            continue
        row_width = math.prod(a.shape[1:]) * 4 if len(a.shape) > 1 else 4
        if a.name.endswith(("scores", "probabilities")):
            # [H,S,S]: compare each prefix query's causal prefix columns only.
            av = floats(a.data); bv = floats(b.data); s = a.shape[1]
            for head in range(2):
                for query in range(3):
                    start = (head * s + query) * s
                    assert av[start:start + query + 1] == bv[start:start + query + 1]
        else:
            assert a.data[:3 * row_width] == b.data[:3 * row_width]
    for a, b in zip(left.provider_kv, right.provider_kv):
        avk, bvk = floats(a.key_rows), floats(b.key_rows)
        avv, bvv = floats(a.value_rows), floats(b.value_rows)
        for head in range(2):
            start = head * 7 * 4
            assert avk[start:start + 3 * 4] == bvk[start:start + 3 * 4]
            assert avv[start:start + 3 * 4] == bvv[start:start + 3 * 4]


@pytest.mark.parametrize("bad", ((), tuple(range(9)), (-1,), (258,), (True,), [1], "x", None))
def test_slice5_token_contract_fails_closed_without_partial_result(bad):
    assert code(lambda: compute_prefill_v1(fixture(), bad)) == "MR006"


def test_slice5_stale_forged_package_alias_and_budget_fail_before_computation():
    package = fixture()
    assert code(lambda: compute_prefill_v1(replace(package, package_sha256="0" * 64), (1,))) == "MR006"
    tensors = list(package.tensors)
    tensors[-1] = replace(tensors[-1], alias_of=None, data=package.tensors[0].data,
                          offset=0, length=len(package.tensors[0].data))
    assert code(lambda: compute_prefill_v1(replace(package, tensors=tuple(tensors)), (1,))) == "MR006"
    assert code(lambda: compute_prefill_v1(package, (1,), scalar_step_budget=1)) == "MR007"
    assert code(lambda: compute_prefill_v1(package, (1,), scalar_step_budget=True)) == "MR007"


def test_slice5_evidence_detects_candidate_or_reference_poison_independently():
    package = fixture(); tokens = (256, 8, 1, 257)
    good_candidate = compute_prefill_v1(package, tokens)
    good_reference = compute_reference_prefill_v1(package, tokens)
    first = good_candidate.checkpoints[3]
    changed = bytearray(first.data)
    struct.pack_into("<f", changed, 0, floats(first.data)[0] + 1.0)
    poisoned_checkpoint = replace(first, data=bytes(changed), sha256=hashlib.sha256(changed).hexdigest())
    poisoned_candidate = replace(good_candidate, checkpoints=(good_candidate.checkpoints[:3] +
                                                               (poisoned_checkpoint,) +
                                                               good_candidate.checkpoints[4:]))
    assert code(lambda: build_prefill_parity_evidence_v1(
        package, tokens, candidate=poisoned_candidate, reference=good_reference
    )) == "MR011"
    poisoned_reference = replace(good_reference, next_logits=b"\0" * len(good_reference.next_logits))
    assert code(lambda: build_prefill_parity_evidence_v1(
        package, tokens, candidate=good_candidate, reference=poisoned_reference
    )) == "MR011"


def test_slice5_evidence_rejects_provider_staging_kv_poison_independently():
    package = fixture(); tokens = (256, 4, 257)
    candidate = compute_prefill_v1(package, tokens)
    reference = compute_reference_prefill_v1(package, tokens)
    staged = candidate.provider_kv[0]
    changed = bytearray(staged.key_rows)
    struct.pack_into("<f", changed, 0, floats(staged.key_rows)[0] + 1.0)
    poisoned = replace(staged, key_rows=bytes(changed),
                       key_sha256=hashlib.sha256(changed).hexdigest())
    candidate = replace(candidate, provider_kv=(poisoned,) + candidate.provider_kv[1:])
    assert code(lambda: build_prefill_parity_evidence_v1(
        package, tokens, candidate=candidate, reference=reference
    )) == "MR011"


def test_slice5_outputs_evidence_and_inputs_are_deeply_immutable_and_side_effect_free():
    package = fixture(); before = package; tokens = (256, 0, 257)
    candidate = compute_prefill_v1(package, tokens)
    evidence = build_prefill_parity_evidence_v1(package, tokens)
    assert package == before and candidate.token_ids == tokens
    for record in (type(candidate), type(candidate.checkpoints[0]), type(candidate.provider_kv[0]),
                   type(evidence), type(evidence.comparisons[0])):
        assert record.__dataclass_params__.frozen and "__dict__" not in record.__slots__
    with pytest.raises(FrozenInstanceError):
        candidate.scalar_steps = 0
    assert not hasattr(candidate, "session") and not hasattr(candidate, "provider_token")


def test_slice5_sources_are_stdlib_private_and_candidate_reference_share_no_helpers():
    root = Path(__file__).resolve().parents[1]
    candidate = (root / "src/relativity_kernel_dsl/model_runtime_prefill_v1.py").read_text("utf-8")
    reference = (root / "src/relativity_kernel_dsl/model_runtime_reference_v1.py").read_text("utf-8")
    for source in (candidate, reference):
        lowered = source.lower()
        for forbidden in ("numpy", "torch", "transformers", "mlx", "tensor_ir", "session", "provider_runtime"):
            assert forbidden not in lowered
    assert "model_runtime_prefill_v1" not in reference
    assert "from .model_runtime_prefill_v1" not in reference
    package_root = (root / "src/relativity_kernel_dsl/__init__.py").read_text("utf-8")
    assert "model_runtime_prefill_v1" not in package_root
    assert "model_runtime_reference_v1" not in package_root
