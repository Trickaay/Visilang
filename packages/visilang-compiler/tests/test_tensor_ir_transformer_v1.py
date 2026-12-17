"""TensorIR-v1 Slice 9 exact tiny pre-norm transformer fixture."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import ast
import hashlib
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from relativity_kernel_dsl.tensor_ir_v1 import (
    LayerNormAttributesV1, MatmulAttributesV1, TensorOpcodeV1,
)
from relativity_kernel_dsl.tensor_transformer_v1 import (
    TRANSFORMER_CHECKPOINT_IDS_V1, TransformerEvidenceV1,
    build_transformer_evidence_v1, build_transformer_fixture_v1,
    dump_transformer_evidence_v1, validate_transformer_evidence_v1,
)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def decode(data):
    return tuple(x[0] for x in struct.iter_unpack("<f", data))


def mm(a, ashape, b, bshape, transpose_rhs=False):
    batch, m, k = ashape
    n = bshape[-2] if transpose_rhs else bshape[-1]
    out = []
    for z in range(batch):
        for i in range(m):
            for j in range(n):
                total = f32(0.0)
                for h in range(k):
                    bv = b[z * bshape[-2] * bshape[-1] + (j * bshape[-1] + h if transpose_rhs else h * bshape[-1] + j)]
                    total = f32(total + f32(a[z * m * k + i * k + h] * bv))
                out.append(total)
    return tuple(out)


def layernorm(x, gamma, beta):
    out = []
    epsilon = struct.unpack("<f", bytes.fromhex("acc52737"))[0]
    for row in range(2):
        items = x[row * 4:(row + 1) * 4]
        total = f32(0.0)
        for item in items:
            total = f32(total + item)
        mean = f32(total / f32(4.0))
        delta = tuple(f32(item - mean) for item in items)
        squares = tuple(f32(item * item) for item in delta)
        total = f32(0.0)
        for item in squares:
            total = f32(total + item)
        variance = f32(total / f32(4.0))
        root = f32(math.sqrt(f32(variance + epsilon)))
        for i, item in enumerate(delta):
            normalized = f32(item / root)
            scaled = f32(normalized * gamma[i])
            out.append(f32(scaled + beta[i]))
    return tuple(out)


def scalar_reference():
    arr = lambda n, scale, offset: tuple(f32((((i + offset) % 11) - 5) * f32(scale)) for i in range(n))
    x = tuple(f32(v) for v in (0.2, -0.1, 0.4, 0.7, -0.3, 0.8, 0.1, -0.5))
    g1 = tuple(f32(v) for v in (1, .9, 1.1, .8)); b1 = tuple(f32(v) for v in (0, .01, -.02, .03))
    g2 = tuple(f32(v) for v in (.95, 1.05, .85, 1.15)); b2 = tuple(f32(v) for v in (.02, -.01, 0, .01))
    wq, wk, wv, wo = (arr(16, *r) for r in ((.03, 0), (.025, 2), (.02, 4), (.035, 1)))
    w1, w2 = arr(32, .02, 3), arr(32, .018, 5)
    n1 = layernorm(x, g1, b1)
    q, k, v = mm(n1, (1, 2, 4), wq, (1, 4, 4)), mm(n1, (1, 2, 4), wk, (1, 4, 4)), mm(n1, (1, 2, 4), wv, (1, 4, 4))
    raw = mm(q, (1, 2, 4), k, (1, 2, 4), True)
    scores = tuple(f32(item * f32(.5)) for item in raw)
    p = []
    for row in range(2):
        items = scores[row * 2:(row + 1) * 2]; best = items[0]
        for item in items[1:]:
            if item > best: best = item
        ex = tuple(f32(math.exp(f32(item - best))) for item in items)
        total = f32(0.0)
        for item in ex: total = f32(total + item)
        p.extend(f32(item / total) for item in ex)
    p = tuple(p)
    attn = mm(p, (1, 2, 2), v, (1, 2, 4))
    attn_out = mm(attn, (1, 2, 4), wo, (1, 4, 4))
    r1 = tuple(f32(a + b) for a, b in zip(x, attn_out))
    n2 = layernorm(r1, g2, b2)
    hidden_pre = mm(n2, (1, 2, 4), w1, (1, 4, 8))
    half, one, c, kgelu = f32(.5), f32(1), f32(.044715), f32(math.sqrt(2 / math.pi))
    hidden = []
    for z in hidden_pre:
        z2 = f32(z*z); z3 = f32(z2*z); inner = f32(z + f32(c*z3))
        hidden.append(f32(f32(half*z) * f32(one + f32(math.tanh(f32(kgelu*inner))))))
    hidden = tuple(hidden)
    ffn_out = mm(hidden, (1, 2, 8), w2, (1, 8, 4))
    output = tuple(f32(a+b) for a, b in zip(r1, ffn_out))
    return dict(n1=n1, q=q, k=k, v=v, scores=scores, p=p, attn=attn,
                attn_out=attn_out, r1=r1, n2=n2, hidden_pre=hidden_pre,
                hidden=hidden, ffn_out=ffn_out, output=output)


def test_slice9_exact_design_c_graph_fixture_and_checkpoint_bytes():
    fixture = build_transformer_fixture_v1()
    module = fixture.module
    assert len(module.parameters) == 1 and module.parameters[0].id.value == "x"
    assert tuple(x.id.value for x in module.constants) == ("Wq", "Wk", "Wv", "Wo", "W1", "W2", "gamma1", "beta1", "gamma2", "beta2", "attention_scale")
    assert tuple(x.value_id.value for x in module.results) == TRANSFORMER_CHECKPOINT_IDS_V1
    assert module.results[-1].value_id.value == "output"
    operations = {x.id.value: x for x in module.operations}
    assert operations["scores"].opcode is TensorOpcodeV1.MUL
    assert operations["scale_broadcast"].opcode is TensorOpcodeV1.BROADCAST_TO
    assert operations["raw_scores"].attributes == MatmulAttributesV1(False, True)
    assert operations["n1"].attributes == LayerNormAttributesV1(1, "acc52737")
    assert operations["n2"].attributes == LayerNormAttributesV1(1, "acc52737")
    evidence = build_transformer_evidence_v1(fixture)
    assert isinstance(evidence, TransformerEvidenceV1)
    assert validate_transformer_evidence_v1(fixture, evidence) == ()
    assert tuple(x.value_id for x in evidence.checkpoints) == TRANSFORMER_CHECKPOINT_IDS_V1
    expected = scalar_reference()
    for row in evidence.checkpoints:
        assert decode(row.data_le_bytes) == expected[row.value_id]
        assert row.data_sha256 == hashlib.sha256(row.data_le_bytes).hexdigest()
        assert row.all_finite and row.max_absolute_error == 0.0 and row.max_relative_error == 0.0
        assert row.first_failing_coordinate is None
    p = expected["p"]
    assert all(abs(f32(p[i] + p[i+1]) - 1.0) <= 2e-7 for i in (0, 2))
    assert expected["r1"] == tuple(f32(a+b) for a,b in zip(decode(fixture.inputs[0].data_le_bytes), expected["attn_out"]))
    assert expected["output"] == tuple(f32(a+b) for a,b in zip(expected["r1"], expected["ffn_out"]))
    assert evidence.checkpoints[-1].expected_shape == (1, 2, 4)


def test_slice9_exact_f32_recipe_hashes_immutability_no_alias_or_mutation():
    fixture = build_transformer_fixture_v1(); evidence = build_transformer_evidence_v1(fixture)
    before_input = fixture.inputs[0].data_le_bytes
    before_constants = tuple(x.data_le_hex for x in fixture.module.constants)
    assert fixture.module_sha256 == hashlib.sha256(fixture.module_canonical_bytes).hexdigest()
    assert fixture.program_sha256 == hashlib.sha256(fixture.program_canonical_bytes).hexdigest()
    assert fixture.fixture_input_sha256 == hashlib.sha256(fixture.fixture_input_canonical_bytes).hexdigest()
    assert fixture.inputs[0].data_le_bytes == before_input
    assert tuple(x.data_le_hex for x in fixture.module.constants) == before_constants
    assert len({id(x.data_le_bytes) for x in evidence.checkpoints}) == len(evidence.checkpoints)
    with pytest.raises(FrozenInstanceError): evidence.final_verdict = False


def test_slice9_attacks_each_input_weight_and_checkpoint_manifest_fail_closed():
    fixture = build_transformer_fixture_v1(); evidence = build_transformer_evidence_v1(fixture)
    inp = fixture.inputs[0]; changed = bytes([inp.data_le_bytes[0] ^ 1]) + inp.data_le_bytes[1:]
    for byte_index in range(len(inp.data_le_bytes)):
        changed = bytearray(inp.data_le_bytes); changed[byte_index] ^= 1; changed = bytes(changed)
        bad_input = replace(inp, data_le_bytes=changed, data_sha256=hashlib.sha256(changed).hexdigest())
        assert validate_transformer_evidence_v1(replace(fixture, inputs=(bad_input,)), evidence)
    for index, constant in enumerate(fixture.module.constants[:6]):
        for byte_index in range(len(bytes.fromhex(constant.data_le_hex))):
            raw = bytearray.fromhex(constant.data_le_hex); raw[byte_index] ^= 1
            bad = replace(constant, data_le_hex=bytes(raw).hex(), data_sha256=hashlib.sha256(raw).hexdigest())
            module = replace(fixture.module, constants=fixture.module.constants[:index] + (bad,) + fixture.module.constants[index+1:])
            assert validate_transformer_evidence_v1(replace(fixture, module=module), evidence)
    rows = evidence.checkpoints
    variants = (rows[:-1], rows + (rows[0],), (rows[1], rows[0]) + rows[2:],
                (replace(rows[0], data_sha256="0"*64),) + rows[1:],
                (replace(rows[0], expected_shape=(8,)),) + rows[1:])
    for variant in variants:
        assert validate_transformer_evidence_v1(fixture, replace(evidence, checkpoints=variant))


def test_slice9_semantic_and_identity_attacks_all_criteria_and_verdict_fail():
    fixture = build_transformer_fixture_v1(); evidence = build_transformer_evidence_v1(fixture)
    ops = fixture.module.operations
    def mutate(name, **changes):
        changed = tuple(replace(op, **changes) if op.id.value == name else op for op in ops)
        return replace(fixture, module=replace(fixture.module, operations=changed))
    attacks = [
        mutate("raw_scores", attributes=MatmulAttributesV1(False, False)),
        mutate("n1", attributes=LayerNormAttributesV1(1, "abc52737")),
        mutate("output", operands=(ops[-1].operands[0], ops[-1].operands[0])),
        replace(fixture, module_sha256="0"*64), replace(fixture, program_sha256="0"*64),
        replace(fixture, fixture_input_sha256="0"*64),
        replace(fixture, module=replace(fixture.module, results=fixture.module.results[:-1])),
    ]
    scale = fixture.module.constants[-1]
    changed_scale = replace(scale, data_le_hex=struct.pack("<f", f32(.25)).hex(), data_sha256=hashlib.sha256(struct.pack("<f", f32(.25))).hexdigest())
    attacks.append(replace(fixture, module=replace(fixture.module, constants=fixture.module.constants[:-1] + (changed_scale,))))
    for attacked in attacks:
        diagnostics = validate_transformer_evidence_v1(attacked, evidence)
        assert diagnostics and not evidence_is_accepted(attacked, evidence)
    for field in ("fixture_matches", "module_identity_matches", "program_identity_matches", "input_identity_matches", "checkpoint_manifest_matches", "semantic_reference_matches", "all_finite", "softmax_rows_match", "residual_identities_match", "output_shape_matches", "final_verdict"):
        assert validate_transformer_evidence_v1(fixture, replace(evidence, **{field: not getattr(evidence, field)}))


def evidence_is_accepted(fixture, evidence):
    return validate_transformer_evidence_v1(fixture, evidence) == () and evidence.final_verdict


def test_slice9_oracle_independence_poison_nonfinite_and_source_boundaries(monkeypatch):
    import relativity_kernel_dsl.tensor_ops_v1 as candidate
    for name in ("execute_elementwise_tensor_v1", "execute_matmul_tensor_v1", "execute_normalization_tensor_v1"):
        monkeypatch.setattr(candidate, name, lambda *a, _n=name, **k: (_ for _ in ()).throw(AssertionError(_n)))
    fixture = build_transformer_fixture_v1()
    assert build_transformer_evidence_v1(fixture).final_verdict
    baseline = build_transformer_evidence_v1(fixture)
    import relativity_kernel_dsl.tensor_oracle_v1 as oracle
    monkeypatch.setattr(oracle, "execute_tensor_oracle_v1", lambda *a, **k: (_ for _ in ()).throw(AssertionError("poison")))
    with pytest.raises(AssertionError, match="poison"):
        build_transformer_evidence_v1(fixture)
    source = Path(sys.modules["relativity_kernel_dsl.tensor_transformer_v1"].__file__).read_text("utf-8")
    imports = [a.name for n in ast.walk(ast.parse(source)) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names]
    assert not any(x.endswith("tensor_ops_v1") or x.lower() in ("numpy", "mlx") for x in imports)
    # Nonfinite forged checkpoint and named semantic mutations are rejected without execution.
    inf = struct.pack("<f", math.inf) + baseline.checkpoints[0].data_le_bytes[4:]
    row = replace(baseline.checkpoints[0], data_le_bytes=inf, data_sha256=hashlib.sha256(inf).hexdigest(), all_finite=False)
    assert validate_transformer_evidence_v1(fixture, replace(baseline, checkpoints=(row,) + baseline.checkpoints[1:]))


def test_slice9_omitted_softmax_shift_and_poisoned_gelu_constants_fail_every_verdict(monkeypatch):
    import relativity_kernel_dsl.tensor_oracle_v1 as oracle
    fixture = build_transformer_fixture_v1()
    original_softmax = oracle._softmax
    def no_max_shift(values, shape):
        answer = []
        for start in range(0, len(values), shape[-1]):
            exponentials = tuple(f32(math.exp(item)) for item in values[start:start + shape[-1]])
            total = f32(0.0)
            for item in exponentials: total = f32(total + item)
            answer.extend(f32(item / total) for item in exponentials)
        return tuple(answer)
    monkeypatch.setattr(oracle, "_softmax", no_max_shift)
    omitted_shift = build_transformer_evidence_v1(fixture)
    assert not omitted_shift.semantic_reference_matches
    assert not omitted_shift.final_verdict
    assert validate_transformer_evidence_v1(fixture, omitted_shift)
    monkeypatch.setattr(oracle, "_softmax", original_softmax)
    original_sqrt = oracle.math.sqrt
    def wrong_gelu_constant(value):
        answer = original_sqrt(value)
        return answer + .001 if abs(value - 2.0 / math.pi) < 1e-15 else answer
    monkeypatch.setattr(oracle.math, "sqrt", wrong_gelu_constant)
    poisoned_gelu = build_transformer_evidence_v1(fixture)
    assert not poisoned_gelu.semantic_reference_matches
    assert not poisoned_gelu.final_verdict
    assert validate_transformer_evidence_v1(fixture, poisoned_gelu)


def test_slice9_optional_numpy_explicit_fixture_is_nonnormative_tolerance_evidence():
    np = pytest.importorskip("numpy")
    fixture = build_transformer_fixture_v1()
    observed = {row.value_id: np.asarray(decode(row.data_le_bytes), dtype=np.float32).reshape(row.expected_shape)
                for row in build_transformer_evidence_v1(fixture).checkpoints}
    x = np.asarray(decode(fixture.inputs[0].data_le_bytes), dtype=np.float32).reshape(1, 2, 4)
    constants = {item.id.value: np.frombuffer(bytes.fromhex(item.data_le_hex), dtype="<f4").copy().reshape(
        tuple(dim.value for dim in item.type.shape)) for item in fixture.module.constants}
    def ln(value, gamma, beta):
        mean = np.sum(value, axis=-1, keepdims=True, dtype=np.float32) / np.float32(4)
        delta = np.subtract(value, mean, dtype=np.float32)
        variance = np.sum(np.multiply(delta, delta, dtype=np.float32), axis=-1, keepdims=True,
                          dtype=np.float32) / np.float32(4)
        return np.add(np.multiply(np.divide(delta, np.sqrt(np.add(variance, np.frombuffer(
            bytes.fromhex("acc52737"), dtype="<f4")[0], dtype=np.float32), dtype=np.float32),
            dtype=np.float32), gamma, dtype=np.float32), beta, dtype=np.float32)
    n1 = ln(x, constants["gamma1"], constants["beta1"])
    q, k, v = (np.matmul(n1, constants[name]).astype(np.float32) for name in ("Wq", "Wk", "Wv"))
    scores = np.multiply(np.matmul(q, np.swapaxes(k, -1, -2)), np.float32(.5), dtype=np.float32)
    shifted = np.subtract(scores, np.max(scores, axis=-1, keepdims=True), dtype=np.float32)
    ex = np.exp(shifted, dtype=np.float32)
    p = np.divide(ex, np.sum(ex, axis=-1, keepdims=True, dtype=np.float32), dtype=np.float32)
    attn = np.matmul(p, v).astype(np.float32); attn_out = np.matmul(attn, constants["Wo"]).astype(np.float32)
    r1 = np.add(x, attn_out, dtype=np.float32); n2 = ln(r1, constants["gamma2"], constants["beta2"])
    hidden_pre = np.matmul(n2, constants["W1"]).astype(np.float32)
    hidden = np.multiply(np.float32(.5) * hidden_pre, np.float32(1) + np.tanh(np.float32(math.sqrt(2/math.pi)) *
        (hidden_pre + np.float32(.044715) * hidden_pre * hidden_pre * hidden_pre)), dtype=np.float32)
    ffn_out = np.matmul(hidden, constants["W2"]).astype(np.float32); output = np.add(r1, ffn_out, dtype=np.float32)
    references = dict(n1=n1, q=q, k=k, v=v, scores=scores, p=p, attn=attn, attn_out=attn_out,
                      r1=r1, n2=n2, hidden_pre=hidden_pre, hidden=hidden, ffn_out=ffn_out, output=output)
    for name in TRANSFORMER_CHECKPOINT_IDS_V1:
        assert np.all(np.abs(observed[name] - references[name]) <= np.float32(1e-5) + np.float32(1e-4) * np.abs(references[name]))

def test_slice9_deterministic_twice_concurrent_and_fresh_process():
    fixture = build_transformer_fixture_v1()
    expected = dump_transformer_evidence_v1(build_transformer_evidence_v1(fixture))
    assert dump_transformer_evidence_v1(build_transformer_evidence_v1(fixture)) == expected
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(x == expected for x in pool.map(lambda _: dump_transformer_evidence_v1(build_transformer_evidence_v1(build_transformer_fixture_v1())), range(24)))
    repo = Path(__file__).resolve().parents[1]
    script = "from relativity_kernel_dsl.tensor_transformer_v1 import *;import hashlib;print(hashlib.sha256(dump_transformer_evidence_v1(build_transformer_evidence_v1(build_transformer_fixture_v1()))).hexdigest())"
    env = dict(os.environ); env["PYTHONPATH"] = str(repo / "src") + os.pathsep + str(repo)
    observed = subprocess.check_output([sys.executable, "-c", script], cwd=repo, env=env, text=True).strip()
    assert observed == hashlib.sha256(expected).hexdigest()
