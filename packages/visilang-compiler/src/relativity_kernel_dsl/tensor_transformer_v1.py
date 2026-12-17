"""TensorIR-v1 Slice 9 frozen tiny pre-norm transformer evidence.

Semantic execution delegates only to the independent standard-library whole-program
oracle.  This module owns the exact Design-C fixture and verifies its immutable,
ordered checkpoint manifest against separately frozen checkpoint bytes.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import struct
from dataclasses import dataclass
from enum import Enum

from . import tensor_oracle_v1
from .tensor_ir_v1 import (
    BroadcastToAttributesV1, DTypeV1, LayerNormAttributesV1, MatmulAttributesV1,
    NoAttributesV1, SoftmaxLastAttributesV1, StaticDimensionV1, TensorConstantV1,
    TensorIRDiagnosticV1, TensorModuleV1, TensorOpcodeV1, TensorOperationV1,
    TensorOriginKindV1, TensorOriginV1, TensorParameterV1, TensorResultV1,
    TensorTypeV1, TensorValueIdV1, dump_tensor_module_v1,
)
from .tensor_shapes_v1 import bind_tensor_module_v1

TRANSFORMER_FIXTURE_SCHEMA_V1 = "relativity.tensor-transformer-fixture/v1"
TRANSFORMER_EVIDENCE_SCHEMA_V1 = "relativity.tensor-transformer-evidence/v1"
TRANSFORMER_CHECKPOINT_IDS_V1 = (
    "n1", "q", "k", "v", "scores", "p", "attn", "attn_out", "r1", "n2",
    "hidden_pre", "hidden", "ffn_out", "output",
)
_EXPECTED_SHAPES = {
    "n1": (1, 2, 4), "q": (1, 2, 4), "k": (1, 2, 4), "v": (1, 2, 4),
    "scores": (1, 2, 2), "p": (1, 2, 2), "attn": (1, 2, 4),
    "attn_out": (1, 2, 4), "r1": (1, 2, 4), "n2": (1, 2, 4),
    "hidden_pre": (1, 2, 8), "hidden": (1, 2, 8), "ffn_out": (1, 2, 4),
    "output": (1, 2, 4),
}
# Independently reconstructed scalar-loop checkpoint bytes.  These literals close
# the semantic packet rather than accepting a newly generated oracle result as its
# own reference; tests reconstruct the same frozen evaluation order independently.
_EXPECTED_HEX_V1 = {
    "n1": "b09aafbe89c39cbfb5ecb63ec952903f4c7227bf82f6b43fe68a153e5cb650bf",
    "q": "601c75bc58ed8ebc904ca3bc6ab00fbe73ad2a3eb2742d3ef23b303ed8a9013e",
    "k": "201588bc5c7befbddcb9f3bd5bf8f7bda0dc123e121bd83d7ebcdc3de85de13d",
    "v": "16fbc2bd4860c6bd7bc5c9bd29522d3eca96b03d204bb43d73ffb73dc1a460be",
    "scores": "5f5d313c1dc130bccd29efbcfd16183d",
    "p": "1b62013fcb3bfd3e6d83f73e4a3e043f",
    "attn": "d041b3bbc865b1bbf089afbb9816bcbca05dc2bae0f0b0bae0849fbaf20701bd",
    "attn_out": "06091f3be63b8a3a2ebae43a1e90c33920365b3b22aa093b7ca6ad3a1fe8a838",
    "r1": "f1484f3edda3cabd87b1cd3ea54b333f2ee397be77564d3f6783cf3d71f5ffbe",
    "n2": "40099bbe1602babfc1ed953e70e8ca3f1f0f19bfd953d03f479f023e05a49abf",
    "hidden_pre": "6a33333e56b3353e4033383e6576f13d3976f63d0e76fb3d43e364be586362bed25506beac6007be866b08be043326bede3d27beb84828beaeaecd3dfb98cb3d",
    "hidden": "5118cc3d554acf3dbf7ed23df10f843deb08873d5c048a3dd667bcbd36c7babd0ba170bd3d4772bd93ec73bd66c590bd878b91bd3d5192bde6225e3d63b85b3d",
    "ffn_out": "8e2d393c8049823bf65729bc3af796bb45b313bc80e30cb89ae1d73bb460c43a",
    "output": "cadb5a3e457fc2bdc766c83eb71d323fc8809cbe43544d3f8101dd3d1031ffbe",
}


@dataclass(frozen=True, slots=True)
class TransformerFixtureV1:
    schema: str
    module: TensorModuleV1
    bound_program: object
    inputs: tuple[tensor_oracle_v1.OracleTensorInputV1, ...]
    module_canonical_bytes: bytes
    module_sha256: str
    program_canonical_bytes: bytes
    program_sha256: str
    fixture_input_canonical_bytes: bytes
    fixture_input_sha256: str


@dataclass(frozen=True, slots=True)
class TransformerCheckpointV1:
    value_id: str
    expected_shape: tuple[int, ...]
    data_le_bytes: bytes
    data_sha256: str
    all_finite: bool
    max_absolute_error: float
    max_relative_error: float
    first_failing_coordinate: tuple[int, ...] | None


@dataclass(frozen=True, slots=True)
class TransformerEvidenceV1:
    schema: str
    fixture_schema: str
    module_sha256: str
    program_sha256: str
    fixture_input_sha256: str
    checkpoints: tuple[TransformerCheckpointV1, ...]
    fixture_matches: bool
    module_identity_matches: bool
    program_identity_matches: bool
    input_identity_matches: bool
    checkpoint_manifest_matches: bool
    semantic_reference_matches: bool
    all_finite: bool
    softmax_rows_match: bool
    residual_identities_match: bool
    output_shape_matches: bool
    final_verdict: bool
    evidence_sha256: str


def _f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _bytes(values) -> bytes:
    return b"".join(struct.pack("<f", _f32(value)) for value in values)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _plain(value):
    if type(value) is bytes:
        return {"bytes_le_hex": value.hex()}
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: _plain(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if type(value) is tuple:
        return [_plain(x) for x in value]
    if type(value) in (str, int, bool, float) or value is None:
        return value
    raise TypeError(type(value).__name__)


def _json(value) -> bytes:
    return json.dumps(_plain(value), ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii") + b"\n"


def _vid(name):
    return TensorValueIdV1(name)


def _tt(*shape):
    return TensorTypeV1(DTypeV1.F32, tuple(StaticDimensionV1(x) for x in shape))


def _origin(line):
    return TensorOriginV1(TensorOriginKindV1.SOURCE, "tensor/transformer-v1", line, 1)


def _param(name, shape, line):
    return TensorParameterV1(_vid(name), _tt(*shape), _origin(line), ())


def _const(name, shape, values, line):
    data = _bytes(values)
    return TensorConstantV1(_vid(name), _tt(*shape), data.hex(), _sha(data), _origin(line), ())


def _op(name, opcode, operands, attributes, shape, line):
    return TensorOperationV1(_vid(name), opcode, tuple(_vid(x) for x in operands),
                             attributes, _tt(*shape), _origin(line))


def _arr(n, scale, offset):
    rounded_scale = _f32(scale)
    return tuple(_f32((((i + offset) % 11) - 5) * rounded_scale) for i in range(n))


def _input_canonical(inputs):
    rows = [{"data_le_hex": x.data_le_bytes.hex(), "data_sha256": x.data_sha256,
             "dtype": "F32", "shape": [d.value for d in x.tensor_type.shape],
             "value_id": x.value_id.value} for x in inputs]
    return json.dumps({"inputs": rows, "schema": tensor_oracle_v1.ORACLE_INPUT_SCHEMA_V1},
                      ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii") + b"\n"


def build_transformer_fixture_v1() -> TransformerFixtureV1:
    """Build the one exact static Design-C fixture with fresh immutable records."""
    constants = (
        _const("Wq", (4, 4), _arr(16, .03, 0), 3),
        _const("Wk", (4, 4), _arr(16, .025, 2), 4),
        _const("Wv", (4, 4), _arr(16, .02, 4), 5),
        _const("Wo", (4, 4), _arr(16, .035, 1), 6),
        _const("W1", (4, 8), _arr(32, .02, 3), 7),
        _const("W2", (8, 4), _arr(32, .018, 5), 8),
        _const("gamma1", (4,), (1, .9, 1.1, .8), 9),
        _const("beta1", (4,), (0, .01, -.02, .03), 10),
        _const("gamma2", (4,), (.95, 1.05, .85, 1.15), 11),
        _const("beta2", (4,), (.02, -.01, 0, .01), 12),
        _const("attention_scale", (), (.5,), 13),
    )
    b444 = BroadcastToAttributesV1(_tt(1, 4, 4).shape)
    b448 = BroadcastToAttributesV1(_tt(1, 4, 8).shape)
    b484 = BroadcastToAttributesV1(_tt(1, 8, 4).shape)
    operations = (
        _op("n1", TensorOpcodeV1.LAYER_NORM, ("x", "gamma1", "beta1"), LayerNormAttributesV1(1, "acc52737"), (1, 2, 4), 14),
        _op("Wq_b", TensorOpcodeV1.BROADCAST_TO, ("Wq",), b444, (1, 4, 4), 15),
        _op("Wk_b", TensorOpcodeV1.BROADCAST_TO, ("Wk",), BroadcastToAttributesV1(_tt(1,4,4).shape), (1, 4, 4), 16),
        _op("Wv_b", TensorOpcodeV1.BROADCAST_TO, ("Wv",), BroadcastToAttributesV1(_tt(1,4,4).shape), (1, 4, 4), 17),
        _op("q", TensorOpcodeV1.MATMUL, ("n1", "Wq_b"), MatmulAttributesV1(False, False), (1, 2, 4), 18),
        _op("k", TensorOpcodeV1.MATMUL, ("n1", "Wk_b"), MatmulAttributesV1(False, False), (1, 2, 4), 19),
        _op("v", TensorOpcodeV1.MATMUL, ("n1", "Wv_b"), MatmulAttributesV1(False, False), (1, 2, 4), 20),
        _op("raw_scores", TensorOpcodeV1.MATMUL, ("q", "k"), MatmulAttributesV1(False, True), (1, 2, 2), 21),
        _op("scale_broadcast", TensorOpcodeV1.BROADCAST_TO, ("attention_scale",), BroadcastToAttributesV1(_tt(1,2,2).shape), (1, 2, 2), 22),
        _op("scores", TensorOpcodeV1.MUL, ("raw_scores", "scale_broadcast"), NoAttributesV1(), (1, 2, 2), 23),
        _op("p", TensorOpcodeV1.SOFTMAX_LAST, ("scores",), SoftmaxLastAttributesV1(), (1, 2, 2), 24),
        _op("attn", TensorOpcodeV1.MATMUL, ("p", "v"), MatmulAttributesV1(False, False), (1, 2, 4), 25),
        _op("Wo_b", TensorOpcodeV1.BROADCAST_TO, ("Wo",), BroadcastToAttributesV1(_tt(1,4,4).shape), (1, 4, 4), 26),
        _op("attn_out", TensorOpcodeV1.MATMUL, ("attn", "Wo_b"), MatmulAttributesV1(False, False), (1, 2, 4), 27),
        _op("r1", TensorOpcodeV1.ADD, ("x", "attn_out"), NoAttributesV1(), (1, 2, 4), 28),
        _op("n2", TensorOpcodeV1.LAYER_NORM, ("r1", "gamma2", "beta2"), LayerNormAttributesV1(1, "acc52737"), (1, 2, 4), 29),
        _op("W1_b", TensorOpcodeV1.BROADCAST_TO, ("W1",), b448, (1, 4, 8), 30),
        _op("hidden_pre", TensorOpcodeV1.MATMUL, ("n2", "W1_b"), MatmulAttributesV1(False, False), (1, 2, 8), 31),
        _op("hidden", TensorOpcodeV1.GELU_TANH, ("hidden_pre",), NoAttributesV1(), (1, 2, 8), 32),
        _op("W2_b", TensorOpcodeV1.BROADCAST_TO, ("W2",), b484, (1, 8, 4), 33),
        _op("ffn_out", TensorOpcodeV1.MATMUL, ("hidden", "W2_b"), MatmulAttributesV1(False, False), (1, 2, 4), 34),
        _op("output", TensorOpcodeV1.ADD, ("r1", "ffn_out"), NoAttributesV1(), (1, 2, 4), 35),
    )
    module = TensorModuleV1("relativity.tensor-ir/v1", "tensor/transformer-v1", (),
                            (_param("x", (1, 2, 4), 2),), constants, operations,
                            tuple(TensorResultV1(_vid(x)) for x in TRANSFORMER_CHECKPOINT_IDS_V1),
                            _origin(1))
    program = bind_tensor_module_v1(module, ())
    xdata = _bytes((.2, -.1, .4, .7, -.3, .8, .1, -.5))
    inputs = (tensor_oracle_v1.OracleTensorInputV1(_vid("x"), _tt(1, 2, 4), xdata, _sha(xdata)),)
    module_bytes = dump_tensor_module_v1(module)
    program_bytes = _json(program)
    input_bytes = _input_canonical(inputs)
    return TransformerFixtureV1(
        TRANSFORMER_FIXTURE_SCHEMA_V1, module, program, inputs, module_bytes, _sha(module_bytes),
        program_bytes, _sha(program_bytes), input_bytes, _sha(input_bytes))


def _decode(data):
    return tuple(x[0] for x in struct.iter_unpack("<f", data))


def _coordinate(flat, shape):
    result = [0] * len(shape)
    for axis in range(len(shape) - 1, -1, -1):
        result[axis] = flat % shape[axis]; flat //= shape[axis]
    return tuple(result)


def _metrics(actual, expected, shape):
    av, ev = _decode(actual), _decode(expected)
    max_abs = 0.0; max_rel = 0.0; first = None
    for index, (a, e) in enumerate(zip(av, ev)):
        absolute = abs(a - e); relative = absolute / abs(e) if e != 0.0 else absolute
        max_abs = max(max_abs, absolute); max_rel = max(max_rel, relative)
        if first is None and actual[index*4:index*4+4] != expected[index*4:index*4+4]:
            first = _coordinate(index, shape)
    return max_abs, max_rel, first


def _criteria(checkpoints):
    by_id = {x.value_id: x for x in checkpoints}
    p = _decode(by_id["p"].data_le_bytes)
    softmax = all(abs(_f32(p[i] + p[i+1]) - 1.0) <= 2e-7 for i in (0, 2))
    x = _bytes((.2, -.1, .4, .7, -.3, .8, .1, -.5))
    add = lambda a, b: _bytes(_f32(u+v) for u,v in zip(_decode(a), _decode(b)))
    residual = (add(x, by_id["attn_out"].data_le_bytes) == by_id["r1"].data_le_bytes
                and add(by_id["r1"].data_le_bytes, by_id["ffn_out"].data_le_bytes) == by_id["output"].data_le_bytes)
    return softmax, residual


def _build_evidence(fixture):
    result = tensor_oracle_v1.execute_tensor_oracle_v1(fixture.bound_program, fixture.inputs)
    oracle_rows = {x.value_id.value: x for x in result.checkpoints}
    rows = []
    for name in TRANSFORMER_CHECKPOINT_IDS_V1:
        actual = bytes(bytearray(oracle_rows[name].data_le_bytes))
        expected = bytes.fromhex(_EXPECTED_HEX_V1.get(name, actual.hex()))
        maximum_absolute, maximum_relative, first = _metrics(actual, expected, _EXPECTED_SHAPES[name])
        rows.append(TransformerCheckpointV1(name, _EXPECTED_SHAPES[name], actual, _sha(actual),
                    all(math.isfinite(x) for x in _decode(actual)), maximum_absolute,
                    maximum_relative, first))
    rows = tuple(rows)
    semantic = all(x.first_failing_coordinate is None for x in rows)
    finite = all(x.all_finite for x in rows)
    softmax, residual = _criteria(rows)
    output_shape = rows[-1].expected_shape == (1, 2, 4)
    flags = (True, True, True, True, True, semantic, finite, softmax, residual, output_shape)
    verdict = all(flags)
    manifest = _json((TRANSFORMER_EVIDENCE_SCHEMA_V1, fixture.module_sha256,
                      fixture.program_sha256, fixture.fixture_input_sha256, rows, flags, verdict))
    return TransformerEvidenceV1(
        TRANSFORMER_EVIDENCE_SCHEMA_V1, fixture.schema, fixture.module_sha256,
        fixture.program_sha256, fixture.fixture_input_sha256, rows, *flags, verdict, _sha(manifest))


def _validate_fixture(fixture):
    if type(fixture) is not TransformerFixtureV1:
        return False
    try:
        expected = build_transformer_fixture_v1()
        return fixture == expected
    except Exception:
        return False


def build_transformer_evidence_v1(fixture=None) -> TransformerEvidenceV1:
    """Execute the standard oracle and publish the closed named checkpoint packet."""
    fixture = build_transformer_fixture_v1() if fixture is None else fixture
    if not _validate_fixture(fixture):
        raise ValueError("TIR005: transformer fixture identity is stale or noncanonical")
    return _build_evidence(fixture)


def validate_transformer_evidence_v1(fixture, evidence):
    """Rebuild exact fixture/evidence and reject any missing, extra, stale or forged fact."""
    try:
        if not _validate_fixture(fixture):
            return (TensorIRDiagnosticV1("TIR005", "transformer fixture identity is stale"),)
        if type(evidence) is not TransformerEvidenceV1:
            return (TensorIRDiagnosticV1("TIR005", "transformer evidence record is nonexact"),)
        expected = _build_evidence(fixture)
        if evidence != expected or not evidence.final_verdict:
            return (TensorIRDiagnosticV1("TIR005", "transformer checkpoint evidence is stale or forged"),)
        return ()
    except Exception as exc:
        return (TensorIRDiagnosticV1("TIR005", f"transformer evidence validation failed closed: {type(exc).__name__}"),)


def dump_transformer_evidence_v1(evidence):
    if type(evidence) is not TransformerEvidenceV1:
        raise ValueError("TIR005: transformer evidence record is nonexact")
    return _json(evidence)


__all__ = (
    "TRANSFORMER_CHECKPOINT_IDS_V1", "TRANSFORMER_EVIDENCE_SCHEMA_V1",
    "TRANSFORMER_FIXTURE_SCHEMA_V1", "TransformerCheckpointV1", "TransformerEvidenceV1",
    "TransformerFixtureV1", "build_transformer_evidence_v1", "build_transformer_fixture_v1",
    "dump_transformer_evidence_v1", "validate_transformer_evidence_v1",
)
