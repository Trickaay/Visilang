from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from relativity_kernel_dsl.model_runtime_tokenizer_v1 import (
    BOS_TOKEN_ID_V1,
    EOS_TOKEN_ID_V1,
    MAX_CONTEXT_TOKENS_V1,
    TOKENIZER_DESCRIPTOR_SHA256_V1,
    DecodedUtf8BytesV1,
    ModelTokenizerDiagnosticV1,
    ModelTokenizerErrorV1,
    TokenizationEvidenceV1,
    TokenizerDescriptorV1,
    decode_utf8_bytes_258_v1,
    encode_utf8_bytes_258_v1,
    tokenizer_descriptor_bytes_v1,
    tokenizer_descriptor_v1,
)
from relativity_kernel_dsl.model_runtime_greedy_v1 import (
    GreedySelectionV1,
    ModelGreedyDiagnosticV1,
    ModelGreedyErrorV1,
    select_finite_greedy_v1,
)


def tokenizer_code(call) -> str:
    with pytest.raises(ModelTokenizerErrorV1) as caught:
        call()
    assert caught.value.diagnostics and caught.value.value is None
    return caught.value.diagnostics[0].code


def greedy_code(call) -> str:
    with pytest.raises(ModelGreedyErrorV1) as caught:
        call()
    assert caught.value.diagnostics and caught.value.selection is None
    return caught.value.diagnostics[0].code


def logits_bytes(overrides: dict[int, float] | None = None, default: float = -9.0) -> bytes:
    values = [default] * 258
    for token_id, value in (overrides or {}).items():
        values[token_id] = value
    return struct.pack("<258f", *values)


def independent_oracle(data: bytes) -> tuple[int, int, tuple[int, ...]]:
    # Deliberately separate from the candidate: compare IEEE-754-decoded Python
    # values exactly, then independently recover bits from the selected row.
    values = tuple(item[0] for item in struct.iter_unpack("<f", data))
    if len(values) != 258 or any(not math.isfinite(value) for value in values):
        raise ValueError("invalid oracle input")
    maximum = max(values)
    ties = tuple(index for index, value in enumerate(values) if value == maximum)
    selected = ties[0]
    bits = int.from_bytes(data[selected * 4:selected * 4 + 4], "little")
    return selected, bits, ties


def test_slice3_descriptor_is_exact_closed_and_matches_frozen_package_identity():
    descriptor = tokenizer_descriptor_v1()
    assert descriptor == TokenizerDescriptorV1(
        "utf8_bytes_258_v1", (0, 255), 256, 257, 258, True, "NONE",
    )
    assert tuple(field.name for field in fields(TokenizerDescriptorV1)) == (
        "tokenizer_id", "byte_token_ids", "bos_token_id", "eos_token_id",
        "vocab_size", "strict_utf8", "normalization",
    )
    assert descriptor.__dataclass_params__.frozen and "__dict__" not in descriptor.__slots__
    assert type(descriptor.byte_token_ids) is tuple
    with pytest.raises(FrozenInstanceError):
        descriptor.vocab_size = 7
    canonical = tokenizer_descriptor_bytes_v1()
    assert type(canonical) is bytes
    assert canonical == json.dumps({
        "bos_token_id": 256, "byte_token_ids": [0, 255], "eos_token_id": 257,
        "normalization": "NONE", "strict_utf8": True,
        "tokenizer_id": "utf8_bytes_258_v1", "vocab_size": 258,
    }, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")
    assert hashlib.sha256(canonical).hexdigest() == TOKENIZER_DESCRIPTOR_SHA256_V1
    assert TOKENIZER_DESCRIPTOR_SHA256_V1 == "3fd88dd415e7efe892421f64ca03e23e8ec7121f4dc2421ebce6b6438501c5d4"
    assert (BOS_TOKEN_ID_V1, EOS_TOKEN_ID_V1, MAX_CONTEXT_TOKENS_V1) == (256, 257, 8)


@pytest.mark.parametrize("text", ("", "ASCII", "caf\u00e9", "\u6f22", "\U0001f642", "\x00", "e\u0301"))
@pytest.mark.parametrize("insert_bos,insert_eos", ((False, False), (True, False), (False, True), (True, True)))
def test_slice3_encode_owns_exact_utf8_bytes_tokens_flags_and_hash(text, insert_bos, insert_eos):
    byte_count = len(text.encode("utf-8")) + insert_bos + insert_eos
    if byte_count > 8:
        assert tokenizer_code(lambda: encode_utf8_bytes_258_v1(text, insert_bos=insert_bos,
                                                               insert_eos=insert_eos)) == "MR007"
        return
    evidence = encode_utf8_bytes_258_v1(text, insert_bos=insert_bos, insert_eos=insert_eos)
    expected_bytes = text.encode("utf-8", errors="strict")
    expected_tokens = ((256,) if insert_bos else ()) + tuple(expected_bytes) + ((257,) if insert_eos else ())
    assert evidence == TokenizationEvidenceV1(
        bytes(bytearray(expected_bytes)), hashlib.sha256(expected_bytes).hexdigest(),
        expected_tokens, insert_bos, insert_eos, TOKENIZER_DESCRIPTOR_SHA256_V1,
    )
    # CPython interns the unique empty bytes value; non-empty evidence must be a
    # fresh owned copy, while emptiness is owned by immutable value semantics.
    if expected_bytes:
        assert evidence.source_utf8_bytes is not expected_bytes
    assert type(evidence.source_utf8_bytes) is bytes and type(evidence.tokens) is tuple
    assert decode_utf8_bytes_258_v1(evidence.tokens, strip_bos=insert_bos,
                                    stop_at_eos=insert_eos).text == text


def test_slice3_empty_text_has_no_implicit_tokens_and_specials_are_explicit():
    assert encode_utf8_bytes_258_v1("", insert_bos=False, insert_eos=False).tokens == ()
    assert encode_utf8_bytes_258_v1("", insert_bos=True, insert_eos=False).tokens == (256,)
    assert encode_utf8_bytes_258_v1("", insert_bos=False, insert_eos=True).tokens == (257,)
    assert encode_utf8_bytes_258_v1("", insert_bos=True, insert_eos=True).tokens == (256, 257)


@pytest.mark.parametrize("codepoint", tuple(range(128)))
def test_slice3_every_valid_single_byte_value_roundtrips(codepoint):
    text = chr(codepoint)
    evidence = encode_utf8_bytes_258_v1(text, insert_bos=False, insert_eos=False)
    assert evidence.tokens == (codepoint,)
    assert decode_utf8_bytes_258_v1(evidence.tokens, strip_bos=False, stop_at_eos=False).text == text


@pytest.mark.parametrize("text", ("\u0080", "\u07ff", "\u0800", "\ud7ff", "\ue000", "\uffff", "\U00010000", "\U0010ffff"))
def test_slice3_utf8_boundary_sequences_cover_valid_leads_and_continuations(text):
    encoded = text.encode("utf-8")
    result = encode_utf8_bytes_258_v1(text, insert_bos=False, insert_eos=False)
    assert result.tokens == tuple(encoded)
    assert decode_utf8_bytes_258_v1(result.tokens, strip_bos=False, stop_at_eos=False).text == text


def test_slice3_unicode_is_not_normalized_and_canonically_equivalent_text_stays_distinct():
    composed = encode_utf8_bytes_258_v1("\u00e9", insert_bos=False, insert_eos=False)
    decomposed = encode_utf8_bytes_258_v1("e\u0301", insert_bos=False, insert_eos=False)
    assert composed.tokens != decomposed.tokens
    assert composed.source_utf8_sha256 != decomposed.source_utf8_sha256
    assert decode_utf8_bytes_258_v1(composed.tokens, strip_bos=False, stop_at_eos=False).text == "\u00e9"
    assert decode_utf8_bytes_258_v1(decomposed.tokens, strip_bos=False, stop_at_eos=False).text == "e\u0301"


class TextSubclass(str):
    pass


@pytest.mark.parametrize("text,bos,eos", (
    (TextSubclass("x"), False, False), (b"x", False, False), ("x", 1, False),
    ("x", False, 0), ("\ud800", False, False),
))
def test_slice3_encode_rejects_nonexact_inputs_and_invalid_unicode(text, bos, eos):
    expected = "MR008" if text == "\ud800" else "MR001"
    assert tokenizer_code(lambda: encode_utf8_bytes_258_v1(text, insert_bos=bos, insert_eos=eos)) == expected


@pytest.mark.parametrize("text,bos,eos", (("123456789", False, False), ("12345678", True, False), ("12345678", False, True), ("1234567", True, True)))
def test_slice3_encode_has_no_implicit_truncation_and_enforces_result_budget(text, bos, eos):
    assert tokenizer_code(lambda: encode_utf8_bytes_258_v1(text, insert_bos=bos, insert_eos=eos)) == "MR007"


@pytest.mark.parametrize("tokens,strip_bos,stop_at_eos,expected", (
    ((), False, False, ""), ((0,), False, False, "\x00"), ((256,), True, False, ""),
    ((257,), False, True, ""), ((256, 257), True, True, ""),
    ((256, 65, 257), True, True, "A"), ((240, 159, 153, 130), False, False, "\U0001f642"),
))
def test_slice3_decode_exact_policy_and_consumption_evidence(tokens, strip_bos, stop_at_eos, expected):
    result = decode_utf8_bytes_258_v1(tokens, strip_bos=strip_bos, stop_at_eos=stop_at_eos)
    assert type(result) is DecodedUtf8BytesV1
    assert result.text == expected and result.tokens == tokens
    assert result.strip_bos is strip_bos and result.stop_at_eos is stop_at_eos
    assert result.consumed_token_count == len(tokens)
    assert result.tokenizer_descriptor_sha256 == TOKENIZER_DESCRIPTOR_SHA256_V1


@pytest.mark.parametrize("tokens,strip_bos,stop_at_eos,code", (
    ([65], False, False, "MR001"), ((True,), False, False, "MR001"),
    ((-1,), False, False, "MR001"), ((258,), False, False, "MR001"),
    ((65,) * 9, False, False, "MR007"), ((256, 65), False, False, "MR008"),
    ((65, 256), True, False, "MR008"), ((256, 256), True, False, "MR008"),
    ((257,), False, False, "MR008"), ((65, 257), False, False, "MR008"),
    ((65, 257, 66), False, True, "MR008"), ((257, 65), False, True, "MR008"),
    ((128,), False, False, "MR008"), ((194,), False, False, "MR008"),
    ((192, 128), False, False, "MR008"), ((237, 160, 128), False, False, "MR008"),
))
def test_slice3_decode_fails_closed_on_malformed_special_placement_trailing_and_invalid_utf8(tokens, strip_bos, stop_at_eos, code):
    assert tokenizer_code(lambda: decode_utf8_bytes_258_v1(tokens, strip_bos=strip_bos,
                                                           stop_at_eos=stop_at_eos)) == code


@pytest.mark.parametrize("strip_bos,stop_at_eos", ((1, False), (False, 0), (None, False), (False, None)))
def test_slice3_decode_policy_arguments_are_exact_bool(strip_bos, stop_at_eos):
    assert tokenizer_code(lambda: decode_utf8_bytes_258_v1((), strip_bos=strip_bos,
                                                           stop_at_eos=stop_at_eos)) == "MR001"


@pytest.mark.parametrize("winner", (0, 129, 257))
def test_slice3_greedy_selects_first_middle_last_and_matches_independent_oracle(winner):
    data = logits_bytes({winner: 3.25})
    selected = select_finite_greedy_v1(data, shape=(258,), byte_order="little")
    oracle_id, oracle_bits, oracle_ties = independent_oracle(data)
    assert (selected.selected_token_id, selected.selected_value_bits, selected.tie_token_ids) == (
        oracle_id, oracle_bits, oracle_ties,
    )
    assert selected.emitted_token_id == winner
    assert selected.selected_value == struct.unpack_from("<f", data, winner * 4)[0]
    assert selected.stop_after_emit is (winner == 257)
    assert selected.no_rng is True


def test_slice3_greedy_exact_ties_include_signed_zero_and_choose_lowest_id_without_tolerance():
    data = logits_bytes({3: -0.0, 4: +0.0, 5: -1.0e-45, 200: +0.0}, default=-1.0)
    selected = select_finite_greedy_v1(data, shape=(258,), byte_order="little")
    assert selected.selected_token_id == 3
    assert selected.tie_token_ids == (3, 4, 200)
    assert selected.selected_value_bits == 0x80000000
    assert math.copysign(1.0, selected.selected_value) == -1.0
    # A poisoned bits-equality tie rule would omit +0; a tolerance tie rule would include token 5.
    assert tuple(i for i in selected.tie_token_ids if data[i * 4:i * 4 + 4] == data[12:16]) == (3,)
    assert 5 not in selected.tie_token_ids


@pytest.mark.parametrize("overrides,winner", (
    ({17: struct.unpack("<f", bytes.fromhex("01000080"))[0], 18: 0.0}, 18),
    ({20: -3.4028234663852886e38, 21: 3.4028234663852886e38}, 21),
    ({255: -1.401298464324817e-45, 256: 1.401298464324817e-45}, 256),
))
def test_slice3_greedy_handles_finite_extremes_and_subnormals_exactly(overrides, winner):
    data = logits_bytes(overrides, default=-2.0 if winner != 21 else -3.4028234663852886e38)
    selected = select_finite_greedy_v1(data, shape=(258,), byte_order="little")
    assert selected.selected_token_id == winner
    assert selected.selected_value_bits == independent_oracle(data)[1]


def test_slice3_greedy_eos_is_emitted_then_marks_stop():
    data = logits_bytes({257: 99.0})
    selected = select_finite_greedy_v1(data, shape=(258,), byte_order="little")
    assert selected.selected_token_id == selected.emitted_token_id == 257
    assert selected.stop_after_emit is True


class BytesSubclass(bytes):
    pass


class TupleSubclass(tuple):
    pass


class StrSubclass(str):
    pass


@pytest.mark.parametrize("data,shape,byte_order,code", (
    (bytearray(258 * 4), (258,), "little", "MR001"),
    (memoryview(bytes(258 * 4)), (258,), "little", "MR001"),
    (BytesSubclass(bytes(258 * 4)), (258,), "little", "MR001"),
    (object(), (258,), "little", "MR001"),
    (bytes(257 * 4), (258,), "little", "MR001"),
    (bytes(259 * 4), (258,), "little", "MR001"),
    (bytes(258 * 4), [258], "little", "MR001"),
    (bytes(258 * 4), TupleSubclass((258,)), "little", "MR001"),
    (bytes(258 * 4), (True,), "little", "MR001"),
    (bytes(258 * 4), (258,), "big", "MR001"),
    (bytes(258 * 4), (258,), StrSubclass("little"), "MR001"),
))
def test_slice3_greedy_rejects_wrong_length_endian_mutable_alias_subclass_and_custom(data, shape, byte_order, code):
    assert greedy_code(lambda: select_finite_greedy_v1(data, shape=shape,
                                                       byte_order=byte_order)) == code


@pytest.mark.parametrize("bits", (0x7F800000, 0xFF800000, 0x7FC00000, 0x7FA00001))
def test_slice3_greedy_rejects_every_nonfinite_class_as_mr009(bits):
    mutable = bytearray(logits_bytes())
    mutable[31 * 4:31 * 4 + 4] = bits.to_bytes(4, "little")
    assert greedy_code(lambda: select_finite_greedy_v1(bytes(mutable), shape=(258,),
                                                       byte_order="little")) == "MR009"


def test_slice3_greedy_evidence_is_frozen_slotted_owned_and_bit_exact():
    source = logits_bytes({7: 1.5, 9: 1.5})
    selected = select_finite_greedy_v1(source, shape=(258,), byte_order="little")
    assert tuple(field.name for field in fields(GreedySelectionV1)) == (
        "logits_bytes", "logits_sha256", "logits_shape", "selected_token_id",
        "selected_value", "selected_value_bits", "tie_token_ids", "emitted_token_id",
        "stop_after_emit", "no_rng",
    )
    assert selected.__dataclass_params__.frozen and "__dict__" not in selected.__slots__
    assert type(selected.logits_bytes) is bytes and selected.logits_bytes == source
    assert selected.logits_bytes is not source
    assert selected.logits_sha256 == hashlib.sha256(source).hexdigest()
    assert selected.logits_shape == (258,) and type(selected.tie_token_ids) is tuple
    with pytest.raises(FrozenInstanceError):
        selected.selected_token_id = 0


def test_slice3_tokenizer_and_greedy_are_deterministic_concurrent_and_fresh_process():
    token_expected = encode_utf8_bytes_258_v1("\x00\U0001f642", insert_bos=True, insert_eos=True)
    logits = logits_bytes({11: 2.0, 12: 2.0})
    greedy_expected = select_finite_greedy_v1(logits, shape=(258,), byte_order="little")
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert set(pool.map(lambda _: encode_utf8_bytes_258_v1(
            "\x00\U0001f642", insert_bos=True, insert_eos=True), range(64))) == {token_expected}
        assert set(pool.map(lambda _: select_finite_greedy_v1(
            logits, shape=(258,), byte_order="little"), range(64))) == {greedy_expected}

    repo = Path(__file__).resolve().parents[1]
    script = (
        "from relativity_kernel_dsl.model_runtime_tokenizer_v1 import *\n"
        "from relativity_kernel_dsl.model_runtime_greedy_v1 import *\n"
        "import struct,json\n"
        "t=encode_utf8_bytes_258_v1('\\x00\\U0001f642',insert_bos=True,insert_eos=True)\n"
        "v=[-9.0]*258;v[11]=v[12]=2.0\n"
        "g=select_finite_greedy_v1(struct.pack('<258f',*v),shape=(258,),byte_order='little')\n"
        "print(json.dumps([list(t.tokens),t.source_utf8_sha256,g.selected_token_id,list(g.tie_token_ids),g.logits_sha256]))\n"
    )
    expected_line = json.dumps([
        list(token_expected.tokens), token_expected.source_utf8_sha256,
        greedy_expected.selected_token_id, list(greedy_expected.tie_token_ids),
        greedy_expected.logits_sha256,
    ]) + "\n"
    outputs = []
    for seed in ("1", "777"):
        env = os.environ.copy(); env["PYTHONHASHSEED"] = seed; env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(repo / "src")
        outputs.append(subprocess.run([sys.executable, "-c", script], cwd=repo, env=env,
                                      check=True, capture_output=True, text=True).stdout)
    assert outputs == [expected_line, expected_line]


def test_slice3_diagnostics_are_exact_and_failures_expose_no_partial_result():
    assert ModelTokenizerDiagnosticV1("MR008", "x").code == "MR008"
    assert ModelGreedyDiagnosticV1("MR009", "x").code == "MR009"
    assert tokenizer_code(lambda: decode_utf8_bytes_258_v1((255,), strip_bos=False,
                                                           stop_at_eos=False)) == "MR008"
    poisoned = bytearray(logits_bytes()); poisoned[:4] = (0x7FC00000).to_bytes(4, "little")
    assert greedy_code(lambda: select_finite_greedy_v1(bytes(poisoned), shape=(258,),
                                                       byte_order="little")) == "MR009"


def test_slice3_sources_are_stdlib_standalone_and_do_not_modify_package_or_runtime_surface():
    repo = Path(__file__).resolve().parents[1]
    for name in ("model_runtime_tokenizer_v1.py", "model_runtime_greedy_v1.py"):
        source = (repo / "src" / "relativity_kernel_dsl" / name).read_text("utf-8")
        lowered = source.lower()
        for forbidden in ("numpy", "torch", "transformers", "mlx", "random", "model_runtime_package", "model_runtime_registry", "provider", "session"):
            assert forbidden not in lowered
    package_root = (repo / "src" / "relativity_kernel_dsl" / "__init__.py").read_text("utf-8")
    assert "model_runtime_tokenizer_v1" not in package_root
    assert "model_runtime_greedy_v1" not in package_root
