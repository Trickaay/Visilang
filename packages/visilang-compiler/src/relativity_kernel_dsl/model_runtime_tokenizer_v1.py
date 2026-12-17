"""Exact standalone UTF-8 byte tokenizer for ModelRuntime-v1 Slice 3."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

BOS_TOKEN_ID_V1 = 256
EOS_TOKEN_ID_V1 = 257
VOCAB_SIZE_V1 = 258
MAX_CONTEXT_TOKENS_V1 = 8


@dataclass(frozen=True, slots=True)
class TokenizerDescriptorV1:
    tokenizer_id: str
    byte_token_ids: tuple[int, int]
    bos_token_id: int
    eos_token_id: int
    vocab_size: int
    strict_utf8: bool
    normalization: str


@dataclass(frozen=True, slots=True)
class ModelTokenizerDiagnosticV1:
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class TokenizationEvidenceV1:
    source_utf8_bytes: bytes
    source_utf8_sha256: str
    tokens: tuple[int, ...]
    insert_bos: bool
    insert_eos: bool
    tokenizer_descriptor_sha256: str


@dataclass(frozen=True, slots=True)
class DecodedUtf8BytesV1:
    text: str
    tokens: tuple[int, ...]
    strip_bos: bool
    stop_at_eos: bool
    consumed_token_count: int
    tokenizer_descriptor_sha256: str


class ModelTokenizerErrorV1(ValueError):
    """Fail-closed tokenizer rejection with no partial value."""

    def __init__(self, code: str, message: str):
        self.diagnostics = (ModelTokenizerDiagnosticV1(code, message),)
        self.value = None
        super().__init__(f"{code}: {message}")


def tokenizer_descriptor_v1() -> TokenizerDescriptorV1:
    """Return the one closed tokenizer descriptor as a fresh immutable value."""
    return TokenizerDescriptorV1(
        "utf8_bytes_258_v1", (0, 255), BOS_TOKEN_ID_V1, EOS_TOKEN_ID_V1,
        VOCAB_SIZE_V1, True, "NONE",
    )


def tokenizer_descriptor_bytes_v1() -> bytes:
    """Canonical bytes binding every descriptor semantic, including the budget."""
    descriptor = tokenizer_descriptor_v1()
    plain = {
        "bos_token_id": descriptor.bos_token_id,
        "byte_token_ids": list(descriptor.byte_token_ids),
        "eos_token_id": descriptor.eos_token_id,
        "normalization": descriptor.normalization,
        "strict_utf8": descriptor.strict_utf8,
        "tokenizer_id": descriptor.tokenizer_id,
        "vocab_size": descriptor.vocab_size,
    }
    return json.dumps(plain, ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii")


TOKENIZER_DESCRIPTOR_SHA256_V1 = hashlib.sha256(tokenizer_descriptor_bytes_v1()).hexdigest()


def _fail(code: str, message: str) -> None:
    raise ModelTokenizerErrorV1(code, message)


def encode_utf8_bytes_258_v1(text: object, *, insert_bos: object,
                              insert_eos: object) -> TokenizationEvidenceV1:
    """Encode an exact ``str`` to raw strict UTF-8 byte IDs without truncation."""
    if type(text) is not str or type(insert_bos) is not bool or type(insert_eos) is not bool:
        _fail("MR001", "text and special-token policies require exact types")
    assert type(text) is str and type(insert_bos) is bool and type(insert_eos) is bool
    try:
        encoded = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError:
        _fail("MR008", "text is not encodable as strict UTF-8")
    tokens = ((BOS_TOKEN_ID_V1,) if insert_bos else ()) + tuple(encoded) + (
        (EOS_TOKEN_ID_V1,) if insert_eos else ())
    if len(tokens) > MAX_CONTEXT_TOKENS_V1:
        _fail("MR007", "resulting token sequence exceeds context budget")
    owned = bytes(bytearray(encoded))
    return TokenizationEvidenceV1(
        owned, hashlib.sha256(owned).hexdigest(), tokens, insert_bos, insert_eos,
        TOKENIZER_DESCRIPTOR_SHA256_V1,
    )


def decode_utf8_bytes_258_v1(tokens: object, *, strip_bos: object,
                              stop_at_eos: object) -> DecodedUtf8BytesV1:
    """Decode exact token tuples under explicit, fail-closed special policies."""
    if type(tokens) is not tuple or type(strip_bos) is not bool or type(stop_at_eos) is not bool:
        _fail("MR001", "tokens and decode policies require exact immutable types")
    assert type(tokens) is tuple and type(strip_bos) is bool and type(stop_at_eos) is bool
    if len(tokens) > MAX_CONTEXT_TOKENS_V1:
        _fail("MR007", "token sequence exceeds context budget")
    if any(type(token) is not int or token < 0 or token >= VOCAB_SIZE_V1 for token in tokens):
        _fail("MR001", "tokens must be exact non-bool integers in vocabulary range")

    bos_positions = tuple(index for index, token in enumerate(tokens) if token == BOS_TOKEN_ID_V1)
    if bos_positions:
        if bos_positions != (0,) or not strip_bos:
            _fail("MR008", "BOS is permitted once at index zero only when stripping it")
        start = 1
    else:
        start = 0

    eos_positions = tuple(index for index, token in enumerate(tokens) if token == EOS_TOKEN_ID_V1)
    if eos_positions:
        if not stop_at_eos:
            _fail("MR008", "EOS requires the explicit stop policy")
        if eos_positions != (len(tokens) - 1,):
            _fail("MR008", "EOS must be unique and final; trailing tokens are forbidden")
        end = len(tokens) - 1
    else:
        end = len(tokens)

    raw = bytes(tokens[start:end])
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        _fail("MR008", "byte-token sequence is not complete strict UTF-8")
    owned_tokens = tuple(list(tokens))
    return DecodedUtf8BytesV1(
        text, owned_tokens, strip_bos, stop_at_eos, len(tokens),
        TOKENIZER_DESCRIPTOR_SHA256_V1,
    )
