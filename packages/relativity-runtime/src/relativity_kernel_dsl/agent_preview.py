"""Versioned, stdlib-only evidence selector boundary; no provider runs on load.

Providers are trusted application adapters. They must use CallContext for every
actual attempt and must not retry behind it. Only stateless selection providers
are admitted here; ToolSpec is a declaration, not executable authority.
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field, fields, replace
import json
import math
import threading
import time
import uuid
import types
from typing import get_args, get_origin, get_type_hints


@dataclass(frozen=True)
class Diagnostic:
    code: str
    message: str

    def __post_init__(self):
        # Avoid recursive ContractError construction when diagnostics themselves
        # are malformed by using a plain ValueError at this leaf.
        if type(self.code) is not str or not self.code or type(self.message) is not str or not self.message:
            raise ValueError("diagnostic code and message must be nonempty strings")
        try:
            self.code.encode("utf-8")
            self.message.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("diagnostics must contain valid Unicode") from exc


class ContractError(ValueError):
    def __init__(self, code: str, message: str):
        self.diagnostic = Diagnostic(code, message)
        super().__init__(f"{code}: {message}")


def _require(condition, code, message):
    if not condition:
        raise ContractError(code, message)


def _text(value, name, *, empty=False):
    _require(type(value) is str and (empty or bool(value)), "SCHEMA", f"{name} must be a string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ContractError("SCHEMA", f"{name} must contain valid Unicode") from exc


def _strings(value, name):
    _require(type(value) is tuple, "SCHEMA", f"{name} must be a tuple")
    for item in value:
        _text(item, name)
    _require(len(set(value)) == len(value), "DUPLICATE_ID", f"{name} contains duplicates")


def _integer(value, name, minimum=0, maximum=None):
    _require(type(value) is int and value >= minimum and (maximum is None or value <= maximum),
             "SCHEMA", f"{name} must be an integer in [{minimum}, {maximum}]")


def _finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _load(text):
    def pairs(items):
        result = {}
        for key, value in items:
            _require(key not in result, "SCHEMA", f"duplicate JSON key: {key}")
            result[key] = value
        return result
    try:
        return json.loads(text, object_pairs_hook=pairs,
                          parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
    except (TypeError, ValueError, RecursionError) as exc:
        if isinstance(exc, ContractError):
            raise
        raise ContractError("SCHEMA", "expected strict JSON") from exc


def _keys(value, names):
    _require(type(value) is dict and set(value) == set(names), "SCHEMA", f"expected fields: {', '.join(names)}")


@dataclass(frozen=True)
class Signature:
    """The initial version deliberately admits one signature, not arbitrary code."""
    name: str = "select_evidence_v1"
    inputs: tuple[tuple[str, str], ...] = (
        ("question", "str"), ("obligations", "list[str]"),
        ("eligible_candidates", "list[evidence]"), ("budget", "object"))
    outputs: tuple[tuple[str, str], ...] = (
        ("selected_source_ids", "list[str]"), ("missing_evidence", "list[str]"))

    def __post_init__(self):
        _require(self.name == "select_evidence_v1" and self.inputs == type(self).__dataclass_fields__["inputs"].default
                 and self.outputs == type(self).__dataclass_fields__["outputs"].default,
                 "UNSUPPORTED_SIGNATURE", "only select_evidence_v1 is supported")


@dataclass(frozen=True)
class EvidenceItem:
    source_id: str
    text: str

    def __post_init__(self):
        _text(self.source_id, "source_id")
        _text(self.text, "text", empty=True)


@dataclass(frozen=True)
class SelectionRequest:
    question: str
    obligations: tuple[str, ...]
    candidates: tuple[EvidenceItem, ...]
    max_records: int = 4
    max_bytes: int = 4096

    def __post_init__(self):
        _text(self.question, "question")
        _strings(self.obligations, "obligations")
        _require(type(self.candidates) is tuple and all(type(c) is EvidenceItem for c in self.candidates),
                 "SCHEMA", "candidates must be a tuple of EvidenceItem")
        _strings(tuple(c.source_id for c in self.candidates), "candidate IDs")
        _integer(self.max_records, "max_records", maximum=4)
        _integer(self.max_bytes, "max_bytes", maximum=4096)

    def to_json(self):
        return _json(asdict(self))


@dataclass(frozen=True)
class Selection:
    selected_source_ids: tuple[str, ...]
    missing_evidence: tuple[str, ...]

    def __post_init__(self):
        _strings(self.selected_source_ids, "selected_source_ids")
        _strings(self.missing_evidence, "missing_evidence")

    def to_json(self):
        return _json(asdict(self))

    @classmethod
    def from_json(cls, text):
        value = _load(text)
        _keys(value, ("selected_source_ids", "missing_evidence"))
        _require(all(type(v) is list for v in value.values()), "SCHEMA", "selection fields must be lists")
        return cls(tuple(value["selected_source_ids"]), tuple(value["missing_evidence"]))


@dataclass(frozen=True)
class CallBudget:
    max_attempts: int = 1
    timeout_s: float = 30.0
    max_output_bytes: int = 4096
    max_input_bytes: int = 65536

    def __post_init__(self):
        _integer(self.max_attempts, "max_attempts", maximum=100)
        _integer(self.max_output_bytes, "max_output_bytes", minimum=1, maximum=1048576)
        _integer(self.max_input_bytes, "max_input_bytes", minimum=1, maximum=1048576)
        _require(type(self.timeout_s) in (int, float) and 0 < self.timeout_s <= 3600
                 and math.isfinite(self.timeout_s), "SCHEMA", "timeout_s must be finite and in (0, 3600]")


@dataclass(frozen=True)
class ProviderCapability:
    provider_id: str
    model_revision: str
    supports_async: bool = False
    stateful: bool = False

    def __post_init__(self):
        _text(self.provider_id, "provider_id")
        _text(self.model_revision, "model_revision")
        _require(type(self.supports_async) is bool and type(self.stateful) is bool,
                 "SCHEMA", "provider flags must be bool")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    side_effect: str = "none"
    schema: str = "relativity.tool-spec/v1"

    def __post_init__(self):
        _text(self.name, "tool name")
        _text(self.description, "tool description")
        _require(self.side_effect in ("none", "stateful") and self.schema == "relativity.tool-spec/v1",
                 "SCHEMA", "invalid tool specification")


@dataclass(frozen=True)
class ProviderResponse:
    content: str
    model_revision: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str = "unknown"
    cache_hit: bool = False
    settings: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        _text(self.content, "content", empty=True)
        _text(self.model_revision, "model_revision")
        _text(self.finish_reason, "finish_reason")
        for name in ("input_tokens", "output_tokens"):
            if getattr(self, name) is not None:
                _integer(getattr(self, name), name)
        _require(type(self.cache_hit) is bool, "SCHEMA", "cache_hit must be bool")
        _require(type(self.settings) is tuple, "SCHEMA", "settings must be a tuple")
        for pair in self.settings:
            _require(type(pair) is tuple and len(pair) == 2, "SCHEMA", "invalid setting pair")
            _text(pair[0], "setting name")
            _text(pair[1], "setting value", empty=True)


@dataclass(frozen=True)
class AttemptTrace:
    attempt_id: str
    outcome: str
    elapsed_s: float
    provider_id: str
    model_revision: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    finish_reason: str = "unknown"
    cache_hit: bool = False
    settings: tuple[tuple[str, str], ...] = ()

    def __post_init__(self):
        _text(self.attempt_id, "attempt_id")
        _require(self.outcome in ("in_progress", "completed", "failed", "timeout", "cancelled"),
                 "SCHEMA", "unknown attempt outcome")
        _require(_finite_number(self.elapsed_s) and self.elapsed_s >= 0,
                 "SCHEMA", "elapsed_s must be finite and nonnegative")
        _text(self.provider_id, "provider_id")
        ProviderResponse("", self.model_revision, self.input_tokens, self.output_tokens,
                         self.finish_reason, self.cache_hit, self.settings)


class CallContext:
    """One invocation's attempt ledger. No retries; timeout is total wall time.

    Synchronous calls must enforce transport timeouts themselves. This boundary
    detects a late return but cannot interrupt arbitrary synchronous Python.
    Async cancellation propagates after the attempt is recorded.
    """
    def __init__(self, budget, capability, cancellation=None):
        self.budget = budget
        self.capability = capability
        self.cancellation = cancellation
        self.deadline = time.monotonic() + budget.timeout_s
        self.trace = []
        self._count = 0
        self._lock = threading.Lock()

    def check(self):
        _require(not (self.cancellation and self.cancellation.is_set()), "CANCELLED", "selection cancelled")
        _require(time.monotonic() < self.deadline, "TIMEOUT", "selection deadline exceeded")

    def _begin(self):
        self.check()
        with self._lock:
            _require(self._count < self.budget.max_attempts, "CALL_BUDGET", "provider attempt budget exhausted")
            self._count += 1
            attempt_id = str(uuid.uuid4())
            self.trace.append(AttemptTrace(attempt_id, "in_progress", 0,
                                          self.capability.provider_id, self.capability.model_revision))
            return len(self.trace) - 1, time.monotonic()

    def _finish(self, index, start, outcome):
        self.trace[index] = replace(self.trace[index], outcome=outcome, elapsed_s=time.monotonic() - start)

    def metadata(self, response):
        _require(type(response) is ProviderResponse and bool(self.trace), "SCHEMA", "metadata requires an attempt")
        self.trace[-1] = replace(self.trace[-1], model_revision=response.model_revision,
            input_tokens=response.input_tokens, output_tokens=response.output_tokens,
            finish_reason=response.finish_reason, cache_hit=response.cache_hit, settings=response.settings)

    def call(self, fn):
        index, start = self._begin()
        try:
            result = fn()
            self.check()
        except BaseException as exc:
            outcome = exc.diagnostic.code.lower() if isinstance(exc, ContractError) and exc.diagnostic.code in ("TIMEOUT", "CANCELLED") else "failed"
            self._finish(index, start, outcome)
            raise
        self._finish(index, start, "completed")
        return result

    async def acall(self, fn):
        index, start = self._begin()
        try:
            result = await asyncio.wait_for(fn(), timeout=max(0, self.deadline - time.monotonic()))
            self.check()
        except asyncio.CancelledError:
            self._finish(index, start, "timeout" if time.monotonic() >= self.deadline else "cancelled")
            raise
        except TimeoutError as exc:
            self._finish(index, start, "timeout")
            raise ContractError("TIMEOUT", "selection deadline exceeded") from exc
        except BaseException as exc:
            outcome = exc.diagnostic.code.lower() if isinstance(exc, ContractError) and exc.diagnostic.code in ("TIMEOUT", "CANCELLED") else "failed"
            self._finish(index, start, outcome)
            raise
        self._finish(index, start, "completed")
        return result


@dataclass(frozen=True)
class AgentProgram:
    schema: str = "relativity.agent-program/v1"
    signature: Signature = field(default_factory=Signature)
    budget: CallBudget = field(default_factory=CallBudget)

    def __post_init__(self):
        _require(self.schema == "relativity.agent-program/v1" and type(self.signature) is Signature
                 and type(self.budget) is CallBudget, "SCHEMA", "invalid agent program")

    def to_json(self):
        return _json(asdict(self))

    @classmethod
    def from_json(cls, text):
        value = _load(text)
        _keys(value, ("schema", "signature", "budget"))
        sig = value["signature"]
        _keys(sig, ("name", "inputs", "outputs"))
        _keys(value["budget"], ("max_attempts", "timeout_s", "max_output_bytes", "max_input_bytes"))
        for name in ("inputs", "outputs"):
            _require(type(sig[name]) is list and all(type(x) is list and len(x) == 2 for x in sig[name]),
                     "SCHEMA", "signature fields must be name/type pairs")
        return cls(value["schema"], Signature(sig["name"], tuple(map(tuple, sig["inputs"])),
                   tuple(map(tuple, sig["outputs"]))), CallBudget(**value["budget"]))


@dataclass(frozen=True)
class AnswerResult:
    """Reader result declaration; citation membership does not prove correctness."""
    status: str
    answer: str
    source_ids: tuple[str, ...]
    missing_evidence: tuple[str, ...]
    schema: str = "relativity.answer/v1"

    def __post_init__(self):
        _require(self.status in ("answer", "conflict", "insufficient_evidence", "operational_failure")
                 and self.schema == "relativity.answer/v1", "SCHEMA", "invalid answer status/schema")
        _text(self.answer, "answer", empty=True)
        _strings(self.source_ids, "source_ids")
        _strings(self.missing_evidence, "missing_evidence")

    def validate_citations(self, eligible_ids):
        _require(set(self.source_ids) <= set(eligible_ids), "INELIGIBLE_SOURCE", "answer cites ineligible IDs")


@dataclass(frozen=True)
class SelectionResult:
    status: str
    selection: Selection | None
    evidence: tuple[EvidenceItem, ...]
    trace: tuple[AttemptTrace, ...]
    diagnostic: Diagnostic | None
    input_bytes: int
    candidate_text_bytes: int
    evidence_bytes: int
    elapsed_s: float
    schema: str = "relativity.selection-result/v1"

    def __post_init__(self):
        _require(self.schema == "relativity.selection-result/v1", "SCHEMA", "invalid selection result schema")
        _require(type(self.evidence) is tuple and all(type(x) is EvidenceItem for x in self.evidence),
                 "SCHEMA", "invalid result evidence")
        _require(type(self.trace) is tuple and all(type(x) is AttemptTrace for x in self.trace),
                 "SCHEMA", "invalid attempt trace")
        for name in ("input_bytes", "candidate_text_bytes", "evidence_bytes"):
            _integer(getattr(self, name), name)
        _require(_finite_number(self.elapsed_s) and self.elapsed_s >= 0,
                 "SCHEMA", "elapsed_s must be finite and nonnegative")
        _require(self.evidence_bytes == sum(len(x.text.encode("utf-8")) for x in self.evidence)
                 and self.input_bytes >= self.candidate_text_bytes >= self.evidence_bytes,
                 "SCHEMA", "inconsistent result byte counts")
        if self.status == "operational_failure":
            _require(type(self.diagnostic) is Diagnostic and self.selection is None and not self.evidence,
                     "SCHEMA", "failure must contain a diagnostic and no admitted evidence")
        else:
            _require(type(self.selection) is Selection and self.diagnostic is None, "SCHEMA", "result needs a selection")
            _require(self.status == ("insufficient_evidence" if self.selection.missing_evidence else "selected")
                     and tuple(x.source_id for x in self.evidence) == self.selection.selected_source_ids,
                     "SCHEMA", "inconsistent result status/evidence")

    def to_json(self):
        return _json(asdict(self))


def _prepare(program, request, provider, cancellation, async_mode=False):
    _require(type(program) is AgentProgram and type(request) is SelectionRequest, "SCHEMA", "invalid program/request")
    cap = provider.capability
    _require(type(cap) is ProviderCapability, "SCHEMA", "provider must declare capabilities")
    _require(not cap.stateful, "STATEFUL_PROVIDER", "selection cannot use a stateful provider; no implicit retry or mutation")
    _require(not async_mode or cap.supports_async, "ASYNC_UNAVAILABLE", "provider has no async implementation")
    return CallContext(program.budget, cap, cancellation)


def _validate_response(response, request, context):
    _require(type(response) is ProviderResponse, "SCHEMA", "provider must return ProviderResponse")
    _require(bool(context.trace), "UNMETERED_PROVIDER", "provider did not record an attempt")
    context.metadata(response)
    _require(not response.cache_hit, "CACHE_DISABLED", "cached responses are not admitted in this preview")
    _require(len(response.content.encode("utf-8")) <= context.budget.max_output_bytes,
             "OUTPUT_BUDGET", "provider output exceeds byte cap")
    selection = Selection.from_json(response.content)
    sources = {item.source_id: item for item in request.candidates}
    _require(set(selection.selected_source_ids) <= set(sources), "INELIGIBLE_SOURCE", "selected IDs must be eligible")
    _require(set(selection.missing_evidence) <= set(request.obligations), "UNKNOWN_OBLIGATION", "missing evidence must name an obligation")
    _require(bool(selection.selected_source_ids or selection.missing_evidence), "EMPTY_SELECTION", "empty selection must explain missing evidence")
    evidence = tuple(sources[source_id] for source_id in selection.selected_source_ids)
    _require(len(evidence) <= request.max_records and sum(len(x.text.encode("utf-8")) for x in evidence) <= request.max_bytes,
             "EVIDENCE_BUDGET", "selection exceeds record or UTF-8 source-text byte cap")
    return selection, evidence


def _result(request, context, start, selection=None, evidence=(), diagnostic=None):
    return SelectionResult("operational_failure" if diagnostic else
        "insufficient_evidence" if selection.missing_evidence else "selected",
        selection, evidence, tuple(context.trace), diagnostic,
        len(request.to_json().encode("utf-8")), sum(len(x.text.encode("utf-8")) for x in request.candidates),
        sum(len(x.text.encode("utf-8")) for x in evidence), time.monotonic() - start)


def _check_input(request, context):
    context.check()
    _require(len(request.to_json().encode("utf-8")) <= context.budget.max_input_bytes,
             "INPUT_BUDGET", "serialized selector input exceeds byte cap")


def run(program, request, provider, *, cancellation=None):
    context = _prepare(program, request, provider, cancellation)
    start = time.monotonic()
    try:
        _check_input(request, context)
        response = provider.complete(request, context)
        context.check()
        selection, evidence = _validate_response(response, request, context)
        return _result(request, context, start, selection, evidence)
    except Exception as exc:
        diagnostic = exc.diagnostic if isinstance(exc, ContractError) else Diagnostic(
            "PROVIDER_FAILURE", f"provider failed ({type(exc).__name__}); no retry was attempted")
        return _result(request, context, start, diagnostic=diagnostic)


async def arun(program, request, provider, *, cancellation=None):
    context = _prepare(program, request, provider, cancellation, async_mode=True)
    start = time.monotonic()
    try:
        _check_input(request, context)
        async def invoke():
            task = asyncio.create_task(provider.acomplete(request, context))
            try:
                if cancellation is None:
                    return await task
                while not task.done():
                    context.check()
                    await asyncio.wait((task,), timeout=min(0.01, max(0, context.deadline - time.monotonic())))
                return await task
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
        response = await asyncio.wait_for(invoke(),
                                          timeout=max(0, context.deadline - time.monotonic()))
        context.check()
        selection, evidence = _validate_response(response, request, context)
        return _result(request, context, start, selection, evidence)
    except asyncio.CancelledError as exc:
        # Normal task cancellation is preserved, with an inspectable immutable ledger.
        exc.selection_result = _result(request, context, start, diagnostic=Diagnostic("CANCELLED", "selection cancelled"))
        raise
    except Exception as exc:
        diagnostic = exc.diagnostic if isinstance(exc, ContractError) else Diagnostic(
            "TIMEOUT" if isinstance(exc, TimeoutError) else "PROVIDER_FAILURE",
            "selection deadline exceeded" if isinstance(exc, TimeoutError) else
            f"provider failed ({type(exc).__name__}); no retry was attempted")
        return _result(request, context, start, diagnostic=diagnostic)


class MockProvider:
    capability = ProviderCapability("deterministic-mock", "fixture-v1", supports_async=True)

    def __init__(self, selection):
        self.content = selection.to_json() if type(selection) is Selection else selection
        _text(self.content, "mock content", empty=True)
        self.calls = 0

    def _response(self):
        self.calls += 1
        return ProviderResponse(self.content, "fixture-v1", finish_reason="stop")

    def complete(self, request, context):
        return context.call(self._response)

    async def acomplete(self, request, context):
        async def invoke():
            return self._response()
        return await context.acall(invoke)


# Closed record registry: loading data never imports a class named by that data.
_RECORDS = {cls.__name__: cls for cls in (
    Diagnostic, Signature, EvidenceItem, SelectionRequest, Selection, CallBudget,
    ProviderCapability, ToolSpec, ProviderResponse, AttemptTrace, AgentProgram,
    AnswerResult, SelectionResult,
)}


def encode_record(record) -> str:
    """Canonical versioned JSON for the closed preview record vocabulary."""
    _require(type(record) in _RECORDS.values(), "SCHEMA", "unsupported record type")
    return _json({"schema": "relativity.agent-record/v1", "kind": type(record).__name__, "value": asdict(record)})


def _decode_value(annotation, value):
    if annotation in _RECORDS.values():
        _keys(value, tuple(f.name for f in fields(annotation)))
        hints = get_type_hints(annotation)
        return annotation(**{k: _decode_value(hints[k], v) for k, v in value.items()})
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is types.UnionType:
        if value is None and type(None) in args:
            return None
        return _decode_value(next(a for a in args if a is not type(None)), value)
    if origin is tuple:
        _require(type(value) is list, "SCHEMA", "expected a JSON array")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_decode_value(args[0], item) for item in value)
        _require(len(value) == len(args), "SCHEMA", "wrong tuple length")
        return tuple(_decode_value(a, item) for a, item in zip(args, value))
    _require(type(value) is annotation or annotation is float and type(value) is int,
             "SCHEMA", f"invalid {annotation.__name__} field")
    if annotation is float:
        _require(_finite_number(value), "SCHEMA", "nonfinite number")
    return value


def decode_record(text: str):
    """Load a known record without code execution, provider calls or credentials."""
    _text(text, "record JSON")
    _require(len(text.encode("utf-8")) <= 1048576, "SCHEMA", "record exceeds one MiB")
    value = _load(text)
    _keys(value, ("schema", "kind", "value"))
    _require(value["schema"] == "relativity.agent-record/v1" and type(value["kind"]) is str
             and value["kind"] in _RECORDS, "SCHEMA", "unknown record schema/kind")
    try:
        return _decode_value(_RECORDS[value["kind"]], value["value"])
    except (TypeError, ValueError, RecursionError) as exc:
        if isinstance(exc, ContractError):
            raise
        raise ContractError("SCHEMA", "invalid record structure") from exc
