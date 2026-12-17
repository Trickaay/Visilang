"""Optional DSPy 3.4.1 evidence selector, separate from numerical runtimes.

The engines here are stateless text-provider boundaries. They do not execute
tools or qualify ModelRuntime. Importing this module does not import DSPy.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import inspect
import json
import math
import time

from .agent_preview import ContractError, ProviderCapability, ProviderResponse, Selection


DSPY_VERSION = "3.4.1"
DEFAULT_INSTRUCTION = (
    "Select source IDs from eligible_candidates to cover the question and obligations. "
    "Respect max_records and max_bytes. Return only original source IDs and a list "
    "of missing evidence obligations. Do not invent source text or source IDs."
)


def _dspy():
    try:
        version = importlib.metadata.version("dspy")
    except importlib.metadata.PackageNotFoundError as exc:
        raise ImportError("Install relativity-kernel-dsl[dspy] to use the DSPy bridge") from exc
    if version != DSPY_VERSION:
        raise ImportError(f"DSPy bridge requires dspy=={DSPY_VERSION}; found {version}")
    import dspy
    return dspy


def _text(value, field):
    if type(value) is not str or not value.strip() or len(value.encode("utf-8")) > 16384:
        raise ValueError(f"{field} must be nonempty text of at most 16384 UTF-8 bytes")


def _preserve_contract_error(error):
    """DSPy wraps engine exceptions; retain this application's diagnostic."""
    current, seen = error, set()
    while current is not None and id(current) not in seen:
        if isinstance(current, ContractError):
            raise current from None
        seen.add(id(current))
        current = current.__cause__
    raise error


@dataclass(frozen=True)
class BridgeConfig:
    """Safe declaration only; credentials are resolved at explicit execution."""

    model: str
    model_revision: str
    instruction: str = DEFAULT_INSTRUCTION
    max_tokens: int = 512
    temperature: float = 0.0
    timeout_seconds: float = 30.0

    def __post_init__(self):
        for name in ("model", "model_revision", "instruction"):
            _text(getattr(self, name), name)
        if type(self.max_tokens) is not int or not 1 <= self.max_tokens <= 8192:
            raise ValueError("max_tokens must be an integer in [1, 8192]")
        if type(self.temperature) not in (float, int) or not 0 <= self.temperature <= 2 or not math.isfinite(self.temperature):
            raise ValueError("temperature must be finite and in [0, 2]")
        if type(self.timeout_seconds) not in (float, int) or not 0 < self.timeout_seconds <= 300 or not math.isfinite(self.timeout_seconds):
            raise ValueError("timeout_seconds must be finite and in (0, 300]")

    def to_json(self):
        return json.dumps({"schema": "relativity.dspy-selector/v1", **self.__dict__},
                          sort_keys=True, separators=(",", ":"), ensure_ascii=False)

    @classmethod
    def from_json(cls, text):
        if type(text) is not str or len(text.encode("utf-8")) > 65536:
            raise ValueError("bridge declaration must be at most 65536 UTF-8 bytes")
        def unique(items):
            result = {}
            for key, value in items:
                if key in result:
                    raise ValueError(f"duplicate declaration field: {key}")
                result[key] = value
            return result
        data = json.loads(text, object_pairs_hook=unique)
        expected = {"schema", "model", "model_revision", "instruction", "max_tokens", "temperature", "timeout_seconds"}
        if type(data) is not dict or set(data) != expected or data.pop("schema") != "relativity.dspy-selector/v1":
            raise ValueError("invalid DSPy selector declaration schema or fields")
        return cls(**data)


class DSPySelector:
    """Caller-owned, stateless selector using explicit per-call DSPy settings.

    Supply separate sync and async engines for an in-process provider. Without
    engines, only an explicit openai/ or anthropic/ model is accepted. Native
    lm15 owns that HTTP transport; retries and response caching are disabled.
    No provider calls occur during construction. Config serialization never
    serializes an engine, LM, API key, request, response, or live session.
    """

    def __init__(self, config: BridgeConfig, *, engine=None, async_engine=None):
        if type(config) is not BridgeConfig:
            raise TypeError("config must be BridgeConfig")
        if async_engine is not None and engine is None:
            raise ValueError("an async custom engine requires a separate sync engine")
        if engine is not None and (not callable(getattr(engine, "complete", None))
                                   or inspect.iscoroutinefunction(engine.complete)):
            raise ValueError("sync engine must implement a synchronous complete(Request)")
        if async_engine is not None and not inspect.iscoroutinefunction(getattr(async_engine, "complete", None)):
            raise ValueError("async engine must implement async complete(Request)")
        if engine is None and not config.model.startswith(("openai/", "anthropic/")):
            raise ValueError("HTTP model must explicitly name openai/ or anthropic/")
        if engine is None and not config.model.partition("/")[2].strip():
            raise ValueError("HTTP model ID is empty")
        self.config = config
        self.engine = engine
        self.async_engine = async_engine
        self.capability = ProviderCapability(
            provider_id="dspy-custom" if engine is not None else config.model.partition("/")[0],
            model_revision=config.model_revision,
            supports_async=engine is None or async_engine is not None,
            stateful=False,
        )

    def _settings(self, effective_timeout):
        return (("adapter", "ChatAdapter;json_fallback=false"),
                ("dspy", DSPY_VERSION), ("response_cache", "false"),
                ("num_retries", "0"), ("max_tokens", str(self.config.max_tokens)),
                ("temperature", str(self.config.temperature)),
                ("configured_timeout_seconds", str(self.config.timeout_seconds)),
                ("transport_timeout_seconds", str(effective_timeout) if effective_timeout is not None else "custom-engine-owned"),
                ("configured_revision", self.config.model_revision))

    def _response(self, response, content="", effective_timeout=None):
        # The returned provider model is recorded separately from the declared
        # revision; a caller-supplied revision is not an attestation by a server.
        return ProviderResponse(
            content=content, model_revision=response.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            finish_reason=response.finish_reason, cache_hit=False,
            settings=self._settings(effective_timeout),
        )

    def _build(self, context):
        dspy = _dspy()
        owner = self
        responses = []
        transport = None
        effective_timeout = None
        def record(response):
            context.metadata(owner._response(response, effective_timeout=effective_timeout))
            if len(response.message.text.encode("utf-8")) > context.budget.max_output_bytes:
                raise ContractError("OUTPUT_BUDGET", "raw DSPy response exceeds byte cap")
            responses.append(response)
            return response
        engine, async_engine = self.engine, self.async_engine
        if engine is None:
            # Public Request -> Response API only. No direct BaseLM.forward or
            # private engine access. Both layers have zero retries and no cache.
            context.check()
            effective_timeout = min(self.config.timeout_seconds, max(0.001, context.deadline - time.monotonic()))
            import httpx
            transport = dspy.LM(
                self.config.model, engine="lm15", cache=False, num_retries=0,
                # A scalar lm15 timeout leaves connect at its own default.
                # Bound all four transport waits to the remaining call budget.
                timeout=httpx.Timeout(effective_timeout),
                max_tokens=self.config.max_tokens, temperature=self.config.temperature,
            )
            class HTTPEngine:
                def complete(self, request):
                    return transport(request)
            class AsyncHTTPEngine:
                async def complete(self, request):
                    return await transport.acall(request)
            engine, async_engine = HTTPEngine(), AsyncHTTPEngine()

        class CountedEngine:
            def complete(self, request):
                response = context.call(lambda: engine.complete(request))
                return record(response)

        class CountedAsyncEngine:
            async def complete(self, request):
                response = await context.acall(lambda: async_engine.complete(request))
                return record(response)

        class SelectEvidence(dspy.Signature):
            question: str = dspy.InputField()
            obligations: list[str] = dspy.InputField()
            eligible_candidates: list[dict[str, str]] = dspy.InputField()
            max_records: int = dspy.InputField()
            max_bytes: int = dspy.InputField()
            selected_source_ids: list[str] = dspy.OutputField()
            missing_evidence: list[str] = dspy.OutputField()

        signature = SelectEvidence.with_instructions(self.config.instruction)

        class EvidenceModule(dspy.Module):
            def __init__(self):
                super().__init__()
                self.select = dspy.Predict(signature)

            def forward(self, **kwargs):
                return self.select(**kwargs)

            async def aforward(self, **kwargs):
                return await self.select.acall(**kwargs)

        lm = dspy.LM(
            self.config.model, engine=CountedEngine(),
            async_engine=CountedAsyncEngine() if async_engine is not None else None,
            cache=False, num_retries=0,
            max_tokens=self.config.max_tokens, temperature=self.config.temperature,
        )
        return dspy, EvidenceModule(), lm, responses, transport, effective_timeout

    @staticmethod
    def _inputs(request):
        return dict(question=request.question, obligations=list(request.obligations),
                    eligible_candidates=[{"source_id": item.source_id, "text": item.text}
                                         for item in request.candidates],
                    max_records=request.max_records, max_bytes=request.max_bytes)

    def _finish(self, prediction, responses, effective_timeout):
        if not responses:
            raise RuntimeError("DSPy produced a prediction without a recorded provider response")
        selection = Selection(tuple(prediction.selected_source_ids), tuple(prediction.missing_evidence))
        return self._response(responses[-1], selection.to_json(), effective_timeout)

    def complete(self, request, context):
        dspy, module, lm, responses, transport, effective_timeout = self._build(context)
        try:
            with dspy.context(lm=lm, adapter=dspy.ChatAdapter(use_json_adapter_fallback=False)):
                prediction = module(**self._inputs(request))
        except Exception as exc:
            _preserve_contract_error(exc)
        finally:
            if transport is not None:
                transport.close()
        return self._finish(prediction, responses, effective_timeout)

    async def acomplete(self, request, context):
        if not self.capability.supports_async:
            raise ValueError("provider has no explicit async engine")
        dspy, module, lm, responses, transport, effective_timeout = self._build(context)
        try:
            with dspy.context(lm=lm, adapter=dspy.ChatAdapter(use_json_adapter_fallback=False)):
                prediction = await module.acall(**self._inputs(request))
        except Exception as exc:
            _preserve_contract_error(exc)
        finally:
            if transport is not None:
                await transport.aclose()
        return self._finish(prediction, responses, effective_timeout)


class MockSelectionEngine:
    """Deterministic lm15-format mock; not an LM or retrieval quality claim."""

    def __init__(self, selected_source_ids=(), missing_evidence=()):
        self.selection = Selection(tuple(selected_source_ids), tuple(missing_evidence))

    def complete(self, request):
        dspy = _dspy()
        text = ("[[ ## selected_source_ids ## ]]\n" + json.dumps(self.selection.selected_source_ids)
                + "\n[[ ## missing_evidence ## ]]\n" + json.dumps(self.selection.missing_evidence)
                + "\n[[ ## completed ## ]]")
        return dspy.lm15.Response(
            id=None, model=request.model,
            message=dspy.lm15.Message(role="assistant", parts=(dspy.lm15.TextPart(text),)),
            finish_reason="stop", usage=dspy.lm15.Usage(),
        )


class AsyncMockSelectionEngine:
    """Separate native async mock interface; no sync-provider thread wrapper."""

    def __init__(self, selected_source_ids=(), missing_evidence=()):
        self.sync = MockSelectionEngine(selected_source_ids, missing_evidence)

    async def complete(self, request):
        return self.sync.complete(request)
