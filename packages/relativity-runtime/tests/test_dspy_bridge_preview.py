"""Real DSPy parsing against deterministic lm15 engines; no network or keys."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import socket
import threading

import pytest

dspy = pytest.importorskip("dspy")
if dspy.__version__ != "3.4.1":
    pytest.skip("bridge qualified only on DSPy 3.4.1", allow_module_level=True)

from relativity_kernel_dsl.agent_preview import (
    AgentProgram, CallBudget, EvidenceItem, SelectionRequest, arun, run,
)
from relativity_kernel_dsl.dspy_bridge import (
    AsyncMockSelectionEngine, BridgeConfig, DSPySelector, MockSelectionEngine,
)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "true")
    def no_network(*args, **kwargs):
        raise AssertionError("DSPy bridge tests must not use the network")
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "getaddrinfo", no_network)


def request(source_id="s1"):
    return SelectionRequest("Where is the endpoint?", ("endpoint",),
                            (EvidenceItem(source_id, "endpoint: /v1/read"),))


def selector(source_id="s1", *, engine=None, async_engine=None, model="mock/fixture"):
    return DSPySelector(BridgeConfig(model, "fixture-v1"),
                        engine=engine or MockSelectionEngine((source_id,)),
                        async_engine=async_engine)


def test_mock_round_trip_records_actual_attempt_metadata():
    result = run(AgentProgram(), request(), selector())
    assert result.status == "selected", result.diagnostic
    assert result.selection.selected_source_ids == ("s1",)
    assert result.evidence == request().candidates
    assert len(result.trace) == 1
    assert result.trace[0].outcome == "completed"
    assert result.trace[0].model_revision == "mock/fixture"
    assert result.trace[0].input_tokens is None
    assert dict(result.trace[0].settings)["adapter"] == "ChatAdapter;json_fallback=false"
    assert result.trace[0].cache_hit is False


def test_construction_save_load_do_not_call_engine_or_include_engine_state():
    class NeverCalled:
        def complete(self, request):
            raise AssertionError("construction must not execute")
    config = BridgeConfig("mock/fixture", "fixture-v1")
    provider = DSPySelector(config, engine=NeverCalled())
    text = provider.config.to_json()
    assert BridgeConfig.from_json(text).to_json() == text
    assert "engine" not in json.loads(text)
    restored = DSPySelector(BridgeConfig.from_json(text), engine=MockSelectionEngine(("s1",)))
    assert run(AgentProgram(), request(), restored).status == "selected"


@pytest.mark.parametrize("extra", ["api_key", "engine", "session", "__class__"])
def test_saved_config_rejects_credentials_or_executable_fields(extra):
    config = json.loads(BridgeConfig("openai/explicit-model", "explicit-revision").to_json())
    config[extra] = "must-not-be-loaded"
    with pytest.raises(ValueError, match="schema or fields"):
        BridgeConfig.from_json(json.dumps(config))


def test_saved_config_rejects_duplicate_keys_and_nonfinite_settings():
    config = BridgeConfig("openai/explicit-model", "explicit-revision")
    with pytest.raises(ValueError, match="duplicate"):
        BridgeConfig.from_json(config.to_json().replace('"max_tokens":512', '"max_tokens":512,"max_tokens":10'))
    with pytest.raises(ValueError, match="temperature"):
        replace(config, temperature=float("nan"))


def test_invalid_structured_output_fails_without_repair_call():
    class Invalid(MockSelectionEngine):
        calls = 0
        def complete(self, request):
            self.calls += 1
            response = super().complete(request)
            return replace(response, message=dspy.lm15.Message(
                role="assistant", parts=(dspy.lm15.TextPart("not structured output"),)))
    engine = Invalid()
    result = run(AgentProgram(), request(), selector(engine=engine))
    assert result.status == "operational_failure"
    assert len(result.trace) == engine.calls == 1
    assert result.diagnostic.code == "PROVIDER_FAILURE"


def test_ineligible_output_rejected_after_real_dspy_parse():
    result = run(AgentProgram(), request(), selector("invented-source"))
    assert result.diagnostic.code == "INELIGIBLE_SOURCE"
    assert result.evidence == ()


def test_budget_exhaustion_prevents_engine_call():
    class NeverCalled:
        def complete(self, request):
            raise AssertionError("budget must stop before engine")
    result = run(AgentProgram(budget=CallBudget(max_attempts=0)), request(), selector(engine=NeverCalled()))
    assert result.status == "operational_failure"
    assert result.trace == ()
    assert result.diagnostic.code == "CALL_BUDGET"


def test_raw_output_budget_is_enforced_before_parsing():
    class Verbose(MockSelectionEngine):
        def complete(self, request):
            response = super().complete(request)
            return replace(response, message=dspy.lm15.Message(
                role="assistant", parts=(dspy.lm15.TextPart("x" * 5000 + response.message.text),)))
    result = run(AgentProgram(), request(), selector(engine=Verbose(("s1",))))
    assert result.diagnostic.code == "OUTPUT_BUDGET"
    assert len(result.trace) == 1


def test_pre_cancelled_sync_request_does_not_execute():
    cancelled = threading.Event()
    cancelled.set()
    result = run(AgentProgram(), request(), selector(), cancellation=cancelled)
    assert result.diagnostic.code == "CANCELLED"
    assert result.trace == ()


def test_concurrent_sync_settings_are_isolated():
    def execute(index):
        source = f"source-{index}"
        provider = selector(source, model=f"mock/{index}")
        return run(AgentProgram(), request(source), provider)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(execute, range(4)))
    for index, result in enumerate(results):
        assert result.selection.selected_source_ids == (f"source-{index}",), result.diagnostic
        assert result.trace[0].model_revision == f"mock/{index}"


def test_native_async_and_concurrent_settings_are_isolated():
    async def main():
        async def execute(index):
            source = f"source-{index}"
            provider = selector(source, model=f"mock/{index}", async_engine=AsyncMockSelectionEngine((source,)))
            return await arun(AgentProgram(), request(source), provider)
        return await asyncio.gather(*(execute(i) for i in range(4)))
    for index, result in enumerate(asyncio.run(main())):
        assert result.selection.selected_source_ids == (f"source-{index}",), result.diagnostic
        assert result.trace[0].model_revision == f"mock/{index}"


def test_native_async_cancellation_has_attempt_trace():
    async def main():
        entered = asyncio.Event()
        class Waiting:
            async def complete(self, request):
                entered.set()
                await asyncio.Future()
        provider = selector(async_engine=Waiting())
        task = asyncio.create_task(arun(AgentProgram(), request(), provider))
        await asyncio.wait_for(entered.wait(), timeout=5)
        task.cancel()
        try:
            await task
        except asyncio.CancelledError as exc:
            assert exc.selection_result.trace[0].outcome == "cancelled"
            assert len(exc.selection_result.trace) == 1
        else:
            pytest.fail("cancellation was swallowed")
    asyncio.run(main())


def test_native_async_timeout_is_not_retried():
    class Slow:
        calls = 0
        async def complete(self, request):
            self.calls += 1
            await asyncio.sleep(10)
    engine = Slow()
    result = asyncio.run(arun(AgentProgram(budget=CallBudget(timeout_s=0.1)), request(),
                             selector(async_engine=engine)))
    assert result.diagnostic.code == "TIMEOUT"
    assert engine.calls == len(result.trace) == 1
    assert result.trace[0].outcome == "timeout"


@pytest.mark.parametrize("model", ["openai/explicit-model", "anthropic/explicit-model"])
def test_http_provider_construction_is_explicit_and_inert(model):
    provider = DSPySelector(BridgeConfig(model, "caller-supplied-revision"))
    assert provider.capability.provider_id == model.split("/")[0]
    assert provider.capability.supports_async


def test_unknown_http_route_is_rejected_without_execution():
    with pytest.raises(ValueError, match="explicitly"):
        DSPySelector(BridgeConfig("implicit-model", "revision"))


def test_engine_kinds_are_checked_before_execution():
    config = BridgeConfig("mock/fixture", "revision")
    with pytest.raises(ValueError, match="sync engine"):
        DSPySelector(config, engine=AsyncMockSelectionEngine())
    with pytest.raises(ValueError, match="async engine"):
        DSPySelector(config, engine=MockSelectionEngine(), async_engine=MockSelectionEngine())
    with pytest.raises(ValueError, match="separate sync"):
        DSPySelector(config, async_engine=AsyncMockSelectionEngine())


@pytest.mark.parametrize("field", ["temperature", "timeout_seconds"])
def test_giant_integer_settings_fail_with_validation_error(field):
    with pytest.raises(ValueError, match=field.split("_")[0]):
        BridgeConfig("mock/fixture", "revision", **{field: 10 ** 1000})


@pytest.mark.parametrize("provider,model", [("openai", "gpt-4o"), ("anthropic", "claude-sonnet-4-20250514")])
def test_native_http_wire_round_trip_with_fake_transport(monkeypatch, provider, model):
    # This is a transport fixture, not a mock of DSPy's parsing or routing.
    # Pinned DSPy ships these test doubles; production bridge uses public APIs.
    from dspy._vendor.lm15.testing import FakeTransport, FakeResponse
    from dspy._vendor.lm15 import transports
    content = ('[[ ## selected_source_ids ## ]]\n["s1"]\n'
               '[[ ## missing_evidence ## ]]\n[]\n[[ ## completed ## ]]')
    if provider == "openai":
        body = {"id": "fixture", "object": "chat.completion", "created": 0, "model": model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 17, "completion_tokens": 11, "total_tokens": 28}}
        expected_url = "https://api.openai.com/v1/chat/completions"
    else:
        body = {"id": "fixture", "type": "message", "model": model, "role": "assistant",
                "content": [{"type": "text", "text": content}], "stop_reason": "end_turn",
                "stop_sequence": None, "usage": {"input_tokens": 17, "output_tokens": 11}}
        expected_url = "https://api.anthropic.com/v1/messages"
    transport = FakeTransport([FakeResponse(200, json.dumps(body).encode())])
    transport_options = []
    def make_transport(**kwargs):
        transport_options.append(kwargs)
        return transport
    monkeypatch.setattr(transports, "StdlibTransport", make_transport)
    monkeypatch.setenv(provider.upper() + "_API_KEY", "deterministic-local-test-key")
    bridge = DSPySelector(BridgeConfig(f"{provider}/{model}", "declared-revision"))
    result = run(AgentProgram(budget=CallBudget(timeout_s=2)), request(), bridge)
    assert result.status == "selected", result.diagnostic
    assert len(result.trace) == len(transport.requests) == 1
    assert transport.requests[0].url == expected_url
    assert result.trace[0].input_tokens == 17
    assert result.trace[0].output_tokens == 11
    assert result.trace[0].model_revision == model
    wire = json.loads(transport.requests[0].body)
    assert wire["model"] == model
    assert wire.get("max_tokens", wire.get("max_completion_tokens")) == 512
    settings = dict(result.trace[0].settings)
    assert 0 < float(settings["transport_timeout_seconds"]) <= 2
    assert transport_options
    assert all(0 < transport_options[0][f"{part}_timeout"] <= 2
               for part in ("connect", "read", "write", "pool"))


def test_native_http_error_has_one_attempt_and_no_retry(monkeypatch):
    from dspy._vendor.lm15.testing import FakeTransport, FakeResponse
    from dspy._vendor.lm15 import transports
    body = {"error": {"type": "rate_limit_error", "message": "fixture limit", "code": "rate_limit"}}
    transport = FakeTransport([FakeResponse(429, json.dumps(body).encode())])
    monkeypatch.setattr(transports, "StdlibTransport", lambda **kwargs: transport)
    monkeypatch.setenv("OPENAI_API_KEY", "deterministic-local-test-key")
    bridge = DSPySelector(BridgeConfig("openai/gpt-4o", "declared-revision"))
    result = run(AgentProgram(), request(), bridge)
    assert result.status == "operational_failure"
    assert len(result.trace) == len(transport.requests) == 1
    assert result.trace[0].outcome == "failed"
