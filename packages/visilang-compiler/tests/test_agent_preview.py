import asyncio
import json
import threading

import pytest

from relativity_kernel_dsl.agent_preview import (
    AgentProgram, CallBudget, ContractError, EvidenceItem, MockProvider,
    Selection, SelectionRequest, run, arun,
)


def request(**kwargs):
    return SelectionRequest("Who owns it?", ("owner",),
                            (EvidenceItem("a", "owner: Ada"),), **kwargs)


def test_declaration_round_trip_does_not_call_provider():
    provider = MockProvider(Selection(("a",), ()))
    program = AgentProgram()
    assert AgentProgram.from_json(program.to_json()) == program
    assert provider.calls == 0
    result = run(program, request(), provider)
    assert result.selection.selected_source_ids == ("a",)
    assert result.evidence == request().candidates
    assert result.status == "selected"
    assert provider.calls == 1
    assert len(result.trace) == 1


@pytest.mark.parametrize("content,code", [
    ('{"selected_source_ids":["invented"],"missing_evidence":[]}', "INELIGIBLE_SOURCE"),
    ('{"selected_source_ids":["a","a"],"missing_evidence":[]}', "DUPLICATE_ID"),
    ('{"selected_source_ids":["a"],"missing_evidence":[],"text":"forged"}', "SCHEMA"),
    ('{"selected_source_ids":[3],"missing_evidence":[]}', "SCHEMA"),
    ('{"selected_source_ids":[],"missing_evidence":[]}', "EMPTY_SELECTION"),
    ('{"selected_source_ids":[],"selected_source_ids":["a"],"missing_evidence":[]}', "SCHEMA"),
    ('not json', "SCHEMA"),
])
def test_untrusted_output_is_rejected(content, code):
    result = run(AgentProgram(), request(), MockProvider(content))
    assert result.status == "operational_failure"
    assert result.diagnostic.code == code
    assert result.evidence == ()
    assert len(result.trace) == 1


def test_utf8_packing_and_no_mutation():
    req = SelectionRequest("q", ("o",), (EvidenceItem("a", "éé"),), max_bytes=3)
    result = run(AgentProgram(), req, MockProvider(Selection(("a",), ())))
    assert result.diagnostic.code == "EVIDENCE_BUDGET"
    assert req.candidates[0].text == "éé"


def test_call_budget_before_provider_and_candidate_budget():
    provider = MockProvider(Selection(("a",), ()))
    result = run(AgentProgram(budget=CallBudget(max_attempts=0)), request(), provider)
    assert result.diagnostic.code == "CALL_BUDGET"
    assert provider.calls == 0
    result = run(AgentProgram(budget=CallBudget(max_input_bytes=2)), request(), provider)
    assert result.diagnostic.code == "INPUT_BUDGET"
    assert provider.calls == 0


def test_cancel_before_call():
    cancel = threading.Event()
    cancel.set()
    provider = MockProvider(Selection(("a",), ()))
    result = run(AgentProgram(), request(), provider, cancellation=cancel)
    assert result.diagnostic.code == "CANCELLED"
    assert provider.calls == 0


def test_output_size_and_missing_obligation():
    result = run(AgentProgram(budget=CallBudget(max_output_bytes=10)), request(),
                 MockProvider(Selection(("a",), ())))
    assert result.diagnostic.code == "OUTPUT_BUDGET"
    result = run(AgentProgram(), request(), MockProvider(Selection((), ("owner",))))
    assert result.status == "insufficient_evidence"
    result = run(AgentProgram(), request(), MockProvider(Selection((), ("invented",))))
    assert result.diagnostic.code == "UNKNOWN_OBLIGATION"


def test_strict_declaration_and_request_validation():
    state = json.loads(AgentProgram().to_json())
    state["api_key"] = "not allowed"
    with pytest.raises(ContractError):
        AgentProgram.from_json(json.dumps(state))
    with pytest.raises(ContractError):
        CallBudget(timeout_s=float("nan"))
    with pytest.raises(ContractError):
        CallBudget(timeout_s=10**999)
    with pytest.raises(ContractError):
        request(max_records=True)
    with pytest.raises(ContractError):
        SelectionRequest("q", ("x",), (EvidenceItem("a", "1"), EvidenceItem("a", "2")))


def test_async_isolation_and_cancellation():
    async def scenario():
        provider = MockProvider(Selection(("a",), ()))
        results = await asyncio.gather(*(arun(AgentProgram(), request(), provider) for _ in range(2)))
        assert all(r.status == "selected" and len(r.trace) == 1 for r in results)
        assert results[0].trace[0].attempt_id != results[1].trace[0].attempt_id
    asyncio.run(scenario())


def test_record_round_trips_and_citation_membership():
    from relativity_kernel_dsl.agent_preview import (
        AnswerResult, ProviderCapability, ToolSpec, encode_record, decode_record,
    )
    answer = AnswerResult("answer", "Ada", ("a",), ())
    result = run(AgentProgram(), request(), MockProvider(Selection(("a",), ())))
    for record in (request(), AgentProgram(), answer, ProviderCapability("mock", "v1"),
                   ToolSpec("lookup", "Look up an eligible source"), result, result.trace[0]):
        encoded = encode_record(record)
        assert decode_record(encoded) == record
        assert encode_record(decode_record(encoded)) == encoded
    answer.validate_citations(("a",))
    with pytest.raises(ContractError, match="INELIGIBLE_SOURCE"):
        answer.validate_citations(("other",))
    with pytest.raises(ContractError):
        decode_record('{"schema":"relativity.agent-record/v1","kind":"os.system","value":{}}')


def test_no_implicit_retry_and_all_attempts_counted():
    from relativity_kernel_dsl.agent_preview import ProviderResponse
    class Double(MockProvider):
        def complete(self, request, context):
            context.call(self._response)
            return context.call(self._response)
    provider = Double(Selection(("a",), ()))
    result = run(AgentProgram(), request(), provider)
    assert provider.calls == 1
    assert result.diagnostic.code == "CALL_BUDGET"
    assert len(result.trace) == 1
    class Failed(MockProvider):
        def _response(self):
            self.calls += 1
            raise RuntimeError("potentially sensitive provider error")
    provider = Failed("unused")
    result = run(AgentProgram(), request(), provider)
    assert result.diagnostic.code == "PROVIDER_FAILURE"
    assert "sensitive" not in result.to_json()
    assert provider.calls == 1 and result.trace[0].outcome == "failed"


def test_async_timeout_cancellation_and_trace():
    class Blocked(MockProvider):
        async def acomplete(self, request, context):
            async def wait():
                self.calls += 1
                await asyncio.Event().wait()
            return await context.acall(wait)
    async def scenario():
        provider = Blocked("unused")
        result = await arun(AgentProgram(budget=CallBudget(timeout_s=0.01)), request(), provider)
        assert result.diagnostic.code == "TIMEOUT"
        assert provider.calls == 1 and len(result.trace) == 1
        task = asyncio.create_task(arun(AgentProgram(), request(), provider))
        while provider.calls != 2:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError) as caught:
            await task
        assert caught.value.selection_result.trace[0].outcome == "cancelled"
    asyncio.run(scenario())


def test_stateful_provider_rejected_without_call():
    from relativity_kernel_dsl.agent_preview import ProviderCapability
    provider = MockProvider("unused")
    provider.capability = ProviderCapability("stateful", "v1", stateful=True)
    with pytest.raises(ContractError, match="STATEFUL_PROVIDER"):
        run(AgentProgram(), request(), provider)
    assert provider.calls == 0


@pytest.mark.parametrize("field,value", [("outcome", "BANANA"), ("elapsed_s", -2),
                                        ("input_tokens", -5), ("elapsed_s", float("inf")),
                                        ("elapsed_s", 10**999)])
def test_trace_record_rejects_invalid_semantics(field, value):
    from relativity_kernel_dsl.agent_preview import encode_record, decode_record
    result = run(AgentProgram(), request(), MockProvider(Selection(("a",), ())))
    record = json.loads(encode_record(result.trace[0]))
    record["value"][field] = value
    with pytest.raises(ContractError):
        decode_record(json.dumps(record))
    if field == "elapsed_s":
        with pytest.raises(ContractError):
            decode_record(json.dumps(record).replace('Infinity', '1e999'))


@pytest.mark.parametrize("field,value", [("schema", "other-v99"), ("selection", None),
                                        ("evidence_bytes", -1), ("status", "answer"),
                                        ("elapsed_s", 10**999)])
def test_result_record_rejects_invalid_semantics(field, value):
    from relativity_kernel_dsl.agent_preview import encode_record, decode_record
    result = run(AgentProgram(), request(), MockProvider(Selection(("a",), ())))
    record = json.loads(encode_record(result))
    record["value"][field] = value
    with pytest.raises(ContractError):
        decode_record(json.dumps(record))


def test_inflight_event_cancellation_interrupts_async_provider():
    class Blocked(MockProvider):
        async def acomplete(self, request, context):
            async def wait():
                self.calls += 1
                await asyncio.Event().wait()
            return await context.acall(wait)
    async def scenario():
        event = threading.Event()
        provider = Blocked("unused")
        task = asyncio.create_task(arun(AgentProgram(), request(), provider, cancellation=event))
        while not provider.calls:
            await asyncio.sleep(0)
        event.set()
        result = await asyncio.wait_for(task, timeout=1)
        assert result.diagnostic.code == "CANCELLED"
        assert result.trace[0].outcome == "cancelled"
    asyncio.run(scenario())


def test_diagnostic_record_rejects_lone_surrogate():
    from relativity_kernel_dsl.agent_preview import decode_record
    malformed = json.dumps({"schema": "relativity.agent-record/v1", "kind": "Diagnostic",
                            "value": {"code": "BAD", "message": "\ud800"}})
    with pytest.raises(ContractError, match="SCHEMA"):
        decode_record(malformed)
