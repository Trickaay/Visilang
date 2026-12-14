"""Bounded OpenAI trial transport, separate from frozen deterministic fixtures.

Import and construction perform no credential lookup or network access. Only an
explicit propose call can spend a request. No retries, redirects or evaluation.
"""
from __future__ import annotations

import copy
import os
import threading
import time

from . import visilang_proposal as proposals
from .dspy_visilang_proposal import INSTRUCTION, DSPY_VERSION, _dspy, _wrapped_diagnostic
from ._workbench_io import WorkbenchError, digest, dumps, loads, require

MODEL = 'gpt-4.1-mini-2025-04-14'
ENDPOINT = 'https://api.openai.com/v1/chat/completions'
MAX_INPUT_BYTES = 16384
MAX_OUTPUT_TOKENS = 1536
MAX_RESPONSE_BYTES = 65536
RESERVATION_NANODOLLARS = 20000000
INPUT_NANODOLLARS_PER_TOKEN = 400
OUTPUT_NANODOLLARS_PER_TOKEN = 1600
PRICE_SOURCE = 'https://developers.openai.com/api/docs/models/gpt-4.1-mini'
PRICE_CHECKED = '2026-10-31'


def _post(payload, api_key, timeout_seconds):
    """One fixed HTTPS POST; no environment proxy, redirects or transport retry."""
    import httpx
    deadline = time.monotonic() + timeout_seconds
    with httpx.Client(transport=httpx.HTTPTransport(retries=0, trust_env=False), trust_env=False,
                      follow_redirects=False, timeout=httpx.Timeout(timeout_seconds)) as client:
        with client.stream('POST', ENDPOINT, content=payload,
                           headers={'Authorization': 'Bearer ' + api_key,
                                    'Content-Type': 'application/json', 'Accept-Encoding': 'identity'}) as response:
            raw = bytearray()
            for chunk in response.iter_raw():
                require(time.monotonic() < deadline, 'TIMEOUT', 'provider response exceeded deadline')
                require(len(raw) + len(chunk) <= MAX_RESPONSE_BYTES, 'OUTPUT_BUDGET', 'provider response exceeds byte cap')
                raw.extend(chunk)
            require(time.monotonic() < deadline, 'TIMEOUT', 'provider response exceeded deadline')
            return response.status_code, bytes(raw)


class LiveSession:
    """One bounded trial; credentials remain private and are never serialized.

Reservations are not refunded after errors with uncertain remote outcome. A
journal hook must finish before sending; the runner uses exclusive durable files.
This session is host code, not a security sandbox against its own caller.
"""
    def __init__(self, api_key, *, max_calls=8, max_spend_nanodollars=250000000, before_attempt=None):
        require(type(api_key) is str and 16 <= len(api_key) <= 4096
                and api_key.isascii() and not any(c.isspace() for c in api_key),
                'MISSING_CREDENTIAL', 'an explicit provider API key is required')
        require(type(max_calls) is int and 1 <= max_calls <= 8, 'INVALID_BUDGET', 'max_calls must be 1..8')
        require(type(max_spend_nanodollars) is int and RESERVATION_NANODOLLARS <= max_spend_nanodollars <= 250000000,
                'INVALID_BUDGET', 'spend allowance must be between $0.02 and $0.25')
        require(before_attempt is None or callable(before_attempt), 'INVALID_JOURNAL', 'journal hook must be callable')
        self._key = api_key
        self._max_calls, self._max_spend = max_calls, max_spend_nanodollars
        self._before_attempt = before_attempt
        self._attempts = []
        self._halted = False
        self._deadline = time.monotonic() + 600
        self._lock = threading.Lock()

    def summary(self):
        attempts = copy.deepcopy(self._attempts)
        costs = [a['estimated_cost_nanodollars'] for a in attempts]
        return {'scope': 'BOUNDED_LIVE_OPENAI_TRIAL', 'model': MODEL, 'endpoint': ENDPOINT,
                'max_calls': self._max_calls, 'max_spend_nanodollars': self._max_spend,
                'reserved_nanodollars': len(attempts) * RESERVATION_NANODOLLARS,
                'actual_http_attempts': sum(a['http_started'] for a in attempts),
                'estimated_cost_nanodollars': sum(costs) if all(x is not None for x in costs) else None,
                'cost_status': 'USAGE_ESTIMATE_NOT_INVOICE' if all(x is not None for x in costs) else 'UNKNOWN_REMOTE_OUTCOME',
                'price_source': PRICE_SOURCE, 'price_checked': PRICE_CHECKED,
                'halted': self._halted, 'attempts': attempts}

    def _complete(self, wire, dspy, case_deadline):
        require(not wire.tools, 'TOOLS_DISABLED', 'proposal trial cannot invoke tools')
        messages = []
        system = wire.system
        if system is not None:
            if type(system) is not str:
                require(all(type(part) is dspy.lm15.TextPart for part in system), 'REQUEST_FORMAT', 'system must be text')
                system = ''.join(part.text for part in system)
            messages.append({'role': 'system', 'content': system})
        for message in wire.messages:
            require(message.role in ('system', 'user', 'assistant')
                    and all(type(part) is dspy.lm15.TextPart for part in message.parts),
                    'REQUEST_FORMAT', 'only text proposal messages are admitted')
            messages.append({'role': message.role, 'content': message.text})
        require(wire.model == MODEL, 'MODEL_MISMATCH', 'trial model is pinned')
        body = {'model': MODEL, 'messages': messages, 'max_completion_tokens': MAX_OUTPUT_TOKENS,
                'temperature': 0, 'n': 1, 'stream': False, 'store': False}
        payload = dumps(body).encode('utf-8')
        require(len(payload) <= MAX_INPUT_BYTES, 'INPUT_BUDGET', 'formatted provider request exceeds byte cap')
        require(self._key.encode() not in payload, 'CREDENTIAL_IN_INPUT', 'credential cannot appear in request data')
        require(not self._halted, 'SESSION_HALTED', 'trial has stopped; no automatic retry is permitted')
        require(len(self._attempts) < self._max_calls, 'CALL_BUDGET', 'trial call budget exhausted')
        require((len(self._attempts)+1)*RESERVATION_NANODOLLARS <= self._max_spend,
                'SPEND_BUDGET', 'trial reservation allowance exhausted')
        remaining = min(45, case_deadline-time.monotonic(), self._deadline-time.monotonic())
        require(remaining > 0, 'TIMEOUT', 'trial deadline exceeded')
        attempt = {'index': len(self._attempts)+1, 'http_started': False, 'outcome': 'RESERVED',
                   'request_sha256': digest(payload), 'request_bytes': len(payload),
                   'request_body_utf8': payload.decode('utf-8'),
                   'response_sha256': None, 'response_bytes': None, 'http_status': None,
                   'response_body_utf8': None,
                   'response_model': None, 'input_tokens': None, 'output_tokens': None,
                   'estimated_cost_nanodollars': None, 'finish_reason': None, 'elapsed_ms': 0}
        self._attempts.append(attempt)
        started = time.monotonic()
        try:
            if self._before_attempt is not None:
                marker = {**attempt, 'outcome': 'HTTP_OUTCOME_UNKNOWN', 'reserved_nanodollars': RESERVATION_NANODOLLARS}
                try:
                    self._before_attempt(copy.deepcopy(marker))
                except Exception:
                    raise WorkbenchError('JOURNAL_FAILURE', 'attempt journal failed before HTTP; no retry') from None
            remaining = min(remaining, case_deadline-time.monotonic(), self._deadline-time.monotonic())
            require(remaining > 0, 'TIMEOUT', 'trial deadline exceeded before HTTP')
            attempt['http_started'] = True
            status, raw = _post(payload, self._key, remaining)
            require(type(status) is int and type(raw) is bytes, 'RESPONSE_FORMAT', 'invalid provider transport response')
            attempt.update(http_status=status, response_bytes=len(raw), response_sha256=digest(raw))
            require(len(raw) <= MAX_RESPONSE_BYTES, 'OUTPUT_BUDGET', 'provider response exceeds byte cap')
            require(status == 200, 'PROVIDER_HTTP', 'provider returned non-success; response body is not retained', status=status)
            require(self._key.encode() not in raw, 'CREDENTIAL_IN_OUTPUT', 'credential reflection blocked')
            document = loads(raw, MAX_RESPONSE_BYTES)
            require(self._key not in dumps(document), 'CREDENTIAL_IN_OUTPUT', 'decoded credential reflection blocked')
            attempt['response_body_utf8'] = raw.decode('utf-8')
            require(type(document) is dict and document.get('model') == MODEL, 'MODEL_MISMATCH', 'provider did not return pinned model')
            attempt['response_model'] = MODEL
            usage = document.get('usage')
            require(type(usage) is dict, 'USAGE_UNAVAILABLE', 'provider token usage is required')
            incoming, outgoing = usage.get('prompt_tokens'), usage.get('completion_tokens')
            require(type(incoming) is int and 0 <= incoming <= 20000
                    and type(outgoing) is int and 0 <= outgoing <= MAX_OUTPUT_TOKENS
                    and type(usage.get('total_tokens')) is int and usage['total_tokens'] == incoming+outgoing,
                    'USAGE_INVALID', 'provider usage is missing or outside the reserved bounds')
            estimated = incoming*INPUT_NANODOLLARS_PER_TOKEN + outgoing*OUTPUT_NANODOLLARS_PER_TOKEN
            attempt.update(input_tokens=incoming, output_tokens=outgoing, estimated_cost_nanodollars=estimated)
            require(estimated <= RESERVATION_NANODOLLARS, 'SPEND_BUDGET', 'observed usage estimate exceeds reservation')
            choices = document.get('choices')
            require(type(choices) is list and len(choices) == 1, 'RESPONSE_FORMAT', 'expected one provider choice')
            choice = choices[0]
            require(type(choice) is dict, 'RESPONSE_FORMAT', 'invalid provider choice')
            attempt['finish_reason'] = choice.get('finish_reason') if type(choice.get('finish_reason')) is str else None
            require(choice.get('finish_reason') == 'stop', 'INCOMPLETE_RESPONSE', 'provider response did not complete')
            message = choice.get('message')
            require(type(message) is dict and message.get('role') == 'assistant'
                    and type(message.get('content')) is str and not message.get('tool_calls')
                    and not message.get('function_call') and not message.get('refusal'),
                    'RESPONSE_FORMAT', 'only a completed assistant text response is admitted')
            require(time.monotonic() < min(case_deadline,self._deadline), 'TIMEOUT', 'late provider response')
            attempt['outcome'] = 'COMPLETED'
            return dspy.lm15.Response(id=None, model=MODEL,
                message=dspy.lm15.Message(role='assistant', parts=(dspy.lm15.TextPart(message['content']),)),
                finish_reason='stop', usage=dspy.lm15.Usage(input_tokens=incoming, output_tokens=outgoing))
        except Exception as exc:
            self._halted = True
            attempt['outcome'] = exc.code if isinstance(exc, WorkbenchError) else 'TRANSPORT_FAILURE'
            # Provider exceptions and error bodies can contain headers/secrets. Never export their text.
            if isinstance(exc, WorkbenchError):
                raise
            raise WorkbenchError('TRANSPORT_FAILURE', 'provider transport or attempt journal failed; no retry') from None
        finally:
            attempt['elapsed_ms'] = max(0, int((time.monotonic()-started)*1000))


def propose(request, *, registry, source_root, session):
    """Generate and validate one candidate. No evaluator is called here."""
    require(type(session) is LiveSession, 'INVALID_SESSION', 'explicit LiveSession required')
    require(session._lock.acquire(blocking=False), 'SESSION_BUSY', 'trial calls must be sequential')
    start = time.monotonic()
    first = len(session._attempts)
    owned_request = owned_registry = None
    try:
        require(not session._halted, 'SESSION_HALTED', 'trial stopped after an operational failure')
        root = os.path.abspath(os.fspath(source_root))
        owned_request, owned_registry, inputs = proposals._prepare(request, registry)
        require(len(dumps(inputs).encode()) <= MAX_INPUT_BYTES, 'INPUT_BUDGET', 'application input exceeds cap')
        dspy = _dspy()
        deadline = min(start+45, session._deadline)
        class Engine:
            def complete(self, wire):
                require(len(session._attempts) == first, 'CALL_BUDGET', 'one request per candidate; no retry or repair')
                return session._complete(wire, dspy, deadline)
        class Signature(dspy.Signature):
            task: str = dspy.InputField()
            catalog_json: str = dspy.InputField()
            constraints_json: str = dspy.InputField()
            proposal_json: str = dspy.OutputField()
        lm = dspy.LM(MODEL, engine=Engine(), cache=False, num_retries=0,
                     max_tokens=MAX_OUTPUT_TOKENS, temperature=0)
        predictor = dspy.Predict(Signature.with_instructions(INSTRUCTION))
        with dspy.context(lm=lm, adapter=dspy.ChatAdapter(use_json_adapter_fallback=False),
                          callbacks=[], disable_history=True, trace=None, track_usage=False,
                          usage_tracker=None, send_stream=None, stream_listeners=[]):
            prediction = predictor(**inputs)
        require(len(session._attempts) == first+1, 'UNMETERED_RESPONSE', 'one recorded attempt required')
        require(time.monotonic() < deadline, 'TIMEOUT', 'proposal deadline exceeded')
        result = proposals.validate_proposal(prediction.proposal_json, owned_request,
                                            registry=owned_registry, source_root=root)
        require(time.monotonic() < deadline, 'TIMEOUT', 'validation deadline exceeded')
        if result['status'] == 'OPERATIONAL_FAILURE':
            session._halted = True
    except Exception as exc:
        session._halted = True
        diagnostic = _wrapped_diagnostic(exc)
        if diagnostic['code'] == 'DSPY_OUTPUT_FAILURE':
            diagnostic['message'] = 'live proposal failed to parse; no repair was attempted'
        result = proposals._result(owned_request, owned_registry, status='OPERATIONAL_FAILURE', diagnostic=diagnostic)
    finally:
        if 'result' in locals() and session._key in dumps(result):
            session._halted = True
            result = proposals._result(status='OPERATIONAL_FAILURE', diagnostic={
                'code': 'CREDENTIAL_IN_OUTPUT', 'message': 'credential reflection blocked', 'details': {}})
            for attempt in session._attempts[first:]:
                attempt['request_body_utf8'] = None
                attempt['response_body_utf8'] = None
        attempt_snapshot = copy.deepcopy(session._attempts[first:])
        session._lock.release()
    result['trace'] = {'scope': 'BOUNDED_LIVE_OPENAI_TRIAL', 'model': MODEL, 'dspy': DSPY_VERSION,
                       'attempts': attempt_snapshot,
                       'elapsed_ms': max(0,int((time.monotonic()-start)*1000)),
                       'automatic_repairs': 0, 'num_retries': 0, 'response_cache': False}
    return result


__all__ = ('LiveSession', 'propose')
