"""Minimal deterministic recording provider for ModelRuntime-v1 Slice 4 tests."""
from __future__ import annotations

from dataclasses import fields, replace

from .model_runtime_load_v1 import (
    ModelLoadErrorV1,
    ProviderLoadedModelCapabilityV1,
    STDLIB_MODEL_REFERENCE_BUILD_SHA256_V1,
    STDLIB_MODEL_REFERENCE_SOURCE_SHA256_V1,
    STDLIB_MODEL_REFERENCE_V1,
    ValidatedModelLoadPlanV1,
)


class RecordingModelProviderV1:
    """Injected pre-import adapter; records calls but makes no physical claims."""

    provider_id = STDLIB_MODEL_REFERENCE_V1
    build_sha256 = STDLIB_MODEL_REFERENCE_BUILD_SHA256_V1
    source_sha256 = STDLIB_MODEL_REFERENCE_SOURCE_SHA256_V1

    def __init__(self, *, result_attack: str | None = None,
                 load_mode: str = "success") -> None:
        self.result_attack = result_attack
        self.load_mode = load_mode
        self._observations: list[str] = []
        self._visible_plans: list[ValidatedModelLoadPlanV1] = []
        self._release_count = 0
        self._serial = 0
        self._live: set[str] = set()
        self.reentrant_call = None
        self.reentrant_error_code: str | None = None
        self.decode_attack: str | None = None
        self._session_serial = 0
        self._command_serial = 0
        self._live_sessions: set[str] = set()
        self._session_close_count = 0

    @property
    def observations(self) -> tuple[str, ...]:
        return tuple(self._observations)

    @property
    def visible_plans(self) -> tuple[ValidatedModelLoadPlanV1, ...]:
        return tuple(self._visible_plans)

    @property
    def release_count(self) -> int:
        return self._release_count

    @property
    def session_close_count(self) -> int:
        return self._session_close_count

    def load(self, plan: ValidatedModelLoadPlanV1) -> object:
        self._observations.append("load")
        if self.load_mode == "raise_before":
            raise RuntimeError("provider failed before mutation")
        if type(plan) is not ValidatedModelLoadPlanV1:
            raise TypeError("exact validated plan required")
        self._visible_plans.append(plan)
        if self.reentrant_call is not None:
            try:
                self.reentrant_call()
            except ModelLoadErrorV1 as exc:
                self.reentrant_error_code = exc.diagnostics[0].code
        self._serial += 1
        token = f"recording-load-{self._serial}"
        if self.load_mode == "raise_after_mutation":
            self._live.add(token)
            raise RuntimeError("provider failed after unknown mutation")
        if self.load_mode == "disguised_success":
            return {"success": True, "token": token}
        value: object = ProviderLoadedModelCapabilityV1(
            plan.provider_id, plan.provider_build_sha256, plan.provider_source_sha256,
            plan.package_sha256, plan.base_weight_semantic_identity,
            tuple(plan.tensor_sha256s), tuple(plan.capabilities), token,
            False, False, False,
        )
        attack = self.result_attack
        if attack == "identity": value = replace(value, provider_id="other")
        elif attack == "build": value = replace(value, provider_build_sha256="0" * 64)
        elif attack == "package": value = replace(value, package_sha256="0" * 64)
        elif attack == "base": value = replace(value, base_weight_semantic_identity="other")
        elif attack == "tensors": value = replace(value, tensor_sha256s=tuple(reversed(value.tensor_sha256s)))
        elif attack == "caps": value = replace(value, capabilities=())
        elif attack == "claim": value = replace(value, physical_single_copy=True)
        elif attack == "claim_type": value = replace(value, uma=0)
        elif attack == "token_type":
            class StringSubclass(str):
                pass
            value = replace(value, provider_token=StringSubclass(token))
        elif attack == "subclass":
            class ProviderCapabilitySubclass(ProviderLoadedModelCapabilityV1):
                pass
            value = ProviderCapabilitySubclass(*(getattr(value, field.name) for field in fields(value)))
        assert isinstance(value, ProviderLoadedModelCapabilityV1)
        self._live.add(value.provider_token)
        return value

    def release(self, capability: object) -> bool:
        self._observations.append("release")
        self._release_count += 1
        if not isinstance(capability, ProviderLoadedModelCapabilityV1):
            raise TypeError("known provider capability required")
        self._live.discard(capability.provider_token)
        return True

    def _injected(self, provider_outcome: object, partial_layers: int) -> object | None:
        from .model_runtime_transactions_v1 import ProviderCommandFailureV1, ProviderOutcomeV1
        outcome = ProviderOutcomeV1.SUCCESS if provider_outcome is None else provider_outcome
        if outcome is ProviderOutcomeV1.FAILED_CLEAN:
            return ProviderCommandFailureV1(outcome, True, 0)
        if outcome is ProviderOutcomeV1.FAILED_MUTATION_POSSIBLE:
            return ProviderCommandFailureV1(outcome, True, partial_layers)
        if outcome is ProviderOutcomeV1.UNEXPECTED:
            raise RuntimeError("injected unexpected provider outcome")
        return None

    def open_session(self, capability: object, plan: object, *, provider_outcome=None,
                     partial_layers: int = 0) -> object:
        from .model_runtime_session_v1 import ProviderSessionCapabilityV1, SessionOpenPlanV1
        self._observations.append("open_session")
        if type(capability) is not ProviderLoadedModelCapabilityV1 or type(plan) is not SessionOpenPlanV1:
            raise TypeError("exact provider model and session plan required")
        if capability.provider_token not in self._live:
            raise ValueError("provider model is not live")
        if self.reentrant_call is not None:
            try:
                self.reentrant_call()
            except ModelLoadErrorV1 as exc:
                self.reentrant_error_code = exc.diagnostics[0].code
        injected = self._injected(provider_outcome, partial_layers)
        if injected is not None:
            return injected
        self._session_serial += 1
        result = ProviderSessionCapabilityV1(
            self.provider_id, self.build_sha256, self.source_sha256,
            capability.provider_token, f"recording-session-{self._session_serial}",
            self._session_serial, plan.context_capacity, plan.batch_size,
            False, False, False,
        )
        self._live_sessions.add(result.provider_session_token)
        return result

    def prefill(self, capability: object, computation: object, *, provider_outcome=None,
                partial_layers: int = 0) -> object:
        from .model_runtime_session_v1 import ProviderSessionCapabilityV1, ProviderSessionCommandV1
        self._observations.append("prefill")
        if type(capability) is not ProviderSessionCapabilityV1:
            raise TypeError("exact provider session required")
        injected = self._injected(provider_outcome, partial_layers)
        if injected is not None:
            return injected
        self._command_serial += 1
        return ProviderSessionCommandV1("prefill", capability.serial,
                                        self._command_serial, computation,
                                        False, False, False)

    def decode_one(self, capability: object, computation: object, *, provider_outcome=None,
                   partial_layers: int = 0) -> object:
        from .model_runtime_decode_v1 import CachedDecodeCandidateV1
        from .model_runtime_session_v1 import ProviderSessionCapabilityV1, ProviderSessionCommandV1
        self._observations.append("decode_one")
        if type(capability) is not ProviderSessionCapabilityV1 or type(computation) is not CachedDecodeCandidateV1:
            raise TypeError("exact provider session/cached candidate required")
        injected = self._injected(provider_outcome, partial_layers)
        if injected is not None:
            return injected
        attacked = computation
        if self.decode_attack == "kv_swap":
            attacked = replace(attacked, layer_key_rows=attacked.layer_value_rows,
                               layer_value_rows=attacked.layer_key_rows)
        elif self.decode_attack == "off_by_one":
            attacked = replace(attacked, layer_key_rows=(bytes(32), attacked.layer_key_rows[1]))
        elif self.decode_attack == "head_transpose":
            row = attacked.layer_key_rows[0]
            attacked = replace(attacked, layer_key_rows=(row[16:] + row[:16], attacked.layer_key_rows[1]))
        elif self.decode_attack == "cache_ignored":
            attacked = replace(attacked, next_logits=bytes(len(attacked.next_logits)))
        self._command_serial += 1
        return ProviderSessionCommandV1("decode_one", capability.serial,
                                        self._command_serial, attacked,
                                        False, False, False)

    def close_session(self, capability: object, *, provider_outcome=None,
                      partial_layers: int = 0) -> object:
        from .model_runtime_session_v1 import ProviderSessionCapabilityV1
        self._observations.append("close_session")
        self._session_close_count += 1
        if type(capability) is not ProviderSessionCapabilityV1:
            raise TypeError("exact provider session required")
        injected = self._injected(provider_outcome, partial_layers)
        if injected is not None:
            return injected
        self._live_sessions.discard(capability.provider_session_token)
        return True


__all__ = ("RecordingModelProviderV1",)
