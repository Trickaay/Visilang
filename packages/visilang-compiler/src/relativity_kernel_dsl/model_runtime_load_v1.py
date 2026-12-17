"""ModelRuntime-v1 Slice 4 atomic model load/publication state machine.

The module is private and stdlib-only.  Provider selection is supplied as an
exact pre-import catalog; no environment probing, import fallback, model
execution, sessions, or physical-memory claims occur here.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from enum import Enum
from typing import Callable

from .model_runtime_package_v1 import (
    ModelPackageTrustV1,
    ModelPackageValidationErrorV1,
    ValidatedModelPackageV1,
    build_tiny_model_package_trust_v1,
    parse_model_package_v1,
)
from .model_runtime_registry_v1 import (
    ModelCapabilityV1,
    ModelFamilyIdV1,
    ModelProfileIdV1,
    ModelRegistryV1,
    ModelRevisionV1,
    model_registry_sha256_v1,
    resolve_model_registry_v1,
    validate_model_registry_v1,
)

U64_MAX_V1 = (1 << 64) - 1
STDLIB_MODEL_REFERENCE_V1 = "STDLIB_MODEL_REFERENCE_V1"
_PROVIDER_BUILD_BYTES = b"relativity.stdlib-model-reference/build/v1\n"
_PROVIDER_SOURCE_BYTES = (
    b"relativity.stdlib-model-reference/source/v1\n"
    b"recording provider; immutable hashes; no physical claims\n"
)
STDLIB_MODEL_REFERENCE_BUILD_SHA256_V1 = hashlib.sha256(_PROVIDER_BUILD_BYTES).hexdigest()
STDLIB_MODEL_REFERENCE_SOURCE_SHA256_V1 = hashlib.sha256(_PROVIDER_SOURCE_BYTES).hexdigest()


@dataclass(frozen=True, slots=True)
class ModelLoadDiagnosticV1:
    code: str
    message: str


class ModelLoadErrorV1(ValueError):
    __slots__ = ("diagnostics", "capability")

    def __init__(self, code: str, message: str):
        self.diagnostics = (ModelLoadDiagnosticV1(code, message),)
        self.capability = None
        super().__init__(f"{code}: {message}")


@dataclass(frozen=True, slots=True)
class ProviderCatalogEntryV1:
    provider_id: str
    build_sha256: str
    source_sha256: str
    profile_id: str
    capabilities: tuple[ModelCapabilityV1, ...]
    physical_single_copy: bool
    uma: bool
    zero_copy: bool


@dataclass(frozen=True, slots=True)
class ProviderCatalogV1:
    entries: tuple[ProviderCatalogEntryV1, ...]


def build_stdlib_provider_catalog_v1() -> ProviderCatalogV1:
    return ProviderCatalogV1((ProviderCatalogEntryV1(
        STDLIB_MODEL_REFERENCE_V1,
        STDLIB_MODEL_REFERENCE_BUILD_SHA256_V1,
        STDLIB_MODEL_REFERENCE_SOURCE_SHA256_V1,
        "gpt2_tiny_fixture_v1",
        tuple(ModelCapabilityV1),
        False, False, False,
    ),))


@dataclass(frozen=True, slots=True)
class ModelLoadRequestV1:
    family_id: ModelFamilyIdV1
    profile_id: ModelProfileIdV1
    revision: ModelRevisionV1
    registry_sha256: str
    validated_package: ValidatedModelPackageV1
    caller_trust: ModelPackageTrustV1
    expected_runtime_epoch: int
    provider_id: str
    provider_build_sha256: str
    required_capabilities: tuple[ModelCapabilityV1, ...]


@dataclass(frozen=True, slots=True)
class ValidatedModelLoadPlanV1:
    provider_id: str
    provider_build_sha256: str
    provider_source_sha256: str
    family_id: str
    profile_id: str
    revision: str
    registry_sha256: str
    package_sha256: str
    profile_config_sha256: str
    tokenizer_descriptor_sha256: str
    generator_recipe_sha256: str
    generator_source_sha256: str
    base_weight_semantic_identity: str
    tensor_sha256s: tuple[str, ...]
    capabilities: tuple[ModelCapabilityV1, ...]


@dataclass(frozen=True, slots=True)
class ProviderLoadedModelCapabilityV1:
    provider_id: str
    provider_build_sha256: str
    provider_source_sha256: str
    package_sha256: str
    base_weight_semantic_identity: str
    tensor_sha256s: tuple[str, ...]
    capabilities: tuple[ModelCapabilityV1, ...]
    provider_token: str
    physical_single_copy: bool
    uma: bool
    zero_copy: bool


class LoadedModelStatusV1(str, Enum):
    OPEN = "OPEN"
    RELEASED = "RELEASED"


@dataclass(frozen=True, slots=True)
class LoadedModelCapabilityV1:
    runtime_epoch: int
    model_id: int
    load_instance: int
    generation: int
    family_id: str
    profile_id: str
    revision: str
    registry_sha256: str
    profile_config_sha256: str
    package_sha256: str
    tokenizer_descriptor_sha256: str
    generator_recipe_sha256: str
    generator_source_sha256: str
    provider_id: str
    provider_build_sha256: str
    provider_source_sha256: str
    base_weight_semantic_identity: str
    logical_base_weight_object_identity: str
    tensor_sha256s: tuple[str, ...]
    capabilities: tuple[ModelCapabilityV1, ...]
    status: LoadedModelStatusV1
    physical_single_copy: bool
    uma: bool
    zero_copy: bool


@dataclass(frozen=True, slots=True)
class LoadAttemptFactV1:
    fact_sequence: int
    runtime_epoch: int
    model_id: int
    package_sha256: str
    provider_id: str
    outcome: str


@dataclass(frozen=True, slots=True)
class ModelPublishedFactV1:
    fact_sequence: int
    runtime_epoch: int
    model_id: int
    generation: int
    logical_base_weight_object_identity: str


@dataclass(frozen=True, slots=True)
class ModelReleaseFactV1:
    fact_sequence: int
    runtime_epoch: int
    model_id: int
    generation: int
    status: LoadedModelStatusV1


@dataclass(frozen=True, slots=True)
class ModelRuntimeTelemetryV1:
    load_attempts: int
    published_models: int
    released_models: int
    open_models: int
    physical_single_copy: bool
    uma: bool
    zero_copy: bool


FailureInjectorV1 = Callable[[str], None]


def _fail(code: str, message: str) -> None:
    raise ModelLoadErrorV1(code, message)


def _hook(injector: FailureInjectorV1 | None, step: str) -> None:
    if injector is not None:
        try:
            injector(step)
        except ModelLoadErrorV1:
            raise
        except Exception as exc:
            _fail("MR011", f"failure injection at {step}: {type(exc).__name__}")


def _exact_sha(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _validate_catalog(value: object) -> ProviderCatalogV1:
    expected = build_stdlib_provider_catalog_v1()
    if type(value) is not ProviderCatalogV1 or type(value.entries) is not tuple:
        _fail("MR011", "provider catalog must be exact immutable ProviderCatalogV1")
    if any(type(item) is not ProviderCatalogEntryV1 for item in value.entries):
        _fail("MR011", "provider catalog entries must have exact types")
    for item in value.entries:
        if any(type(claim) is not bool for claim in (
            item.physical_single_copy, item.uma, item.zero_copy
        )):
            _fail("MR012", "provider catalog physical claims must be exact booleans")
        if item.physical_single_copy or item.uma or item.zero_copy:
            _fail("MR012", "provider catalog cannot assert physical single-copy, UMA, or zero-copy")
        if (type(item.provider_id) is not str or not _exact_sha(item.build_sha256)
                or not _exact_sha(item.source_sha256) or type(item.profile_id) is not str
                or type(item.capabilities) is not tuple
                or any(type(capability) is not ModelCapabilityV1 for capability in item.capabilities)):
            _fail("MR011", "provider catalog fields must have exact closed types")
    if value != expected:
        _fail("MR011", "provider catalog must equal the frozen one-provider catalog")
    return value


class ModelRuntimeV1:
    """Single-owner serial runtime. Reentrant operations are rejected as BUSY."""

    __slots__ = (
        "_registry", "_catalog", "_provider", "_runtime_epoch", "_next_model_id",
        "_models", "_provider_caps", "_ledger", "_busy", "_release_attempted",
        "_packages", "_sessions", "_session_ledger", "_next_session_id",
        "_transaction_ledger", "_closed_sessions",
        "_active_session_counts",
        "_provider_session_caps",
    )

    def __init__(self, registry: object, provider_catalog: object, provider: object,
                 *, runtime_epoch: object):
        if type(runtime_epoch) is not int or not 1 <= runtime_epoch <= U64_MAX_V1:
            _fail("MR010", "runtime_epoch must be an exact nonzero u64")
        if type(registry) is not ModelRegistryV1 or validate_model_registry_v1(registry):
            _fail("MR006", "runtime requires the exact valid frozen registry")
        catalog = _validate_catalog(provider_catalog)
        entry = catalog.entries[0]
        if (getattr(provider, "provider_id", None) != entry.provider_id
                or getattr(provider, "build_sha256", None) != entry.build_sha256
                or getattr(provider, "source_sha256", None) != entry.source_sha256
                or not callable(getattr(provider, "load", None))
                or not callable(getattr(provider, "release", None))
                or not callable(getattr(provider, "open_session", None))
                or not callable(getattr(provider, "prefill", None))
                or not callable(getattr(provider, "decode_one", None))
                or not callable(getattr(provider, "close_session", None))):
            _fail("MR011", "injected provider does not match the pre-import catalog")
        self._registry = registry
        self._catalog = catalog
        self._provider = provider
        self._runtime_epoch = runtime_epoch
        self._next_model_id = 1
        self._models: dict[int, LoadedModelCapabilityV1] = {}
        self._provider_caps: dict[int, ProviderLoadedModelCapabilityV1] = {}
        self._ledger: tuple[LoadAttemptFactV1 | ModelPublishedFactV1 | ModelReleaseFactV1, ...] = ()
        self._busy = False
        self._release_attempted: set[int] = set()
        self._packages: dict[int, ValidatedModelPackageV1] = {}
        self._sessions: dict[int, object] = {}
        self._session_ledger: tuple[object, ...] = ()
        self._next_session_id = 1
        self._transaction_ledger: tuple[object, ...] = ()
        self._closed_sessions: dict[int, tuple[object, object, object]] = {}
        self._active_session_counts: dict[int, int] = {}
        self._provider_session_caps: dict[int, object] = {}

    @property
    def runtime_epoch(self) -> int:
        return self._runtime_epoch

    @property
    def next_model_id(self) -> int:
        return self._next_model_id

    @property
    def ledger(self) -> tuple[LoadAttemptFactV1 | ModelPublishedFactV1 | ModelReleaseFactV1, ...]:
        return self._ledger

    @property
    def loaded_models(self) -> tuple[LoadedModelCapabilityV1, ...]:
        return tuple(self._models[key] for key in sorted(self._models))

    @property
    def session_ledger(self) -> tuple[object, ...]:
        return self._session_ledger

    @property
    def next_session_id(self) -> int:
        return self._next_session_id

    @property
    def transaction_ledger(self) -> tuple[object, ...]:
        return self._transaction_ledger

    @property
    def loaded_sessions(self) -> tuple[object, ...]:
        return tuple(self._sessions[key].capability for key in sorted(self._sessions))

    def _enter(self) -> None:
        if self._busy:
            _fail("MR010", "runtime is BUSY; reentrant operation rejected")
        self._busy = True

    def _leave(self) -> None:
        self._busy = False

    def _cleanup(self, temporary: object) -> None:
        try:
            self._provider.release(temporary)
        except Exception:
            pass

    def load_model(self, request: object, *, failure_injector: FailureInjectorV1 | None = None) -> LoadedModelCapabilityV1:
        self._enter()
        temporary: object | None = None
        temporary_known = False
        try:
            if self._next_model_id > U64_MAX_V1:
                _fail("MR010", "model identity sequence is exhausted")
            if type(request) is not ModelLoadRequestV1:
                _fail("MR006", "load request must be exact ModelLoadRequestV1")
            req = request

            _hook(failure_injector, "before_registry")
            resolved = resolve_model_registry_v1(
                self._registry, req.family_id, req.profile_id, req.revision,
                req.required_capabilities,
            )
            if resolved.diagnostics:
                diagnostic = resolved.diagnostics[0]
                _fail(diagnostic.code, diagnostic.message)
            assert resolved.entry is not None
            if req.expected_runtime_epoch != self._runtime_epoch or type(req.expected_runtime_epoch) is not int:
                _fail("MR010", "expected runtime epoch does not match exact live runtime")
            if req.registry_sha256 != model_registry_sha256_v1(self._registry) or not _exact_sha(req.registry_sha256):
                _fail("MR006", "request registry hash does not bind the runtime registry")
            _hook(failure_injector, "after_registry")

            _hook(failure_injector, "before_package")
            if type(req.validated_package) is not ValidatedModelPackageV1:
                _fail("MR006", "validated package must have exact type")
            _hook(failure_injector, "after_package")

            _hook(failure_injector, "before_trust")
            expected_trust = build_tiny_model_package_trust_v1(self._registry)
            if type(req.caller_trust) is not ModelPackageTrustV1 or req.caller_trust != expected_trust:
                _fail("MR005", "caller trust does not equal frozen package authority")
            try:
                reconstructed = parse_model_package_v1(
                    req.validated_package.package_bytes, req.caller_trust, self._registry)
            except ModelPackageValidationErrorV1 as exc:
                diagnostic = exc.diagnostics[0]
                _fail(diagnostic.code, diagnostic.message)
            if reconstructed != req.validated_package:
                _fail("MR006", "validated package record was forged or mutated")
            _hook(failure_injector, "after_trust")

            _hook(failure_injector, "before_capabilities")
            catalog_entry = self._catalog.entries[0]
            if (type(req.provider_id) is not str or req.provider_id != catalog_entry.provider_id
                    or req.provider_build_sha256 != catalog_entry.build_sha256):
                _fail("MR011", "requested provider identity/build is not catalog-exact")
            if (type(req.required_capabilities) is not tuple
                    or any(type(item) is not ModelCapabilityV1 for item in req.required_capabilities)
                    or req.required_capabilities != resolved.entry.capabilities):
                _fail("MR004", "load requires the exact canonical tiny capability tuple")
            _hook(failure_injector, "after_capabilities")

            _hook(failure_injector, "before_budgets")
            package = reconstructed
            config = resolved.entry.config
            physical = tuple(tensor for tensor in package.tensors if tensor.alias_of is None)
            if (len(package.package_bytes) > config.max_package_bytes
                    or len(package.manifest_bytes) > config.max_manifest_bytes
                    or len(physical) > config.max_physical_tensors
                    or len(package.payload_bytes) > config.max_total_weight_bytes):
                _fail("MR007", "validated load plan exceeds registry budgets")
            _hook(failure_injector, "after_budgets")

            base_identity = f"sha256:{package.package_sha256}:logical-base-weights-v1"
            plan = ValidatedModelLoadPlanV1(
                catalog_entry.provider_id, catalog_entry.build_sha256, catalog_entry.source_sha256,
                resolved.entry.family_id.value, resolved.entry.profile_id.value,
                resolved.entry.revision.value, req.registry_sha256, package.package_sha256,
                package.profile_config_sha256, package.tokenizer_descriptor_sha256,
                package.generator_recipe_sha256, package.generator_source_sha256,
                base_identity, tuple(tensor.sha256 for tensor in package.tensors),
                req.required_capabilities,
            )

            _hook(failure_injector, "before_provider")
            try:
                raw = self._provider.load(plan)
            except ModelLoadErrorV1:
                raise
            except Exception as exc:
                _fail("MR011", f"provider load failed with unknown mutation: {type(exc).__name__}")
            temporary = raw
            temporary_known = isinstance(raw, ProviderLoadedModelCapabilityV1)
            _hook(failure_injector, "after_provider")

            _hook(failure_injector, "before_staging")
            if type(raw) is not ProviderLoadedModelCapabilityV1:
                _fail("MR011", "provider returned disguised or nonexact success")
            if any(type(claim) is not bool for claim in (
                raw.physical_single_copy, raw.uma, raw.zero_copy
            )):
                _fail("MR012", "provider physical claims must be exact booleans")
            if raw.physical_single_copy or raw.uma or raw.zero_copy:
                _fail("MR012", "provider result asserted an unproved physical claim")
            if (type(raw.provider_id) is not str
                    or not _exact_sha(raw.provider_build_sha256)
                    or not _exact_sha(raw.provider_source_sha256)
                    or not _exact_sha(raw.package_sha256)
                    or type(raw.base_weight_semantic_identity) is not str
                    or type(raw.tensor_sha256s) is not tuple
                    or any(not _exact_sha(item) for item in raw.tensor_sha256s)
                    or type(raw.capabilities) is not tuple
                    or any(type(item) is not ModelCapabilityV1 for item in raw.capabilities)
                    or raw.provider_id != plan.provider_id
                    or raw.provider_build_sha256 != plan.provider_build_sha256
                    or raw.provider_source_sha256 != plan.provider_source_sha256
                    or raw.package_sha256 != plan.package_sha256
                    or raw.base_weight_semantic_identity != plan.base_weight_semantic_identity
                    or raw.tensor_sha256s != plan.tensor_sha256s
                    or raw.capabilities != plan.capabilities
                    or type(raw.provider_token) is not str or not raw.provider_token):
                _fail("MR011", "provider result does not exactly bind validated load plan")

            model_id = self._next_model_id
            logical_identity = f"model-runtime:{self._runtime_epoch}:model:{model_id}:generation:{model_id}"
            public = LoadedModelCapabilityV1(
                self._runtime_epoch, model_id, model_id, model_id,
                plan.family_id, plan.profile_id, plan.revision, plan.registry_sha256,
                plan.profile_config_sha256, plan.package_sha256,
                plan.tokenizer_descriptor_sha256, plan.generator_recipe_sha256,
                plan.generator_source_sha256, plan.provider_id, plan.provider_build_sha256,
                plan.provider_source_sha256, plan.base_weight_semantic_identity,
                logical_identity, plan.tensor_sha256s, plan.capabilities,
                LoadedModelStatusV1.OPEN, False, False, False,
            )
            _hook(failure_injector, "after_staging")

            _hook(failure_injector, "before_fact")
            start = len(self._ledger) + 1
            facts = (
                LoadAttemptFactV1(start, self._runtime_epoch, model_id,
                                  plan.package_sha256, plan.provider_id, "PUBLISHED"),
                ModelPublishedFactV1(start + 1, self._runtime_epoch, model_id,
                                     model_id, logical_identity),
            )
            _hook(failure_injector, "after_fact")
            _hook(failure_injector, "before_publication")
            staged_models = dict(self._models); staged_models[model_id] = public
            staged_provider = dict(self._provider_caps); staged_provider[model_id] = raw
            staged_packages = dict(self._packages); staged_packages[model_id] = package
            staged_ledger = self._ledger + facts
            _hook(failure_injector, "after_publication")

            self._models = staged_models
            self._provider_caps = staged_provider
            self._packages = staged_packages
            self._ledger = staged_ledger
            self._active_session_counts[model_id] = 0
            self._next_model_id = model_id + 1
            temporary = None
            return public
        except ModelLoadErrorV1:
            if temporary is not None and temporary_known:
                self._cleanup(temporary)
            raise
        except Exception as exc:
            if temporary is not None and temporary_known:
                self._cleanup(temporary)
            _fail("MR011", f"load failed closed: {type(exc).__name__}")
        finally:
            self._leave()

    def _exact_current(self, capability: object) -> LoadedModelCapabilityV1:
        if type(capability) is not LoadedModelCapabilityV1:
            _fail("MR010", "model capability must have exact runtime-issued type")
        current = self._models.get(capability.model_id)
        if (current is not capability or capability.runtime_epoch != self._runtime_epoch):
            _fail("MR010", "model capability is stale, copied, foreign, or superseded")
        return current

    def inspect_model(self, capability: object) -> LoadedModelCapabilityV1:
        if self._busy:
            _fail("MR010", "runtime is BUSY; reentrant operation rejected")
        return self._exact_current(capability)

    def release_model(self, capability: object) -> LoadedModelCapabilityV1:
        self._enter()
        try:
            current = self._exact_current(capability)
            if current.status is not LoadedModelStatusV1.OPEN or current.model_id in self._release_attempted:
                _fail("MR010", "model is not an exact live OPEN capability")
            if any(getattr(record, "model", None) is current for record in self._sessions.values()):
                _fail("MR010", "model release rejected while a live session exists")
            self._release_attempted.add(current.model_id)
            provider_capability = self._provider_caps[current.model_id]
            try:
                released = self._provider.release(provider_capability)
            except Exception as exc:
                _fail("MR011", f"provider release failed with unknown mutation: {type(exc).__name__}")
            if type(released) is not bool or released is not True:
                _fail("MR011", "provider release did not return exact success")
            tombstone = replace(current, status=LoadedModelStatusV1.RELEASED)
            fact = ModelReleaseFactV1(
                len(self._ledger) + 1, self._runtime_epoch, current.model_id,
                current.generation, LoadedModelStatusV1.RELEASED,
            )
            staged = dict(self._models); staged[current.model_id] = tombstone
            staged_provider = dict(self._provider_caps); del staged_provider[current.model_id]
            staged_packages = dict(self._packages); del staged_packages[current.model_id]
            self._models = staged
            self._provider_caps = staged_provider
            self._packages = staged_packages
            self._ledger = self._ledger + (fact,)
            del self._active_session_counts[current.model_id]
            return tombstone
        finally:
            self._leave()

    def telemetry(self) -> ModelRuntimeTelemetryV1:
        attempts = sum(type(fact) is LoadAttemptFactV1 for fact in self._ledger)
        published = sum(type(fact) is ModelPublishedFactV1 for fact in self._ledger)
        released = sum(type(fact) is ModelReleaseFactV1 for fact in self._ledger)
        opened = sum(item.status is LoadedModelStatusV1.OPEN for item in self._models.values())
        return ModelRuntimeTelemetryV1(attempts, published, released, opened,
                                       False, False, False)

    def open_session(self, model_capability: object, plan: object, *,
                     control: object | None = None) -> object:
        self._enter()
        try:
            if control is not None:
                from .model_runtime_session_v1 import open_session_transaction_v1
                return open_session_transaction_v1(self, model_capability, plan, control)
            from .model_runtime_session_v1 import open_session_v1
            return open_session_v1(self, model_capability, plan)
        finally:
            self._leave()

    def inspect_session(self, capability: object) -> object:
        if self._busy:
            _fail("MR010", "runtime is BUSY; reentrant operation rejected")
        from .model_runtime_session_v1 import inspect_session_v1
        return inspect_session_v1(self, capability)

    def snapshot_session(self, capability: object) -> object:
        if self._busy:
            _fail("MR010", "runtime is BUSY; reentrant operation rejected")
        from .model_runtime_session_v1 import snapshot_session_v1
        return snapshot_session_v1(self, capability)

    def inspect_evidence(self, capability: object) -> object:
        if self._busy:
            _fail("MR010", "runtime is BUSY; reentrant operation rejected")
        from .model_runtime_session_v1 import inspect_evidence_v1
        return inspect_evidence_v1(self, capability)

    def inspect_model_sharing(self, capability: object) -> object:
        if self._busy:
            _fail("MR010", "runtime is BUSY; reentrant operation rejected")
        from .model_runtime_multisession_v1 import inspect_model_sharing_v1
        return inspect_model_sharing_v1(self, capability)

    def prefill_session(self, capability: object, token_ids: object, *,
                        expected_revision: object, control: object | None = None) -> object:
        self._enter()
        try:
            if control is not None:
                from .model_runtime_session_v1 import prefill_session_transaction_v1
                return prefill_session_transaction_v1(
                    self, capability, token_ids, expected_revision=expected_revision,
                    control=control)
            from .model_runtime_session_v1 import prefill_session_v1
            return prefill_session_v1(self, capability, token_ids,
                                      expected_revision=expected_revision)
        finally:
            self._leave()

    def decode_one(self, capability: object, token_ids: object, *,
                   expected_revision: object, control: object | None = None) -> object:
        self._enter()
        try:
            if control is not None:
                from .model_runtime_session_v1 import decode_one_transaction_v1
                return decode_one_transaction_v1(
                    self, capability, token_ids, expected_revision=expected_revision,
                    control=control)
            from .model_runtime_session_v1 import decode_one_v1
            return decode_one_v1(self, capability, token_ids,
                                 expected_revision=expected_revision)
        finally:
            self._leave()

    def close_session(self, capability: object, *, control: object | None = None) -> object:
        self._enter()
        try:
            from .model_runtime_session_v1 import (
                SessionCapabilityV1, SessionStateV1, _exact_session, _poison,
                _transaction_result,
            )
            from .model_runtime_transactions_v1 import (
                CancellationObservationV1, CommandNameV1, CommandStageV1,
                ProviderCommandFailureV1, ProviderOutcomeV1, validate_control_v1,
            )
            if type(capability) is not SessionCapabilityV1:
                _fail("MR010", "session capability must have exact runtime-issued type")
            closed = self._closed_sessions.get(capability.session_id)
            if closed is not None:
                last_live, tombstone, result = closed
                if capability is last_live or capability is tombstone:
                    return result
                _fail("MR010", "session capability is stale, copied, foreign, or superseded")
            try:
                command_control = validate_control_v1(
                    control, CommandNameV1.CLOSE, CommandStageV1.CLOSE_PROVIDER)
            except (TypeError, ValueError) as exc:
                _fail("MR010", str(exc).split(": ", 1)[-1])
            record = _exact_session(self, capability)
            before = record.capability
            snapshot = record.snapshot
            if command_control.cancellation is CancellationObservationV1.BEFORE_PROVIDER:
                return _transaction_result(
                    self, command_control, "CANCELLED", before, before, snapshot,
                    provider_observed=False, model_id=before.model_id,
                    session_id=before.session_id, revision_before=before.revision,
                    revision_after=before.revision, authoritative=before.state is not SessionStateV1.POISONED)
            try:
                provider_result = self._provider.close_session(
                    record.provider_capability,
                    provider_outcome=command_control.provider_outcome,
                    partial_layers=command_control.partial_layers)
            except Exception:
                provider_result = ProviderCommandFailureV1(
                    ProviderOutcomeV1.UNEXPECTED, True, command_control.partial_layers)
            if type(provider_result) is ProviderCommandFailureV1:
                if provider_result.outcome is ProviderOutcomeV1.FAILED_CLEAN:
                    return _transaction_result(
                        self, command_control, "FAILED_CLEAN", before, before, snapshot,
                        provider_observed=True, model_id=before.model_id,
                        session_id=before.session_id, revision_before=before.revision,
                        revision_after=before.revision,
                        authoritative=before.state is not SessionStateV1.POISONED)
                poisoned, evidence = _poison(self, record)
                return _transaction_result(
                    self, command_control, "POISONED", before, poisoned, evidence.snapshot,
                    provider_observed=True, model_id=before.model_id,
                    session_id=before.session_id, revision_before=before.revision,
                    revision_after=poisoned.revision, authoritative=False)
            if type(provider_result) is not bool or provider_result is not True:
                poisoned, evidence = _poison(self, record)
                return _transaction_result(
                    self, command_control, "POISONED", before, poisoned, evidence.snapshot,
                    provider_observed=True, model_id=before.model_id,
                    session_id=before.session_id, revision_before=before.revision,
                    revision_after=poisoned.revision, authoritative=False)
            tombstone = replace(record.capability, revision=record.capability.revision + 1,
                                state=SessionStateV1.CLOSED)
            result = _transaction_result(
                self, command_control, "SUCCESS", record.capability, tombstone, snapshot,
                provider_observed=True, model_id=tombstone.model_id,
                session_id=tombstone.session_id, revision_before=record.capability.revision,
                revision_after=tombstone.revision, authoritative=False)
            staged = dict(self._sessions); del staged[tombstone.session_id]
            staged_closed = dict(self._closed_sessions)
            staged_closed[tombstone.session_id] = (record.capability, tombstone, result)
            staged_provider_sessions = dict(self._provider_session_caps)
            del staged_provider_sessions[tombstone.session_id]
            self._sessions = staged
            self._closed_sessions = staged_closed
            self._provider_session_caps = staged_provider_sessions
            self._active_session_counts[tombstone.model_id] -= 1
            return result
        finally:
            self._leave()

    def transaction_telemetry(self) -> object:
        from .model_runtime_transactions_v1 import telemetry_v1
        return telemetry_v1(self._transaction_ledger)


__all__ = (
    "LoadAttemptFactV1", "LoadedModelCapabilityV1", "LoadedModelStatusV1",
    "ModelLoadDiagnosticV1", "ModelLoadErrorV1", "ModelLoadRequestV1",
    "ModelPublishedFactV1", "ModelReleaseFactV1", "ModelRuntimeTelemetryV1",
    "ModelRuntimeV1", "ProviderCatalogEntryV1", "ProviderCatalogV1",
    "ProviderLoadedModelCapabilityV1", "STDLIB_MODEL_REFERENCE_BUILD_SHA256_V1",
    "STDLIB_MODEL_REFERENCE_SOURCE_SHA256_V1", "STDLIB_MODEL_REFERENCE_V1",
    "U64_MAX_V1", "ValidatedModelLoadPlanV1", "build_stdlib_provider_catalog_v1",
)
