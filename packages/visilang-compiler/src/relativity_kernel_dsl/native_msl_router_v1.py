"""Explicit fail-closed NativeMSL-v1 direct/translated route selection."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json

from . import _ir_model as M
from .native_msl_v1 import (
    NativeMSLArtifactV1,
    NativeMSLCompileErrorV1,
    NativeMSLDiagnosticV1,
    NativeMSLEligibilityV1,
    check_native_msl_eligibility_v1,
    compile_native_msl_v1,
)
from .native_msl_inspection_v1 import (
    NativeMSLInspectionErrorV1,
    NativeMSLInspectionV1,
    inspect_native_msl_v1,
)
from .native_msl_integrity_v1 import (
    NativeMSLArtifactValidationErrorV1,
    NativeMSLIntegrityV1,
    validate_native_msl_artifact_v1,
)


class NativeMSLRoutePolicyV1(Enum):
    DIRECT_REQUIRED = "DIRECT_REQUIRED"
    TRANSLATED_REQUIRED = "TRANSLATED_REQUIRED"
    DIRECT_THEN_TRANSLATED = "DIRECT_THEN_TRANSLATED"


@dataclass(frozen=True, slots=True)
class NativeMSLRouteDiagnosticV1:
    code: str
    message: str
    node_id: None = None

    def __post_init__(self) -> None:
        messages = {
            "NMSL202": "NativeMSL-v1 translated adapter failed closed",
            "NMSL900": "NativeMSL-v1 router failed closed",
        }
        if type(self) is not NativeMSLRouteDiagnosticV1 or self.code not in messages or self.message != messages[self.code] or self.node_id is not None:
            raise ValueError("invalid NativeMSL-v1 route diagnostic")


class NativeMSLRouteErrorV1(ValueError):
    """Atomic route failure carrying no direct or translated partial result."""

    def __init__(self, code: str) -> None:
        messages = {
            "NMSL202": "NativeMSL-v1 translated adapter failed closed",
            "NMSL900": "NativeMSL-v1 router failed closed",
        }
        if code not in messages:
            raise ValueError("invalid route error code")
        self.diagnostics = (NativeMSLRouteDiagnosticV1(code, messages[code]),)
        super().__init__(f"{code}: {messages[code]}")


def _json_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _reject_constant(token: str):
    raise ValueError(f"nonfinite {token}")


def _canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"


@dataclass(frozen=True, slots=True)
class NativeMSLTranslatedArtifactV1:
    schema: str
    artifact_identity: str
    payload: bytes
    metadata_json: str

    def __post_init__(self) -> None:
        if type(self) is not NativeMSLTranslatedArtifactV1:
            raise TypeError("translated artifact subclasses are unsupported")
        if self.schema != "relativity.native-msl-translated-artifact/v1":
            raise ValueError("invalid translated artifact schema")
        if type(self.artifact_identity) is not str or not self.artifact_identity or not self.artifact_identity.isascii():
            raise TypeError("artifact identity must be an exact nonempty ASCII str")
        if type(self.payload) is not bytes or not self.payload:
            raise TypeError("translated payload must be exact nonempty bytes")
        if type(self.metadata_json) is not str:
            raise TypeError("translated metadata must be exact str")
        document = json.loads(self.metadata_json, object_pairs_hook=_json_pairs, parse_constant=_reject_constant)
        expected = {"identity": self.artifact_identity, "route": "translated"}
        if type(document) is not dict or document != expected or any(type(v) is not str for v in document.values()):
            raise ValueError("translated metadata is malformed")
        if self.metadata_json != _canonical_json(expected):
            raise ValueError("translated metadata is not canonical")


@dataclass(frozen=True, slots=True)
class NativeMSLFallbackDecisionV1:
    decision: str
    reason_code: str
    reason_message: str
    adapter_artifact_identity: str

    def __post_init__(self) -> None:
        if type(self) is not NativeMSLFallbackDecisionV1:
            raise TypeError("fallback decision subclasses are unsupported")
        if (self.decision != "FALLBACK" or self.reason_code != "NMSL100" or
                self.reason_message != "unsupported NativeMSL-v1 capability profile" or
                type(self.adapter_artifact_identity) is not str or not self.adapter_artifact_identity or
                not self.adapter_artifact_identity.isascii()):
            raise ValueError("invalid NativeMSL-v1 fallback decision")


@dataclass(frozen=True, slots=True)
class NativeMSLRouteResultV1:
    status: str
    selected_route: str
    direct_artifact: NativeMSLArtifactV1 | None
    inspection: NativeMSLInspectionV1 | None
    translated_artifact: NativeMSLTranslatedArtifactV1 | None
    fallback: NativeMSLFallbackDecisionV1 | None
    diagnostics: tuple[NativeMSLDiagnosticV1, ...]

    def __post_init__(self) -> None:
        if type(self) is not NativeMSLRouteResultV1 or type(self.diagnostics) is not tuple:
            raise TypeError("route result must be exact and immutable")
        if any(type(item) is not NativeMSLDiagnosticV1 for item in self.diagnostics):
            raise TypeError("route diagnostics must be exact NativeMSL diagnostics")
        if self.status == "UNSUPPORTED":
            if (self.selected_route != "NONE" or self.direct_artifact is not None or self.inspection is not None or
                    self.translated_artifact is not None or self.fallback is not None or
                    len(self.diagnostics) != 1 or self.diagnostics[0].code != "NMSL100"):
                raise ValueError("invalid unsupported route result")
            return
        if self.status != "ROUTED" or self.diagnostics:
            raise ValueError("invalid route status")
        if self.selected_route == "DIRECT":
            if (type(self.direct_artifact) is not NativeMSLArtifactV1 or
                    type(self.inspection) is not NativeMSLInspectionV1 or
                    self.translated_artifact is not None or self.fallback is not None):
                raise ValueError("invalid direct route result")
        elif self.selected_route == "TRANSLATED":
            if (self.direct_artifact is not None or self.inspection is not None or
                    type(self.translated_artifact) is not NativeMSLTranslatedArtifactV1 or
                    (self.fallback is not None and type(self.fallback) is not NativeMSLFallbackDecisionV1)):
                raise ValueError("invalid translated route result")
        else:
            raise ValueError("invalid selected route")


def _compile_direct(module, entry_selector):
    return compile_native_msl_v1(module, entry_selector)


def _inspect_direct(artifact, eligibility):
    return inspect_native_msl_v1(artifact, eligibility)


def _adapter_once(adapter, module, entry_selector) -> NativeMSLTranslatedArtifactV1:
    try:
        if not callable(adapter):
            raise TypeError("adapter is not callable")
        artifact = adapter(module, entry_selector)
        if type(artifact) is not NativeMSLTranslatedArtifactV1:
            raise TypeError("adapter returned a malformed artifact")
        # Reconstruct the exact record so post-construction mutation/alias attacks
        # cannot cross the router boundary.
        rebuilt = NativeMSLTranslatedArtifactV1(
            artifact.schema, artifact.artifact_identity, artifact.payload, artifact.metadata_json
        )
        if rebuilt != artifact:
            raise ValueError("translated artifact does not round-trip")
        return rebuilt
    except Exception:
        raise NativeMSLRouteErrorV1("NMSL202") from None


def _canonical_unsupported(eligibility) -> bool:
    return (
        type(eligibility) is NativeMSLEligibilityV1 and eligibility.status == "UNSUPPORTED_PROFILE" and
        len(eligibility.diagnostics) == 1 and type(eligibility.diagnostics[0]) is NativeMSLDiagnosticV1 and
        eligibility.diagnostics[0].code == "NMSL100" and
        eligibility.diagnostics[0].message == "unsupported NativeMSL-v1 capability profile" and
        eligibility.diagnostics[0].node_id is None
    )


def route_native_msl_v1(module, entry_selector, policy, translated_adapter, direct_integrity):
    """Apply one exact route policy; fallback exists only for canonical NMSL100."""
    if type(policy) is not NativeMSLRoutePolicyV1:
        raise TypeError("policy must be exact NativeMSLRoutePolicyV1")
    if policy is NativeMSLRoutePolicyV1.TRANSLATED_REQUIRED:
        artifact = _adapter_once(translated_adapter, module, entry_selector)
        return NativeMSLRouteResultV1("ROUTED", "TRANSLATED", None, None, artifact, None, ())

    eligibility = check_native_msl_eligibility_v1(module, entry_selector)
    if eligibility.status != "ELIGIBLE":
        if _canonical_unsupported(eligibility):
            if policy is NativeMSLRoutePolicyV1.DIRECT_REQUIRED:
                return NativeMSLRouteResultV1("UNSUPPORTED", "NONE", None, None, None, None, eligibility.diagnostics)
            artifact = _adapter_once(translated_adapter, module, entry_selector)
            fallback = NativeMSLFallbackDecisionV1(
                "FALLBACK", "NMSL100", eligibility.diagnostics[0].message, artifact.artifact_identity
            )
            return NativeMSLRouteResultV1("ROUTED", "TRANSLATED", None, None, artifact, fallback, ())
        raise NativeMSLCompileErrorV1(eligibility.diagnostics)

    try:
        artifact = _compile_direct(module, entry_selector)
        if type(artifact) is not NativeMSLArtifactV1:
            raise NativeMSLRouteErrorV1("NMSL900")
        inspection = _inspect_direct(artifact, eligibility)
        if type(inspection) is not NativeMSLInspectionV1:
            raise NativeMSLRouteErrorV1("NMSL900")
        validate_native_msl_artifact_v1(module, artifact, inspection, direct_integrity)
    except (NativeMSLCompileErrorV1, NativeMSLInspectionErrorV1, NativeMSLArtifactValidationErrorV1, NativeMSLRouteErrorV1):
        raise
    except Exception:
        raise NativeMSLRouteErrorV1("NMSL900") from None
    return NativeMSLRouteResultV1("ROUTED", "DIRECT", artifact, inspection, None, None, ())


__all__ = (
    "NativeMSLRoutePolicyV1", "NativeMSLRouteDiagnosticV1", "NativeMSLRouteErrorV1",
    "NativeMSLTranslatedArtifactV1", "NativeMSLFallbackDecisionV1", "NativeMSLRouteResultV1",
    "route_native_msl_v1",
)
