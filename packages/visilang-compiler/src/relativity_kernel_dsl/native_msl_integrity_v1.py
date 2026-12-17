"""Separately trusted substitution-integrity boundary for NativeMSL-v1."""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import hashlib
import inspect
import json
import math
from pathlib import Path
import re

from . import _ir_model as M
from ._ir_dump import dump_module
from ._ir_validation import validate_module
from . import native_msl_v1 as _emitter
from . import native_msl_inspection_v1 as _inspector


_HASH = re.compile(r"[0-9a-f]{64}\Z")
_ERROR = "NativeMSL-v1 artifact integrity validation failed"
_EMITTER_ID = "relativity_kernel_dsl.native_msl_v1:source/v1"
_INSPECTOR_ID = "relativity_kernel_dsl.native_msl_inspection_v1:source/v1"


@dataclass(frozen=True, slots=True)
class NativeMSLIntegrityDiagnosticV1:
    code: str
    message: str
    node_id: None = None

    def __post_init__(self) -> None:
        if type(self) is not NativeMSLIntegrityDiagnosticV1:
            raise TypeError("integrity diagnostic subclasses are unsupported")
        if self.code != "NMSL201" or self.message != _ERROR or self.node_id is not None:
            raise ValueError("invalid NativeMSL-v1 integrity diagnostic")


class NativeMSLArtifactValidationErrorV1(ValueError):
    """Exact closed integrity failure; never carries a partial product."""

    def __init__(self) -> None:
        self.diagnostics = (NativeMSLIntegrityDiagnosticV1("NMSL201", _ERROR),)
        super().__init__(f"NMSL201: {_ERROR}")


@dataclass(frozen=True, slots=True)
class NativeMSLIntegrityV1:
    """Caller-supplied unkeyed hashes: substitution integrity, not provenance."""

    schema: str
    baseline_id: str
    typed_ir_sha256: str
    msl_sha256: str
    metadata_sha256: str
    inspection_sha256: str
    emitter_source_identity: str
    emitter_source_sha256: str
    inspector_source_identity: str
    inspector_source_sha256: str
    provenance_authenticated: bool
    sha256_is_authentication: bool

    def __post_init__(self) -> None:
        if type(self) is not NativeMSLIntegrityV1:
            raise TypeError("NativeMSLIntegrityV1 subclasses are unsupported")
        if self.schema != "relativity.native-msl-integrity/v1":
            raise ValueError("invalid NativeMSL-v1 integrity schema")
        if type(self.baseline_id) is not str or not self.baseline_id or not self.baseline_id.isascii():
            raise TypeError("baseline_id must be an exact nonempty ASCII str")
        for name in (
            "typed_ir_sha256", "msl_sha256", "metadata_sha256", "inspection_sha256",
            "emitter_source_sha256", "inspector_source_sha256",
        ):
            value = getattr(self, name)
            if type(value) is not str or _HASH.fullmatch(value) is None:
                raise TypeError(f"{name} must be an exact lowercase SHA-256 digest")
        if self.emitter_source_identity != _EMITTER_ID or self.inspector_source_identity != _INSPECTOR_ID:
            raise ValueError("source identities must name the frozen NativeMSL-v1 implementations")
        if type(self.provenance_authenticated) is not bool or self.provenance_authenticated is not False:
            raise TypeError("provenance_authenticated must be exact false")
        if type(self.sha256_is_authentication) is not bool or self.sha256_is_authentication is not False:
            raise TypeError("SHA-256 substitution integrity is not authentication")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _source_hash(module, callable_name: str) -> str:
    path = Path(module.__file__).resolve()
    implementation = getattr(module, callable_name)
    if not callable(implementation):
        raise TypeError("NativeMSL implementation is not callable")
    source = inspect.getsource(implementation).encode("utf-8")
    identity = f"{implementation.__module__}:{implementation.__qualname__}".encode("utf-8")
    return _sha(path.read_bytes() + b"\x00" + identity + b"\x00" + source)


def native_msl_source_identities_v1() -> tuple[str, str, str, str]:
    """Expose current implementation identities for a trusted baseline builder."""
    return (
        _EMITTER_ID, _source_hash(_emitter, "compile_native_msl_v1"),
        _INSPECTOR_ID, _source_hash(_inspector, "inspect_native_msl_v1"),
    )


def _plain(value):
    kind = type(value)
    if value is None or kind in (str, int, bool):
        return value
    if kind is float:
        if not math.isfinite(value):
            raise ValueError("nonfinite value")
        return value
    if kind is bytes:
        return {"bytes_sha256": _sha(value), "length": len(value)}
    if kind is tuple:
        return [_plain(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    raise TypeError("noncanonical value")


def _canonical_json(document: object) -> str:
    return json.dumps(document, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"


def dump_native_msl_metadata_json_v1(artifact) -> str:
    """Canonical complete semantic metadata for one exact direct artifact."""
    if type(artifact) is not _emitter.NativeMSLArtifactV1:
        raise TypeError("artifact must be exact NativeMSLArtifactV1")
    document = _plain(artifact)
    # Source and TypedIR bytes have dedicated integrity bindings; metadata retains
    # their exact digests and lengths rather than duplicating the documents.
    document["typed_ir_dump"] = {"sha256": _sha(artifact.typed_ir_dump.encode("utf-8")), "length": len(artifact.typed_ir_dump.encode("utf-8"))}
    document["msl_source"] = {"sha256": _sha(artifact.msl_utf8), "length": len(artifact.msl_utf8)}
    document["msl_utf8"] = {"sha256": _sha(artifact.msl_utf8), "length": len(artifact.msl_utf8)}
    return _canonical_json(document)


def dump_native_msl_inspection_json_v1(inspection) -> str:
    """Canonical complete JSON for one exact independent inspection."""
    if type(inspection) is not _inspector.NativeMSLInspectionV1:
        raise TypeError("inspection must be exact NativeMSLInspectionV1")
    return _canonical_json(_plain(inspection))


def _bad() -> None:
    raise NativeMSLArtifactValidationErrorV1()


def validate_native_msl_artifact_v1(module, artifact, inspection, integrity) -> None:
    """Rebuild all direct products from canonical TypedIR and compare exactly.

    The required integrity record is supplied separately. Its SHA-256 values only
    detect substitution relative to that trusted record; they authenticate neither
    origin nor provenance. No observation hooks or caller-selected implementations
    are accepted at this boundary.
    """
    try:
        if (type(module) is not M.IRModule or
                type(artifact) is not _emitter.NativeMSLArtifactV1 or
                type(inspection) is not _inspector.NativeMSLInspectionV1 or
                type(integrity) is not NativeMSLIntegrityV1):
            _bad()
        rebuilt_integrity = NativeMSLIntegrityV1(
            *(getattr(integrity, field.name) for field in fields(NativeMSLIntegrityV1))
        )
        if rebuilt_integrity != integrity:
            _bad()
        if validate_module(module):
            _bad()
        canonical_dump = dump_module(module)
        if type(canonical_dump) is not str or canonical_dump != artifact.typed_ir_dump:
            _bad()
        if _sha(canonical_dump.encode("utf-8")) != integrity.typed_ir_sha256:
            _bad()
        emitter_id, emitter_sha, inspector_id, inspector_sha = native_msl_source_identities_v1()
        if (integrity.emitter_source_identity != emitter_id or integrity.emitter_source_sha256 != emitter_sha or
                integrity.inspector_source_identity != inspector_id or integrity.inspector_source_sha256 != inspector_sha):
            _bad()
        eligibility = _emitter.check_native_msl_eligibility_v1(module, M.EntryId(artifact.entry_id))
        if type(eligibility) is not _emitter.NativeMSLEligibilityV1 or eligibility.status != "ELIGIBLE":
            _bad()
        rebuilt = _emitter.compile_native_msl_v1(module, M.EntryId(artifact.entry_id))
        if type(rebuilt) is not _emitter.NativeMSLArtifactV1 or rebuilt != artifact:
            _bad()
        rebuilt_inspection = _inspector.inspect_native_msl_v1(rebuilt, eligibility)
        if type(rebuilt_inspection) is not _inspector.NativeMSLInspectionV1 or rebuilt_inspection != inspection:
            _bad()
        metadata_json = dump_native_msl_metadata_json_v1(rebuilt)
        inspection_json = dump_native_msl_inspection_json_v1(rebuilt_inspection)
        if (_sha(rebuilt.msl_utf8) != integrity.msl_sha256 or
                _sha(metadata_json.encode("utf-8")) != integrity.metadata_sha256 or
                _sha(inspection_json.encode("utf-8")) != integrity.inspection_sha256):
            _bad()
    except NativeMSLArtifactValidationErrorV1:
        raise
    except Exception:
        raise NativeMSLArtifactValidationErrorV1() from None


__all__ = (
    "NativeMSLIntegrityDiagnosticV1", "NativeMSLArtifactValidationErrorV1", "NativeMSLIntegrityV1",
    "native_msl_source_identities_v1", "dump_native_msl_metadata_json_v1",
    "dump_native_msl_inspection_json_v1", "validate_native_msl_artifact_v1",
)
