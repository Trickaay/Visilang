"""Frozen Slice 8 evidence contract for the bounded legacy differential.

This private module contains records, fixed bounds, and a pure checker only.  It
performs no filesystem access or imports of the live legacy implementation; the
trusted oracle remains an explicit test-only concern.
"""
from __future__ import annotations

from dataclasses import dataclass
import re


EXHAUSTIVE_CASES_V1 = 89_553
RANDOM_CASES_V1 = 256
EXCLUDED_CASES_V1 = 14
_SHA256 = re.compile(r"^[0-9a-f]{64}$")

# Frozen after the independent test-only legacy/native run.
_EXPECTED_HASHES_V1 = (
    "63fe7b6e5db1383966f54441758420476ff1c3b3603610b838816d63ee8b65ed",
    "80ecc695270d56d20802f603b23c26fcb42b1a845b8b7d1536dac6af2433ae24",
    "35ae8caa613df32e1ba9e1ae6f278e54520e311c7db1d034d62941b82a8c0359",
    "b4ea2baeb90c5e00b534cdb7bbe62572b227d88a65147fe80349196b3c98bee0",
    "8f54e449041f3791d66e61f72d8f87090d9efb40be5ac4af2ba0a89dd4b1ad30",
)


@dataclass(frozen=True, slots=True)
class LegacyDifferentialEvidenceV1:
    """Exact immutable aggregate from the test-only trusted differential run."""

    exhaustive_cases: int
    random_cases: int
    excluded_cases: int
    mismatch_count: int
    exhaustive_input_sha256: str
    exhaustive_output_sha256: str
    random_input_sha256: str
    random_output_sha256: str
    excluded_sha256: str

    def __post_init__(self) -> None:
        for name in ("exhaustive_cases", "random_cases", "excluded_cases", "mismatch_count"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise TypeError(f"{name} must be an exact nonnegative int")
        for name in (
            "exhaustive_input_sha256", "exhaustive_output_sha256",
            "random_input_sha256", "random_output_sha256", "excluded_sha256",
        ):
            value = getattr(self, name)
            if type(value) is not str or _SHA256.fullmatch(value) is None:
                raise TypeError(f"{name} must be one lowercase SHA-256")


def check_legacy_differential_evidence_v1(
    evidence: LegacyDifferentialEvidenceV1,
) -> LegacyDifferentialEvidenceV1:
    """Fail closed on omissions, caps, mismatches, drift, or forged aggregates."""
    if type(evidence) is not LegacyDifferentialEvidenceV1:
        raise TypeError("evidence must be an exact LegacyDifferentialEvidenceV1 record")
    if evidence.exhaustive_cases != EXHAUSTIVE_CASES_V1:
        raise ValueError("exhaustive case count is incomplete or capped")
    if evidence.random_cases != RANDOM_CASES_V1:
        raise ValueError("random case count is incomplete or capped")
    if evidence.excluded_cases != EXCLUDED_CASES_V1:
        raise ValueError("excluded malformed-domain count is incomplete or capped")
    if evidence.mismatch_count != 0:
        raise ValueError("legacy differential mismatch detected")
    hashes = (
        evidence.exhaustive_input_sha256, evidence.exhaustive_output_sha256,
        evidence.random_input_sha256, evidence.random_output_sha256,
        evidence.excluded_sha256,
    )
    if hashes != _EXPECTED_HASHES_V1:
        raise ValueError("legacy differential evidence hash drift or forgery detected")
    return evidence
