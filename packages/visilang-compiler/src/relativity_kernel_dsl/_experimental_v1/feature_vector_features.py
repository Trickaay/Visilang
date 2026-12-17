"""Bounded structured feature_vectors and a lossy, nonsecret harmonic projection.

This layer does not encrypt, authenticate, tokenize text, train a model or
admit memory. It retains exact graph fields separately from derived spectra.
"""
from __future__ import annotations

import math
import re

from .tva_visilang import Edge, Program, ValidationError, canonical_program

FEATURE_VECTOR_SCHEMA = "feature_vector.v1"
FEATURE_SCHEMA = "tva-harmonic.v1"
BINS = 16
MAX_EDGES = 256
MAX_VALUE = 1_000_000
FEATURE_TOLERANCE = 1e-7
_IDENTIFIER = re.compile(r"[A-Za-z0-9_.-]{1,64}\Z", re.ASCII)


def _fields(value, names, label):
    if type(value) is not dict or any(type(k) is not str for k in value):
        raise ValidationError(f"{label} must be an ordinary string-keyed object")
    if set(value) != set(names):
        raise ValidationError(f"{label} has missing or extra fields")


def _identifier(value, label):
    if type(value) is not str or _IDENTIFIER.fullmatch(value) is None:
        raise ValidationError(f"{label} must be 1..64 ASCII identifier characters")


def validate_feature_vector(value: dict) -> dict:
    """Validate profile values and return a detached canonical dictionary.

    Duplicate JSON keys and encoded byte bounds are enforced by the envelope
    parser, before this dictionary API. The embedded old scalar profile is
    restricted to 256 edges and values of absolute magnitude <=1,000,000.
    """
    _fields(value, ("schema", "feature_vector_id", "revision", "context", "program"), "feature_vector")
    if type(value["schema"]) is not str or value["schema"] != FEATURE_VECTOR_SCHEMA:
        raise ValidationError("unsupported feature_vector schema")
    _identifier(value["feature_vector_id"], "feature_vector_id")
    _identifier(value["context"], "context")
    if type(value["revision"]) is not int or not 0 <= value["revision"] <= 2**31 - 1:
        raise ValidationError("revision must be an integer in 0..2^31-1")
    program = value["program"]
    _fields(program, ("schema", "destination", "edges"), "program")
    if type(program["schema"]) is not str or program["schema"] != "tva.message-int.v1":
        raise ValidationError("unsupported program schema")
    raw_edges = program["edges"]
    if type(raw_edges) is not list or len(raw_edges) > MAX_EDGES:
        raise ValidationError("program edges must be an array of at most 256 elements")
    edges = []
    for raw in raw_edges:
        _fields(raw, ("id", "source", "eligible", "polarity", "value"), "edge")
        if type(raw["value"]) is not int or abs(raw["value"]) > MAX_VALUE:
            raise ValidationError("edge value must be an integer with magnitude <=1,000,000")
        edges.append(Edge(raw["id"], raw["source"], raw["eligible"], raw["polarity"], raw["value"]))
    canonical = canonical_program(Program(program["destination"], tuple(edges)))
    return {"schema": FEATURE_VECTOR_SCHEMA, "feature_vector_id": value["feature_vector_id"],
            "revision": value["revision"], "context": value["context"], "program": canonical}


def _bins(canonical):
    values = [0] * BINS
    counts = [0] * BINS
    for edge in canonical["program"]["edges"]:
        if edge["eligible"] and edge["polarity"] != 0:
            index = edge["source"] % BINS
            values[index] += edge["polarity"] * edge["value"]
            counts[index] += 1
    return values, counts


def binned_signals(feature_vector: dict) -> tuple[list[int], list[int]]:
    """Return exact value/count bins; graph identities and order are not retained."""
    return _bins(validate_feature_vector(feature_vector))


def _spectrum(values):
    # Reducing k*j modulo N improves phase accuracy for this fixed finite DFT.
    # Forward normalization is 1/N; both signs are needed to reconstruct bins.
    return [[math.fsum(values[j] * math.cos(-math.tau * ((k * j) % BINS) / BINS)
                       for j in range(BINS)) / BINS,
             math.fsum(values[j] * math.sin(-math.tau * ((k * j) % BINS) / BINS)
                       for j in range(BINS)) / BINS]
            for k in range(BINS)]


def _features(canonical):
    values, counts = _bins(canonical)
    return {"schema": FEATURE_SCHEMA, "bins": BINS,
            "value_spectrum": _spectrum(values), "count_spectrum": _spectrum(counts)}


def harmonic_features(feature_vector: dict) -> dict:
    """Compute all 16 complex coefficients for value and count channels."""
    return _features(validate_feature_vector(feature_vector))


def _pairs(value, label):
    if type(value) is not list or len(value) != BINS:
        raise ValidationError(f"{label} must have 16 complex pairs")
    for pair in value:
        if type(pair) is not list or len(pair) != 2:
            raise ValidationError(f"{label} complex pairs must be arrays of length two")
        for component in pair:
            if type(component) not in (int, float):
                raise ValidationError(f"{label} components must be finite real numbers")
            # The transform of the bounded signal cannot exceed this conservative
            # bound. Check before float conversion to reject enormous Python ints.
            if abs(component) > MAX_EDGES * MAX_VALUE or not math.isfinite(component):
                raise ValidationError(f"{label} component outside finite profile bounds")


def inverse_spectrum(pairs: list) -> list[float]:
    """Recover real bins approximately from a full bounded complex spectrum.

    This returns only the real part. It is a numerical helper for our real-input
    spectra, not a validator that an arbitrary complex array came from a graph.
    """
    _pairs(pairs, "spectrum")
    return [math.fsum(real * math.cos(math.tau * ((k * j) % BINS) / BINS)
                      - imag * math.sin(math.tau * ((k * j) % BINS) / BINS)
                      for k, (real, imag) in enumerate(pairs))
            for j in range(BINS)]


def make_payload(feature_vector: dict) -> dict:
    canonical = validate_feature_vector(feature_vector)
    return {"feature_vector": canonical, "features": _features(canonical)}


def validate_payload(value: dict) -> dict:
    """Validate and recompute a detached payload; reject mismatched features.

    The absolute 1e-7 coefficient tolerance accommodates small numeric encoder
    variation. Return the recomputed canonical view, never promote supplied
    coefficients to canonical memory or use them as authenticators.
    """
    _fields(value, ("feature_vector", "features"), "payload")
    canonical = validate_feature_vector(value["feature_vector"])
    features = value["features"]
    _fields(features, ("schema", "bins", "value_spectrum", "count_spectrum"), "features")
    if type(features["schema"]) is not str or features["schema"] != FEATURE_SCHEMA:
        raise ValidationError("unsupported harmonic feature schema")
    if type(features["bins"]) is not int or features["bins"] != BINS:
        raise ValidationError("harmonic bins must equal 16")
    expected = _features(canonical)
    for key in ("value_spectrum", "count_spectrum"):
        _pairs(features[key], key)
        for got, want in zip(features[key], expected[key]):
            if any(abs(a - b) > FEATURE_TOLERANCE for a, b in zip(got, want)):
                raise ValidationError("harmonic features do not match canonical feature_vector")
    return {"feature_vector": canonical, "features": expected}
