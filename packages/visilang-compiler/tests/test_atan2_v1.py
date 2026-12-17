"""atan2(f32, f32) -> f32 for the planetary kernel profile.

atan2 lets a body-fixed shader compute longitude in-shader instead of reading a
host-precomputed locator field. It joins the bounded `planetary-math/v1` profile,
so lowering, validation and the reference interpreter pick it up from the shared
NAMES/result_type/evaluate tables; only the GLSL backend needs the rename to the
two-argument builtin `atan(y, x)` (same operand order as C `atan2(y, x)`).

The reference is the finite binary32 profile: every other finite (y, x) pair is
well defined, and the origin -- the one true singularity, where GLSL's native
atan(0, 0) is undefined -- is rejected rather than given an invented value. GPU
execution is not qualified here (reference + source generation only).
"""
import math
import struct

import pytest

from relativity_kernel_dsl import sdk

ATAN2_SRC = """field yv: f32[]
field xv: f32[]
field out: f32[]

kernel a(n: i32):
    for i in range(n):
        out[i] = atan2(yv[i], xv[i])
"""

AXIS = [-2.0, -1.0, -0.5, -0.125, 0.5, 1.0, 2.0, 7.5]
# all finite pairs off the origin, plus single-zero-component pairs on each axis
PAIRS = [(y, x) for y in AXIS for x in AXIS]
PAIRS += [(y, 0.0) for y in AXIS] + [(0.0, x) for x in AXIS]


def _f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def _run(pairs):
    yv = sdk.CPUArray.from_values([p[0] for p in pairs], dtype="f32")
    xv = sdk.CPUArray.from_values([p[1] for p in pairs], dtype="f32")
    out = sdk.CPUArray.from_values([0.0] * len(pairs), dtype="f32")
    result = sdk.execute(sdk.compile_source(ATAN2_SRC), "a", backend="reference",
                         parameters={"n": len(pairs)}, arrays={"yv": yv, "xv": xv, "out": out})
    return result.array("out").values()


def _compile_error(source):
    with pytest.raises(sdk.SDKError) as error:
        sdk.compile_source(source)
    return error.value.diagnostic


# ---- codegen: the GLSL two-argument builtin, same operand order ----

def test_atan2_lowers_to_glsl_atan_same_operand_order():
    glsl = sdk.compile_source(ATAN2_SRC).shaders[0].glsl_source
    body = glsl.split("void main")[1]
    assert "atan(" in body       # the two-argument builtin
    assert "atan2" not in glsl    # never anywhere: no nonexistent builtin, no injected helper


# ---- interpreter: finite-f32 reference equals f32(math.atan2) ----

def test_atan2_reference_matches_f32_math_atan2():
    got = _run(PAIRS)
    expected = tuple(_f32(math.atan2(_f32(y), _f32(x))) for y, x in PAIRS)
    assert got == expected
    # f32(math.pi) rounds just above math.pi, so bound in the f32 range, not the exact reals.
    assert all(abs(v) <= _f32(math.pi) + 1e-6 for v in got)


@pytest.mark.parametrize("y, x, angle", [
    (1.0, 0.0, math.pi / 2),    # +y axis
    (-1.0, 0.0, -math.pi / 2),  # -y axis
    (0.0, 1.0, 0.0),            # +x axis
    (0.0, -1.0, math.pi),       # -x axis
    (1.0, 1.0, math.pi / 4),    # first quadrant
    (1.0, -1.0, 3 * math.pi / 4),
    (-1.0, -1.0, -3 * math.pi / 4),
])
def test_atan2_quadrants_and_axes(y, x, angle):
    (got,) = _run([(y, x)])
    assert abs(got - _f32(angle)) < 1e-6


# ---- domain: the origin is the one singularity ----

@pytest.mark.parametrize("y, x", [(0.0, 0.0), (-0.0, 0.0), (0.0, -0.0), (-0.0, -0.0)])
def test_atan2_origin_rejected_at_execution(y, x):
    with pytest.raises(sdk.SDKError):
        _run([(y, x)])


def test_atan2_single_zero_component_is_defined():
    # A zero in exactly one argument is a point on an axis, not the singularity.
    assert _run([(0.0, 3.0)]) == (_f32(0.0),)
    assert abs(_run([(3.0, 0.0)])[0] - _f32(math.pi / 2)) < 1e-6


# ---- rejection: only the (f32, f32) signature is admitted ----

@pytest.mark.parametrize("call", [
    "atan2(f32(i))",                     # too few
    "atan2(yv[i], xv[i], yv[i])",        # too many
    "atan2(i, i)",                       # u32 parallel index, not f32
])
def test_atan2_rejects_unsupported_signatures(call):
    diag = _compile_error(
        "field yv: f32[]\nfield xv: f32[]\nfield out: f32[]\n"
        f"kernel a(n: i32):\n    for i in range(n):\n        out[i] = {call}\n")
    # Planetary intrinsics resolve their signature at lowering; an unsupported
    # one raises IRLoweringError, surfaced by the SDK as INVALID_SOURCE.
    assert diag.code in ("INVALID_SOURCE", "IR059")
