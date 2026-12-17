"""Scalar floor(f32) -> f32 for the planetary kernel profile, and the 2D read it unblocks.

`fract(f32)` was already admitted but `floor(f32)` was not -- only `floor(vec3)` --
even though the finite-f32 reference already computes the scalar case. That asymmetry
broke the one place the pair must agree: splitting a fractional planetary coordinate
`u` into an integer base cell and a fractional weight. The weight is `fract(u)`; the
base cell is `i32(floor(u))`. Without scalar floor you reconstruct the cell as
`u - fract(u)`, a different f32 expression that can round into a *different* cell than
`fract` reports -- silently sampling the wrong four texels. Admitting scalar floor is a
one-row widening of the shared `planetary-math/v1` table, so lowering, validation and
the reference interpreter pick it up; the GLSL backend already emits the builtin by
passthrough, so codegen is unchanged.

Two layers, each tested at what it can honestly show:
  * Reference-executable (elementwise): scalar floor, and the floor/fract decomposition
    that reconstructs the coordinate. These run on the CPU reference backend.
  * Gather: a 4-tap bilinear read addresses four *computed* neighbour cells (longitude
    via wrap_index, latitude via clamp). It compiles to structurally correct GLSL, and
    since P2b relaxed the race-free proof to admit read-only gathers it also executes on
    the reference backend (grid is never written). The numerical and boundary checks
    live in test_read_only_gather_v1.py; here we assert only structure and that it runs.
GPU execution is not qualified here (reference + source generation only).
"""
import math
import struct

import pytest

from relativity_kernel_dsl import sdk


def _f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


# floor must be a floor, not a truncation: negatives round toward -inf.
COORDS = [0.0, 0.25, 0.5, 0.99, 1.0, 1.5, 2.75, -0.5, -1.25, -0.0, 383.5, -384.5, 7.0]


def _run_unary(expr, values):
    source = ("field uu: f32[]\nfield out: f32[]\n\n"
              "kernel k(n: i32):\n    for i in range(n):\n"
              f"        out[i] = {expr}\n")
    uu = sdk.CPUArray.from_values(values, dtype="f32")
    out = sdk.CPUArray.from_values([0.0] * len(values), dtype="f32")
    result = sdk.execute(sdk.compile_source(source), "k", backend="reference",
                         parameters={"n": len(values)}, arrays={"uu": uu, "out": out})
    return result.array("out").values()


def _compile_error(source):
    with pytest.raises(sdk.SDKError) as error:
        sdk.compile_source(source)
    return error.value.diagnostic


# ---- reference: scalar floor equals f32(math.floor), including negatives ----

def test_scalar_floor_reference_matches_f32_math_floor():
    got = _run_unary("floor(uu[i])", COORDS)
    assert got == tuple(_f32(math.floor(_f32(c))) for c in COORDS)
    # floor(-0.5) == -1 and floor(-384.5) == -385 -- toward -inf, never truncation.
    assert _run_unary("floor(uu[i])", [-0.5, -384.5]) == (_f32(-1.0), _f32(-385.0))


def test_floor_fract_decomposition_reconstructs_the_coordinate():
    # The whole reason scalar floor must exist: base cell and fractional weight come
    # from the matched builtin pair, so f32(i32(floor(u))) + fract(u) == u exactly.
    got = _run_unary("f32(i32(floor(uu[i]))) + fract(uu[i])", COORDS)
    assert got == tuple(_f32(c) for c in COORDS)


# ---- codegen: scalar floor is the GLSL builtin by passthrough, no helper ----

def test_scalar_floor_emits_glsl_builtin():
    glsl = sdk.compile_source(
        "field uu: f32[]\nfield out: f32[]\n\n"
        "kernel k(n: i32):\n    for i in range(n):\n        out[i] = floor(uu[i])\n"
    ).shaders[0].glsl_source
    assert "floor(" in glsl.split("void main")[1]   # native builtin, same name
    assert "_relativity_floor" not in glsl            # no injected helper, no rename


# ---- regression: vec3 floor stays admitted (the signature is widened, not replaced) ----

def test_vec3_floor_still_admitted():
    glsl = sdk.compile_source(
        "field uu: f32[]\nfield out: f32[]\n\n"
        "kernel k(n: i32):\n    for i in range(n):\n"
        "        out[i] = floor(vec3(uu[i], uu[i], uu[i])).x\n"
    ).shaders[0].glsl_source
    assert glsl.startswith("#version 450")


# ---- rejection: the widened signature is still tight (f32 and vec3 only) ----

@pytest.mark.parametrize("call", [
    "floor(uu[i], uu[i])",   # arity 2 -- no such signature
    "floor(i)",              # u32 parallel index -- not admitted
])
def test_floor_rejects_unsupported_signatures(call):
    diag = _compile_error(
        "field uu: f32[]\nfield out: f32[]\n\n"
        f"kernel k(n: i32):\n    for i in range(n):\n        out[i] = {call}\n")
    assert diag.code in ("INVALID_SOURCE", "IR059")


# ---- the 4-tap bilinear read: compiles correctly, execution gated by the proof ----

BILINEAR_SRC = """field grid: f32[]
field uu: f32[]
field vv: f32[]
field out: f32[]

kernel sample(n: i32, W: i32, H: i32):
    for i in range(n):
        u = uu[i]
        v = vv[i]
        c0 = i32(floor(u))
        r0 = i32(floor(v))
        fu = fract(u)
        fv = fract(v)
        a00 = clamp(r0, 0, H - 1) * W + wrap_index(c0, W)
        a01 = clamp(r0, 0, H - 1) * W + wrap_index(c0 + 1, W)
        a10 = clamp(r0 + 1, 0, H - 1) * W + wrap_index(c0, W)
        a11 = clamp(r0 + 1, 0, H - 1) * W + wrap_index(c0 + 1, W)
        top = mix(grid[a00], grid[a01], fu)
        bot = mix(grid[a10], grid[a11], fu)
        out[i] = mix(top, bot, fv)
"""


def test_bilinear_read_compiles_to_structural_glsl():
    # Latitude clamps at the poles, longitude wraps -- the correct planetary addressing
    # for a flat row-major field. The structure is four texel reads, four wraps, four
    # clamps, two coordinate splits and three interpolations.
    body = sdk.compile_source(BILINEAR_SRC).shaders[0].glsl_source.split("void main")[1]
    assert body.count("floor(") == 2                      # one coordinate split per axis
    assert body.count("fract(") == 2
    assert body.count("_relativity_wrap_index(") == 4     # four neighbour columns
    assert body.count("clamp(") == 4                      # four neighbour rows
    assert body.count("mix(") == 3                        # top, bottom, final blend
    assert body.count("grid[") == 4                       # exactly the four texels


def test_bilinear_gather_executes_on_reference_backend():
    # P2b relaxed the race-free proof to admit read-only gathers (grid is never
    # written), so this bilinear read now *executes* on the CPU reference backend --
    # it no longer merely compiles. The numerical and boundary checks live in
    # test_read_only_gather_v1.py; here we only assert that execution is permitted.
    artifact = sdk.compile_source(BILINEAR_SRC)
    result = sdk.execute(artifact, "sample", backend="reference",
                         parameters={"n": 1, "W": 4, "H": 3},
                         arrays={"grid": sdk.CPUArray.from_values([float(i) for i in range(12)], dtype="f32"),
                                 "uu": sdk.CPUArray.from_values([0.5], dtype="f32"),
                                 "vv": sdk.CPUArray.from_values([0.5], dtype="f32"),
                                 "out": sdk.CPUArray.from_values([0.0], dtype="f32")})
    # (0.5, 0.5) interpolates grid cells 0,1,4,5 -> (0+1+4+5)/4 == 2.5.
    assert result.array("out").values() == (_f32(2.5),)
