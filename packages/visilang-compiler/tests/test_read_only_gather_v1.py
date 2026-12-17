"""P2b: bounded read-only gather execution on the reference backend.

The reference interpreter's race-free proof used to require *every* array read to be
at the invocation index, so a data-dependent gather (a bilinear tap addressing four
computed neighbour cells) compiled to correct GLSL but could not be executed on CPU.
That was stricter than correctness requires: reads never race -- only concurrent
writes to the same cell do. Each resource is a distinct buffer (the interpreter copies
every supplied array into its own bytearray), so the only aliasing possible is a
resource with itself, i.e. a resource that is both read and written.

P2b relaxes the proof: a read at a non-invocation index is permitted when the resource
is read-only for the whole dispatch (never the target of a Store/AtomicAdd in the entry
or a helper it calls). Writes stay pinned to the invocation index, and a non-invocation
read of a *written* resource is still rejected. Bounds are checked at execution. GLSL
generation is unchanged. GPU execution is not qualified here (reference semantics only).

The numerical check uses an independent textbook bilinear in double precision and
requires the f32 reference to agree within a tight tolerance, across interior, seam
(longitude wrap) and pole (latitude clamp) samples.
"""
import math
import struct

import pytest

from relativity_kernel_dsl import sdk


def _f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


# ---- positive: a read-only gather executes ----

def test_read_only_gather_at_computed_index_executes():
    # out (written at i) reads table (never written) at a computed, non-invocation
    # index. Permitted now; the gathered values come back in invocation order.
    source = ("field table: i32[]\nfield out: i32[]\n\n"
              "kernel k(n: i32, W: i32):\n    for i in range(n):\n"
              "        out[i] = table[wrap_index(i32(i) + 1, W)]\n")
    table = sdk.CPUArray.from_values([10, 20, 30, 40], dtype="i32")
    out = sdk.CPUArray.from_values([0, 0, 0, 0], dtype="i32")
    result = sdk.execute(sdk.compile_source(source), "k", backend="reference",
                         parameters={"n": 4, "W": 4}, arrays={"table": table, "out": out})
    # out[i] = table[(i+1) % 4]: a left-rotate by one.
    assert result.array("out").values() == (20, 30, 40, 10)
    assert table.values() == (10, 20, 30, 40)   # read-only buffer untouched


def test_read_only_gather_at_constant_index_executes():
    # A constant index is also non-invocation; a read-only resource makes it safe.
    source = ("field table: f32[]\nfield out: f32[]\n\n"
              "kernel k(n: i32):\n    for i in range(n):\n        out[i] = table[0]\n")
    table = sdk.CPUArray.from_values([7.5, 1.0, 2.0], dtype="f32")
    out = sdk.CPUArray.from_values([0.0, 0.0, 0.0], dtype="f32")
    result = sdk.execute(sdk.compile_source(source), "k", backend="reference",
                         parameters={"n": 3}, arrays={"table": table, "out": out})
    assert result.array("out").values() == (_f32(7.5), _f32(7.5), _f32(7.5))


# ---- positive: the 4-tap bilinear read, against an independent reference ----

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

_W, _H = 4, 3
_GRID = [float(r * 10 + c) for r in range(_H) for c in range(_W)]
# interior; the corner; the longitude seam (u near W wraps to column 0); the north
# pole (v < 0 clamps to row 0); the south pole (v beyond H-1 clamps to the last row).
_SAMPLES = [(1.25, 0.5), (0.0, 0.0), (3.75, 1.0), (-0.5, 1.5),
            (0.5, -0.4), (0.5, 2.9), (3.9, 2.9)]


def _independent_bilinear(u, v):
    """Textbook bilinear in double precision -- longitude wraps, latitude clamps.
    Deliberately unrelated to the interpreter's evaluation order."""
    c0, r0 = math.floor(u), math.floor(v)
    fu, fv = u - c0, v - r0

    def texel(r, c):
        rr = min(max(int(r), 0), _H - 1)
        cc = int(c) % _W
        return _GRID[rr * _W + cc]

    top = texel(r0, c0) * (1 - fu) + texel(r0, c0 + 1) * fu
    bot = texel(r0 + 1, c0) * (1 - fu) + texel(r0 + 1, c0 + 1) * fu
    return top * (1 - fv) + bot * fv


def _run_bilinear():
    uu = sdk.CPUArray.from_values([s[0] for s in _SAMPLES], dtype="f32")
    vv = sdk.CPUArray.from_values([s[1] for s in _SAMPLES], dtype="f32")
    grid = sdk.CPUArray.from_values(_GRID, dtype="f32")
    out = sdk.CPUArray.from_values([0.0] * len(_SAMPLES), dtype="f32")
    result = sdk.execute(sdk.compile_source(BILINEAR_SRC), "sample", backend="reference",
                         parameters={"n": len(_SAMPLES), "W": _W, "H": _H},
                         arrays={"grid": grid, "uu": uu, "vv": vv, "out": out})
    return result.array("out").values()


def test_bilinear_read_executes_and_matches_independent_reference():
    got = _run_bilinear()
    expected = [_independent_bilinear(u, v) for u, v in _SAMPLES]
    assert len(got) == len(expected)
    for (u, v), g, e in zip(_SAMPLES, got, expected):
        assert abs(g - e) <= 1e-5, f"sample ({u}, {v}): {g} vs {e}"


def test_bilinear_pole_clamp_collapses_to_longitude_interpolation():
    # Below the north pole both latitude taps clamp to row 0, so the result is a pure
    # longitude blend on that row: at u=0.5 that is (grid[0] + grid[1]) / 2 == 0.5.
    (got,) = _run_one(0.5, -0.4)
    assert got == _f32(0.5)


def test_bilinear_longitude_seam_wraps():
    # At u=3.9 on a 4-column grid, the right tap is column 0 of the same row, not an
    # out-of-bounds column 4. Row 2 clamps: mix(grid[11]=23, grid[8]=20, 0.9) == 20.3.
    (got,) = _run_one(3.9, 2.9)
    assert abs(got - _f32(20.3)) <= 1e-5


def _run_one(u, v):
    uu = sdk.CPUArray.from_values([u], dtype="f32")
    vv = sdk.CPUArray.from_values([v], dtype="f32")
    grid = sdk.CPUArray.from_values(_GRID, dtype="f32")
    out = sdk.CPUArray.from_values([0.0], dtype="f32")
    result = sdk.execute(sdk.compile_source(BILINEAR_SRC), "sample", backend="reference",
                         parameters={"n": 1, "W": _W, "H": _H},
                         arrays={"grid": grid, "uu": uu, "vv": vv, "out": out})
    return result.array("out").values()


def test_bilinear_is_deterministic_across_runs():
    assert _run_bilinear() == _run_bilinear()


# ---- negative: the write path and the written-resource read stay closed ----

def test_non_invocation_read_of_a_written_resource_is_rejected():
    # buf is read AND written -- a read-after-write race. Still rejected.
    source = ("field buf: f32[]\n\n"
              "kernel k(n: i32, W: i32):\n    for i in range(n):\n"
              "        buf[i] = buf[wrap_index(i32(i) + 1, W)]\n")
    with pytest.raises(sdk.SDKError) as error:
        sdk.execute(sdk.compile_source(source), "k", backend="reference",
                    parameters={"n": 4, "W": 4},
                    arrays={"buf": sdk.CPUArray.from_values([1.0, 2.0, 3.0, 4.0], dtype="f32")})
    assert "non-invocation read of a written resource" in str(error.value)


def test_non_invocation_store_is_still_rejected():
    # The write restriction is untouched: a store must be at the invocation index.
    source = ("field grid: f32[]\nfield out: f32[]\n\n"
              "kernel k(n: i32, W: i32):\n    for i in range(n):\n"
              "        out[wrap_index(i32(i) + 1, W)] = grid[i]\n")
    with pytest.raises(sdk.SDKError) as error:
        sdk.execute(sdk.compile_source(source), "k", backend="reference",
                    parameters={"n": 4, "W": 4},
                    arrays={"grid": sdk.CPUArray.from_values([1.0, 2.0, 3.0, 4.0], dtype="f32"),
                            "out": sdk.CPUArray.from_values([0.0] * 4, dtype="f32")})
    assert "non-invocation store index" in str(error.value)


def test_out_of_bounds_gather_is_caught_at_execution():
    # A read-only gather still bounds-checks every computed index at execution.
    source = ("field grid: f32[]\nfield out: f32[]\n\n"
              "kernel k(n: i32):\n    for i in range(n):\n        out[i] = grid[i32(i) + 1000]\n")
    with pytest.raises(sdk.SDKError) as error:
        sdk.execute(sdk.compile_source(source), "k", backend="reference",
                    parameters={"n": 2},
                    arrays={"grid": sdk.CPUArray.from_values([1.0, 2.0], dtype="f32"),
                            "out": sdk.CPUArray.from_values([0.0, 0.0], dtype="f32")})
    assert "bounds check failed on load" in str(error.value)
