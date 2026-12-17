"""wrap_index(i32, i32) -> i32 and the sharpened IR056 mixed-% diagnostic.

Longitude wrapping decision for the Windows pipeline: mixed-integral % stays
strict (converting a negative index to u32 first produces the wrong column --
u32(-1) % 384 == 255, not 383, silently moving water/heat to the wrong place),
IR056 now names the operator, operand types and a safe remedy, and a checked
wrap_index helper gives the unique column in [0, width) for a signed index.

The wrap_index reference is the INT_MIN-safe floor-modulo (never negating the
index, never adding the width unconditionally). These checks cover the diagnostic,
the interpreter (reference backend), the generated GLSL and the rejection paths;
actual GPU execution is out of scope here (the SDK reports native execution as
unverified). The accompanying integer oracle is plain Python i % width.
"""
import pytest

from relativity_kernel_dsl import sdk

WRAP_SRC = """field idx: i32[]
field out: i32[]

kernel wrap(n: i32, width: i32):
    for i in range(n):
        out[i] = wrap_index(idx[i], width)
"""

WIDTHS = [1, 3, 384, 2 ** 31 - 1]
INDICES = [-2 ** 31, -769, -385, -384, -383, -1, 0, 1, 383, 384, 385, 769, 2 ** 31 - 1]


def _compile_error(source):
    with pytest.raises(sdk.SDKError) as error:
        sdk.compile_source(source)
    return error.value.diagnostic


# ---- the sharpened IR056 diagnostic ----

def test_mixed_integral_modulo_reports_detailed_ir056():
    # i lowers to u32 (gl_GlobalInvocationID.x); width is i32 -> strict % rejects.
    diag = _compile_error(
        "field dst: f32[]\nkernel w(n: i32, width: i32):\n"
        "    for i in range(n):\n        dst[i] = f32(i % width)\n")
    assert diag.code == "IR056"
    message = diag.message
    assert "u32" in message and "i32" in message          # both operand types named
    assert "%" in message                                  # the operator
    assert "wrap_index" in message                         # the safe remedy


def test_same_type_and_cast_modulo_still_emit():
    # Strict same-type remainder semantics are intact: the documented workarounds
    # and a pure i32 % i32 continue to compile unchanged.
    for expr in ("i32(i) % width", "width % 3", "width % width"):
        art = sdk.compile_source(
            f"field dst: f32[]\nkernel w(n: i32, width: i32):\n"
            f"    for i in range(n):\n        dst[i] = f32({expr})\n")
        assert art.shaders[0].glsl_source.startswith("#version 450")


# ---- codegen: the helper is emitted only where used ----

def test_wrap_index_emits_helper_and_call():
    glsl = sdk.compile_source(WRAP_SRC).shaders[0].glsl_source
    assert "int _relativity_wrap_index(int index, int width)" in glsl
    assert "_relativity_wrap_index(" in glsl.split("void main")[1]   # called in the body


def test_helper_absent_when_wrap_index_unused():
    # A kernel that does not use wrap_index must not gain the helper (existing
    # output stays byte for byte unchanged).
    glsl = sdk.compile_source(
        "field out: i32[]\nkernel w(n: i32, width: i32):\n"
        "    for i in range(n):\n        out[i] = i32(i) % width\n").shaders[0].glsl_source
    assert "_relativity_wrap_index" not in glsl


# ---- interpreter: values equal floor-modulo across the matrix ----

@pytest.mark.parametrize("width", WIDTHS)
def test_wrap_index_values_match_floor_modulo(width):
    idx = sdk.CPUArray.from_values(INDICES, dtype="i32")
    out = sdk.CPUArray.from_values([0] * len(INDICES), dtype="i32")
    result = sdk.execute(sdk.compile_source(WRAP_SRC), "wrap", backend="reference",
                         parameters={"n": len(INDICES), "width": width},
                         arrays={"idx": idx, "out": out})
    got = result.array("out").values()
    assert got == tuple(i % width for i in INDICES)
    assert all(0 <= v < width for v in got)
    assert idx.values() == tuple(INDICES)   # inputs preserved


def test_negative_longitude_counterexample():
    # The 384-column ocean: one column west of index 0 is 383, never 255.
    idx = sdk.CPUArray.from_values([-1], dtype="i32")
    out = sdk.CPUArray.from_values([0], dtype="i32")
    result = sdk.execute(sdk.compile_source(WRAP_SRC), "wrap", backend="reference",
                         parameters={"n": 1, "width": 384}, arrays={"idx": idx, "out": out})
    assert result.array("out").values() == (383,)
    assert (2 ** 32 - 1) % 384 == 255        # what converting -1 to u32 first would give


def test_int_min_index_is_handled_without_overflow():
    # INT_MIN must not be negated. floor-mod(-2**31, 384) == 256.
    idx = sdk.CPUArray.from_values([-2 ** 31], dtype="i32")
    out = sdk.CPUArray.from_values([0], dtype="i32")
    result = sdk.execute(sdk.compile_source(WRAP_SRC), "wrap", backend="reference",
                         parameters={"n": 1, "width": 384}, arrays={"idx": idx, "out": out})
    assert result.array("out").values() == ((-2 ** 31) % 384,) == (256,)


# ---- rejection paths ----

@pytest.mark.parametrize("width_literal", ["0", "-1"])
def test_wrap_index_rejects_nonpositive_literal_width(width_literal):
    diag = _compile_error(
        "field out: i32[]\nkernel w(n: i32):\n"
        f"    for i in range(n):\n        out[i] = wrap_index(i32(i), {width_literal})\n")
    assert diag.code == "IR091"


def test_wrap_index_runtime_negative_width_rejected_at_execution():
    # A width that is a runtime expression (0 - 1), not a literal, compiles --
    # the literal check only sees literals -- and is caught at execution by the
    # positive-width precondition. This is the literal/runtime split the spec
    # distinguishes.
    art = sdk.compile_source(
        "field out: i32[]\nkernel w(n: i32):\n"
        "    for i in range(n):\n        out[i] = wrap_index(i32(i), 0 - 1)\n")
    with pytest.raises(sdk.SDKError):
        sdk.execute(art, "w", backend="reference", parameters={"n": 1},
                    arrays={"out": sdk.CPUArray.from_values([0], dtype="i32")})


def test_wrap_index_accepts_positive_literal_width():
    art = sdk.compile_source(
        "field out: i32[]\nkernel w(n: i32):\n"
        "    for i in range(n):\n        out[i] = wrap_index(i32(i), 384)\n")
    assert "_relativity_wrap_index" in art.shaders[0].glsl_source


def test_wrap_index_runtime_zero_width_rejected_at_execution():
    with pytest.raises(sdk.SDKError):
        sdk.execute(sdk.compile_source(WRAP_SRC), "wrap", backend="reference",
                    parameters={"n": 1, "width": 0},
                    arrays={"idx": sdk.CPUArray.from_values([5], dtype="i32"),
                            "out": sdk.CPUArray.from_values([0], dtype="i32")})


@pytest.mark.parametrize("call", [
    "wrap_index(i32(i))",                 # too few arguments
    "wrap_index(i32(i), width, width)",   # too many
    "wrap_index(f32(i), f32(width))",     # wrong operand types
])
def test_wrap_index_rejects_bad_signatures(call):
    diag = _compile_error(
        "field out: i32[]\nkernel w(n: i32, width: i32):\n"
        f"    for i in range(n):\n        out[i] = {call}\n")
    # Unsupported signatures surface as IR059 (unsupported intrinsic signature)
    # or, when the result type cannot even be formed, an invalid-source parse.
    assert diag.code in ("IR059", "INVALID_SOURCE")
