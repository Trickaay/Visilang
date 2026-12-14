"""Public SDK tests: reference numerical results, ownership and honest capabilities."""
from dataclasses import FrozenInstanceError
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl import sdk

SOURCE = """field source_values: f32[]
field output_values: f32[]

kernel scale_values(n: i32, scale: f32):
    for i in range(n):
        output_values[i] = source_values[i] * scale
"""


def test_headless_import_has_no_optional_imports():
    code = "import sys; from relativity_kernel_dsl import sdk; sdk.capabilities(); " \
           "assert not any(x in sys.modules for x in ('dspy', 'pygame', 'sdl3', 'numpy', 'mlx'))"
    subprocess.run([sys.executable, "-c", code], check=True,
                   env={**os.environ, "PYTHONPATH": str(Path(__file__).parents[1] / "src")})


def test_source_compile_inspect_and_determinism():
    assert sdk.validate_source(SOURCE) == ()
    first = sdk.compile_source(SOURCE, target="glsl")
    second = sdk.compile_source(SOURCE, target="glsl")
    assert first == second
    assert first.shaders[0].name == "scale_values"
    assert "#version 450" in first.shaders[0].glsl_source
    detail = sdk.inspect_artifact(first)
    assert detail["execution_kind"] == "source_generation"
    assert detail["native_execution_verified"] is False
    assert detail["entries"][0]["parameters"] == [["n", "i32"], ["scale", "f32"]]
    json.dumps(detail)


def test_existing_imports_and_direct_codegen_unchanged():
    from relativity_kernel_dsl.parser import parse
    from relativity_kernel_dsl.typed_ir import lower_module, dump_module
    from relativity_kernel_dsl._ir_codegen_glsl import compile_ir_kernel_direct
    ir = lower_module(parse(SOURCE), source_id="<python>")
    actual = sdk.compile_source(SOURCE)
    assert actual.canonical_ir == dump_module(ir)
    assert actual.shaders[0] == compile_ir_kernel_direct(ir, "scale_values")


def test_owned_cpu_array_and_reference_results():
    mutable = [1.25, -2.0, 0.5]
    source = sdk.CPUArray.from_values(mutable, dtype="f32")
    output = sdk.CPUArray.from_values([0.0, 0.0, 0.0], dtype="f32")
    mutable[0] = 99.0
    artifact = sdk.compile_source(SOURCE)
    result = sdk.execute(artifact, "scale_values", backend="reference",
                         parameters={"n": 3, "scale": 2.0},
                         arrays={"source_values": source, "output_values": output})
    assert result.array("output_values").values() == (2.5, -4.0, 1.0)
    assert source.values() == (1.25, -2.0, 0.5)
    assert output.values() == (0.0, 0.0, 0.0)
    assert source.shape == (3,) and source.strides == (4,)
    assert result.execution_kind == "reference"
    assert result.native_execution_verified is False
    with pytest.raises(FrozenInstanceError):
        source.dtype = "u32"


@pytest.mark.parametrize("dtype,values", [
    ("f32", [math.nan]), ("f32", [math.inf]), ("f32", [1e100]),
    ("i32", [True]), ("i32", [1.0]), ("i32", [2**31]),
    ("u32", [-1]), ("u32", [2**32]), ("f64", [1.0]),
])
def test_array_contract_rejects_lossy_or_unsupported_values(dtype, values):
    with pytest.raises(sdk.SDKError) as error:
        sdk.CPUArray.from_values(values, dtype=dtype)
    assert error.value.diagnostic.code == "INVALID_ARRAY"


def test_direct_array_constructor_validates_payload():
    with pytest.raises(sdk.SDKError):
        sdk.CPUArray("f32", b"x")
    with pytest.raises(sdk.SDKError):
        sdk.CPUArray("f32", bytearray(4))
    with pytest.raises(sdk.SDKError):
        sdk.CPUArray("f32", b"\x00\x00\xc0\x7f")


@pytest.mark.parametrize("target", ["msl", "cuda", "native"])
def test_unsupported_compilation_targets_are_explicit(target):
    with pytest.raises(sdk.SDKError) as error:
        sdk.compile_source(SOURCE, target=target)
    assert error.value.diagnostic.code == "UNSUPPORTED_TARGET"


def test_syntax_diagnostics_do_not_execute_source():
    diagnostics = sdk.validate_source("signature Answer")
    assert diagnostics and diagnostics[0].code == "INVALID_SOURCE"
    with pytest.raises(sdk.SDKError) as error:
        sdk.parse_source("signature Answer")
    assert error.value.diagnostic.code == "INVALID_SOURCE"


@pytest.mark.parametrize("backend", ["native", "recording", "mlx", "gpu"])
def test_unavailable_execution_never_falls_back(backend):
    with pytest.raises(sdk.SDKError) as error:
        sdk.execute(sdk.compile_source(SOURCE), "scale_values", backend=backend,
                    parameters={}, arrays={})
    assert error.value.diagnostic.code == "UNSUPPORTED_BACKEND"


@pytest.mark.parametrize("parameters", [
    {"n": True, "scale": 2.0}, {"n": -1, "scale": 2.0},
    {"n": 2**32, "scale": 2.0}, {"n": 1, "scale": float("nan")},
    {"n": 1}, {"n": 1, "scale": 2.0, "extra": 1},
])
def test_parameter_rejection_preserves_inputs(parameters):
    values = sdk.CPUArray.from_values([1.0], dtype="f32")
    with pytest.raises(sdk.SDKError):
        sdk.execute(sdk.compile_source(SOURCE), "scale_values", backend="reference",
                    parameters=parameters, arrays={"source_values": values, "output_values": values})
    assert values.values() == (1.0,)


def test_wrong_dtype_and_out_of_bounds_rejected():
    artifact = sdk.compile_source(SOURCE)
    good = sdk.CPUArray.from_values([1.0], dtype="f32")
    wrong = sdk.CPUArray.from_values([1], dtype="i32")
    with pytest.raises(sdk.SDKError, match="dtype"):
        sdk.execute(artifact, "scale_values", backend="reference", parameters={"n": 1, "scale": 2.0},
                    arrays={"source_values": wrong, "output_values": good})
    with pytest.raises(sdk.SDKError, match="bounds"):
        sdk.execute(artifact, "scale_values", backend="reference", parameters={"n": 2, "scale": 2.0},
                    arrays={"source_values": good, "output_values": good})
    assert good.values() == (1.0,)


def test_capabilities_are_json_ready_and_distinguish_execution():
    entries = {item["id"]: item for item in sdk.capabilities()}
    assert entries["glsl"]["execution_kind"] == "source_generation"
    assert entries["reference"]["available"] is True
    assert entries["native"]["available"] is False
    assert entries["recording"]["available"] is False
    json.dumps(sdk.capabilities())


@pytest.mark.parametrize("dtype,values,expected", [
    ("u32", [0, 2**32 - 1], (1, 0)),
    ("i32", [-2, 2**31 - 1], (-1, -(2**31))),
])
def test_integer_arrays_preserve_existing_kernel_wrap_semantics(dtype, values, expected):
    literal = "1u" if dtype == "u32" else "1"
    source = f"""field values: {dtype}[]

kernel increment(n: i32):
    for i in range(n):
        values[i] = values[i] + {literal}
"""
    original = sdk.CPUArray.from_values(values, dtype=dtype)
    result = sdk.execute(sdk.compile_source(source), "increment", backend="reference",
                         parameters={"n": 2}, arrays={"values": original})
    assert result.array("values").values() == expected
    assert original.values() == tuple(values)


def test_reference_race_rejection_does_not_mutate_input():
    source = SOURCE.replace("output_values[i] =", "output_values[0] =")
    original = sdk.CPUArray.from_values([1.0, 2.0], dtype="f32")
    with pytest.raises(sdk.SDKError) as error:
        sdk.execute(sdk.compile_source(source), "scale_values", backend="reference",
                    parameters={"n": 2, "scale": 2.0},
                    arrays={"source_values": original, "output_values": original})
    assert error.value.diagnostic.code == "REFERENCE_REJECTED"
    assert original.values() == (1.0, 2.0)


def test_missing_and_extra_resources_rejected():
    artifact = sdk.compile_source(SOURCE)
    for arrays in ({}, {"unknown": sdk.CPUArray.from_values([], dtype="f32")}):
        with pytest.raises(sdk.SDKError) as error:
            sdk.execute(artifact, "scale_values", backend="reference",
                        parameters={"n": 0, "scale": 2.0}, arrays=arrays)
        assert error.value.diagnostic.code == "INVALID_ARRAYS"


def test_empty_dispatch_returns_empty_owned_arrays():
    empty = sdk.CPUArray.from_values([], dtype="f32")
    result = sdk.execute(sdk.compile_source(SOURCE), "scale_values", backend="reference",
                         parameters={"n": 0, "scale": 2.0},
                         arrays={"source_values": empty, "output_values": empty})
    assert result.array("output_values").values() == ()
    assert result.array("output_values") is not empty
