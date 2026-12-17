"""Run after package installation: python examples/python_sdk_preview.py."""
import json

from relativity_kernel_dsl.sdk import CPUArray, compile_source, execute, inspect_artifact


SOURCE = """field source_values: f32[]
field output_values: f32[]

kernel scale_values(n: i32, scale: f32):
    for i in range(n):
        output_values[i] = source_values[i] * scale
"""


def main():
    artifact = compile_source(SOURCE, target="glsl")
    result = execute(artifact, "scale_values", backend="reference",
                     parameters={"n": 3, "scale": 2.0},
                     arrays={"source_values": CPUArray.from_values([1.25, -2.0, 0.5], dtype="f32"),
                             "output_values": CPUArray.from_values([0.0, 0.0, 0.0], dtype="f32")})
    assert result.array("output_values").values() == (2.5, -4.0, 1.0)
    print(json.dumps({"artifact": inspect_artifact(artifact),
                      "execution_kind": result.execution_kind,
                      "output_values": result.array("output_values").values()}, indent=2))


if __name__ == "__main__":
    main()
