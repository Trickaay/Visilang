"""Installed-package exact TVA reference evaluation; no Lean or GPU required."""
from relativity_kernel_dsl.structured_runtime import (
    Edge, Program, SourceBinding, StructuredPlan, evaluate,
)


def main():
    # This application owns the scalar and eligibility decision. The hash is a
    # fixture provenance declaration, not authentication of a live memory record.
    binding = SourceBinding(1, "fixture:sample", "r1", "0" * 64, True, 2**63 - 1)
    plan = StructuredPlan(Program(8, (Edge(1, 1, True, 1, binding.value),
                                      Edge(2, 1, True, 1, binding.value))))
    restored = StructuredPlan.from_tokens(plan.to_tokens())
    result = evaluate(restored, backend="exact-reference", bindings=(binding,))
    assert result.total == 18446744073709551614
    assert (result.numerator, result.denominator, result.valid) == (18446744073709551614, 2, True)
    print(result.to_json())


if __name__ == "__main__":
    main()
