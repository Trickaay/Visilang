"""Explicit declaration -> host context -> candidate plan -> exact evaluation."""
import json

from relativity_kernel_dsl import visilang_frontend as v
from relativity_kernel_dsl.structured_runtime import SourceBinding, evaluate


def main():
    symbol = v.parse_declaration('agent₂').declaration
    context = v.Context('demo', 'r1', 7, (v.SymbolBinding(symbol, (1,)),))
    # Synthetic caller-owned evidence declaration. A qualifier grants no authority.
    bindings = (SourceBinding(1, 'fixture:scalar', 'r1', 'a'*64, True, 2**63 - 1),)
    source = v.SourceProgram(7, 'demo', 'r1', (
        v.SourceEdge(0, 'agent₂', True, 1),
        v.SourceEdge(1, 'agent_{2}', True, 1),
    ))
    compiled = v.compile_source(source.to_json(), context=context, bindings=bindings)
    assert compiled.receipt.execution == 'NOT_RUN'
    result = evaluate(compiled.plan, backend='exact-reference', bindings=compiled.bindings)
    assert (result.total, result.count) == (18446744073709551614, 2)
    print(json.dumps({'frontend_receipt': json.loads(compiled.receipt.to_json()),
                      'runtime_result': json.loads(result.to_json())}, indent=2))


if __name__ == '__main__':
    main()
