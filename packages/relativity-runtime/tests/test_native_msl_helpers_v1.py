from __future__ import annotations

from dataclasses import replace
import re

import pytest

from relativity_kernel_dsl import _ir_model as M
import relativity_kernel_dsl.native_msl_v1 as native
from relativity_kernel_dsl.native_msl_v1 import NativeMSLCompileErrorV1, compile_native_msl_v1
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module, validate_module


def lower(source: str, source_id: str = "native-msl/helpers-v1.rfrk") -> M.IRModule:
    module = lower_module(parse(source), source_id=source_id)
    assert validate_module(module) == ()
    return module


def compile_source(source: str):
    module = lower(source)
    return module, compile_native_msl_v1(module, M.EntryId("e0"))


def calls(body):
    result = []

    def expr(value):
        if type(value) is M.Call:
            result.append(value.function)
        for child in native._children(value):
            expr(child)

    def walk(items):
        for op in items:
            for value in native._op_exprs(op):
                expr(value)
            for nested in native._nested_bodies(op):
                walk(nested)
    walk(body)
    return tuple(result)


def independent_closure(module: M.IRModule, entry: M.Entry) -> tuple[M.Function, ...]:
    functions = {item.id: item for item in module.functions}
    declaration = {item.id: index for index, item in enumerate(module.functions)}
    reachable = set()
    pending = list(calls(entry.body))
    while pending:
        fid = pending.pop(0)
        if fid not in reachable:
            reachable.add(fid)
            pending.extend(calls(functions[fid].body))
    emitted = set()
    ordered = []
    while len(emitted) != len(reachable):
        ready = next(item for item in module.functions
                     if item.id in reachable and item.id not in emitted and
                     set(calls(item.body)) <= emitted)
        emitted.add(ready.id)
        ordered.append(ready)
    assert tuple(declaration[x.id] for x in ordered if not calls(x.body)) == tuple(sorted(
        declaration[x.id] for x in ordered if not calls(x.body)))
    return tuple(ordered)


def expected_helper_events(module: M.IRModule, entry: M.Entry):
    ordered = independent_closure(module, entry)
    return tuple(event for function in ordered
                 for event in native._expected_body_emitted_operations_v1(function.body))


def test_slice5_pure_expand_helper_is_direct_id_named_and_return_is_evaluated_once():
    module = lower(
        "field out: u32[]\n"
        "func hostile_expand(v: u32) -> u32:\n"
        "    x = (v | (v << 1u))\n"
        "    return x\n"
        "kernel hostile_kernel(n: i32):\n"
        "    for i in range(n):\n"
        "        out[i] = hostile_expand(u32(i))\n"
    )
    function = replace(module.functions[0], display_name="helper 名 / hostile")
    entry = replace(module.entries[0], display_name="kernel 名 / hostile")
    module = replace(module, functions=(function,), entries=(entry,))
    assert validate_module(module) == ()
    artifact = compile_native_msl_v1(module, entry.id)
    call = module.entries[0].body[0].body[0].value
    source = artifact.msl_source
    assert type(call) is M.Call
    assert f"uint fn_{function.id.value}(uint v_{function.parameters[0].id.value})" in source
    assert source.count(f"fn_{function.id.value}(") == 2
    assert "hostile_expand" not in source and "hostile_kernel" not in source
    assert f"uint t_{call.id.value.encode().hex()} = fn_{function.id.value}(" in source
    ret = function.body[-1]
    assert source.count(f"return t_{ret.value.id.value.encode().hex()};") == 1
    assert artifact.emitted_operations[:len(expected_helper_events(module, module.entries[0]))] == expected_helper_events(module, module.entries[0])


def test_slice5_resource_read_and_write_helpers_use_direct_calls_and_exact_hidden_constness():
    module, artifact = compile_source(
        "field src: u32[]\nfield dst: u32[]\n"
        "func read_at(i: u32) -> u32:\n"
        "    return src[i]\n"
        "func write_at(i: u32, value: u32) -> u32:\n"
        "    dst[i] = value\n"
        "    return value\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        x = read_at(i)\n"
        "        y = write_at(i, x)\n"
    )
    read_fn, write_fn = module.functions
    source = artifact.msl_source
    assert f"uint fn_{read_fn.id.value}(uint v_{read_fn.parameters[0].id.value}, const device B_r0& buf_r0)" in source
    assert f"uint fn_{write_fn.id.value}(uint v_{write_fn.parameters[0].id.value}, uint v_{write_fn.parameters[1].id.value}, device B_r1& buf_r1)" in source
    assert source.count("const device B_r0& buf_r0") == 2
    assert source.count("device B_r1& buf_r1") == 2
    assert source.count(f"fn_{read_fn.id.value}(") == source.count(f"fn_{write_fn.id.value}(") == 2
    assert f"fn_{read_fn.id.value}(" in source and f"fn_{write_fn.id.value}(" in source


def test_slice5_transitive_diamond_is_callee_first_declaration_stable_and_irrelevant_omitted():
    module, artifact = compile_source(
        "field out: u32[]\n"
        "func leaf(x: u32) -> u32:\n    return x + 1u\n"
        "func left(x: u32) -> u32:\n    return leaf(x)\n"
        "func right(x: u32) -> u32:\n    return leaf(x)\n"
        "func top(x: u32) -> u32:\n    return left(x) + right(x)\n"
        "func irrelevant(x: u32) -> u32:\n    return x\n"
        "kernel k(n: i32):\n    for i in range(n):\n        out[i] = top(i)\n"
    )
    ordered = independent_closure(module, module.entries[0])
    assert tuple(item.display_name for item in ordered) == ("leaf", "left", "right", "top")
    positions = tuple(artifact.msl_source.index(f"fn_{item.id.value}(") for item in ordered)
    assert positions == tuple(sorted(positions))
    assert f"fn_{module.functions[-1].id.value}(" not in artifact.msl_source
    assert artifact.emitted_operations[:len(expected_helper_events(module, module.entries[0]))] == expected_helper_events(module, module.entries[0])


def test_slice5_call_value_arguments_are_materialized_left_to_right_before_hidden_resources_once():
    module, artifact = compile_source(
        "field a: u32[]\nfield b: u32[]\nfield dst: u32[]\n"
        "func combine(x: u32, y: u32) -> u32:\n"
        "    return x + y + a[0u] + b[0u]\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        dst[i] = combine(a[i], b[i])\n"
    )
    function = module.functions[0]
    call = module.entries[0].body[0].body[0].value
    assert type(call) is M.Call
    first, second = call.arguments
    source = artifact.msl_source
    call_line = next(line for line in source.splitlines() if f"= fn_{function.id.value}(" in line)
    first_temp = f"t_{first.id.value.encode().hex()}"
    second_temp = f"t_{second.id.value.encode().hex()}"
    assert source.index(f"uint {first_temp} = buf_r0.data[") < source.index(f"uint {second_temp} = buf_r1.data[") < source.index(call_line)
    assert call_line.endswith(f"fn_{function.id.value}({first_temp}, {second_temp}, buf_r0, buf_r1);")
    assert call_line.count("buf_r0") == call_line.count("buf_r1") == 1


def test_slice5_transitive_hidden_resources_follow_each_function_recomputed_order_without_duplicates():
    module, artifact = compile_source(
        "field a: u32[]\nfield b: u32[]\nfield out: u32[]\n"
        "func read_a(i: u32) -> u32:\n    return a[i]\n"
        "func sum_b(i: u32) -> u32:\n    return b[i] + read_a(i)\n"
        "func twice(i: u32) -> u32:\n    return sum_b(i) + read_a(i)\n"
        "kernel k(n: i32):\n    for i in range(n):\n        out[i] = twice(i)\n"
    )
    source = artifact.msl_source
    by_id = {item.id: item for item in module.functions}
    for function in independent_closure(module, module.entries[0]):
        signature = next(line for line in source.splitlines() if re.match(rf"^uint fn_{function.id.value}\(", line))
        hidden = [f"buf_{rid.value}" for rid in function.resource_order]
        assert [name for name in hidden if name in signature] == hidden
        assert all(signature.count(name) == 1 for name in hidden)
        for callee_id in calls(function.body):
            callee = by_id[callee_id]
            call_line = next(line for line in source.splitlines()
                             if f"= fn_{callee.id.value}(" in line and line.startswith("    "))
            for rid in callee.resource_order:
                assert call_line.count(f"buf_{rid.value}") == 1


def test_slice5_if_all_paths_return_emits_valid_branch_returns_and_no_fallthrough():
    module, artifact = compile_source(
        "field out: i32[]\n"
        "func choose(x: i32) -> i32:\n"
        "    if x > 0:\n        return x + 1\n"
        "    else:\n        return x - 1\n"
        "kernel k(n: i32):\n    for i in range(n):\n        out[i] = choose(i32(i))\n"
    )
    function = module.functions[0]
    helper_source = artifact.msl_source[
        artifact.msl_source.index(f"int fn_{function.id.value}("):
        artifact.msl_source.index("kernel void main0")
    ]
    assert helper_source.count("return t_") == 2
    assert "if (t_" in helper_source and "} else {" in helper_source
    assert artifact.emitted_operations[:len(expected_helper_events(module, module.entries[0]))] == expected_helper_events(module, module.entries[0])


def test_slice5_recursion_fallthrough_void_and_helper_parallel_for_fail_closed_serial_is_later_additive():
    fallthrough = lower(
        "field out: i32[]\nfunc f(x: i32) -> i32:\n    if x > 0:\n        return x\n"
        "kernel k(n: i32):\n    for i in range(n):\n        out[i] = f(i32(i))\n"
    )
    with pytest.raises(NativeMSLCompileErrorV1) as caught:
        compile_native_msl_v1(fallthrough, "k")
    assert tuple(item.code for item in caught.value.diagnostics) == ("NMSL107",)
    assert not hasattr(caught.value, "artifact")

    base = lower(
        "field out: i32[]\nfunc f(x: i32) -> i32:\n    return x\n"
        "kernel k(n: i32):\n    for i in range(n):\n        out[i] = f(i32(i))\n"
    )
    function = base.functions[0]
    void = replace(base, functions=(replace(function, return_type=M.VOID),))
    parallel = M.ParallelFor(function.body[0].id, function.body[0].origin, function.scope,
                             function.scope, function.parameters[0], function.body[0].value,
                             function.body, function.effects)
    parallel_module = replace(base, functions=(replace(function, body=(parallel,)),))
    ret = function.body[0]
    self_call = M.Call(ret.value.id, M.I32, ret.value.origin, function.id, (ret.value,))
    recursive = replace(base, functions=(replace(function, body=(replace(ret, value=self_call),)),))
    for attacked in (void, parallel_module, recursive):
        with pytest.raises(NativeMSLCompileErrorV1) as attacked_error:
            compile_native_msl_v1(attacked, "k")
        assert attacked_error.value.diagnostics[0].code in {"NMSL001", "NMSL107"}
        assert not hasattr(attacked_error.value, "artifact")

    serial = lower(
        "field out: i32[]\nfunc f(x: i32) -> i32:\n"
        "    for j in range(2):\n        x = x + j\n"
        "    return x\n"
        "kernel k(n: i32):\n    for i in range(n):\n        out[i] = f(i32(i))\n"
    )
    serial_artifact = compile_native_msl_v1(serial, "k")
    serial_op = next(op for op in serial.functions[0].body if type(op) is M.SerialFor)
    assert f"for (int v_{serial_op.index.id.value} = 0;" in serial_artifact.msl_source


def test_slice5_stale_call_graph_effects_order_and_unsupported_helper_node_fail_closed(monkeypatch):
    module = lower(
        "field a: u32[]\nfield out: u32[]\n"
        "func f(i: u32) -> u32:\n    return a[i]\n"
        "kernel k(n: i32):\n    for i in range(n):\n        out[i] = f(i)\n"
    )
    function = module.functions[0]
    attacks = (
        replace(module, functions=(replace(function, effects=()),)),
        replace(module, functions=(replace(function, resource_order=()),)),
    )
    for attack in attacks:
        with pytest.raises(NativeMSLCompileErrorV1) as caught:
            compile_native_msl_v1(attack, "k")
        assert caught.value.diagnostics[0].code in {"NMSL001", "NMSL106"}
        assert not hasattr(caught.value, "artifact")

    original = native._emit_entry_msl_v1
    monkeypatch.setattr(native, "_emit_entry_msl_v1", lambda *args: replace(
        original(*args), source=original(*args).source.replace(f"fn_{function.id.value}", "fn_forged", 1)))
    with pytest.raises(NativeMSLCompileErrorV1) as caught:
        compile_native_msl_v1(module, "k")
    assert tuple(item.code for item in caught.value.diagnostics) == ("NMSL110",)
    assert not hasattr(caught.value, "artifact")
