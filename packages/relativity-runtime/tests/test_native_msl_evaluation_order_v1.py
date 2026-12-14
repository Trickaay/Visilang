from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from relativity_kernel_dsl import _ir_model as M
import relativity_kernel_dsl.native_msl_v1 as native
from relativity_kernel_dsl.native_msl_v1 import (
    NativeMSLCompileErrorV1,
    NativeMSLEmittedOperationV1,
    compile_native_msl_v1,
)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module, validate_module


def lower(source: str, source_id: str = "native-msl/evaluation-order.rfrk") -> M.IRModule:
    module = lower_module(parse(source), source_id=source_id)
    assert validate_module(module) == ()
    return module


def compile_source(source: str):
    module = lower(source)
    return module, compile_native_msl_v1(module, M.EntryId("e0"))


def trace_pairs(artifact) -> tuple[tuple[str, str], ...]:
    return tuple((item.node_id, item.operation) for item in artifact.emitted_operations)


def position(source: str, needle: str) -> int:
    found = source.find(needle)
    assert found >= 0, needle
    return found


def test_slice4_store_rhs_precedes_index_and_compound_target_is_read_and_written_once():
    module, artifact = compile_source(
        "field rhs: i32[]\n"
        "field indices: i32[]\n"
        "field out: i32[]\n"
        "kernel ordered(n: i32):\n"
        "    for i in range(n):\n"
        "        out[indices[i]] += rhs[i]\n"
    )
    source = artifact.msl_source
    loop = module.entries[0].body[0]
    store = loop.body[0]
    assert type(store) is M.Store and type(store.value) is M.Load and type(store.index) is M.Load

    rhs_access = f"buf_{store.value.resource.value}.data["
    index_access = f"buf_{store.index.resource.value}.data["
    target_access = f"buf_{store.resource.value}.data["
    assert position(source, rhs_access) < position(source, index_access) < position(source, target_access)
    assert source.count(rhs_access) == source.count(index_access) == 1
    assert source.count(target_access) == 2
    assert "as_type<int>(as_type<uint>(" in source
    pairs = trace_pairs(artifact)
    rhs_event = pairs.index((store.value.id.value, "load"))
    index_event = pairs.index((store.index.id.value, "load"))
    read_event = pairs.index((store.id.value, "store_read"))
    write_event = pairs.index((store.id.value, "store_write"))
    assert rhs_event < index_event < read_event < write_event


def test_slice4_nested_construct_intrinsic_and_swizzle_materialize_left_to_right_once():
    module, artifact = compile_source(
        "field a: f32[]\n"
        "field b: f32[]\n"
        "field c: f32[]\n"
        "field out: f32[]\n"
        "kernel nested(n: i32):\n"
        "    for i in range(n):\n"
        "        v = vec3(a[i], b[i], c[i])\n"
        "        x = clamp(dot(v.xyz, vec3(c[i], b[i], a[i])), a[i], c[i])\n"
        "        out[i] = x\n"
    )
    loop = module.entries[0].body[0]
    first = loop.body[0].value
    second = loop.body[1].value
    assert type(first) is M.Construct and type(second) is M.Intrinsic
    source = artifact.msl_source

    first_loads = tuple(value for value in first.values if type(value) is M.Load)
    positions = tuple(position(source, f"buf_{value.resource.value}.data[") for value in first_loads)
    assert positions == tuple(sorted(positions))
    assert source.count("clamp(") == 1 and source.count("dot(") == 1
    assert source.count("float3(") == 2
    assert trace_pairs(artifact).count((second.id.value, "intrinsic:clamp")) == 1
    assert any(node == second.arguments[0].arguments[0].id.value and op == "swizzle:xyz"
               for node, op in trace_pairs(artifact))
    def loads(expr):
        if type(expr) is M.Load:
            return (expr.resource,) + loads(expr.index)
        children = ()
        if type(expr) is M.Unary:
            children = (expr.operand,)
        elif type(expr) is M.Binary:
            children = (expr.left, expr.right)
        elif type(expr) is M.Cast:
            children = (expr.value,)
        elif type(expr) is M.Construct:
            children = expr.values
        elif type(expr) is M.Intrinsic:
            children = expr.arguments
        elif type(expr) is M.Swizzle:
            children = (expr.base,)
        return sum((loads(child) for child in children), ())
    observed = loads(first) + loads(second)
    for resource in module.resources[:3]:
        expected = observed.count(resource.id)
        assert source.count(f"buf_{resource.id.value}.data[") == expected


def test_slice4_if_condition_once_and_branch_expressions_remain_inside_exclusive_control():
    module, artifact = compile_source(
        "field cond: i32[]\n"
        "field yes: i32[]\n"
        "field no: i32[]\n"
        "field out: i32[]\n"
        "kernel choose(n: i32):\n"
        "    for i in range(n):\n"
        "        if cond[i] > 0:\n"
        "            out[i] = yes[i]\n"
        "        else:\n"
        "            out[i] = no[i]\n"
    )
    if_op = module.entries[0].body[0].body[0]
    source = artifact.msl_source
    cond_access = f"buf_{module.resources[0].id.value}.data["
    yes_access = f"buf_{module.resources[1].id.value}.data["
    no_access = f"buf_{module.resources[2].id.value}.data["
    if_pos = position(source, f"if (t_{if_op.condition.id.value.encode('utf-8').hex()})")
    else_pos = position(source, "} else {")
    assert source.count(cond_access) == source.count(yes_access) == source.count(no_access) == 1
    assert position(source, cond_access) < if_pos < position(source, yes_access) < else_pos < position(source, no_access)
    assert trace_pairs(artifact).count((if_op.id.value, "if")) == 1


def test_slice4_and_or_use_control_flow_temporaries_and_do_not_eagerly_emit_rhs():
    module, artifact = compile_source(
        "field left: i32[]\n"
        "field right: i32[]\n"
        "field out: i32[]\n"
        "kernel shortcircuit(n: i32):\n"
        "    for i in range(n):\n"
        "        both = (left[i] > 0) and (right[i] > 0)\n"
        "        if both or (right[i] > 1):\n"
        "            out[i] = 1\n"
    )
    loop = module.entries[0].body[0]
    and_expr = loop.body[0].value
    or_expr = loop.body[1].condition
    source = artifact.msl_source
    and_name = f"t_{and_expr.id.value.encode('utf-8').hex()}"
    or_name = f"t_{or_expr.id.value.encode('utf-8').hex()}"
    assert f"bool {and_name} =" in source
    assert f"if ({and_name}) {{" in source
    assert f"bool {or_name} =" in source
    assert f"if (!{or_name}) {{" in source
    body_after_guard = source[source.index("return;") + len("return;"):]
    assert "&&" not in body_after_guard and "||" not in body_after_guard
    assert trace_pairs(artifact).count((and_expr.id.value, "short_circuit:and")) == 1
    assert trace_pairs(artifact).count((or_expr.id.value, "short_circuit:or")) == 1


def test_slice4_let_setlocal_evaluate_and_operation_tuple_are_exactly_once_and_ordered():
    module, artifact = compile_source(
        "field a: f32[]\n"
        "field b: f32[]\n"
        "field out: f32[]\n"
        "kernel operations(n: i32):\n"
        "    for i in range(n):\n"
        "        x = a[i]\n"
        "        x = b[i]\n"
        "        sqrt(a[i])\n"
        "        out[i] = x\n"
    )
    ops = module.entries[0].body[0].body
    assert tuple(type(op) for op in ops) == (M.Let, M.SetLocal, M.Evaluate, M.Store)
    pairs = trace_pairs(artifact)
    op_events = tuple((node, operation) for node, operation in pairs if operation in {"let", "set_local", "evaluate", "store_write"})
    assert op_events == (
        (ops[0].id.value, "let"), (ops[1].id.value, "set_local"),
        (ops[2].id.value, "evaluate"), (ops[3].id.value, "store_write"),
    )
    evaluate_load = ops[2].value.arguments[0]
    assert pairs.count((evaluate_load.id.value, "load")) == 1
    assert artifact.msl_source.count(f"buf_{evaluate_load.resource.value}.data[") == 2
    assert artifact.msl_source.count("sqrt(") == 1


def test_slice4_i32_wrap_cast_domain_shift_and_float_operations_are_explicit():
    module, artifact = compile_source(
        "field ints: i32[]\n"
        "field floats: f32[]\n"
        "field out_i: i32[]\n"
        "field out_f: f32[]\n"
        "kernel arithmetic(n: i32):\n"
        "    for i in range(n):\n"
        "        x = -(ints[i] * 3 + 1)\n"
        "        y = x << 2\n"
        "        z = f32(y) + floats[i]\n"
        "        out_i[i] = y\n"
        "        out_f[i] = z\n"
    )
    source = artifact.msl_source
    assert source.count("as_type<int>(") >= 3
    assert "as_type<uint>(" in source
    assert " << " in source
    assert "float(" in source
    pairs = trace_pairs(artifact)
    casts = tuple(operation for _, operation in pairs if operation.startswith("cast:"))
    assert casts == ("cast:i32->f32",)
    assert source.count(f"buf_{module.resources[0].id.value}.data[") == 1
    assert source.count(f"buf_{module.resources[1].id.value}.data[") == 1


def test_slice4_independent_trace_validation_rejects_duplicate_missing_reordered_or_renamed_temp(monkeypatch):
    module = lower(
        "field a: i32[]\nfield b: i32[]\nfield out: i32[]\n"
        "kernel traced(n: i32):\n"
        "    for i in range(n):\n"
        "        out[b[i]] = a[i] + 1\n"
    )
    baseline = compile_native_msl_v1(module, M.EntryId("e0"))
    original = native._emit_entry_msl_v1

    attacks = (
        baseline.emitted_operations + (baseline.emitted_operations[-1],),
        baseline.emitted_operations[:-1],
        tuple(reversed(baseline.emitted_operations)),
        (replace(baseline.emitted_operations[0], temporary="t_forged"),) + baseline.emitted_operations[1:],
    )
    for attacked in attacks:
        monkeypatch.setattr(native, "_emit_entry_msl_v1", lambda *args, attacked=attacked: replace(original(*args), emitted_operations=attacked))
        with pytest.raises(NativeMSLCompileErrorV1) as caught:
            compile_native_msl_v1(module, M.EntryId("e0"))
        assert tuple(item.code for item in caught.value.diagnostics) == ("NMSL110",)
    monkeypatch.setattr(native, "_emit_entry_msl_v1", original)


def test_slice4_hostile_ids_are_ascii_id_keyed_deterministic_and_later_serial_slice_is_additive():
    base = lower(
        "field a: i32[]\nfield out: i32[]\n"
        "kernel hostile(n: i32):\n"
        "    for i in range(n):\n"
        "        out[i] = a[i] + 1\n"
    )
    entry = base.entries[0]
    loop = entry.body[0]
    let_store = loop.body[0]
    hostile_id = let_store.value.id.value
    hostile_entry = replace(entry, display_name="kernel 名")
    hostile = replace(base, resources=tuple(
        replace(r, display_name=f"resource_{index}_名") for index, r in enumerate(base.resources)
    ), entries=(hostile_entry,))
    assert validate_module(hostile) == ()

    with ThreadPoolExecutor(max_workers=8) as pool:
        artifacts = tuple(pool.map(lambda _: compile_native_msl_v1(hostile, hostile_entry.id), range(32)))
    assert all(item == artifacts[0] for item in artifacts)
    source = artifacts[0].msl_source
    assert source.isascii()
    assert hostile_id not in source and "kernel 名" not in source and "resource_0_名" not in source
    event = next(item for item in artifacts[0].emitted_operations if item.node_id == hostile_id)
    assert event.temporary == "t_" + hostile_id.encode("utf-8").hex()
    assert type(event) is NativeMSLEmittedOperationV1

    helper = lower(
        "field out: i32[]\nfunc f(x: i32) -> i32:\n    return x\n"
        "kernel k(n: i32):\n    for i in range(n):\n        out[i] = f(i32(i))\n"
    )
    helper_artifact = compile_native_msl_v1(helper, M.EntryId("e0"))
    assert "int fn_f0(int v_s0)" in helper_artifact.msl_source
    assert helper_artifact.msl_source.count("fn_f0(") == 2

    serial = lower(
        "field out: i32[]\nkernel k(n: i32):\n    for i in range(n):\n"
        "        for j in range(2):\n            out[i] = j\n"
    )
    serial_artifact = compile_native_msl_v1(serial, M.EntryId("e0"))
    serial_op = serial.entries[0].body[0].body[0]
    assert type(serial_op) is M.SerialFor
    assert f"for (int v_{serial_op.index.id.value} = 0;" in serial_artifact.msl_source
