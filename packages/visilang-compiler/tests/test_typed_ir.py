from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path

import pytest

from relativity_kernel_dsl import ast_nodes as A
from relativity_kernel_dsl._ir_dump import IRDumpError
from relativity_kernel_dsl._ir_model import (AccessMode, Effect, NodeId, Origin, OriginKind,
    ResourceId, SymbolId, SymbolKind, U32)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import dump_module, lower_module, validate_module

ROOT = Path(__file__).resolve().parents[1]
POC0 = ROOT / "tests/golden/poc0"


def small_ir():
    return lower_module(parse((POC0 / "parallel_for.rfrk").read_text(encoding="utf-8")))


def test_slice_1_scalar_ir_is_recursively_immutable_valid_and_canonical():
    ir = small_ir()
    assert validate_module(ir) == ()
    with pytest.raises(FrozenInstanceError):
        ir.source_id = "changed"
    with pytest.raises((AttributeError, TypeError)):
        ir.resources.append(ir.resources[0])
    first = dump_module(ir)
    assert first == dump_module(small_ir())
    assert first.endswith("\n") and not first.endswith("\n\n") and "\r" not in first
    decoded = json.loads(first)
    assert decoded["kind"] == "IRModule"
    constants = []
    def walk(value):
        if isinstance(value, dict):
            if value.get("kind") == "Constant": constants.append(value)
            for child in value.values(): walk(child)
        elif isinstance(value, list):
            for child in value: walk(child)
    walk(decoded)
    assert all(type(x["literal"]) is str for x in constants)


@pytest.mark.parametrize("attack", ["resource_id", "effects", "resource_order", "stage", "origin", "constant"])
def test_slice_8_validator_and_dump_reject_semantic_corruption(attack):
    ir = small_ir(); entry = ir.entries[0]; loop = entry.body[0]
    if attack == "resource_id":
        bad_resource = replace(ir.resources[0], id=ResourceId("r9"))
        bad = replace(ir, resources=(bad_resource,) + ir.resources[1:])
    elif attack == "effects":
        bad = replace(ir, entries=(replace(entry, effects=(Effect(ir.resources[0].id, AccessMode.WRITE),)),))
    elif attack == "resource_order":
        bad = replace(ir, entries=(replace(entry, resource_order=tuple(reversed(entry.resource_order))),))
    elif attack == "stage":
        from relativity_kernel_dsl._ir_model import Stage
        bad = replace(ir, entries=(replace(entry, stage=Stage.FRAGMENT),))
    elif attack == "origin":
        bad = replace(ir, origin=Origin(OriginKind.UNKNOWN, "guessed", 1, 1))
    else:
        store = loop.body[0]
        from relativity_kernel_dsl._ir_model import Constant
        corrupt = Constant(store.value.id, store.value.type, store.value.origin, "nan")
        bad_store = replace(store, value=corrupt)
        bad_loop = replace(loop, body=(bad_store,))
        bad = replace(ir, entries=(replace(entry, body=(bad_loop,)),))
    assert validate_module(bad)
    with pytest.raises(IRDumpError): dump_module(bad)


@pytest.mark.parametrize("attack", ["node_id", "type", "scope", "reference"])
def test_validator_recomputes_ids_types_scopes_and_references(attack):
    from relativity_kernel_dsl._ir_model import NodeId, buffer_type
    ir = small_ir(); entry = ir.entries[0]; loop = entry.body[0]; store = loop.body[0]
    if attack == "node_id":
        bad_store = replace(store, id=NodeId(loop.id.value))
    elif attack == "type":
        bad_resource = replace(ir.resources[0], type=buffer_type(U32))
        bad = replace(ir, resources=(bad_resource,) + ir.resources[1:])
        assert validate_module(bad); return
    elif attack == "scope":
        bad_store = replace(store, scope=entry.scope)
    else:
        bad_ref = replace(store.value.right, symbol=SymbolId("s999"))
        bad_store = replace(store, value=replace(store.value, right=bad_ref))
    bad = replace(ir, entries=(replace(entry, body=(replace(loop, body=(bad_store,)),)),))
    assert validate_module(bad)
    with pytest.raises(IRDumpError): dump_module(bad)


def test_validator_rejects_ast_backend_and_mutable_collections():
    assert validate_module(A.Module([], [], []))[0].code == "IR001"
    ir = small_ir()
    object.__setattr__(ir, "resources", list(ir.resources))
    assert validate_module(ir)[0].code == "IR005"


def test_unsupported_capabilities_fail_closed_in_adapter():
    from relativity_kernel_dsl._ir_poc0_adapter import IRAdapterError, compile_ir_kernel
    ir = replace(small_ir(), capabilities=("poc0", "reduce"))
    assert validate_module(ir)[0].code == "IR006"
    with pytest.raises(IRAdapterError, match="unsupported TypedIR capability|unsupported capabilities"):
        compile_ir_kernel(ir, "parallel_for")


# ADR-0009 verifier attacks.  These are deliberately source-to-IR where the
# malformed source is representable by POC0's permissive frozen parser; each
# case must be rejected either during lowering or by the independent validator.
@pytest.mark.parametrize("source", [
    "func f(x: f32) -> f32:\n    return sqrt(x, x)\nkernel k(n: i32):\n    for i in range(n):\n        y = f(1.0)\n",
    "func f(x: f32) -> f32:\n    return dot(x, x)\nkernel k(n: i32):\n    for i in range(n):\n        y = f(1.0)\n",
    "func f(a: bool, b: bool, c: bool) -> vec3:\n    return vec3(a, b, c)\nkernel k(n: i32):\n    for i in range(n):\n        y = 0\n",
    "func f(v: vec3) -> i32:\n    return i32(v)\nkernel k(n: i32):\n    for i in range(n):\n        y = 0\n",
    "shader k():\n    out_color = vec3(frag_coord.z, 0.0, 0.0)\n",
    "field x: f32[]\nkernel k(n: i32, j: f32):\n    for i in range(n):\n        y = x[j]\n",
    "kernel k(n: f32):\n    for i in range(n):\n        y = 0\n",
    "field x: f32[]\nkernel k(n: i32):\n    for i in range(n):\n        y = atomic_add(x[i], 1.0)\n",
    "field x: u32[]\nkernel k(n: i32, j: f32):\n    for i in range(n):\n        y = atomic_add(x[j], 1u)\n",
    "field x: u32[]\nkernel k(n: i32):\n    for i in range(n):\n        y = atomic_add(x[i], 1.0)\n",
    "field x: f32[]\nkernel k(n: i32):\n    fold total: f32 = 0.0\n    for i in range(n):\n        total += vec3(1.0, 1.0, 1.0)\n",
    "kernel k(n: i32):\n    fold total: i32 = 0\n    for i in range(n):\n        total += 1\n",
    "func f(x: vec3) -> f32:\n    return length(x, x)\nkernel k(n: i32):\n    for i in range(n):\n        y = 0\n",
    "func f(x: vec3) -> vec3:\n    return normalize(x, x)\nkernel k(n: i32):\n    for i in range(n):\n        y = 0\n",
    "func f(x: vec3) -> vec3:\n    return cross(x)\nkernel k(n: i32):\n    for i in range(n):\n        y = 0\n",
    "func f(x: f32) -> i32:\n    return findMSB(x)\nkernel k(n: i32):\n    for i in range(n):\n        y = 0\n",
    "func f(x: f32) -> f32:\n    return clamp(x, x)\nkernel k(n: i32):\n    for i in range(n):\n        y = 0\n",
])
def test_adr0009_malformed_source_typing_is_rejected(source):
    from relativity_kernel_dsl._ir_lowering import IRLoweringError
    try:
        module = lower_module(parse(source), source_id="attack.rfrk")
    except IRLoweringError:
        return
    assert validate_module(module), source


@pytest.mark.parametrize("literal", ["01", "+1", "-0", "2147483648", "-2147483649"])
def test_adr0009_i32_literals_are_bounded_canonical_decimal(literal):
    ir = lower_module(parse("field x: i32[]\nkernel k(n: i32):\n    for i in range(n):\n        x[i] = 1\n"), source_id="attack.rfrk")
    entry = ir.entries[0]; loop = entry.body[0]; store = loop.body[0]
    bad = replace(ir, entries=(replace(entry, body=(replace(loop, body=(replace(store, value=replace(store.value, literal=literal)),)),)),))
    assert validate_module(bad)


@pytest.mark.parametrize("literal", ["01", "+1", "-0", "-1", "4294967296"])
def test_adr0009_u32_literals_are_bounded_canonical_decimal(literal):
    ir = lower_module(parse("field x: u32[]\nkernel k(n: i32):\n    for i in range(n):\n        x[i] = 1u\n"), source_id="attack.rfrk")
    entry = ir.entries[0]; loop = entry.body[0]; store = loop.body[0]
    bad = replace(ir, entries=(replace(entry, body=(replace(loop, body=(replace(store, value=replace(store.value, literal=literal)),)),)),))
    assert validate_module(bad)


@pytest.mark.parametrize("literal", ["0", "-0", "+0.0", "00.0", "01.0", "1e0", "1.0000000000000000", "inf", "nan"])
def test_adr0009_f32_literals_use_finite_exact_repr(literal):
    ir = lower_module(parse("field x: f32[]\nkernel k(n: i32):\n    for i in range(n):\n        x[i] = 0.0\n"), source_id="attack.rfrk")
    entry = ir.entries[0]; loop = entry.body[0]; store = loop.body[0]
    bad = replace(ir, entries=(replace(entry, body=(replace(loop, body=(replace(store, value=replace(store.value, literal=literal)),)),)),))
    assert validate_module(bad)


def test_adr0009_f32_negative_zero_is_the_only_preserved_negative_zero():
    ir = lower_module(parse("field x: f32[]\nkernel k(n: i32):\n    for i in range(n):\n        x[i] = -0.0\n"), source_id="attack.rfrk")
    assert validate_module(ir) == ()
    assert "-0.0" in dump_module(ir)


@pytest.mark.parametrize("identity", ["0", "-0", "+0.0", "01.0", "1e0", "nan", "inf"])
def test_adr0009_fold_identities_use_the_same_f32_canonical_form(identity):
    ir = lower_module(parse((POC0 / "folds.rfrk").read_text(encoding="utf-8")), source_id="folds.rfrk")
    fold = next(x for x in ir.resources if x.display_name == "scalar_sum")
    bad_fold = replace(fold, identity=(identity,))
    bad = replace(ir, resources=tuple(bad_fold if x is fold else x for x in ir.resources))
    assert validate_module(bad)


def test_adr0009_node_ids_are_exact_complete_lexical_preorder():
    ir = small_ir(); entry = ir.entries[0]; loop = entry.body[0]; store = loop.body[0]
    bad_loop = replace(loop, id=store.id, body=(replace(store, id=loop.id),))
    bad = replace(ir, entries=(replace(entry, body=(bad_loop,)),))
    assert validate_module(bad)


@pytest.mark.parametrize("operator", ["unknown", "and", "<<", "%"])
def test_adr0009_forged_binary_operators_or_operand_domains_are_rejected(operator):
    ir = small_ir(); entry = ir.entries[0]; loop = entry.body[0]; store = loop.body[0]
    bad_value = replace(store.value, operator=operator)
    bad = replace(ir, entries=(replace(entry, body=(replace(loop, body=(replace(store, value=bad_value),)),)),))
    assert validate_module(bad)


def test_adr0009_forged_unary_operator_is_rejected():
    ir = lower_module(parse("func f(x: i32) -> i32:\n    return -x\nkernel k(n: i32):\n    for i in range(n):\n        y = 0\n"), source_id="attack.rfrk")
    fn = ir.functions[0]; ret = fn.body[0]
    bad = replace(ir, functions=(replace(fn, body=(replace(ret, value=replace(ret.value, operator="unknown")),)),))
    assert validate_module(bad)


@pytest.mark.parametrize("operator", ["+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>=", "+", "??="])
def test_adr0009_compound_store_and_local_types_are_explicit(operator):
    ir = lower_module(parse("field x: f32[]\nkernel k(n: i32):\n    for i in range(n):\n        y = 1.0\n        y += 2.0\n        x[i] += 1.0\n"), source_id="attack.rfrk")
    entry = ir.entries[0]; loop = entry.body[0]; let, local, store = loop.body
    # Every operator is tested against bool to force an operand-domain check;
    # the unknown spelling additionally proves the table is closed.
    bool_value = replace(local.value, type=__import__("relativity_kernel_dsl._ir_model", fromlist=["BOOL"]).BOOL)
    attack_value = local.value if operator == "+" else bool_value
    bad_local = replace(local, operator=operator, value=attack_value)
    bad_store = replace(store, operator=operator, value=store.value if operator == "+" else replace(store.value, type=bool_value.type))
    bad_loop = replace(loop, body=(let, bad_local, bad_store))
    bad = replace(ir, entries=(replace(entry, body=(bad_loop,)),))
    codes = {x.code for x in validate_module(bad)}
    assert "IR035" in codes and "IR037" in codes


@pytest.mark.parametrize("kind,source_id,line,column", [
    (OriginKind.SOURCE, "", 0, 0),
    (OriginKind.SOURCE, "other.rfrk", 0, 0),
    (OriginKind.SOURCE, "C:/secret/file.rfrk", 0, 0),
    (OriginKind.SOURCE, "../secret.rfrk", 0, 0),
    (OriginKind.SYNTHETIC, "other.rfrk", None, None),
    (OriginKind.SYNTHETIC, "attack.rfrk", 1, None),
    (OriginKind.UNKNOWN, "attack.rfrk", None, None),
])
def test_adr0009_origins_are_honest_and_path_safe(kind, source_id, line, column):
    ir = lower_module(parse("kernel k(n: i32):\n    for i in range(n):\n        y = 0\n"), source_id="attack.rfrk")
    assert validate_module(replace(ir, origin=Origin(kind, source_id, line, column)))


def test_adr0009_fragment_protocol_requires_exact_kind_scope_and_type():
    ir = lower_module(parse("shader k():\n    out_color = vec3(0.0, 0.0, 0.0)\n"), source_id="attack.rfrk")
    entry = ir.entries[0]; protocol = entry.protocol
    forged = replace(protocol, frag_coord=replace(protocol.frag_coord, kind=SymbolKind.LOCAL))
    assert validate_module(replace(ir, entries=(replace(entry, protocol=forged),)))


@pytest.mark.parametrize("source", [
    "func recur(x: i32) -> i32:\n    return recur(x)\nkernel k(n: i32):\n    for i in range(n):\n        y = recur(0)\n",
    "func a(x: i32) -> i32:\n    return b(x)\nfunc b(x: i32) -> i32:\n    return a(x)\nkernel k(n: i32):\n    for i in range(n):\n        y = a(0)\n",
])
def test_adr0009_direct_and_mutual_call_cycles_fail_during_lowering(source):
    from relativity_kernel_dsl._ir_lowering import IRLoweringError
    with pytest.raises(IRLoweringError, match="recursive|cycle"):
        lower_module(parse(source), source_id="attack.rfrk")


def test_adr0009_forged_cycle_is_rejected_by_validation_before_adapter():
    ir = lower_module(parse((POC0 / "helper_binding.rfrk").read_text(encoding="utf-8")), source_id="helper_binding.rfrk")
    leaf, middle = ir.functions
    ret = middle.body[0]; binary = ret.value; call = binary.left
    forged_call = replace(call, function=middle.id)
    forged_middle = replace(middle, body=(replace(ret, value=replace(binary, left=forged_call)),))
    bad = replace(ir, functions=(leaf, forged_middle))
    assert "IR076" in {x.code for x in validate_module(bad)}


@pytest.mark.parametrize("literal", ["True", "False", "1", "0"])
def test_adr0009_bool_literals_are_exact_lowercase_tokens(literal):
    from relativity_kernel_dsl._ir_model import BOOL, Constant
    ir = lower_module(parse("func f(x: i32) -> bool:\n    return x == x\nkernel k(n: i32):\n    for i in range(n):\n        y = 0\n"), source_id="attack.rfrk")
    fn = ir.functions[0]; ret = fn.body[0]
    bad_constant = Constant(ret.value.id, BOOL, ret.value.origin, literal)
    bad = replace(ir, functions=(replace(fn, body=(replace(ret, value=bad_constant),)),))
    assert "IR050" in {x.code for x in validate_module(bad)}


def test_adr0009_hostile_frozen_record_cycle_fails_closed():
    ir = lower_module(parse("kernel k(n: i32):\n    for i in range(n):\n        y = 0\n"), source_id="attack.rfrk")
    entry = ir.entries[0]; loop = entry.body[0]; let = loop.body[0]
    object.__setattr__(let.value, "origin", let.value)
    diagnostics = validate_module(ir)
    assert diagnostics and diagnostics[0].code in {"IR003", "IR999"}
