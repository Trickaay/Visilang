from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
import json
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl import _ir_model as M
from relativity_kernel_dsl.native_msl_v1 import (
    NativeMSLDiagnosticV1,
    NativeMSLEligibilityV1,
    check_native_msl_eligibility_v1,
)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.reduce_frontend import parse_reduce_v1
from relativity_kernel_dsl.reduce_lowering import lower_reduce_module
from relativity_kernel_dsl.typed_ir import lower_module, validate_module

ROOT = Path(__file__).resolve().parents[1]
BVH = ROOT / "src/relativity_kernel_dsl/kernels/bvh_pipeline.rfrk"


def lower(source: str, source_id: str = "native-msl-test.rfrk") -> M.IRModule:
    return lower_module(parse(source), source_id=source_id)


def morton_module() -> M.IRModule:
    return lower_module(parse(BVH.read_text(encoding="utf-8")), source_id="canonical_bvh.rfrk")


def diagnostic_codes(result: NativeMSLEligibilityV1) -> tuple[str, ...]:
    return tuple(item.code for item in result.diagnostics)


def test_slice1_canonical_morton_is_eligible_with_exact_closure_facts():
    module = morton_module()
    entry = next(item for item in module.entries if item.display_name == "morton_encode")

    by_object = check_native_msl_eligibility_v1(module, entry)
    by_id = check_native_msl_eligibility_v1(module, entry.id)
    by_name = check_native_msl_eligibility_v1(module, "morton_encode")

    assert by_object == by_id == by_name
    assert by_object.status == "ELIGIBLE"
    assert by_object.selected_entry_id == "e1"
    assert by_object.selected_entry_name == "morton_encode"
    assert by_object.closure_function_ids == ("f0",)
    assert by_object.closure_function_names == ("expand_bits",)
    assert by_object.logical_resource_order == ("r0", "r1", "r3")
    assert tuple((r.resource_id, r.display_name, r.access, r.element_type) for r in by_object.resources) == (
        ("r0", "positions", "read", "vec4"),
        ("r1", "morton", "write", "u32"),
        ("r3", "prim_index", "write", "i32"),
    )
    assert by_object.type_facts == ("f32", "i32", "u32", "vec3", "vec4")
    assert {"&", "*", "-", "<<", "|", "cast", "clamp", "call", "load", "store", "swizzle"} <= set(by_object.operator_facts)
    assert by_object.diagnostics == ()
    assert not hasattr(by_object, "source") and not hasattr(by_object, "source_bytes")


def test_slice1_records_are_exact_frozen_slotted_and_closed_diagnostics():
    result = check_native_msl_eligibility_v1(morton_module(), "morton_encode")
    for value in (result, *result.resources):
        assert is_dataclass(value) and type(value).__dataclass_params__.frozen
        assert hasattr(type(value), "__slots__")
        with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
            value.status = "changed"
    assert tuple(field.name for field in fields(NativeMSLDiagnosticV1)) == ("code", "message", "node_id")
    with pytest.raises((TypeError, ValueError)):
        NativeMSLDiagnosticV1("OTHER", "x", None)


def test_slice1_ir_validation_precedes_capability_and_invalid_never_falls_back():
    module = morton_module()
    entry = next(item for item in module.entries if item.display_name == "morton_encode")
    bad = replace(module, capabilities=("other",), entries=(replace(entry, effects=()),) + module.entries[2:])
    result = check_native_msl_eligibility_v1(bad, "morton_encode")
    assert result.status == "INVALID"
    assert diagnostic_codes(result)[0] in {"NMSL001", "NMSL106"}
    assert "NMSL100" not in diagnostic_codes(result)


def test_slice1_valid_noncanonical_profile_is_only_unsupported_profile_result():
    module = lower("field x: u32[]\nkernel k(n: u32):\n    for i in range(n):\n        x[i] = i\n")
    module = replace(module, capabilities=("poc0", "scan_region_u32_add_v1"))
    # This forged profile is invalid under whole-module validation, so it is not fallback eligible.
    assert validate_module(module)
    invalid = check_native_msl_eligibility_v1(module, "k")
    assert invalid.status == "INVALID" and "NMSL100" not in diagnostic_codes(invalid)

    canonical = morton_module()
    unsupported = replace(canonical, capabilities=("poc0", "reduce_region_unordered_v1"))
    # Also invalid because profile-specific validation applies first.
    assert validate_module(unsupported)
    assert check_native_msl_eligibility_v1(unsupported, "morton_encode").status == "INVALID"

    reduce_source = (
        "field values: f32[]\n"
        "kernel scalar_sum(n: i32):\n"
        "    reduce i in range(n) ordering=unordered:\n"
        "        result: f32 = add(identity=0.0) of values[i]\n"
    )
    valid_other_profile = lower_reduce_module(
        parse_reduce_v1(reduce_source, source_id="native-msl-reduce.rfrk")
    )
    assert validate_module(valid_other_profile) == ()
    result = check_native_msl_eligibility_v1(valid_other_profile, "scalar_sum")
    assert result.status == "UNSUPPORTED_PROFILE"
    assert diagnostic_codes(result) == ("NMSL100",)


def test_slice1_entry_selection_rejects_unknown_wrong_type_and_stale_identity():
    module = morton_module()
    entry = next(item for item in module.entries if item.display_name == "morton_encode")
    stale = replace(entry)
    for selector in ("unknown", M.EntryId("e999"), stale, object(), True, 1):
        result = check_native_msl_eligibility_v1(module, selector)
        assert result.status == "INVALID"
        assert diagnostic_codes(result) == ("NMSL002",)


def test_slice1_reachable_hostile_helper_rejected_but_irrelevant_entry_tolerated():
    hostile = lower(
        "field data: u32[]\n"
        "func bad(i: u32) -> u32:\n"
        "    return atomic_add(data[i], 1u)\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        x = bad(u32(i))\n"
    )
    assert validate_module(hostile) == ()
    rejected = check_native_msl_eligibility_v1(hostile, "k")
    assert rejected.status == "INVALID"
    assert diagnostic_codes(rejected) == ("NMSL102",)

    irrelevant = lower(
        "field data: u32[]\n"
        "func bad(i: u32) -> u32:\n"
        "    return atomic_add(data[i], 1u)\n"
        "kernel good(n: i32):\n"
        "    for i in range(n):\n"
        "        data[i] = u32(i)\n"
        "kernel bad_entry(n: i32):\n"
        "    for i in range(n):\n"
        "        x = bad(u32(i))\n"
    )
    assert check_native_msl_eligibility_v1(irrelevant, "good").status == "ELIGIBLE"


def test_slice1_canonical_legacy_fold_in_nonselected_entry_is_tolerated():
    result = check_native_msl_eligibility_v1(morton_module(), "morton_encode")
    assert result.status == "ELIGIBLE"


def test_slice1_helper_fallthrough_and_entry_return_are_rejected():
    fallthrough = lower(
        "func f(x: i32) -> i32:\n"
        "    if x > 0:\n"
        "        return x\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        y = f(1)\n"
    )
    assert validate_module(fallthrough) == ()
    result = check_native_msl_eligibility_v1(fallthrough, "k")
    assert result.status == "INVALID" and diagnostic_codes(result) == ("NMSL107",)

    base = lower("kernel k(n: i32):\n    for i in range(n):\n        y = 0\n")
    entry = base.entries[0]
    loop = entry.body[0]
    ret = M.Return(loop.id, loop.origin, entry.scope, loop.count, ())
    bad = replace(base, entries=(replace(entry, body=(ret,), effects=()),), scopes=(base.scopes[0],))
    assert check_native_msl_eligibility_v1(bad, "k").status == "INVALID"


def test_slice1_operator_intrinsic_shift_cast_and_bool_abi_rejections():
    sources_codes = (
        ("func f(a: i32, b: u32) -> i32:\n    return a + b\nkernel k(n: i32):\n    for i in range(n):\n        x = f(1, 1u)\n", "NMSL104"),
        ("func f(a: i32) -> i32:\n    return a / 2\nkernel k(n: i32):\n    for i in range(n):\n        x = f(1)\n", "NMSL104"),
        ("func f(a: u32, b: u32) -> u32:\n    return a << b\nkernel k(n: i32):\n    for i in range(n):\n        x = f(1u, u32(i))\n", "NMSL104"),
        ("func f(a: u32) -> i32:\n    return findMSB(a)\nkernel k(n: i32):\n    for i in range(n):\n        x = f(u32(i))\n", "NMSL104"),
        ("kernel k(n: i32, flag: bool):\n    for i in range(n):\n        x = flag\n", "NMSL101"),
    )
    for source, code in sources_codes:
        module = lower(source)
        assert validate_module(module) == ()
        result = check_native_msl_eligibility_v1(module, "k")
        assert code in diagnostic_codes(result), (source, result)


def test_slice1_compound_shift_count_must_be_constant_and_in_range():
    module = lower(
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        x = 1u\n"
        "        x += 32u\n"
    )
    entry = module.entries[0]
    loop = entry.body[0]
    let, update = loop.body
    forged_update = replace(update, operator="<<=")
    forged_loop = replace(loop, body=(let, forged_update))
    module = replace(module, entries=(replace(entry, body=(forged_loop,)),))
    assert validate_module(module) == ()
    result = check_native_msl_eligibility_v1(module, "k")
    assert result.status == "INVALID"
    assert diagnostic_codes(result) == ("NMSL104",)


def test_slice1_forged_recursion_and_impossible_matrix_type_fail_closed():
    recursive = lower(
        "func f(x: i32) -> i32:\n"
        "    return x\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        y = f(1)\n"
    )
    function = recursive.functions[0]
    ret = function.body[0]
    self_call = M.Call(ret.value.id, M.I32, ret.value.origin, function.id, (ret.value,))
    forged_function = replace(function, body=(replace(ret, value=self_call),))
    forged_recursion = replace(recursive, functions=(forged_function,))
    recursion_result = check_native_msl_eligibility_v1(forged_recursion, "k")
    assert recursion_result.status == "INVALID"
    assert diagnostic_codes(recursion_result) == ("NMSL001",)

    module = lower("kernel k(n: i32):\n    for i in range(n):\n        x = 0\n")
    entry = module.entries[0]
    loop = entry.body[0]
    impossible = M.IRType("matrix")
    parameter = replace(entry.parameters[0], type=impossible)
    count = replace(loop.count, type=impossible)
    forged_loop = replace(loop, count=count)
    forged_entry = replace(entry, parameters=(parameter,), body=(forged_loop,))
    matrix_result = check_native_msl_eligibility_v1(
        replace(module, entries=(forged_entry,)), "k"
    )
    assert matrix_result.status == "INVALID"
    assert diagnostic_codes(matrix_result) == ("NMSL001",)


def test_slice1_stale_effects_and_resource_order_are_invalid_106():
    module = lower("field a: u32[]\nfield b: u32[]\nkernel k(n: i32):\n    for i in range(n):\n        b[i] = a[i]\n")
    entry = module.entries[0]
    attacks = (
        replace(module, entries=(replace(entry, effects=()),)),
        replace(module, entries=(replace(entry, resource_order=tuple(reversed(entry.resource_order))),)),
    )
    for attack in attacks:
        result = check_native_msl_eligibility_v1(attack, "k")
        assert result.status == "INVALID"
        assert diagnostic_codes(result)[0] == "NMSL106"


def test_slice1_exact_root_and_hostile_subclass_mutable_custom_throwing_fail_closed():
    module = morton_module()
    class IRModuleSubclass(M.IRModule):
        pass
    subclass = IRModuleSubclass(*[getattr(module, f.name) for f in fields(M.IRModule)])
    object.__setattr__(module, "entries", list(module.entries))
    for value in (subclass, module, object()):
        result = check_native_msl_eligibility_v1(value, "morton_encode")
        assert type(result) is NativeMSLEligibilityV1
        assert result.status == "INVALID"
        assert diagnostic_codes(result) == ("NMSL001",)


@pytest.mark.parametrize("selector", ["morton_encode", M.EntryId("e1")])
def test_slice1_is_deterministic_concurrently(selector):
    module = morton_module()
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(lambda _: check_native_msl_eligibility_v1(module, selector), range(64)))
    assert all(item == results[0] for item in results)
    assert len({repr(item) for item in results}) == 1


def test_slice1_is_deterministic_in_fresh_process():
    code = """
import json
from pathlib import Path
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module
from relativity_kernel_dsl.native_msl_v1 import check_native_msl_eligibility_v1
p=Path('src/relativity_kernel_dsl/kernels/bvh_pipeline.rfrk')
m=lower_module(parse(p.read_text(encoding='utf-8')), source_id='canonical_bvh.rfrk')
r=check_native_msl_eligibility_v1(m, 'morton_encode')
print(json.dumps({f:getattr(r,f) for f in ('status','selected_entry_id','closure_function_ids','logical_resource_order','type_facts','operator_facts')}, sort_keys=True))
"""
    command = [sys.executable, "-c", code]
    outputs = [subprocess.check_output(command, cwd=ROOT, text=True).strip() for _ in range(3)]
    assert len(set(outputs)) == 1
    assert json.loads(outputs[0])["status"] == "ELIGIBLE"
