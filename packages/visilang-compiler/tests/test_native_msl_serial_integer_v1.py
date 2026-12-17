from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from relativity_kernel_dsl import _ir_model as M
import relativity_kernel_dsl.native_msl_v1 as native
from relativity_kernel_dsl.native_msl_v1 import (
    NativeMSLCompileErrorV1,
    check_native_msl_eligibility_v1,
    compile_native_msl_v1,
)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import lower_module, validate_module


ROOT = Path(__file__).resolve().parents[1]
BVH = ROOT / "src/relativity_kernel_dsl/kernels/bvh_pipeline.rfrk"
MASK32 = 0xFFFFFFFF
INT_MIN = -(1 << 31)
INT_MAX = (1 << 31) - 1


def lower(source: str, source_id: str = "native-msl/serial-integer-v1.rfrk") -> M.IRModule:
    module = lower_module(parse(source), source_id=source_id)
    assert validate_module(module) == ()
    return module


def compile_source(source: str):
    module = lower(source)
    return module, compile_native_msl_v1(module, M.EntryId("e0"))


def codes(module: M.IRModule) -> tuple[str, ...]:
    return tuple(item.code for item in check_native_msl_eligibility_v1(module, "k").diagnostics)


def u32(value: int) -> int:
    return value & MASK32


def i32(value: int) -> int:
    value &= MASK32
    return value if value <= INT_MAX else value - (1 << 32)


def arithmetic_rshift_i32(value: int, count: int) -> int:
    bits = value & MASK32
    shifted = bits >> count
    if count and bits & 0x80000000:
        shifted |= (MASK32 << (32 - count)) & MASK32
    return i32(shifted)


def serial_summary(count: int) -> tuple[int, int | None, int | None]:
    iterations = max(0, count)
    return iterations, (0 if iterations else None), (iterations - 1 if iterations else None)


def test_slice6_serial_count_load_is_materialized_once_before_safe_i32_loop_and_traced():
    module, artifact = compile_source(
        "field counts: i32[]\nfield out: i32[]\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        for j in range(counts[i]):\n"
        "            out[i] += j\n"
    )
    outer = module.entries[0].body[0]
    serial = outer.body[0]
    assert type(serial) is M.SerialFor and serial.count.type is M.I32
    assert type(serial.count) is M.Load
    count_temp = native._temp(serial.count.id)
    index_name = f"v_{serial.index.id.value}"
    source = artifact.msl_source
    access = f"buf_{serial.count.resource.value}.data["
    loop_line = f"for (int {index_name} = 0; {index_name} < {count_temp}; ++{index_name}) {{"
    assert source.count(access) == 1
    assert source.index(access) < source.index(loop_line)
    assert source.count(loop_line) == 1
    assert "<= " not in loop_line and "uint(" not in loop_line

    pairs = tuple((event.node_id, event.operation) for event in artifact.emitted_operations)
    load_pos = pairs.index((serial.count.id.value, "load"))
    count_pos = pairs.index((serial.id.value, "serial_for:count"))
    index_pos = pairs.index((serial.id.value, "serial_for:index"))
    write_pos = pairs.index((serial.body[0].id.value, "store_write"))
    assert load_pos < count_pos < index_pos < write_pos


@pytest.mark.parametrize(
    "count, expected",
    [
        (INT_MIN, (0, None, None)),
        (-1, (0, None, None)),
        (0, (0, None, None)),
        (1, (1, 0, 0)),
        (3, (3, 0, 2)),
        (INT_MAX, (INT_MAX, 0, INT_MAX - 1)),
    ],
)
def test_slice6_independent_serial_count_oracle_freezes_nonpositive_zero_and_intmax_safe(count, expected):
    assert serial_summary(count) == expected


def test_slice6_nested_serial_loops_have_distinct_id_names_counts_once_and_ordered_bodies():
    module, artifact = compile_source(
        "field limits: i32[]\nfield out: i32[]\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        for j in range(limits[i]):\n"
        "            for q in range(j + 1):\n"
        "                out[i] += q\n"
    )
    first = module.entries[0].body[0].body[0]
    second = first.body[0]
    assert type(first) is type(second) is M.SerialFor
    names = (f"v_{first.index.id.value}", f"v_{second.index.id.value}")
    assert names[0] != names[1]
    source = artifact.msl_source
    assert source.count(f"buf_{first.count.resource.value}.data[") == 1
    assert source.count(f"for (int {names[0]} = 0;") == 1
    assert source.count(f"for (int {names[1]} = 0;") == 1
    assert source.index(f"for (int {names[0]} = 0;") < source.index(f"for (int {names[1]} = 0;")
    pairs = tuple((e.node_id, e.operation) for e in artifact.emitted_operations)
    assert pairs.count((first.id.value, "serial_for:count")) == 1
    assert pairs.count((first.id.value, "serial_for:index")) == 1
    assert pairs.count((second.id.value, "serial_for:count")) == 1
    assert pairs.count((second.id.value, "serial_for:index")) == 1


def test_slice6_helper_serial_loop_is_structural_and_counted_once():
    module, artifact = compile_source(
        "field out: i32[]\n"
        "func sum_to(count: i32) -> i32:\n"
        "    total = 0\n"
        "    for j in range(count):\n"
        "        total += j\n"
        "    return total\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        out[i] = sum_to(i32(i))\n"
    )
    serial = next(op for op in module.functions[0].body if type(op) is M.SerialFor)
    source = artifact.msl_source
    count_temp = native._temp(serial.count.id)
    assert source.count(f"int {count_temp} = v_{module.functions[0].parameters[0].id.value};") == 1
    assert source.count(f"for (int v_{serial.index.id.value} = 0;") == 1
    assert tuple((e.node_id, e.operation) for e in artifact.emitted_operations).count(
        (serial.id.value, "serial_for:count")
    ) == 1


def test_slice6_u32_serial_count_is_deferred_because_serial_indices_are_frozen_i32():
    module = lower(
        "field out: i32[]\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        for j in range(3u):\n"
        "            out[i] = j\n"
    )
    assert codes(module) == ("NMSL104",)
    with pytest.raises(NativeMSLCompileErrorV1) as caught:
        compile_native_msl_v1(module, "k")
    assert tuple(item.code for item in caught.value.diagnostics) == ("NMSL104",)
    assert not hasattr(caught.value, "artifact")


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (MASK32, 1, (0, MASK32 - 1, MASK32)),
        (0, 1, (1, MASK32, 0)),
        (0x80000000, 2, (0x80000002, 0x7FFFFFFE, 0)),
    ],
)
def test_slice6_independent_u32_wrap_oracle_vectors(a, b, expected):
    assert (u32(a + b), u32(a - b), u32(a * b)) == expected


@pytest.mark.parametrize(
    "a,b,expected",
    [
        (INT_MAX, 1, (INT_MIN, INT_MAX - 1, INT_MAX, -INT_MAX)),
        (INT_MIN, -1, (INT_MAX, INT_MIN + 1, INT_MIN, INT_MIN)),
        (-1, -1, (-2, 0, 1, 1)),
    ],
)
def test_slice6_independent_i32_wrap_oracle_vectors(a, b, expected):
    assert (i32(a + b), i32(a - b), i32(a * b), i32(-a)) == expected


@pytest.mark.parametrize(
    "value,count,expected",
    [
        (INT_MIN, 0, INT_MIN),
        (INT_MIN, 1, -1073741824),
        (INT_MIN, 31, -1),
        (-1, 31, -1),
        (INT_MAX, 31, 0),
    ],
)
def test_slice6_independent_signed_right_shift_oracle_vectors(value, count, expected):
    assert arithmetic_rshift_i32(value, count) == expected


def test_slice6_integer_source_uses_defined_wrap_bitwise_comparison_and_shift_patterns():
    module, artifact = compile_source(
        "field si: i32[]\nfield ui: u32[]\nfield out_i: i32[]\nfield out_u: u32[]\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        a = si[i] + 2147483647\n"
        "        b = -(a * -1)\n"
        "        c = (a << 31) | (b >> 1)\n"
        "        x = (ui[i] + 0xffffffff) * 3u - 1u\n"
        "        y = (x ^ 0x80000000) & 0xffffffff\n"
        "        if (a < b) and (x >= y):\n"
        "            out_i[i] = c\n"
        "            out_u[i] = y\n"
    )
    source = artifact.msl_source
    assert source.count("as_type<int>(as_type<uint>(") >= 2
    assert "as_type<int>(uint(0) - as_type<uint>(" in source
    assert "as_type<uint>(" in source and " << " in source
    assert ("2147483648u" in source or "0x80000000u" in source)
    assert ("4294967295u" in source or "0xffffffffu" in source)
    assert " ? (0xffffffffu << " in source
    assert " / " not in source and " % " not in source
    operators = set(check_native_msl_eligibility_v1(module, "k").operator_facts)
    assert {"+", "-", "*", "^", "&", "|", "<<", ">>", "<", ">="} <= operators


def test_slice6_compound_signed_zero_shift_avoids_unsigned_shift_by_32():
    module = lower(
        "field src: i32[]\nfield out: i32[]\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        x = src[i]\n"
        "        x += 0\n"
        "        out[i] = x\n"
        "        out[i] += 0\n"
    )
    entry = module.entries[0]
    loop = entry.body[0]
    let, update, store, compound_store = loop.body
    forged_loop = replace(
        loop,
        body=(let, replace(update, operator=">>="), store, replace(compound_store, operator=">>=")),
    )
    module = replace(module, entries=(replace(entry, body=(forged_loop,)),))
    assert validate_module(module) == ()
    artifact = compile_native_msl_v1(module, "k")
    source = artifact.msl_source
    assert "32u -" not in source
    assert source.count("set_local:>>=") == 0  # operation names live in the trace, not source text
    assert tuple(e.operation for e in artifact.emitted_operations).count("set_local:>>=") == 1
    assert tuple(e.operation for e in artifact.emitted_operations).count("store_read") == 1


def test_slice6_casts_use_explicit_as_type_or_constructor_and_missing_float_integer_domain_is_104():
    _, artifact = compile_source(
        "field src: u32[]\nfield out_i: i32[]\nfield out_f: f32[]\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        bits = i32(src[i])\n"
        "        out_i[i] = bits\n"
        "        out_f[i] = f32(bits)\n"
    )
    assert "as_type<int>(" in artifact.msl_source
    assert "float(" in artifact.msl_source

    missing_domain = lower(
        "field src: f32[]\nfield out: u32[]\n"
        "kernel k(n: i32):\n"
        "    for i in range(n):\n"
        "        out[i] = u32(src[i])\n"
    )
    assert codes(missing_domain) == ("NMSL104",)

    rounded_out_of_range_domains = (
        "u32(clamp(src[i], 0.0, 4294967295.0))",
        "i32(clamp(src[i], -2147483648.0, 2147483647.0))",
    )
    for expression in rounded_out_of_range_domains:
        destination = "u32" if expression.startswith("u32") else "i32"
        attacked = lower(
            f"field src: f32[]\nfield out: {destination}[]\n"
            "kernel k(n: i32):\n"
            "    for i in range(n):\n"
            f"        out[i] = {expression}\n"
        )
        assert codes(attacked) == ("NMSL104",)


def test_slice6_canonical_morton_clamp_cast_and_expand_bits_integer_profile_compile():
    module = lower_module(parse(BVH.read_text(encoding="utf-8")), source_id="canonical_bvh.rfrk")
    entry = next(item for item in module.entries if item.display_name == "morton_encode")
    artifact = compile_native_msl_v1(module, entry.id)
    source = artifact.msl_source
    assert "fn_f0(" in source
    assert source.count("uint(") >= 3
    assert source.count(" * ") >= 4
    assert source.count(" << ") >= 2
    assert " / " not in source and " % " not in source


def test_slice6_hostile_mixed_div_rem_nonconstant_or_out_of_range_shift_are_104():
    attacks = (
        (
            "func f(a: i32, b: u32) -> bool:\n    return a == b\n",
            "        x = f(i32(i), 1u)\n",
        ),
        (
            "func f(a: u32) -> u32:\n    return a / 2u\n",
            "        x = f(i)\n",
        ),
        (
            "func f(a: i32) -> i32:\n    return a % 2\n",
            "        x = f(i32(i))\n",
        ),
        (
            "func f(a: i32, b: i32) -> i32:\n    return a >> b\n",
            "        x = f(i32(i), 1)\n",
        ),
        (
            "func f(a: i32) -> i32:\n    return a << 32\n",
            "        x = f(i32(i))\n",
        ),
    )
    for function, call in attacks:
        module = lower(function + "kernel k(n: i32):\n    for i in range(n):\n" + call)
        assert codes(module) == ("NMSL104",), function


def test_slice6_independent_trace_rejects_missing_loop_event_and_source_count_duplication(monkeypatch):
    module = lower(
        "field counts: i32[]\nfield out: i32[]\n"
        "kernel k(n: i32):\n    for i in range(n):\n"
        "        for j in range(counts[i]):\n            out[i] += j\n"
    )
    baseline = compile_native_msl_v1(module, "k")
    serial = module.entries[0].body[0].body[0]
    original = native._emit_entry_msl_v1

    def missing_event(*args):
        emission = original(*args)
        events = tuple(e for e in emission.emitted_operations
                       if not (e.node_id == serial.id.value and e.operation == "serial_for:index"))
        return replace(emission, emitted_operations=events)

    monkeypatch.setattr(native, "_emit_entry_msl_v1", missing_event)
    with pytest.raises(NativeMSLCompileErrorV1) as missing:
        compile_native_msl_v1(module, "k")
    assert tuple(item.code for item in missing.value.diagnostics) == ("NMSL110",)

    def duplicate_count(*args):
        emission = original(*args)
        access_line = next(line for line in emission.source.splitlines()
                           if f"buf_{serial.count.resource.value}.data[" in line)
        return replace(emission, source=emission.source.replace(access_line, access_line + "\n" + access_line, 1))

    monkeypatch.setattr(native, "_emit_entry_msl_v1", duplicate_count)
    with pytest.raises(NativeMSLCompileErrorV1) as duplicated:
        compile_native_msl_v1(module, "k")
    assert tuple(item.code for item in duplicated.value.diagnostics) == ("NMSL110",)

    def inclusive_bound(*args):
        emission = original(*args)
        count = native._temp(serial.count.id)
        return replace(emission, source=emission.source.replace(f" < {count};", f" <= {count};", 1))

    monkeypatch.setattr(native, "_emit_entry_msl_v1", inclusive_bound)
    with pytest.raises(NativeMSLCompileErrorV1) as inclusive:
        compile_native_msl_v1(module, "k")
    assert tuple(item.code for item in inclusive.value.diagnostics) == ("NMSL110",)
    assert baseline.msl_source.count(f"buf_{serial.count.resource.value}.data[") == 1
