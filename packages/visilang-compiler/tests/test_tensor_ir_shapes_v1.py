from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.tensor_ir_v1 import (
    BroadcastToAttributesV1,
    DTypeV1,
    NoAttributesV1,
    StaticDimensionV1,
    SymbolicDimensionV1,
    TensorConstantV1,
    TensorDimensionSymbolIdV1,
    TensorDimensionSymbolV1,
    TensorModuleV1,
    TensorOpcodeV1,
    TensorOperationV1,
    TensorOriginKindV1,
    TensorOriginV1,
    TensorParameterV1,
    TensorResultV1,
    TensorTypeV1,
    TensorValueIdV1,
    validate_tensor_module_v1,
)
from relativity_kernel_dsl.tensor_shapes_v1 import (
    BOUND_TENSOR_PROGRAM_SCHEMA_V1,
    MAX_DIMENSION_SYMBOLS_V1,
    MAX_TENSOR_VALUES_V1,
    BoundTensorBudgetFactsV1,
    BoundTensorProgramV1,
    BoundTensorValueV1,
    TensorShapeErrorV1,
    bind_tensor_module_v1,
    dump_bound_tensor_program_v1,
    dump_tensor_bindings_v1,
    validate_bound_tensor_program_v1,
)

INT_MAX = (1 << 31) - 1


def o(line: int) -> TensorOriginV1:
    return TensorOriginV1(TensorOriginKindV1.SOURCE, "tensor/slice3", line, 1)


def i(name: str) -> TensorValueIdV1:
    return TensorValueIdV1(name)


def sid(name: str) -> TensorDimensionSymbolIdV1:
    return TensorDimensionSymbolIdV1(name)


def st(*shape: int) -> TensorTypeV1:
    return TensorTypeV1(DTypeV1.F32, tuple(StaticDimensionV1(x) for x in shape))


def sy(*names: str) -> TensorTypeV1:
    return TensorTypeV1(DTypeV1.F32, tuple(SymbolicDimensionV1(sid(x)) for x in names))


def symbolic_module() -> TensorModuleV1:
    n = TensorDimensionSymbolV1(sid("n"), 0, 65)
    m = TensorDimensionSymbolV1(sid("m"), 1, 4)
    unused = TensorDimensionSymbolV1(sid("unused"), 0, INT_MAX)
    parameter = TensorParameterV1(
        i("x"), TensorTypeV1(DTypeV1.F32, (
            SymbolicDimensionV1(sid("n")), SymbolicDimensionV1(sid("m")),
            SymbolicDimensionV1(sid("n")),
        )), o(2), (),
    )
    operation = TensorOperationV1(
        i("broadcast"), TensorOpcodeV1.BROADCAST_TO, (i("x"),),
        BroadcastToAttributesV1((
            SymbolicDimensionV1(sid("n")), StaticDimensionV1(1),
            SymbolicDimensionV1(sid("m")), StaticDimensionV1(1),
        )),
        TensorTypeV1(DTypeV1.F32, (
            SymbolicDimensionV1(sid("n")), StaticDimensionV1(1),
            SymbolicDimensionV1(sid("m")), StaticDimensionV1(1),
        )), o(3),
    )
    return TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice3", (n, m, unused),
        (parameter,), (), (operation,), (TensorResultV1(i("broadcast")),), o(1),
    )


def bindings(n: int = 2, m: int = 3, unused: int = 0):
    return ((sid("n"), n), (sid("m"), m), (sid("unused"), unused))


def code_for_bind(module: object, supplied: object) -> str:
    with pytest.raises(TensorShapeErrorV1) as caught:
        bind_tensor_module_v1(module, supplied)
    return caught.value.code


def test_slice3_symbol_bounds_identity_and_count_are_closed_by_module_validation():
    module = symbolic_module()
    assert validate_tensor_module_v1(module) == ()
    attacks = (
        replace(module, dimension_symbols=(replace(module.dimension_symbols[0], lower_bound=-1),) + module.dimension_symbols[1:]),
        replace(module, dimension_symbols=(replace(module.dimension_symbols[0], upper_bound=INT_MAX + 1),) + module.dimension_symbols[1:]),
        replace(module, dimension_symbols=(replace(module.dimension_symbols[0], lower_bound=66),) + module.dimension_symbols[1:]),
        replace(module, dimension_symbols=tuple(
            TensorDimensionSymbolV1(sid(f"s{x}"), 0, 1) for x in range(MAX_DIMENSION_SYMBOLS_V1 + 1)
        )),
    )
    assert all(validate_tensor_module_v1(item)[0].code == "TIR005" for item in attacks)
    bool_bound = replace(module, dimension_symbols=(
        TensorDimensionSymbolV1(sid("n"), False, 65), *module.dimension_symbols[1:]))
    assert validate_tensor_module_v1(bool_bound)[0].code == "TIR001"


def test_slice3_symbolic_references_use_exact_declared_id_not_coercion_or_subclasses():
    class IdSubclass(TensorDimensionSymbolIdV1):
        pass
    module = symbolic_module()
    unknown = replace(module.parameters[0], type=TensorTypeV1(
        DTypeV1.F32, (SymbolicDimensionV1(sid("N")),)))
    assert validate_tensor_module_v1(replace(module, parameters=(unknown,)))[0].code == "TIR002"
    subclassed = replace(module.parameters[0], type=TensorTypeV1(
        DTypeV1.F32, (SymbolicDimensionV1(IdSubclass("n")),)))
    assert validate_tensor_module_v1(replace(module, parameters=(subclassed,)))[0].code == "TIR001"


def test_slice3_static_and_symbolic_upper_bounds_are_checked_without_allocation():
    module = symbolic_module()
    too_many = replace(module.parameters[0], type=TensorTypeV1(
        DTypeV1.F32, (SymbolicDimensionV1(sid("unused")), StaticDimensionV1(2))))
    assert validate_tensor_module_v1(replace(module, parameters=(too_many,)))[0].code == "TIR006"
    stride_overflow = replace(module.parameters[0], type=TensorTypeV1(
        DTypeV1.F32, (StaticDimensionV1(0), SymbolicDimensionV1(sid("unused")),
                      SymbolicDimensionV1(sid("unused")), SymbolicDimensionV1(sid("unused")))))
    assert validate_tensor_module_v1(replace(module, parameters=(stride_overflow,)))[0].code == "TIR006"


def test_slice3_binding_is_exact_complete_declaration_order_including_unused_symbols():
    module = symbolic_module()
    attacks = (
        bindings()[:-1],
        bindings() + ((sid("extra"), 1),),
        (bindings()[1], bindings()[0], bindings()[2]),
        ((sid("n"), 2), (sid("n"), 3), (sid("unused"), 0)),
        ((sid("n"), 2), (sid("m"), 3), (sid("unknown"), 0)),
        {sid("n"): 2, sid("m"): 3, sid("unused"): 0},
        list(bindings()),
        ((sid("n"), 2), (sid("m"), 3), [sid("unused"), 0]),
    )
    assert all(code_for_bind(module, attack) == "TIR005" for attack in attacks)


def test_slice3_binding_rejects_bool_subclass_custom_and_out_of_bounds_values():
    class IntSubclass(int):
        pass
    class IdSubclass(TensorDimensionSymbolIdV1):
        pass
    attacks = (
        ((sid("n"), True), (sid("m"), 3), (sid("unused"), 0)),
        ((sid("n"), IntSubclass(2)), (sid("m"), 3), (sid("unused"), 0)),
        ((IdSubclass("n"), 2), (sid("m"), 3), (sid("unused"), 0)),
        ((sid("n"), object()), (sid("m"), 3), (sid("unused"), 0)),
        bindings(-1), bindings(66), bindings(m=0), bindings(unused=INT_MAX + 1),
    )
    assert all(code_for_bind(symbolic_module(), attack) == "TIR005" for attack in attacks)


@pytest.mark.parametrize(("shape", "binding_value", "expected_shape", "count", "nbytes", "strides"), (
    ((), 0, (), 1, 4, ()),
    (("n",), 0, (0,), 0, 0, (4,)),
    (("n", 1), 1, (1, 1), 1, 4, (4, 4)),
    ((2, "n", 3), 0, (2, 0, 3), 0, 0, (0, 12, 4)),
    ((1, 2, "n", 4), 65, (1, 2, 65, 4), 520, 2080, (2080, 1040, 16, 4)),
))
def test_slice3_bound_dense_abi_ranks_zero_through_four(shape, binding_value, expected_shape,
                                                         count, nbytes, strides):
    dims = tuple(SymbolicDimensionV1(sid(x)) if type(x) is str else StaticDimensionV1(x)
                 for x in shape)
    tensor_type = TensorTypeV1(DTypeV1.F32, dims)
    module = TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice3",
        (TensorDimensionSymbolV1(sid("n"), 0, 65),),
        (TensorParameterV1(i("x"), tensor_type, o(2), ()),), (), (),
        (TensorResultV1(i("x")),), o(1),
    )
    program = bind_tensor_module_v1(module, ((sid("n"), binding_value),))
    row = program.values[0].abi.rows[0]
    assert (row.shape, row.element_count, row.nbytes, row.strides_bytes) == (
        expected_shape, count, nbytes, strides)
    assert program.values[0].bound_type == TensorTypeV1(
        DTypeV1.F32, tuple(StaticDimensionV1(x) for x in expected_shape))


def test_slice3_binder_substitutes_stored_types_and_attributes_without_shape_inference():
    module = symbolic_module()
    program = bind_tensor_module_v1(module, bindings(2, 3, INT_MAX))
    assert type(program) is BoundTensorProgramV1
    assert program.schema == BOUND_TENSOR_PROGRAM_SCHEMA_V1
    assert tuple(item.value_id.value for item in program.values) == ("x", "broadcast")
    assert tuple(d.value for d in program.bound_module.parameters[0].type.shape) == (2, 3, 2)
    operation = program.bound_module.operations[0]
    assert tuple(d.value for d in operation.result_type.shape) == (2, 1, 3, 1)
    assert tuple(d.value for d in operation.attributes.shape) == (2, 1, 3, 1)
    assert program.values[1].bound_type == operation.result_type
    assert program.values[1].bound_type != program.values[0].bound_type


def test_slice3_bound_program_owns_hashes_abis_upper_bounds_and_budget_facts():
    module = symbolic_module()
    program = bind_tensor_module_v1(module, bindings())
    assert program.module_sha256 == hashlib.sha256(program.original_module_canonical_bytes).hexdigest()
    assert program.bindings_canonical_bytes == dump_tensor_bindings_v1(bindings())
    assert program.bindings_sha256 == hashlib.sha256(program.bindings_canonical_bytes).hexdigest()
    assert all(type(item) is BoundTensorValueV1 for item in program.values)
    assert [item.abi.rows[0].shape for item in program.values] == [(2, 3, 2), (2, 1, 3, 1)]
    assert [item.upper_bound_abi.rows[0].shape for item in program.values] == [
        (65, 4, 65), (65, 1, 4, 1)]
    assert program.budget_facts == BoundTensorBudgetFactsV1(
        value_count=2, operation_count=1,
        aggregate_bound_nbytes=48 + 24,
        aggregate_upper_bound_nbytes=65 * 4 * 65 * 4 + 65 * 1 * 4 * 1 * 4,
    )
    assert all(item.abi.constant_nbytes == item.upper_bound_abi.constant_nbytes == 0
               for item in program.values)


def test_slice3_static_constants_remain_payload_bound_and_symbolic_constants_are_rejected():
    payload = b"\x00\x00\x80?"
    constant = TensorConstantV1(i("c"), st(1), payload.hex(), hashlib.sha256(payload).hexdigest(), o(2), ())
    module = TensorModuleV1(
        "relativity.tensor-ir/v1", "tensor/slice3", (), (), (constant,), (),
        (TensorResultV1(i("c")),), o(1),
    )
    value = bind_tensor_module_v1(module, ()).values[0]
    assert value.abi.rows[0].data_le_hex == payload.hex()
    symbolic_constant = replace(constant, type=sy("n"), data_le_hex="", data_sha256=hashlib.sha256(b"").hexdigest())
    bad = replace(module, dimension_symbols=(TensorDimensionSymbolV1(sid("n"), 0, 1),),
                  constants=(symbolic_constant,))
    assert validate_tensor_module_v1(bad)[0].code == "TIR004"


def test_slice3_value_budget_is_closed_at_4096():
    base = symbolic_module()
    parameters = tuple(TensorParameterV1(i(f"p{x}"), st(), o(2), ())
                       for x in range(MAX_TENSOR_VALUES_V1 + 1))
    module = replace(base, dimension_symbols=(), parameters=parameters, operations=(),
                     results=(TensorResultV1(i("p0")),))
    assert validate_tensor_module_v1(module)[0].code == "TIR014"


def test_slice3_bound_records_are_frozen_slotted_tuple_owned_and_dump_is_canonical():
    program = bind_tensor_module_v1(symbolic_module(), bindings())
    for record in (BoundTensorValueV1, BoundTensorBudgetFactsV1, BoundTensorProgramV1):
        assert record.__dataclass_params__.frozen
        assert "__dict__" not in record.__slots__
    assert type(program.bindings) is tuple and type(program.values) is tuple
    with pytest.raises(FrozenInstanceError):
        program.schema = "changed"
    dumped = dump_bound_tensor_program_v1(program)
    assert dumped.endswith(b"\n") and dumped.count(b"\n") == 1 and dumped.isascii()
    assert dumped.decode("ascii") == json.dumps(
        json.loads(dumped), ensure_ascii=True, allow_nan=False, sort_keys=True,
        separators=(",", ":"),
    ) + "\n"


@pytest.mark.parametrize("attack", (
    "schema", "module_hash", "module_bytes", "bindings", "binding_bytes", "binding_hash",
    "bound_module", "value_order", "value_id", "bound_type", "shape", "stride", "bytes",
    "upper_shape", "budget", "mutable_values", "subclass",
))
def test_slice3_independent_validator_rejects_stale_mutated_or_reordered_bound_program(attack):
    module = symbolic_module()
    supplied = bindings()
    good = bind_tensor_module_v1(module, supplied)
    first = good.values[0]
    if attack == "schema":
        bad = replace(good, schema="stale")
    elif attack == "module_hash":
        bad = replace(good, module_sha256="0" * 64)
    elif attack == "module_bytes":
        bad = replace(good, original_module_canonical_bytes=b"{}\n")
    elif attack == "bindings":
        bad = replace(good, bindings=bindings(3))
    elif attack == "binding_bytes":
        bad = replace(good, bindings_canonical_bytes=b"[]\n")
    elif attack == "binding_hash":
        bad = replace(good, bindings_sha256="0" * 64)
    elif attack == "bound_module":
        bad = replace(good, bound_module=replace(good.bound_module, source_id="stale"))
    elif attack == "value_order":
        bad = replace(good, values=tuple(reversed(good.values)))
    elif attack == "value_id":
        bad = replace(good, values=(replace(first, value_id=i("stale")),) + good.values[1:])
    elif attack == "bound_type":
        bad = replace(good, values=(replace(first, bound_type=st(1)),) + good.values[1:])
    elif attack in ("shape", "stride", "bytes"):
        row = first.abi.rows[0]
        changes = {"shape": (3, 2, 2), "stride": row.strides_bytes[::-1], "bytes": row.nbytes + 4}
        field = {"shape": "shape", "stride": "strides_bytes", "bytes": "nbytes"}[attack]
        abi = replace(first.abi, rows=(replace(row, **{field: changes[attack]}),))
        bad = replace(good, values=(replace(first, abi=abi),) + good.values[1:])
    elif attack == "upper_shape":
        row = first.upper_bound_abi.rows[0]
        abi = replace(first.upper_bound_abi, rows=(replace(row, shape=(1, 1, 1)),))
        bad = replace(good, values=(replace(first, upper_bound_abi=abi),) + good.values[1:])
    elif attack == "budget":
        bad = replace(good, budget_facts=replace(good.budget_facts, aggregate_bound_nbytes=0))
    elif attack == "mutable_values":
        bad = replace(good, values=list(good.values))
    else:
        class ProgramSubclass(BoundTensorProgramV1):
            pass
        bad = ProgramSubclass(*tuple(getattr(good, name) for name in good.__slots__))
    diagnostics = validate_bound_tensor_program_v1(module, supplied, bad)
    assert diagnostics and diagnostics[0].code == "TIR005"


def test_slice3_independent_validator_does_not_call_candidate_binding_or_dump_helpers(monkeypatch):
    import relativity_kernel_dsl.tensor_shapes_v1 as candidate
    module = symbolic_module()
    supplied = bindings()
    program = bind_tensor_module_v1(module, supplied)
    monkeypatch.setattr(candidate, "bind_tensor_module_v1", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("poison")))
    monkeypatch.setattr(candidate, "dump_bound_tensor_program_v1", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("poison")))
    assert validate_bound_tensor_program_v1(module, supplied, program) == ()


def test_slice3_binding_and_program_bytes_are_deterministic_concurrent_and_fresh_process():
    module = symbolic_module()
    supplied = bindings()
    expected_binding = dump_tensor_bindings_v1(supplied)
    expected_program = dump_bound_tensor_program_v1(bind_tensor_module_v1(module, supplied))
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert set(pool.map(lambda _: dump_tensor_bindings_v1(supplied), range(64))) == {expected_binding}
        assert set(pool.map(lambda _: dump_bound_tensor_program_v1(
            bind_tensor_module_v1(module, supplied)), range(64))) == {expected_program}

    repo = Path(__file__).resolve().parents[1]
    script = r'''from relativity_kernel_dsl.tensor_ir_v1 import *
from relativity_kernel_dsl.tensor_shapes_v1 import *
def o(n): return TensorOriginV1(TensorOriginKindV1.SOURCE,"tensor/slice3",n,1)
def sid(x): return TensorDimensionSymbolIdV1(x)
def i(x): return TensorValueIdV1(x)
t=TensorTypeV1(DTypeV1.F32,(SymbolicDimensionV1(sid("n")),))
m=TensorModuleV1("relativity.tensor-ir/v1","tensor/slice3",(TensorDimensionSymbolV1(sid("n"),0,65),),(TensorParameterV1(i("x"),t,o(2),()),),(),(),(TensorResultV1(i("x")),),o(1))
sys.stdout.buffer.write(dump_bound_tensor_program_v1(bind_tensor_module_v1(m,((sid("n"),2),))))'''
    outputs = []
    for seed in ("1", "777"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = str(repo / "src")
        outputs.append(subprocess.run(
            [sys.executable, "-c", "import sys\n" + script], cwd=repo, env=env,
            check=True, capture_output=True,
        ).stdout)
    assert outputs[0] == outputs[1]
