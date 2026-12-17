"""TensorIR-v1 Slice 12 exact ResourceModel U8 projection."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, replace
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.resource_model_binding_v1 import (
    AdapterKindV1, ReleaseOwnershipV1, StorageModeV1, VisibilityV1,
    validate_physical_binding_snapshots_v1,
)
from relativity_kernel_dsl.resource_model_v1 import (
    AccessCapabilityV1, DTypeV1 as ResourceDTypeV1, LayoutV1, LifetimeV1,
    LogicalResourceDescriptorV1, MemoryDomainV1,
)
from relativity_kernel_dsl.tensor_ir_v1 import DTypeV1 as TensorDTypeV1
from relativity_kernel_dsl.tensor_oracle_v1 import (
    dump_tensor_oracle_result_v1, execute_tensor_oracle_v1,
)
from relativity_kernel_dsl.tensor_resource_projection_v1 import (
    TensorResourceBindingStatusV1, TensorResourceProjectionErrorV1,
    TensorResourceProjectionResultV1, TensorResourceProjectionRowV1,
    TensorResourceRoleV1, dump_tensor_resource_projection_v1,
    project_tensor_resources_v1, validate_tensor_resource_projection_v1,
)
from relativity_kernel_dsl.tensor_shapes_v1 import dump_bound_tensor_program_v1
from relativity_kernel_dsl.tensor_transformer_v1 import build_transformer_fixture_v1
from tests.test_tensor_ir_oracle_v1 import mixed_fixture


def _tir015(call):
    with pytest.raises(TensorResourceProjectionErrorV1) as caught:
        call()
    assert caught.value.diagnostics == (caught.value.diagnostics[0],)
    assert caught.value.diagnostics[0].code == "TIR015"
    return caught.value


def test_slice12_records_are_exact_frozen_slotted_and_transformer_covers_every_declared_value_once():
    fixture = build_transformer_fixture_v1()
    oracle = execute_tensor_oracle_v1(fixture.bound_program, fixture.inputs)
    result = project_tensor_resources_v1(fixture.bound_program, oracle)
    assert tuple(field.name for field in fields(TensorResourceProjectionRowV1)) == (
        "value_id", "resource_id", "tensor_dtype", "tensor_shape",
        "tensor_strides_bytes", "tensor_nbytes", "module_sha256",
        "program_sha256", "artifact_sha256", "oracle_sha256", "role",
        "descriptor", "binding_status", "binding", "recording_bytes",
    )
    assert tuple(field.name for field in fields(TensorResourceProjectionResultV1)) == (
        "schema", "module_sha256", "program_sha256", "artifact_sha256",
        "oracle_sha256", "rows", "ordered_result_ids",
    )
    declarations = (fixture.bound_program.bound_module.parameters
                    + fixture.bound_program.bound_module.constants
                    + fixture.bound_program.bound_module.operations)
    assert tuple(row.value_id.value for row in result.rows) == tuple(x.id.value for x in declarations)
    assert len({row.value_id.value for row in result.rows}) == len(result.rows) == len(declarations)
    assert result.ordered_result_ids == tuple(x.value_id for x in fixture.bound_program.bound_module.results)
    result_names = {x.value for x in result.ordered_result_ids}
    assert all(row.role is (TensorResourceRoleV1.RESULT if row.value_id.value in result_names
                            else TensorResourceRoleV1.PARAMETER if row.value_id.value == "x"
                            else TensorResourceRoleV1.CONSTANT if row.value_id.value in {
                                x.id.value for x in fixture.bound_program.bound_module.constants}
                            else TensorResourceRoleV1.INTERMEDIATE)
               for row in result.rows)
    assert validate_tensor_resource_projection_v1(fixture.bound_program, oracle, result) == ()
    assert not hasattr(result, "__dict__")
    with pytest.raises(FrozenInstanceError):
        result.schema = "drift"  # type: ignore[misc]


def test_slice12_rows_bind_tensor_f32_abi_to_exact_u8_dense_graph_descriptors_and_access():
    fixture = build_transformer_fixture_v1()
    oracle = execute_tensor_oracle_v1(fixture.bound_program, fixture.inputs)
    result = project_tensor_resources_v1(fixture.bound_program, oracle)
    values = {x.value_id.value: x for x in fixture.bound_program.values}
    constants = {x.id.value for x in fixture.bound_program.bound_module.constants}
    parameters = {x.id.value for x in fixture.bound_program.bound_module.parameters}
    for row in result.rows:
        abi = values[row.value_id.value].abi.rows[0]
        assert row.tensor_dtype is TensorDTypeV1.F32
        assert (row.tensor_shape, row.tensor_strides_bytes, row.tensor_nbytes) == (
            abi.shape, abi.strides_bytes, abi.nbytes)
        descriptor = row.descriptor
        assert type(descriptor) is LogicalResourceDescriptorV1
        assert descriptor.resource_id == row.resource_id
        assert descriptor.dtype is ResourceDTypeV1.U8
        assert descriptor.shape == (row.tensor_nbytes,)
        assert descriptor.logical_byte_length == row.tensor_nbytes
        assert descriptor.layout is LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1
        expected_access = (AccessCapabilityV1.READ if row.value_id.value in parameters | constants
                           else AccessCapabilityV1.READ_WRITE)
        assert descriptor.access_capability is expected_access
        assert descriptor.permitted_domains == (MemoryDomainV1.HOST, MemoryDomainV1.GPU)
        assert descriptor.lifetime is LifetimeV1.GRAPH
        assert descriptor.provenance.kind == "tensor-ir-value/v1"
        assert descriptor.provenance.reference.endswith("#" + row.value_id.value)
        assert descriptor.dtype is not ResourceDTypeV1.F32
    assert len({row.resource_id for row in result.rows}) == len(result.rows)


def test_slice12_exact_recording_bytes_bindings_and_resource_model_validation_no_aliases():
    fixture = build_transformer_fixture_v1()
    oracle = execute_tensor_oracle_v1(fixture.bound_program, fixture.inputs)
    result = project_tensor_resources_v1(fixture.bound_program, oracle)
    descriptors = tuple(row.descriptor for row in result.rows)
    snapshots = tuple(row.binding for row in result.rows)
    assert all(snapshot is not None for snapshot in snapshots)
    assert validate_physical_binding_snapshots_v1(descriptors, snapshots) == snapshots
    nonempty = [row for row in result.rows if row.tensor_nbytes]
    assert len({row.binding.allocation_id for row in nonempty}) == len(nonempty)
    assert len({row.binding.generation for row in nonempty}) == len(nonempty)
    assert len({row.binding.handle_reference.token for row in nonempty}) == len(nonempty)
    assert len({id(row.recording_bytes) for row in nonempty}) == len(nonempty)
    checkpoint = {x.value_id.value: x.data_le_bytes for x in oracle.checkpoints}
    for row in result.rows:
        snapshot = row.binding
        binding = snapshot.bindings[0]
        assert row.binding_status is TensorResourceBindingStatusV1.RECORDING_BYTES
        assert (binding.resource_id, binding.offset_bytes, binding.length_bytes) == (
            row.resource_id, 0, row.tensor_nbytes)
        assert (binding.alias_group_id, binding.alias_root_resource_id,
                binding.view_parent_resource_id) == (None, None, None)
        assert snapshot.adapter_kind is AdapterKindV1.RECORDING_BYTES
        assert snapshot.storage_mode is StorageModeV1.HOST
        assert snapshot.visibility is VisibilityV1.CPU_GPU
        assert snapshot.release_ownership is ReleaseOwnershipV1.ARENA_OWNED
        expected = (bytes.fromhex(next(x.data_le_hex for x in fixture.bound_program.bound_module.constants
                                       if x.id.value == row.value_id.value))
                    if row.value_id.value in {x.id.value for x in fixture.bound_program.bound_module.constants}
                    else checkpoint[row.value_id.value])
        assert row.recording_bytes == expected


def test_slice12_dead_values_are_planned_without_forged_allocation_and_headless_constants_still_record():
    _, program, inputs = mixed_fixture(symbolic=True)
    oracle = execute_tensor_oracle_v1(program, inputs)
    result = project_tensor_resources_v1(program, oracle)
    dead = next(row for row in result.rows if row.value_id.value == "dead")
    assert dead.role is TensorResourceRoleV1.INTERMEDIATE
    assert dead.binding_status is TensorResourceBindingStatusV1.PLANNED_UNMATERIALIZED
    assert dead.binding is None and dead.recording_bytes is None
    bias = next(row for row in project_tensor_resources_v1(program).rows if row.value_id.value == "bias")
    assert bias.binding_status is TensorResourceBindingStatusV1.RECORDING_BYTES
    assert bias.recording_bytes == bytes.fromhex(program.bound_module.constants[0].data_le_hex)
    assert all(row.binding is None and row.recording_bytes is None
               for row in project_tensor_resources_v1(program).rows
               if row.value_id.value not in {"bias"})


def test_slice12_zero_byte_is_exact_empty_even_when_unexecuted():
    _, program, inputs = mixed_fixture()
    zero_value = replace(program.values[-1],
                         bound_type=replace(program.values[-1].bound_type, shape=()))
    # A stale hand mutation is not accepted merely to manufacture EMPTY.
    _tir015(lambda: project_tensor_resources_v1(replace(program, values=program.values[:-1] + (zero_value,))))
    # A genuine zero-byte program is built through the existing exact binder fixture.
    from tests.test_tensor_ir_oracle_v1 import tt, param, op, origin, inp, vid
    from relativity_kernel_dsl.tensor_ir_v1 import (
        NoAttributesV1, TensorModuleV1, TensorOpcodeV1, TensorResultV1,
    )
    from relativity_kernel_dsl.tensor_shapes_v1 import bind_tensor_module_v1
    module = TensorModuleV1("relativity.tensor-ir/v1", "tensor/slice8", (),
        (param("x", tt(2, 0, 3), 2),), (),
        (op("out", TensorOpcodeV1.NEG, ("x",), NoAttributesV1(), tt(2, 0, 3), 3),),
        (TensorResultV1(vid("out")),), origin(1))
    exact = bind_tensor_module_v1(module, ())
    projected = project_tensor_resources_v1(exact)
    for row in projected.rows:
        assert row.tensor_nbytes == 0
        assert row.binding_status is TensorResourceBindingStatusV1.EMPTY
        assert row.recording_bytes == b""
        snapshot = row.binding
        assert (snapshot.allocation_id, snapshot.generation, snapshot.adapter_id,
                snapshot.adapter_kind, snapshot.storage_mode, snapshot.visibility,
                snapshot.release_ownership, snapshot.handle_reference) == (None,) * 8
        assert snapshot.requested_capacity_bytes == 0
        assert (snapshot.requested_alignment, snapshot.adapter_required_alignment) == (1, 1)


def test_slice12_hashes_are_exact_and_transformer_has_every_checkpoint_and_value():
    fixture = build_transformer_fixture_v1()
    oracle = execute_tensor_oracle_v1(fixture.bound_program, fixture.inputs)
    result = project_tensor_resources_v1(fixture.bound_program, oracle)
    assert result.module_sha256 == fixture.bound_program.module_sha256
    assert result.program_sha256 == hashlib.sha256(
        dump_bound_tensor_program_v1(fixture.bound_program)).hexdigest()
    assert result.oracle_sha256 == hashlib.sha256(dump_tensor_oracle_result_v1(oracle)).hexdigest()
    assert all((row.module_sha256, row.program_sha256, row.artifact_sha256, row.oracle_sha256)
               == (result.module_sha256, result.program_sha256,
                   result.artifact_sha256, result.oracle_sha256) for row in result.rows)
    assert result.artifact_sha256 == hashlib.sha256(
        dump_tensor_resource_projection_v1(result, include_artifact_hash=False)).hexdigest()
    assert tuple(x.value_id.value for x in oracle.checkpoints) == oracle.executed_value_ids
    assert all(row.binding_status is TensorResourceBindingStatusV1.RECORDING_BYTES
               for row in result.rows)


@pytest.mark.parametrize("attack", [
    "missing", "extra", "reorder", "duplicate", "role", "shape", "stride", "nbytes",
    "hash", "f32", "same-allocation", "same-handle", "fake-dead", "missing-bytes", "mutable",
])
def test_slice12_independent_validator_rejects_projection_attacks_atomically_tir015(attack):
    _, program, inputs = mixed_fixture(symbolic=True)
    oracle = execute_tensor_oracle_v1(program, inputs)
    good = project_tensor_resources_v1(program, oracle)
    rows = good.rows
    if attack == "missing": bad = replace(good, rows=rows[:-1])
    elif attack == "extra": bad = replace(good, rows=rows + (replace(rows[0], value_id=rows[-1].value_id),))
    elif attack == "reorder": bad = replace(good, rows=(rows[1], rows[0]) + rows[2:])
    elif attack == "duplicate": bad = replace(good, rows=(rows[0], rows[0]) + rows[2:])
    elif attack == "role": bad = replace(good, rows=(replace(rows[0], role=TensorResourceRoleV1.RESULT),) + rows[1:])
    elif attack == "shape": bad = replace(good, rows=(replace(rows[0], tensor_shape=(99,)),) + rows[1:])
    elif attack == "stride": bad = replace(good, rows=(replace(rows[0], tensor_strides_bytes=(99,)),) + rows[1:])
    elif attack == "nbytes": bad = replace(good, rows=(replace(rows[0], tensor_nbytes=1),) + rows[1:])
    elif attack == "hash": bad = replace(good, rows=(replace(rows[0], program_sha256="0" * 64),) + rows[1:])
    elif attack == "f32": bad = replace(good, rows=(replace(rows[0], descriptor=replace(rows[0].descriptor, dtype=ResourceDTypeV1.F32, shape=rows[0].tensor_shape)),) + rows[1:])
    elif attack == "same-allocation": bad = replace(good, rows=rows[:1] + (replace(rows[1], binding=replace(rows[1].binding, allocation_id=rows[0].binding.allocation_id)),) + rows[2:])
    elif attack == "same-handle": bad = replace(good, rows=rows[:1] + (replace(rows[1], binding=replace(rows[1].binding, handle_reference=rows[0].binding.handle_reference)),) + rows[2:])
    elif attack == "fake-dead": bad = replace(good, rows=rows[:-1] + (replace(rows[-1], binding_status=TensorResourceBindingStatusV1.RECORDING_BYTES, binding=rows[0].binding, recording_bytes=rows[0].recording_bytes),))
    elif attack == "missing-bytes": bad = replace(good, rows=(replace(rows[0], recording_bytes=None),) + rows[1:])
    else: bad = replace(good, rows=list(rows))
    diagnostics = validate_tensor_resource_projection_v1(program, oracle, bad)
    assert diagnostics and diagnostics[0].code == "TIR015" and len(diagnostics) == 1


def test_slice12_rejects_stale_program_or_oracle_and_is_deterministic_concurrent_fresh_process():
    fixture = build_transformer_fixture_v1()
    oracle = execute_tensor_oracle_v1(fixture.bound_program, fixture.inputs)
    expected = dump_tensor_resource_projection_v1(project_tensor_resources_v1(fixture.bound_program, oracle))
    _tir015(lambda: project_tensor_resources_v1(replace(fixture.bound_program, module_sha256="0" * 64), oracle))
    _tir015(lambda: project_tensor_resources_v1(fixture.bound_program, replace(oracle, result_sha256="0" * 64)))
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = tuple(pool.map(lambda _: dump_tensor_resource_projection_v1(
            project_tensor_resources_v1(fixture.bound_program, oracle)), range(24)))
    assert all(item == expected for item in observed)
    repo = Path(__file__).resolve().parents[1]
    script = ("from relativity_kernel_dsl.tensor_transformer_v1 import build_transformer_fixture_v1 as b;"
              "from relativity_kernel_dsl.tensor_oracle_v1 import execute_tensor_oracle_v1 as e;"
              "from relativity_kernel_dsl.tensor_resource_projection_v1 import *;import hashlib;"
              "f=b();print(hashlib.sha256(dump_tensor_resource_projection_v1(project_tensor_resources_v1(f.bound_program,e(f.bound_program,f.inputs)))).hexdigest())")
    env = dict(os.environ); env["PYTHONPATH"] = str(repo / "src") + os.pathsep + str(repo)
    actual = subprocess.check_output([sys.executable, "-c", script], cwd=repo, env=env, text=True).strip()
    assert actual == hashlib.sha256(expected).hexdigest()
