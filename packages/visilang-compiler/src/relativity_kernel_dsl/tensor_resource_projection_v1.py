"""TensorIR-v1 Slice 12 concrete-storage ResourceModel projection.

This is a deterministic headless recording projection.  ResourceModel describes
opaque byte storage, so every logical descriptor is U8 even though the retained
TensorIR ABI facts are F32.  The module creates no graph, backend allocation,
native handle, residency, sharing, donation, view, or zero-copy claim.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, replace
from enum import Enum

from .resource_model_binding_v1 import (
    AdapterKindV1, BindingV1, OpaqueHandleReferenceV1,
    PhysicalBindingSnapshotV1, ReleaseOwnershipV1, StorageModeV1, VisibilityV1,
    validate_physical_binding_snapshots_v1,
)
from .resource_model_v1 import (
    AccessCapabilityV1, DeclarationOriginV1, DTypeV1 as ResourceDTypeV1,
    LayoutV1, LifetimeV1, LogicalResourceDescriptorV1, MemoryDomainV1,
    ProvenanceReferenceV1,
)
from .tensor_abi_v1 import TensorABIRowV1, TensorABIV1
from .tensor_ir_v1 import (
    DTypeV1 as TensorDTypeV1, TensorConstantV1, TensorIRDiagnosticV1,
    TensorModuleV1, TensorOperationV1, TensorParameterV1, TensorValueIdV1,
    validate_tensor_module_v1,
)
from .tensor_oracle_v1 import (
    ORACLE_CHECKPOINT_SCHEMA_V1, ORACLE_INPUT_SCHEMA_V1, ORACLE_SCHEMA_V1,
    OracleTensorInputV1, TensorOracleCheckpointV1, TensorOracleOperationFactsV1,
    TensorOracleOutputV1, TensorOracleResultV1, dump_tensor_oracle_result_v1,
    validate_tensor_oracle_result_v1,
)
from .tensor_shapes_v1 import (
    BOUND_TENSOR_PROGRAM_SCHEMA_V1, BoundTensorBudgetFactsV1,
    BoundTensorProgramV1, BoundTensorValueV1, dump_bound_tensor_program_v1,
)

TENSOR_RESOURCE_PROJECTION_SCHEMA_V1 = "relativity.tensor-resource-projection/v1"
_ADAPTER_ID = "tensor-resource-projection-v1"


class TensorResourceRoleV1(str, Enum):
    PARAMETER = "PARAMETER"
    CONSTANT = "CONSTANT"
    INTERMEDIATE = "INTERMEDIATE"
    RESULT = "RESULT"


class TensorResourceBindingStatusV1(str, Enum):
    EMPTY = "EMPTY"
    RECORDING_BYTES = "RECORDING_BYTES"
    PLANNED_UNMATERIALIZED = "PLANNED_UNMATERIALIZED"


@dataclass(frozen=True, slots=True)
class TensorResourceProjectionRowV1:
    value_id: TensorValueIdV1
    resource_id: str
    tensor_dtype: TensorDTypeV1
    tensor_shape: tuple[int, ...]
    tensor_strides_bytes: tuple[int, ...]
    tensor_nbytes: int
    module_sha256: str
    program_sha256: str
    artifact_sha256: str
    oracle_sha256: str | None
    role: TensorResourceRoleV1
    descriptor: LogicalResourceDescriptorV1
    binding_status: TensorResourceBindingStatusV1
    binding: PhysicalBindingSnapshotV1 | None
    recording_bytes: bytes | None


@dataclass(frozen=True, slots=True)
class TensorResourceProjectionResultV1:
    schema: str
    module_sha256: str
    program_sha256: str
    artifact_sha256: str
    oracle_sha256: str | None
    rows: tuple[TensorResourceProjectionRowV1, ...]
    ordered_result_ids: tuple[TensorValueIdV1, ...]


class TensorResourceProjectionErrorV1(ValueError):
    """Atomic fail-closed Slice-12 diagnostic carrier."""

    def __init__(self, message: str):
        self.diagnostics = (TensorIRDiagnosticV1("TIR015", message),)
        super().__init__(f"TIR015: {message}")


def _fail(message: str) -> None:
    raise TensorResourceProjectionErrorV1(message)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _valid_sha(value: object) -> bool:
    return (type(value) is str and len(value) == 64
            and all(character in "0123456789abcdef" for character in value))


def _plain(value: object, *, include_artifact_hash: bool = True) -> object:
    kind = type(value)
    if kind is bytes:
        return {"bytes_le_hex": value.hex()}
    if isinstance(value, Enum):
        return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        answer = {}
        for field in dataclasses.fields(value):
            if not include_artifact_hash and field.name == "artifact_sha256":
                continue
            answer[field.name] = _plain(
                getattr(value, field.name), include_artifact_hash=include_artifact_hash)
        return answer
    if kind is tuple:
        return [_plain(item, include_artifact_hash=include_artifact_hash) for item in value]
    if kind in (str, int, bool) or value is None:
        return value
    _fail(f"projection contains noncanonical {kind.__name__}")


def _json(value: object, *, include_artifact_hash: bool = True) -> bytes:
    return json.dumps(_plain(value, include_artifact_hash=include_artifact_hash),
                      ensure_ascii=True, allow_nan=False, sort_keys=True,
                      separators=(",", ":")).encode("ascii") + b"\n"


def _layout(shape: tuple[int, ...]) -> tuple[tuple[int, ...], int, int]:
    count = 1
    for extent in shape:
        if type(extent) is not int or extent < 0:
            _fail("bound tensor shape is stale or nonexact")
        count *= extent
    strides = []
    for axis in range(len(shape)):
        stride = 4
        for extent in shape[axis + 1:]:
            stride *= extent
        strides.append(stride)
    return tuple(strides), count, count * 4


def _validate_program(program: object) -> tuple[
    BoundTensorProgramV1, tuple[object, ...], dict[str, BoundTensorValueV1], bytes,
]:
    if type(program) is not BoundTensorProgramV1:
        _fail("input must be exact BoundTensorProgramV1")
    if (program.schema != BOUND_TENSOR_PROGRAM_SCHEMA_V1
            or type(program.original_module_canonical_bytes) is not bytes
            or not _valid_sha(program.module_sha256)
            or _sha(program.original_module_canonical_bytes) != program.module_sha256
            or type(program.bindings_canonical_bytes) is not bytes
            or not _valid_sha(program.bindings_sha256)
            or _sha(program.bindings_canonical_bytes) != program.bindings_sha256
            or type(program.bound_module) is not TensorModuleV1
            or validate_tensor_module_v1(program.bound_module)):
        _fail("bound program identity, module, or hashes are stale")
    try:
        program_bytes = dump_bound_tensor_program_v1(program)
    except Exception:
        _fail("bound program record tree is mutable, aliased, subclassed, or malformed")
    module = program.bound_module
    declarations = module.parameters + module.constants + module.operations
    if (type(program.values) is not tuple or len(program.values) != len(declarations)
            or any(type(item) is not BoundTensorValueV1 for item in program.values)):
        _fail("bound values omit, add, reorder, or use nonexact records")
    seen: set[str] = set()
    by_id: dict[str, BoundTensorValueV1] = {}
    aggregate = 0
    for declaration, value in zip(declarations, program.values):
        tensor_type = (declaration.result_type if type(declaration) is TensorOperationV1
                       else declaration.type)
        name = declaration.id.value
        if (type(value.value_id) is not TensorValueIdV1 or value.value_id != declaration.id
                or name in seen or value.bound_type != tensor_type
                or tensor_type.dtype is not TensorDTypeV1.F32
                or type(value.abi) is not TensorABIV1
                or type(value.abi.rows) is not tuple or len(value.abi.rows) != 1
                or type(value.abi.rows[0]) is not TensorABIRowV1):
            _fail("bound declaration identity, type, order, or ABI is stale")
        row = value.abi.rows[0]
        shape = tuple(item.value for item in tensor_type.shape)
        strides, count, nbytes = _layout(shape)
        expected_abi_role = ("PARAMETER" if type(declaration) is TensorParameterV1
                             else "CONSTANT" if type(declaration) is TensorConstantV1
                             else "RESULT")
        expected_hex = declaration.data_le_hex if type(declaration) is TensorConstantV1 else None
        expected_hash = declaration.data_sha256 if type(declaration) is TensorConstantV1 else None
        if (row.value_id != name or row.role != expected_abi_role or row.dtype != "F32"
                or row.layout != "DENSE_ROW_MAJOR" or row.shape != shape
                or row.strides_bytes != strides or row.element_count != count
                or row.nbytes != nbytes or row.byte_order != "little"
                or row.data_le_hex != expected_hex or row.data_sha256 != expected_hash):
            _fail("bound tensor shape, stride, nbytes, dtype, or payload fact is stale")
        seen.add(name); by_id[name] = value; aggregate += nbytes
    facts = program.budget_facts
    if (type(facts) is not BoundTensorBudgetFactsV1
            or facts.value_count != len(declarations)
            or facts.operation_count != len(module.operations)
            or facts.aggregate_bound_nbytes != aggregate):
        _fail("bound program budget facts are stale")
    return program, declarations, by_id, program_bytes


def _validate_oracle(program: BoundTensorProgramV1, oracle: object,
                     program_bytes: bytes) -> tuple[TensorOracleResultV1, dict[str, bytes], str]:
    if type(oracle) is not TensorOracleResultV1 or oracle.schema != ORACLE_SCHEMA_V1:
        _fail("oracle result must be an exact standard-oracle record")
    oracle_program_bytes = _json(program)
    if (type(oracle.program_canonical_bytes) is not bytes
            or oracle.program_canonical_bytes != oracle_program_bytes
            or oracle.program_sha256 != _sha(oracle_program_bytes)
            or type(oracle.input_canonical_bytes) is not bytes
            or oracle.input_sha256 != _sha(oracle.input_canonical_bytes)
            or type(oracle.checkpoint_canonical_bytes) is not bytes
            or oracle.checkpoint_sha256 != _sha(oracle.checkpoint_canonical_bytes)):
        _fail("oracle program, input, checkpoint, or hash identity is stale")
    module = program.bound_module
    declarations = module.parameters + module.constants + module.operations
    declaration_names = tuple(item.id.value for item in declarations)
    value_by_id = {item.value_id.value: item for item in program.values}
    if (type(oracle.executed_value_ids) is not tuple
            or type(oracle.omitted_value_ids) is not tuple
            or oracle.executed_value_ids + oracle.omitted_value_ids != declaration_names):
        # Execution and omission are each declaration ordered, but concatenating them
        # is not generally declaration order. Check partition and each subsequence.
        executed = oracle.executed_value_ids
        omitted = oracle.omitted_value_ids
        if (type(executed) is not tuple or type(omitted) is not tuple
                or tuple(x for x in declaration_names if x in set(executed)) != executed
                or tuple(x for x in declaration_names if x in set(omitted)) != omitted
                or set(executed).intersection(omitted)
                or set(executed).union(omitted) != set(declaration_names)):
            _fail("oracle executed/omitted value partition is stale")
    operation_names = tuple(item.id.value for item in module.operations)
    if (type(oracle.executed_operation_ids) is not tuple
            or type(oracle.omitted_operation_ids) is not tuple
            or tuple(x for x in operation_names if x in set(oracle.executed_operation_ids))
                != oracle.executed_operation_ids
            or tuple(x for x in operation_names if x in set(oracle.omitted_operation_ids))
                != oracle.omitted_operation_ids
            or set(oracle.executed_operation_ids).intersection(oracle.omitted_operation_ids)
            or set(oracle.executed_operation_ids).union(oracle.omitted_operation_ids)
                != set(operation_names)):
        _fail("oracle executed/omitted operation partition is stale")
    try:
        inputs_plain = json.loads(oracle.input_canonical_bytes)
    except Exception:
        _fail("oracle input canonical bytes are malformed")
    if (type(inputs_plain) is not dict or inputs_plain.get("schema") != ORACLE_INPUT_SCHEMA_V1
            or type(inputs_plain.get("inputs")) is not list):
        _fail("oracle input canonical manifest is noncanonical")
    data_by_id: dict[str, bytes] = {}
    oracle_inputs = []
    input_rows = inputs_plain["inputs"]
    if len(input_rows) != len(module.parameters):
        _fail("oracle input manifest is incomplete")
    for declaration, raw in zip(module.parameters, input_rows):
        value = value_by_id[declaration.id.value].abi.rows[0]
        if (type(raw) is not dict or raw.get("value_id") != declaration.id.value
                or raw.get("dtype") != "F32" or raw.get("shape") != list(value.shape)
                or type(raw.get("data_le_hex")) is not str
                or type(raw.get("data_sha256")) is not str):
            _fail("oracle parameter bytes, type, shape, or order are stale")
        try:
            data = bytes.fromhex(raw["data_le_hex"])
        except ValueError:
            _fail("oracle parameter hex is malformed")
        if len(data) != value.nbytes or _sha(data) != raw["data_sha256"]:
            _fail("oracle parameter bytes, length, or hash are stale")
        data_by_id[declaration.id.value] = bytes(bytearray(data))
        oracle_inputs.append(OracleTensorInputV1(
            TensorValueIdV1(declaration.id.value),
            value_by_id[declaration.id.value].bound_type,
            bytes(bytearray(data)), raw["data_sha256"]))
    for declaration in module.constants:
        try:
            data = bytes.fromhex(declaration.data_le_hex)
        except ValueError:
            _fail("constant bytes are malformed")
        value = value_by_id[declaration.id.value].abi.rows[0]
        if len(data) != value.nbytes or _sha(data) != declaration.data_sha256:
            _fail("constant bytes, length, or hash are stale")
        data_by_id[declaration.id.value] = bytes(bytearray(data))
    if (type(oracle.checkpoints) is not tuple
            or len(oracle.checkpoints) != len(oracle.executed_value_ids)):
        _fail("oracle checkpoints are incomplete")
    checkpoint_record_ids: set[int] = set()
    checkpoint_payload_ids: set[int] = set()
    for name, checkpoint in zip(oracle.executed_value_ids, oracle.checkpoints):
        value = value_by_id[name]
        abi = value.abi.rows[0]
        if (type(checkpoint) is not TensorOracleCheckpointV1
                or id(checkpoint) in checkpoint_record_ids
                or checkpoint.value_id.value != name
                or checkpoint.dtype is not TensorDTypeV1.F32
                or checkpoint.tensor_type != value.bound_type
                or checkpoint.shape != abi.shape
                or type(checkpoint.data_le_bytes) is not bytes
                or len(checkpoint.data_le_bytes) != abi.nbytes
                or checkpoint.data_sha256 != _sha(checkpoint.data_le_bytes)
                or (checkpoint.data_le_bytes and id(checkpoint.data_le_bytes) in checkpoint_payload_ids)):
            _fail("oracle checkpoint identity, ownership, shape, bytes, or hash is stale")
        checkpoint_record_ids.add(id(checkpoint)); checkpoint_payload_ids.add(id(checkpoint.data_le_bytes))
        if name in {item.id.value for item in module.operations}:
            if type(checkpoint.operation_facts) is not TensorOracleOperationFactsV1:
                _fail("executed operation checkpoint lacks exact operation facts")
        elif checkpoint.operation_facts is not None:
            _fail("parameter/constant checkpoint cannot carry operation facts")
        prior = data_by_id.get(name)
        if prior is not None and prior != checkpoint.data_le_bytes:
            _fail("oracle checkpoint disagrees with canonical parameter or constant bytes")
        data_by_id[name] = bytes(bytearray(checkpoint.data_le_bytes))
    expected_checkpoint_bytes = json.dumps(
        {"checkpoints": [_plain(item) for item in oracle.checkpoints],
         "schema": ORACLE_CHECKPOINT_SCHEMA_V1}, ensure_ascii=True, allow_nan=False,
        sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"
    if oracle.checkpoint_canonical_bytes != expected_checkpoint_bytes:
        _fail("oracle checkpoint canonical bytes are stale")
    result_names = tuple(item.value_id.value for item in module.results)
    if (type(oracle.outputs) is not tuple or len(oracle.outputs) != len(result_names)):
        _fail("oracle outputs are incomplete")
    for name, output in zip(result_names, oracle.outputs):
        if (type(output) is not TensorOracleOutputV1 or output.value_id.value != name
                or output.tensor_type != value_by_id[name].bound_type
                or output.shape != value_by_id[name].abi.rows[0].shape
                or output.data_sha256 != _sha(output.data_le_bytes)
                or output.data_le_bytes != data_by_id.get(name)):
            _fail("oracle ordered output identity, bytes, type, shape, or hash is stale")
    if oracle.result_sha256 != _sha(_json((
            ORACLE_SCHEMA_V1, tuple(oracle.outputs), oracle.executed_value_ids,
            oracle.omitted_value_ids, oracle.executed_operation_ids,
            oracle.omitted_operation_ids, oracle.program_sha256, oracle.input_sha256,
            oracle.checkpoint_sha256, oracle.budget_facts, oracle.claims))):
        _fail("oracle result hash is stale")
    if validate_tensor_oracle_result_v1(program, tuple(oracle_inputs), oracle):
        _fail("standard oracle replay rejects the supplied result or checkpoints")
    oracle_bytes = dump_tensor_oracle_result_v1(oracle)
    return oracle, data_by_id, _sha(oracle_bytes)


def _resource_id(module_sha: str, value_id: str) -> str:
    digest = _sha((module_sha + "\x00" + value_id).encode("ascii"))
    return "tensor-resource:" + digest


def _descriptor(declaration: object, resource_id: str, nbytes: int,
                module_sha: str) -> LogicalResourceDescriptorV1:
    is_input = type(declaration) in (TensorParameterV1, TensorConstantV1)
    origin = declaration.origin
    kind = ("TENSOR_PARAMETER" if type(declaration) is TensorParameterV1
            else "TENSOR_CONSTANT" if type(declaration) is TensorConstantV1
            else "TENSOR_OPERATION_RESULT")
    return LogicalResourceDescriptorV1(
        resource_id, declaration.id.value, ResourceDTypeV1.U8, (nbytes,),
        LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1,
        AccessCapabilityV1.READ if is_input else AccessCapabilityV1.READ_WRITE,
        (MemoryDomainV1.HOST, MemoryDomainV1.GPU), LifetimeV1.GRAPH,
        DeclarationOriginV1(kind, origin.source_id, origin.line, origin.column),
        ProvenanceReferenceV1(
            "tensor-ir-value/v1", f"{module_sha}#{declaration.id.value}"),
    )


def _empty_binding(resource_id: str) -> PhysicalBindingSnapshotV1:
    return PhysicalBindingSnapshotV1(
        None, None, None, None, 0, None, None, None, 1, 1, None, (),
        (BindingV1(resource_id, 0, 0, None, None, None),))


def _recording_binding(resource_id: str, nbytes: int, ordinal: int
                       ) -> PhysicalBindingSnapshotV1:
    allocation = f"tensor-allocation:{ordinal}:{resource_id}"
    token = f"tensor-handle:{ordinal}:{resource_id}"
    return PhysicalBindingSnapshotV1(
        allocation, ordinal + 1, _ADAPTER_ID, AdapterKindV1.RECORDING_BYTES,
        nbytes, StorageModeV1.HOST, VisibilityV1.CPU_GPU,
        ReleaseOwnershipV1.ARENA_OWNED, 4, 4,
        OpaqueHandleReferenceV1(_ADAPTER_ID, "recording-tensor", token), (),
        (BindingV1(resource_id, 0, nbytes, None, None, None),))


def _build(program: object, oracle: object | None) -> TensorResourceProjectionResultV1:
    exact, declarations, values, program_bytes = _validate_program(program)
    module_sha = exact.module_sha256
    program_sha = _sha(program_bytes)
    oracle_sha = None
    data_by_id: dict[str, bytes] = {}
    if oracle is not None:
        _, data_by_id, oracle_sha = _validate_oracle(exact, oracle, program_bytes)
    else:
        for declaration in exact.bound_module.constants:
            data = bytes.fromhex(declaration.data_le_hex)
            abi = values[declaration.id.value].abi.rows[0]
            if len(data) != abi.nbytes or _sha(data) != declaration.data_sha256:
                _fail("constant recording bytes are stale")
            data_by_id[declaration.id.value] = bytes(bytearray(data))
    result_names = {item.value_id.value for item in exact.bound_module.results}
    rows = []
    for ordinal, declaration in enumerate(declarations):
        name = declaration.id.value
        value = values[name]
        abi = value.abi.rows[0]
        resource_id = _resource_id(module_sha, name)
        descriptor = _descriptor(declaration, resource_id, abi.nbytes, module_sha)
        role = (TensorResourceRoleV1.RESULT if name in result_names
                else TensorResourceRoleV1.PARAMETER if type(declaration) is TensorParameterV1
                else TensorResourceRoleV1.CONSTANT if type(declaration) is TensorConstantV1
                else TensorResourceRoleV1.INTERMEDIATE)
        if abi.nbytes == 0:
            status = TensorResourceBindingStatusV1.EMPTY
            binding = _empty_binding(resource_id)
            recording = b""
        elif name in data_by_id:
            status = TensorResourceBindingStatusV1.RECORDING_BYTES
            binding = _recording_binding(resource_id, abi.nbytes, ordinal)
            recording = bytes(bytearray(data_by_id[name]))
        else:
            status = TensorResourceBindingStatusV1.PLANNED_UNMATERIALIZED
            binding = None
            recording = None
        rows.append(TensorResourceProjectionRowV1(
            TensorValueIdV1(name), resource_id, TensorDTypeV1.F32, abi.shape,
            abi.strides_bytes, abi.nbytes, module_sha, program_sha, "", oracle_sha,
            role, descriptor, status, binding, recording))
    provisional = TensorResourceProjectionResultV1(
        TENSOR_RESOURCE_PROJECTION_SCHEMA_V1, module_sha, program_sha, "", oracle_sha,
        tuple(rows), tuple(TensorValueIdV1(item.value_id.value)
                           for item in exact.bound_module.results))
    artifact_sha = _sha(_json(provisional, include_artifact_hash=False))
    final = replace(provisional, artifact_sha256=artifact_sha,
                    rows=tuple(replace(row, artifact_sha256=artifact_sha)
                               for row in provisional.rows))
    bound_rows = tuple(row for row in final.rows if row.binding is not None)
    try:
        descriptors = tuple(row.descriptor for row in bound_rows)
        snapshots = tuple(row.binding for row in bound_rows)
        if validate_physical_binding_snapshots_v1(descriptors, snapshots) != snapshots:
            _fail("ResourceModel did not preserve exact binding snapshots")
    except TensorResourceProjectionErrorV1:
        raise
    except Exception:
        _fail("derived descriptors or bindings fail ResourceModel validation")
    return final


def project_tensor_resources_v1(
    bound_program: object, oracle_result: object | None = None,
) -> TensorResourceProjectionResultV1:
    """Project every declared TensorIR value to an exact headless U8 resource row."""
    try:
        return _build(bound_program, oracle_result)
    except TensorResourceProjectionErrorV1:
        raise
    except Exception as exc:
        _fail(f"tensor resource projection failed closed: {type(exc).__name__}")


def _exact_projection_tree(value: object) -> bool:
    if type(value) is not TensorResourceProjectionResultV1 or type(value.rows) is not tuple:
        return False
    if (type(value.ordered_result_ids) is not tuple
            or any(type(item) is not TensorValueIdV1 for item in value.ordered_result_ids)):
        return False
    row_ids: set[int] = set()
    value_ids: set[int] = set()
    descriptors: set[int] = set()
    bindings: set[int] = set()
    payloads: set[int] = set()
    for row in value.rows:
        if (type(row) is not TensorResourceProjectionRowV1 or id(row) in row_ids
                or type(row.value_id) is not TensorValueIdV1 or id(row.value_id) in value_ids
                or type(row.descriptor) is not LogicalResourceDescriptorV1
                or id(row.descriptor) in descriptors
                or (row.binding is not None and
                    (type(row.binding) is not PhysicalBindingSnapshotV1
                     or id(row.binding) in bindings))
                or (row.recording_bytes is not None and type(row.recording_bytes) is not bytes)
                or (row.recording_bytes and id(row.recording_bytes) in payloads)):
            return False
        row_ids.add(id(row)); value_ids.add(id(row.value_id)); descriptors.add(id(row.descriptor))
        if row.binding is not None:
            bindings.add(id(row.binding))
        if row.recording_bytes:
            payloads.add(id(row.recording_bytes))
    return True


def validate_tensor_resource_projection_v1(
    bound_program: object, oracle_result: object | None, projection: object,
) -> tuple[TensorIRDiagnosticV1, ...]:
    """Reconstruct all rows and reject stale, forged, aliased, or mutable artifacts."""
    try:
        if not _exact_projection_tree(projection):
            return (TensorIRDiagnosticV1(
                "TIR015", "projection tree is mutable, subclassed, aliased, or nonexact"),)
        expected = _build(bound_program, oracle_result)
        if projection != expected:
            return (TensorIRDiagnosticV1(
                "TIR015", "projection rows, order, roles, ABI, hashes, descriptors, bindings, or bytes are stale"),)
        return ()
    except TensorResourceProjectionErrorV1 as exc:
        return exc.diagnostics
    except Exception as exc:
        return (TensorIRDiagnosticV1(
            "TIR015", f"projection validation failed closed: {type(exc).__name__}"),)


def dump_tensor_resource_projection_v1(
    projection: object, *, include_artifact_hash: bool = True,
) -> bytes:
    """Return deterministic compact ASCII projection bytes with one trailing LF."""
    if type(include_artifact_hash) is not bool or not _exact_projection_tree(projection):
        _fail("projection dump requires one exact immutable nonaliased artifact")
    return _json(projection, include_artifact_hash=include_artifact_hash)


__all__ = (
    "TENSOR_RESOURCE_PROJECTION_SCHEMA_V1", "TensorResourceBindingStatusV1",
    "TensorResourceProjectionErrorV1", "TensorResourceProjectionResultV1",
    "TensorResourceProjectionRowV1", "TensorResourceRoleV1",
    "dump_tensor_resource_projection_v1", "project_tensor_resources_v1",
    "validate_tensor_resource_projection_v1",
)
