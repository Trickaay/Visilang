"""Deterministic TensorIR-v1 to nonexecuted MLX Python source artifacts."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import struct
from dataclasses import dataclass
from enum import Enum

from .tensor_ir_v1 import (
    BroadcastToAttributesV1, LayerNormAttributesV1, MatmulAttributesV1,
    ReductionAttributesV1, TensorModuleV1, TensorOpcodeV1,
    dump_tensor_module_v1,
)
from .tensor_shapes_v1 import (
    BoundTensorProgramV1, dump_bound_tensor_program_v1,
    validate_bound_tensor_program_v1,
)
from .tensor_router_v1 import (
    SupportedTensorRouteV1, TensorCapabilityCatalogV1, TensorProfileV1,
    TensorRoutePhaseV1, dump_tensor_capability_catalog_v1,
    route_tensor_program_v1,
)
from .tensor_mlx_inspection_v1 import (
    PROGRAM_SCHEMA_V1, TensorMLXInspectionErrorV1, TensorMLXSourceInspectionV1,
    inspect_tensor_mlx_source_v1,
)

ARTIFACT_SCHEMA_V1 = "relativity.tensor-mlx-source-artifact/v1"
METADATA_SCHEMA_V1 = "relativity.tensor-mlx-source-metadata/v1"
SHAPE_PROOF_SCHEMA_V1 = "relativity.tensor-mlx-shape-proof/v1"
LOWERER_IDENTITY_V1 = "relativity.tensor-mlx-source-v1:closed-lowerer:v1"


@dataclass(frozen=True, slots=True)
class TensorMLXShapeProofRowV1:
    value_id: str
    source_name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True, slots=True)
class TensorMLXShapeProofV1:
    schema: str
    rows: tuple[TensorMLXShapeProofRowV1, ...]
    complete: bool


@dataclass(frozen=True, slots=True)
class TensorMLXSourceMetadataV1:
    schema: str
    lowerer_identity: str
    inspector_identity: str
    source_filename: str
    source_encoding: str
    line_endings: str
    generated_source_emitted: bool
    generated_source_executed: bool
    mlx_imported: bool
    mlx_executed: bool
    native_execution: bool
    performance: bool
    zero_copy: bool
    provenance_authenticated: bool
    implementation_self_sealed: bool


@dataclass(frozen=True, slots=True)
class TensorMLXSourceArtifactV1:
    schema: str
    tensor_ir_json_bytes: bytes
    tensor_ir_sha256: str
    bound_program_json_bytes: bytes
    bound_program_sha256: str
    declarative_program_json_bytes: bytes
    declarative_program_sha256: str
    lowered_python_bytes: bytes
    lowered_python_sha256: str
    shape_proof: TensorMLXShapeProofV1
    tensor_abi: tuple[object, ...]
    capability_catalog_json_bytes: bytes
    capability_catalog_sha256: str
    capability_decision: SupportedTensorRouteV1
    metadata: TensorMLXSourceMetadataV1
    source_inspection: TensorMLXSourceInspectionV1


class TensorMLXSourceErrorV1(ValueError):
    def __init__(self, message: str):
        self.code = "TMLX102"
        self.message = message
        super().__init__(f"TMLX102: {message}")


def _name(identifier):
    return "v_" + hashlib.sha256(identifier.encode("ascii")).hexdigest()[:24]


def _temp(identifier, suffix):
    return "t_" + hashlib.sha256((identifier + "\x00" + suffix).encode("ascii")).hexdigest()[:24]


def _ref(name): return {"ref": name}
def _lit(value): return {"literal": value}
def _f32(value): return repr(struct.unpack("<f", struct.pack("<f", value))[0])
def _epsilon(value): return repr(struct.unpack("<f", bytes.fromhex(value))[0])


def _lower(program: BoundTensorProgramV1):
    module = program.bound_module
    arguments = []
    names = {}
    for role, declarations in (("PARAMETER", module.parameters), ("CONSTANT", module.constants)):
        for declaration in declarations:
            name = _name(declaration.id.value); names[declaration.id.value] = name
            arguments.append({"value_id": declaration.id.value, "name": name, "role": role,
                              "shape": [x.value for x in declaration.type.shape]})
    rows = []
    simple = {TensorOpcodeV1.NEG:"mx.negative", TensorOpcodeV1.ADD:"mx.add",
              TensorOpcodeV1.SUB:"mx.subtract", TensorOpcodeV1.MUL:"mx.multiply",
              TensorOpcodeV1.DIV:"mx.divide", TensorOpcodeV1.EXP:"mx.exp",
              TensorOpcodeV1.TANH:"mx.tanh", TensorOpcodeV1.SQRT:"mx.sqrt"}
    for op in module.operations:
        oid=op.id.value; out=_name(oid); shape=tuple(x.value for x in op.result_type.shape)
        operands=[names[x.value] for x in op.operands]
        def add(target, function, args, keywords=(), generated=True, row_shape=shape):
            rows.append({"target":target,"function":function,"args":list(args),
                         "keywords":[[k,v] for k,v in keywords],"shape":list(row_shape),
                         "origin_value_id":oid,"generated":generated})
        if op.opcode in simple:
            add(out,simple[op.opcode],tuple(_ref(x) for x in operands),generated=False)
        elif op.opcode is TensorOpcodeV1.BROADCAST_TO:
            assert type(op.attributes) is BroadcastToAttributesV1
            add(out,"mx.broadcast_to",(_ref(operands[0]),_lit(tuple(x.value for x in op.attributes.shape))),generated=False)
        elif op.opcode is TensorOpcodeV1.MATMUL:
            assert type(op.attributes) is MatmulAttributesV1
            lhs,rhs=operands
            if op.attributes.transpose_lhs:
                target=_temp(oid,"transpose_lhs"); add(target,"mx.swapaxes",(_ref(lhs),_lit(-1),_lit(-2)),row_shape=()); lhs=target
            if op.attributes.transpose_rhs:
                target=_temp(oid,"transpose_rhs"); add(target,"mx.swapaxes",(_ref(rhs),_lit(-1),_lit(-2)),row_shape=()); rhs=target
            add(out,"mx.matmul",(_ref(lhs),_ref(rhs)),generated=False)
        elif op.opcode in (TensorOpcodeV1.REDUCE_SUM,TensorOpcodeV1.REDUCE_MEAN,TensorOpcodeV1.REDUCE_MAX):
            assert type(op.attributes) is ReductionAttributesV1
            fn={TensorOpcodeV1.REDUCE_SUM:"mx.sum",TensorOpcodeV1.REDUCE_MEAN:"mx.mean",TensorOpcodeV1.REDUCE_MAX:"mx.max"}[op.opcode]
            add(out,fn,(_ref(operands[0]),),(("axis",_lit(tuple(op.attributes.axes))),("keepdims",_lit(op.attributes.keepdims))),generated=False)
        elif op.opcode is TensorOpcodeV1.SOFTMAX_LAST:
            maximum=_temp(oid,"maximum"); shifted=_temp(oid,"shifted"); exponential=_temp(oid,"exponential"); denominator=_temp(oid,"denominator")
            add(maximum,"mx.max",(_ref(operands[0]),),(("axis",_lit((-1,))),("keepdims",_lit(True))))
            add(shifted,"mx.subtract",(_ref(operands[0]),_ref(maximum)))
            add(exponential,"mx.exp",(_ref(shifted),))
            add(denominator,"mx.sum",(_ref(exponential),),(("axis",_lit((-1,))),("keepdims",_lit(True))))
            add(out,"mx.divide",(_ref(exponential),_ref(denominator)),generated=False)
        elif op.opcode is TensorOpcodeV1.LAYER_NORM:
            assert type(op.attributes) is LayerNormAttributesV1
            axes=tuple(range(-op.attributes.normalized_rank,0)); x,gamma,beta=operands
            mean=_temp(oid,"mean"); diff=_temp(oid,"diff"); square=_temp(oid,"square"); variance=_temp(oid,"variance")
            epsilon=_temp(oid,"epsilon"); adjusted=_temp(oid,"adjusted"); root=_temp(oid,"root"); normalized=_temp(oid,"normalized"); scaled=_temp(oid,"scaled")
            add(mean,"mx.mean",(_ref(x),),(("axis",_lit(axes)),("keepdims",_lit(True))))
            add(diff,"mx.subtract",(_ref(x),_ref(mean))); add(square,"mx.multiply",(_ref(diff),_ref(diff)))
            add(variance,"mx.mean",(_ref(square),),(("axis",_lit(axes)),("keepdims",_lit(True))))
            add(epsilon,"mx.array",(_lit(_epsilon(op.attributes.epsilon_le_hex)),),(("dtype",_lit("mx.float32")),),row_shape=())
            add(adjusted,"mx.add",(_ref(variance),_ref(epsilon))); add(root,"mx.sqrt",(_ref(adjusted),))
            add(normalized,"mx.divide",(_ref(diff),_ref(root))); add(scaled,"mx.multiply",(_ref(normalized),_ref(gamma)))
            add(out,"mx.add",(_ref(scaled),_ref(beta)),generated=False)
        elif op.opcode is TensorOpcodeV1.GELU_TANH:
            x=operands[0]; constants=(("half",_f32(.5)),("one",_f32(1.0)),("cubic",_f32(.044715)),("scale",_f32((2.0/3.141592653589793)**.5)))
            c={}
            for suffix,value in constants:
                c[suffix]=_temp(oid,"constant_"+suffix); add(c[suffix],"mx.array",(_lit(value),),(("dtype",_lit("mx.float32")),),row_shape=())
            x2=_temp(oid,"square"); x3=_temp(oid,"cube"); cubic=_temp(oid,"cubic_term"); inner=_temp(oid,"inner")
            scaled=_temp(oid,"scaled_inner"); activated=_temp(oid,"tanh"); plus=_temp(oid,"one_plus"); halfx=_temp(oid,"half_x")
            add(x2,"mx.multiply",(_ref(x),_ref(x))); add(x3,"mx.multiply",(_ref(x2),_ref(x)))
            add(cubic,"mx.multiply",(_ref(c["cubic"]),_ref(x3))); add(inner,"mx.add",(_ref(x),_ref(cubic)))
            add(scaled,"mx.multiply",(_ref(c["scale"]),_ref(inner))); add(activated,"mx.tanh",(_ref(scaled),))
            add(plus,"mx.add",(_ref(c["one"]),_ref(activated))); add(halfx,"mx.multiply",(_ref(c["half"]),_ref(x)))
            add(out,"mx.multiply",(_ref(halfx),_ref(plus)),generated=False)
        else:
            raise TensorMLXSourceErrorV1("unsupported opcode")
        names[oid]=out
    plan={"schema":PROGRAM_SCHEMA_V1,"function":"tensor_program","arguments":arguments,
          "statements":rows,"outputs":[_name(x.value_id.value) for x in module.results]}
    def expression(value):
        if "ref" in value: return value["ref"]
        literal=value["literal"]
        if literal=="mx.float32": return "mx.float32"
        if type(literal) is str: return literal
        return repr(literal)
    lines=["import mlx.core as mx","",f"def tensor_program({', '.join(x['name'] for x in arguments)}):"]
    for row in rows:
        args=[expression(x) for x in row["args"]]+[f"{k}={expression(v)}" for k,v in row["keywords"]]
        lines.append(f"    {row['target']} = {row['function']}({', '.join(args)})")
    lines.append(f"    return ({', '.join(plan['outputs'])},)")
    source=("\n".join(lines)+"\n").encode("ascii")
    plan_bytes=json.dumps(plan,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",", ":")).encode("ascii")+b"\n"
    return plan_bytes,source


def _validate_inputs(module, program, catalog, decision):
    if type(module) is not TensorModuleV1 or type(program) is not BoundTensorProgramV1:
        raise TensorMLXSourceErrorV1("exact module and bound program required")
    diagnostics=validate_bound_tensor_program_v1(module,program.bindings,program)
    if diagnostics: raise TensorMLXSourceErrorV1("bound program validation failed")
    if type(catalog) is not TensorCapabilityCatalogV1 or type(decision) is not SupportedTensorRouteV1:
        raise TensorMLXSourceErrorV1("exact capability catalog and supported decision required")
    expected=route_tensor_program_v1(module,program,catalog,decision.requested_mode)
    if expected != decision or decision.selected_route!="MLX" or decision.reason_code!="MLX_CAPABILITY_SUPPORTED":
        raise TensorMLXSourceErrorV1("decision is not the exact supported MLX route")
    if decision.phase_transcript!=(TensorRoutePhaseV1.PRE_IMPORT,) or decision.artifact is not None or decision.observations.adapter_invocation_count != 0:
        raise TensorMLXSourceErrorV1("source generation requires observation-free PRE_IMPORT decision")
    capabilities=set(catalog.supported_opcode_profiles)
    if any((op.opcode,TensorProfileV1.F32_DENSE_RANK_0_4) not in capabilities for op in module.operations):
        raise TensorMLXSourceErrorV1("capability catalog does not close every operation")


def generate_tensor_mlx_source_v1(module: object, program: object, catalog: object,
                                   decision: object) -> TensorMLXSourceArtifactV1:
    """Build one complete frozen source artifact; never import or execute MLX."""
    try:
        _validate_inputs(module,program,catalog,decision)
        tensor_bytes=dump_tensor_module_v1(module); bound_bytes=dump_bound_tensor_program_v1(program)
        catalog_bytes=dump_tensor_capability_catalog_v1(catalog)
        plan_bytes,source=_lower(program)
        inspection=inspect_tensor_mlx_source_v1(source,program,plan_bytes)
        shape_rows=tuple(TensorMLXShapeProofRowV1(v.value_id.value,_name(v.value_id.value),
                         tuple(x.value for x in v.bound_type.shape),"F32") for v in program.values)
        shape_proof=TensorMLXShapeProofV1(SHAPE_PROOF_SCHEMA_V1,shape_rows,True)
        metadata=TensorMLXSourceMetadataV1(METADATA_SCHEMA_V1,LOWERER_IDENTITY_V1,
                    inspection.inspector_identity,"lowered-v1.py","ASCII","LF",True,
                    False,False,False,False,False,False,False,False)
        return TensorMLXSourceArtifactV1(
            ARTIFACT_SCHEMA_V1,tensor_bytes,hashlib.sha256(tensor_bytes).hexdigest(),
            bound_bytes,hashlib.sha256(bound_bytes).hexdigest(),plan_bytes,
            hashlib.sha256(plan_bytes).hexdigest(),source,hashlib.sha256(source).hexdigest(),
            shape_proof,tuple(v.abi for v in program.values),catalog_bytes,
            hashlib.sha256(catalog_bytes).hexdigest(),decision,metadata,inspection)
    except TensorMLXSourceErrorV1:
        raise
    except TensorMLXInspectionErrorV1 as exc:
        raise TensorMLXSourceErrorV1(exc.message) from None
    except Exception as exc:
        raise TensorMLXSourceErrorV1(f"source generation failed closed: {type(exc).__name__}") from None


def validate_tensor_mlx_source_artifact_v1(module,program,catalog,decision,artifact):
    try:
        if type(artifact) is not TensorMLXSourceArtifactV1:
            return False
        return artifact == generate_tensor_mlx_source_v1(module,program,catalog,decision)
    except Exception:
        return False


def _plain(value):
    if type(value) is bytes: return {"bytes_hex":value.hex()}
    if isinstance(value,Enum): return value.value
    if dataclasses.is_dataclass(value) and not isinstance(value,type):
        return {field.name:_plain(getattr(value,field.name)) for field in dataclasses.fields(value)}
    if type(value) is tuple: return [_plain(x) for x in value]
    if type(value) in (str,int,bool,float) or value is None: return value
    raise TypeError(type(value).__name__)


def dump_tensor_mlx_source_artifact_v1(artifact):
    if type(artifact) is not TensorMLXSourceArtifactV1: raise TensorMLXSourceErrorV1("artifact must be exact")
    return json.dumps(_plain(artifact),ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",", ":")).encode("ascii")+b"\n"


__all__=("ARTIFACT_SCHEMA_V1","LOWERER_IDENTITY_V1","METADATA_SCHEMA_V1","SHAPE_PROOF_SCHEMA_V1",
"TensorMLXShapeProofRowV1","TensorMLXShapeProofV1","TensorMLXSourceArtifactV1","TensorMLXSourceErrorV1",
"TensorMLXSourceMetadataV1","dump_tensor_mlx_source_artifact_v1","generate_tensor_mlx_source_v1",
"validate_tensor_mlx_source_artifact_v1")
