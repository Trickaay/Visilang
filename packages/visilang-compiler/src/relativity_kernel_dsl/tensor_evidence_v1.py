"""Closed, deterministic TensorIR-v1 Windows evidence packet (author candidate)."""
from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
from types import MappingProxyType

from .tensor_execution_graph_v1 import (
    derive_tensor_execution_graph_v1, dump_tensor_execution_graph_projection_v1,
)
from .tensor_ir_v1 import (
    BroadcastToAttributesV1, DTypeV1, LayerNormAttributesV1,
    MatmulAttributesV1, NoAttributesV1, ReductionAttributesV1,
    SoftmaxLastAttributesV1, StaticDimensionV1, TensorModuleV1,
    TensorOpcodeV1, TensorOperationV1, TensorOriginKindV1, TensorOriginV1,
    TensorParameterV1, TensorResultV1, TensorTypeV1, TensorValueIdV1,
    dump_tensor_module_v1,
)
from .tensor_mlx_source_v1 import dump_tensor_mlx_source_artifact_v1, generate_tensor_mlx_source_v1
from .tensor_oracle_v1 import (
    OracleTensorInputV1, dump_tensor_oracle_result_v1, execute_tensor_oracle_v1,
)
from .tensor_resource_projection_v1 import (
    dump_tensor_resource_projection_v1, project_tensor_resources_v1,
)
from .tensor_router_v1 import (
    TensorCapabilityCatalogV1, TensorExecutionModeV1, TensorPlatformV1,
    TensorProfileV1, TensorRoutePhaseV1, dump_tensor_capability_catalog_v1,
    dump_tensor_route_result_v1, route_tensor_program_v1,
)
from .tensor_shapes_v1 import bind_tensor_module_v1, dump_bound_tensor_program_v1
from .tensor_transformer_v1 import (
    TRANSFORMER_CHECKPOINT_IDS_V1, build_transformer_evidence_v1,
    build_transformer_fixture_v1,
)

MAC_GATES_V1 = (
    "PASS_MLX_IMPORT", "PASS_MLX_FIRST_COMPILE", "PASS_MLX_EVAL_EXPORT",
    "PASS_MLX_STDLIB_PARITY", "PASS_TENSOR_MLX_BRIDGE",
)
ARTIFACT_PATHS_V1 = (
    "ir/dialect-v1.json", "ir/abi-shapes-bindings-v1.json",
    "semantics/opcodes-v1.json", "oracle/stdlib-numpy-v1.json",
    "transformer/checkpoints-v1.json", "routing/windows-fallback-v1.json",
    "mlx/source-inspection-v1.json", "projection/u8-resource-v1.json",
    "execution/static-graph-alias-v1.json", "diagnostics-v1.json",
    "ir/module-v1.json", "ir/bound-program-v1.json",
    "fixtures/static-binding-v1.json", "fixtures/symbolic-binding-v1.json",
    "fixtures/inputs-constants-v1.json", "semantics/opcode-vectors-v1.json",
    "oracle/complete-v1.json", "transformer/complete-v1.json",
    "mlx/lowered-v1.py", "mlx/program-v1.json", "mlx/inspection-v1.json",
    "projection/u8-resource-complete-v1.json",
    "execution/static-graph-alias-complete-v1.json", "routing/matrix-v1.json",
    "protected/identities-v1.json", "nonclaims-v1.json", "mac/schema-v1.json",
    *(f"mac/{gate.lower()}-v1.json" for gate in MAC_GATES_V1),
)
ARTIFACT_MEDIA_V1 = tuple("text/x-python" if x.endswith(".py") else "application/json"
                          for x in ARTIFACT_PATHS_V1)
REQUIRED_RELATIVE_PATHS_V1 = (*ARTIFACT_PATHS_V1, "manifest-v1.json")

CLAIMS_V1 = MappingProxyType({
    "mlx_import": False, "mlx_execution": False, "mlx_compile": False,
    "native_apple": False, "zero_copy": False, "uma": False,
    "performance": False, "model_runtime": False, "production": False,
    "authentication": False, "provenance": False, "automatic_placement": False,
})
TRUST_FACTS_V1 = MappingProxyType({
    "caller_supplied": True, "input_only_validation": True,
    "sha256_substitution_integrity_only": True, "self_sealed_integrity": False,
    "authentication": False, "provenance": False,
})
SOURCE_ROOTS_V1 = (
    "src/relativity_kernel_dsl/tensor_evidence_v1.py",
    "src/relativity_kernel_dsl/tensor_ir_v1.py",
    "src/relativity_kernel_dsl/tensor_abi_v1.py",
    "src/relativity_kernel_dsl/tensor_abi_decoder_v1.py",
    "src/relativity_kernel_dsl/tensor_shapes_v1.py",
    "src/relativity_kernel_dsl/tensor_ops_v1.py",
    "src/relativity_kernel_dsl/tensor_oracle_v1.py",
    "src/relativity_kernel_dsl/tensor_transformer_v1.py",
    "src/relativity_kernel_dsl/tensor_router_v1.py",
    "src/relativity_kernel_dsl/tensor_mlx_source_v1.py",
    "src/relativity_kernel_dsl/tensor_mlx_inspection_v1.py",
    "src/relativity_kernel_dsl/tensor_resource_projection_v1.py",
    "src/relativity_kernel_dsl/tensor_execution_graph_v1.py",
)


@dataclass(frozen=True, slots=True)
class TensorArtifactTrustV1:
    path: str
    media_type: str


@dataclass(frozen=True, slots=True)
class TensorProtectedSourceTrustV1:
    path: str
    sha256: str


@dataclass(frozen=True, slots=True)
class TensorEvidenceTrustV1:
    manifest_sha256: str
    artifacts: tuple[TensorArtifactTrustV1, ...]
    protected_sources: tuple[TensorProtectedSourceTrustV1, ...]


@dataclass(frozen=True, slots=True)
class MacTensorEvidenceTrustV1:
    tool: str
    harness_sha256: str
    environment: tuple[tuple[str, str], ...]


class TensorEvidenceErrorV1(ValueError):
    pass


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes_v1(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if type(key) is not str or key in result:
            raise TensorEvidenceErrorV1("invalid or duplicate JSON key")
        result[key] = value
    return result


def _strict(data: object):
    if type(data) is not bytes:
        raise TypeError("packet leaves must be exact immutable bytes")
    try:
        value = json.loads(data, object_pairs_hook=_pairs,
                           parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
    except (UnicodeError, ValueError, TypeError) as error:
        raise TensorEvidenceErrorV1("invalid canonical JSON") from error
    if canonical_json_bytes_v1(value) != data:
        raise TensorEvidenceErrorV1("JSON is not canonical")
    return value


def _module_path(root: Path, module: str) -> Path | None:
    base = root / "src" / Path(*module.split("."))
    py = base.with_suffix(".py")
    if py.is_file(): return py
    init = base / "__init__.py"
    return init if init.is_file() else None


def derive_tensor_production_source_closure_v1(root: Path) -> tuple[str, ...]:
    root = Path(root)
    pending = [root / path for path in SOURCE_ROOTS_V1]
    seen: set[str] = set()
    while pending:
        path = pending.pop()
        try: relative = path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError as error: raise TensorEvidenceErrorV1("source escaped repository") from error
        if relative in seen: continue
        if not path.is_file(): raise TensorEvidenceErrorV1(f"missing protected source: {relative}")
        seen.add(relative)
        try: tree = ast.parse(path.read_bytes(), filename=relative)
        except (OSError, SyntaxError) as error: raise TensorEvidenceErrorV1("protected source is not parseable") from error
        package = relative.removeprefix("src/").removesuffix(".py").replace("/", ".")
        if package.endswith(".__init__"): package = package[:-9]
        else: package = package.rpartition(".")[0]
        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import): names.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                prefix = package.split(".")
                if node.level:
                    prefix = prefix[:len(prefix) - node.level + 1]
                base = ".".join((*prefix, *((node.module or "").split(".") if node.module else ())))
                names.append(base)
                names.extend(f"{base}.{alias.name}" for alias in node.names if alias.name != "*")
            for name in names:
                if name == "relativity_kernel_dsl" or name.startswith("relativity_kernel_dsl."):
                    candidate = _module_path(root, name)
                    if candidate is not None: pending.append(candidate)
    return tuple(sorted(seen))


def _catalog(fixture, platform, mlx_available):
    profile = TensorProfileV1.F32_DENSE_RANK_0_4
    return TensorCapabilityCatalogV1(
        "relativity.tensor-capability-catalog/v1", platform, mlx_available,
        fixture.module_sha256, _sha(dump_bound_tensor_program_v1(fixture.bound_program)),
        tuple((opcode, profile) for opcode in TensorOpcodeV1),
        tuple(TensorRoutePhaseV1.PRE_IMPORT for _ in TensorOpcodeV1),
    )


def _mac_template(gate, predecessor):
    return {"schema": "relativity.tensor-mac-gate/v1", "gate": gate,
            "predecessor": predecessor, "status": "NOT_RUN", "claim_satisfied": False,
            "predecessor_packet_sha256": None, "environment": None,
            "observations": None, "errors": None}


def _opcode_vectors_v1():
    """Reconstruct and execute one discriminating stdlib fixture per opcode."""
    no = NoAttributesV1
    cases = (
        (TensorOpcodeV1.NEG, ((2,),), ((-2.0, 3.5),), no(), (2,)),
        (TensorOpcodeV1.ADD, ((2,), (2,)), ((1.25, -2.0), (3.0, .5)), no(), (2,)),
        (TensorOpcodeV1.SUB, ((2,), (2,)), ((1.25, -2.0), (3.0, .5)), no(), (2,)),
        (TensorOpcodeV1.MUL, ((2,), (2,)), ((1.25, -2.0), (3.0, .5)), no(), (2,)),
        (TensorOpcodeV1.DIV, ((2,), (2,)), ((1.25, -2.0), (2.0, .5)), no(), (2,)),
        (TensorOpcodeV1.EXP, ((2,),), ((-1.0, .5),), no(), (2,)),
        (TensorOpcodeV1.TANH, ((2,),), ((-1.25, .5),), no(), (2,)),
        (TensorOpcodeV1.SQRT, ((2,),), ((.25, 4.0),), no(), (2,)),
        (TensorOpcodeV1.GELU_TANH, ((2,),), ((-1.75, .625),), no(), (2,)),
        (TensorOpcodeV1.BROADCAST_TO, ((2, 1),), ((1.25, -2.5),),
         BroadcastToAttributesV1((StaticDimensionV1(2), StaticDimensionV1(3))), (2, 3)),
        (TensorOpcodeV1.MATMUL, ((2, 3), (3, 2)),
         ((1., -2., 3., .5, 4., -1.), (2., -1., .25, 3., -2., .5)),
         MatmulAttributesV1(False, False), (2, 2)),
        (TensorOpcodeV1.REDUCE_SUM, ((2, 3),), ((1., -2., 4., .5, 3., -1.),),
         ReductionAttributesV1((1,), False), (2,)),
        (TensorOpcodeV1.REDUCE_MEAN, ((2, 3),), ((1., -2., 4., .5, 3., -1.),),
         ReductionAttributesV1((1,), False), (2,)),
        (TensorOpcodeV1.REDUCE_MAX, ((2, 3),), ((1., -2., 4., .5, 3., -1.),),
         ReductionAttributesV1((1,), False), (2,)),
        (TensorOpcodeV1.SOFTMAX_LAST, ((2, 3),), ((1., -2., 4., .5, 3., -1.),),
         SoftmaxLastAttributesV1(), (2, 3)),
        (TensorOpcodeV1.LAYER_NORM, ((2, 3), (3,), (3,)),
         ((1., -2., 4., .5, 3., -1.), (1.5, .5, -2.), (.25, -1., 2.)),
         LayerNormAttributesV1(1, struct.pack("<f", .001).hex()), (2, 3)),
    )
    rows = []
    for ordinal, (opcode, shapes, values, attrs, output_shape) in enumerate(cases):
        source = f"tensor/opcode-vector/{opcode.value.lower()}"
        origin = lambda line: TensorOriginV1(TensorOriginKindV1.SOURCE, source, line, 1)
        types = tuple(TensorTypeV1(DTypeV1.F32, tuple(StaticDimensionV1(x) for x in shape))
                      for shape in shapes)
        ids = tuple(TensorValueIdV1(f"input_{i}") for i in range(len(types)))
        parameters = tuple(TensorParameterV1(identity, tensor_type, origin(i + 2), ())
                           for i, (identity, tensor_type) in enumerate(zip(ids, types)))
        result_type = TensorTypeV1(
            DTypeV1.F32, tuple(StaticDimensionV1(x) for x in output_shape))
        operation = TensorOperationV1(
            TensorValueIdV1("result"), opcode,
            tuple(TensorValueIdV1(identity.value) for identity in ids), attrs, result_type,
            origin(len(parameters) + 2))
        module = TensorModuleV1(
            "relativity.tensor-ir/v1", source, (), parameters, (), (operation,),
            (TensorResultV1(TensorValueIdV1("result")),), origin(1))
        program = bind_tensor_module_v1(module, ())
        inputs = []
        for identity, tensor_type, scalars in zip(ids, types, values):
            data = b"".join(struct.pack("<f", float(x)) for x in scalars)
            inputs.append(OracleTensorInputV1(identity, tensor_type, data, _sha(data)))
        oracle = execute_tensor_oracle_v1(program, tuple(inputs))
        checkpoint = oracle.checkpoints[-1]
        empty_policy = ({"input_shape": [2, 0], "outcome": "+0.0f"}
                        if opcode is TensorOpcodeV1.REDUCE_SUM else
                        {"input_shape": [2, 0], "outcome": "TIR013"}
                        if opcode in (TensorOpcodeV1.REDUCE_MEAN, TensorOpcodeV1.REDUCE_MAX)
                        else {"applicable": False})
        rows.append({
            "opcode": opcode.value, "module": _strict(dump_tensor_module_v1(module)),
            "bound_program": _strict(dump_bound_tensor_program_v1(program)),
            "bindings": [],
            "inputs": [{"id": x.value_id.value, "shape": [d.value for d in x.tensor_type.shape],
                        "data_le_hex": x.data_le_bytes.hex(), "sha256": x.data_sha256}
                       for x in inputs],
            "constants": [], "arity": len(inputs),
            "attributes_canonical_hex": checkpoint.operation_facts.attributes_canonical_bytes.hex(),
            "input_shapes": [list(x) for x in shapes], "output_shape": list(output_shape),
            "expected_checkpoint": {"id": "result", "data_le_hex": checkpoint.data_le_bytes.hex(),
                                    "sha256": checkpoint.data_sha256},
            "empty_policy": empty_policy,
            "tolerance": {"formula": "exact-f32-bytes", "abs": 0.0, "rel": 0.0},
        })
    return {"schema": "relativity.tensor-opcode-vectors/v1", "vectors": rows}


def build_tensor_evidence_observations_v1(root: Path, workdir: Path):
    """Author-time deterministic rebuild. ``workdir`` is deliberately scratch-only."""
    Path(workdir).mkdir(parents=True, exist_ok=True)
    fixture = build_transformer_fixture_v1()
    transformer = build_transformer_evidence_v1(fixture)
    oracle = execute_tensor_oracle_v1(fixture.bound_program, fixture.inputs)
    resources = project_tensor_resources_v1(fixture.bound_program, oracle)
    windows_catalog = _catalog(fixture, TensorPlatformV1.WINDOWS, False)
    windows_route = route_tensor_program_v1(
        fixture.module, fixture.bound_program, windows_catalog,
        TensorExecutionModeV1.STDLIB_REFERENCE_ONLY, execute_selected=True,
        adapter_inputs=fixture.inputs, stdlib_adapter=lambda *_: oracle)
    graph = derive_tensor_execution_graph_v1(
        fixture.bound_program, oracle, resources, windows_catalog, windows_route, None)
    mac_catalog = _catalog(fixture, TensorPlatformV1.MACOS, True)
    mac_route = route_tensor_program_v1(
        fixture.module, fixture.bound_program, mac_catalog, TensorExecutionModeV1.MLX_ONLY)
    mlx = generate_tensor_mlx_source_v1(fixture.module, fixture.bound_program, mac_catalog, mac_route)
    module_bytes = dump_tensor_module_v1(fixture.module)
    program_bytes = dump_bound_tensor_program_v1(fixture.bound_program)
    oracle_bytes = dump_tensor_oracle_result_v1(oracle)
    projection_bytes = dump_tensor_resource_projection_v1(resources)
    graph_bytes = dump_tensor_execution_graph_projection_v1(graph)
    mlx_dump = _strict(dump_tensor_mlx_source_artifact_v1(mlx))
    module_sha, program_sha = fixture.module_sha256, _sha(program_bytes)
    module_doc, oracle_doc = _strict(module_bytes), _strict(oracle_bytes)
    checkpoint_rows = [{"id": row["value_id"]["value"], "shape": row["shape"],
                        "data_le_hex": row["data_le_bytes"]["bytes_le_hex"], "sha256": row["data_sha256"],
                        "max_abs": 0.0, "max_rel": 0.0, "first_failure": None}
                       for row in oracle_doc["checkpoints"]]
    opcode_vectors = _opcode_vectors_v1()
    route_rows = []
    for platform, available in (("WINDOWS", False), ("WINDOWS", True), ("MACOS", True)):
        for mode in ("STDLIB_REFERENCE_ONLY", "MLX_ONLY", "MLX_THEN_STDLIB_REFERENCE"):
            outcome = "STDLIB_REFERENCE" if mode == "STDLIB_REFERENCE_ONLY" else (
                "MLX" if available else ("STDLIB_REFERENCE_FALLBACK" if mode.endswith("STDLIB_REFERENCE") else "TMLX101"))
            route_rows.append({"platform": platform, "mlx_available": available, "mode": mode,
                               "outcome": outcome, "phase": "PRE_IMPORT", "mlx_executed": False})
    artifacts: dict[str, object] = {
        "ir/dialect-v1.json": {"schema": "relativity.tensor-ir/v1", "module_sha256": module_sha,
            "canonical_dump_sha256": _sha(dump_tensor_module_v1(fixture.module)), "immutable": True,
            "single_result_ssa": True, "records": ["module", "symbol", "type", "parameter", "constant", "operation", "result", "origin"]},
        "ir/abi-shapes-bindings-v1.json": {"schema": "relativity.tensor-abi-shape-binding-evidence/v1",
            "module_sha256": module_sha, "program_sha256": program_sha, "dtype": "F32",
            "rank_bounds": [0, 4], "row_major_little_endian": True, "binding_complete": True,
            "all_shapes_static_after_binding": True, "values": len(fixture.bound_program.values),
            "program_bytes_sha256": _sha(dump_bound_tensor_program_v1(fixture.bound_program))},
        "semantics/opcodes-v1.json": {"schema": "relativity.tensor-opcode-evidence/v1",
            "opcodes": [x.value for x in TensorOpcodeV1], "every_opcode_evidenced": True,
            "explicit_broadcast_only": True, "empty_domains": {"REDUCE_SUM": "+0.0f", "REDUCE_MEAN": "TIR013", "REDUCE_MAX": "TIR013"}},
        "oracle/stdlib-numpy-v1.json": {"schema": "relativity.tensor-oracle-evidence/v1",
            "module_sha256": module_sha, "program_sha256": program_sha,
            "inputs_sha256": fixture.fixture_input_sha256, "result_sha256": _sha(dump_tensor_oracle_result_v1(oracle)),
            "normative": "stdlib-explicit-binary32", "numpy_optional_only": True,
            "all_finite": all(checkpoint.all_finite for checkpoint in transformer.checkpoints),
            "checkpoint_count": len(oracle.checkpoints)},
        "transformer/checkpoints-v1.json": {"schema": "relativity.tensor-transformer-closed-evidence/v1",
            "module_sha256": module_sha, "program_sha256": program_sha, "inputs_sha256": fixture.fixture_input_sha256,
            "checkpoint_ids": list(TRANSFORMER_CHECKPOINT_IDS_V1), "checkpoint_hashes": [x.data_sha256 for x in transformer.checkpoints],
            "constants": [x.id.value for x in fixture.module.constants], "errors": {"max_abs": 0.0, "max_rel": 0.0, "first_failure": None},
            "all_within_tolerance": transformer.final_verdict, "mlx_source_sha256": mlx.lowered_python_sha256},
        "routing/windows-fallback-v1.json": {"schema": "relativity.tensor-windows-routing-evidence/v1",
            "catalog_sha256": _sha(dump_tensor_capability_catalog_v1(windows_catalog)),
            "route_sha256": _sha(dump_tensor_route_result_v1(windows_route)), "route": windows_route.selected_route,
            "fallback_explicit": windows_route.fallback_used, "mlx_available": False, "mlx_executed": False},
        "mlx/source-inspection-v1.json": {"schema": "relativity.tensor-mlx-source-inspection-evidence/v1",
            "source_sha256": mlx.lowered_python_sha256, "program_sha256": mlx.declarative_program_sha256,
            "ast_nodes": mlx.source_inspection.node_count, "assignments": len(mlx.source_inspection.statements),
            "stdlib_ast_inspected": True, "semantic_expansion_matches": mlx.source_inspection.semantic_expansion_matches,
            "generated_not_executed": True, "mlx_imported": False, "mlx_executed": False},
        "projection/u8-resource-v1.json": {"schema": "relativity.tensor-u8-resource-evidence/v1",
            "module_sha256": module_sha, "program_sha256": program_sha, "tensor_dtype": "F32", "resource_dtype": "U8",
            "rows": len(resources.rows), "artifact_sha256": _sha(dump_tensor_resource_projection_v1(resources)),
            "bindings_complete": all(row.binding is not None for row in resources.rows)},
        "execution/static-graph-alias-v1.json": {"schema": "relativity.tensor-static-graph-alias-evidence/v1",
            "module_sha256": module_sha, "program_sha256": program_sha,
            "resource_projection_sha256": graph.resource_projection_sha256,
            "graph_sha256": _sha(dump_tensor_execution_graph_projection_v1(graph)),
            "resources": len(graph.graph.resources), "nodes": len(graph.graph.nodes), "edges": len(graph.resolution.edges),
            "stages": len(graph.resolution.stages),
            "alias_edges": sum(any(reason.kind.startswith("ALIAS") for reason in edge.reasons)
                               for edge in graph.resource_model_alias_resolution.edges)},
        "ir/module-v1.json": module_bytes,
        "ir/bound-program-v1.json": program_bytes,
        "fixtures/static-binding-v1.json": {"schema": "relativity.tensor-static-binding-fixture/v1",
            "module_sha256": module_sha, "program_sha256": program_sha, "bindings": [],
            "all_shapes_static": True},
        "fixtures/symbolic-binding-v1.json": {"schema": "relativity.tensor-symbolic-binding-fixture/v1",
            "symbols": [{"id": "n", "minimum": 0, "maximum": 65}], "bindings": [{"id": "n", "value": 2}],
            "unbound_shape": [{"symbol": "n"}], "bound_shape": [2]},
        "fixtures/inputs-constants-v1.json": {"schema": "relativity.tensor-input-constant-bytes/v1",
            "module_sha256": module_sha, "program_sha256": program_sha,
            "inputs": [{"id": x.value_id.value, "shape": [d.value for d in x.tensor_type.shape],
                        "data_le_hex": x.data_le_bytes.hex(), "sha256": x.data_sha256} for x in fixture.inputs],
            "constants": [{"id": x["id"], "shape": x["type"]["shape"], "data_le_hex": x["data_le_hex"],
                           "sha256": _sha(bytes.fromhex(x["data_le_hex"]))} for x in module_doc["constants"]]},
        "semantics/opcode-vectors-v1.json": opcode_vectors,
        "oracle/complete-v1.json": oracle_bytes,
        "transformer/complete-v1.json": {"schema": "relativity.tensor-transformer-checkpoints/v1",
            "module_sha256": module_sha, "program_sha256": program_sha,
            "inputs_sha256": fixture.fixture_input_sha256, "checkpoints": checkpoint_rows,
            "tolerance": "abs<=1e-5+1e-4*abs(reference)"},
        "mlx/lowered-v1.py": mlx.lowered_python_bytes,
        "mlx/program-v1.json": mlx.declarative_program_json_bytes,
        "mlx/inspection-v1.json": {**mlx_dump["source_inspection"], "schema": "relativity.tensor-mlx-inspection/v1"},
        "projection/u8-resource-complete-v1.json": projection_bytes,
        "execution/static-graph-alias-complete-v1.json": graph_bytes,
        "routing/matrix-v1.json": {"schema": "relativity.tensor-routing-matrix/v1", "rows": route_rows},
        "diagnostics-v1.json": {"schema": "relativity.tensor-diagnostics/v1",
            "codes": [*(f"TIR{i:03d}" for i in range(1, 17)), *(f"TMLX{i}" for i in range(100, 111))]},
        "protected/identities-v1.json": {"schema": "relativity.tensor-protected-identities/v1",
            "protected_sources": [{"path": path, "sha256": _sha((Path(root) / path).read_bytes())}
                                  for path in derive_tensor_production_source_closure_v1(root)]},
        "nonclaims-v1.json": {"schema": "relativity.tensor-nonclaims/v1", "claims": dict(CLAIMS_V1)},
        "mac/schema-v1.json": {"schema": "relativity.tensor-mac-continuation-schema/v1", "gates": list(MAC_GATES_V1),
            "trust_binding": "exact-caller-trust+ordered-windows-packet-bytes",
            "environment": ["mlx_version", "python_version", "macos_version", "device"],
            "compile": {"api": "mx.compile", "shapeless": False, "invocation": "first"},
            "evaluation": {"api": "mx.eval", "scope": "all-checkpoints", "host_copy": "owned-bytes"},
            "tolerance": {"formula": "abs<=1e-5+1e-4*abs(reference)", "records": ["max_abs", "max_rel", "first_failure"]}},
    }
    predecessor = "PASS_TENSORIR_V1_WINDOWS_SOURCE_ORACLE_JOIN"
    for gate in MAC_GATES_V1:
        artifacts[f"mac/{gate.lower()}-v1.json"] = _mac_template(gate, predecessor)
        predecessor = gate
    return tuple((path, artifacts[path] if type(artifacts[path]) is bytes else canonical_json_bytes_v1(artifacts[path]))
                 for path in ARTIFACT_PATHS_V1)


def build_tensor_evidence_manifest_v1(observations, root: Path) -> bytes:
    if type(observations) is not tuple or tuple(path for path, _ in observations) != ARTIFACT_PATHS_V1:
        raise TypeError("manifest input must be exact ordered immutable observations")
    if any(type(path) is not str or type(data) is not bytes for path, data in observations):
        raise TypeError("manifest leaves must be exact str/bytes")
    protected = [{"path": path, "sha256": _sha((Path(root) / path).read_bytes())}
                 for path in derive_tensor_production_source_closure_v1(root)]
    manifest = {"schema": "relativity.tensor-ir-reviewed-evidence-manifest/v1",
        "status": "READY_FOR_REVERIFICATION", "review_state": "READY_FOR_REVERIFICATION",
        "artifacts": [{"path": path, "media_type": media, "sha256": _sha(data), "size": len(data)}
                      for (path, data), media in zip(observations, ARTIFACT_MEDIA_V1)],
        "protected_sources": protected, "trust": dict(TRUST_FACTS_V1), "claims": dict(CLAIMS_V1)}
    return canonical_json_bytes_v1(manifest)


def read_tensor_evidence_bundle_v1(golden: Path):
    golden = Path(golden)
    return MappingProxyType({path: (golden / path).read_bytes()
                             for path in REQUIRED_RELATIVE_PATHS_V1})


def write_tensor_evidence_bundle_v1(root: Path, golden: Path, workdir: Path) -> None:
    """Author-only golden writer; never called by either validator."""
    observations = build_tensor_evidence_observations_v1(root, workdir)
    golden = Path(golden)
    for path, data in observations:
        target = golden / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    (golden / "manifest-v1.json").write_bytes(build_tensor_evidence_manifest_v1(observations, root))


def _validate_semantics(bundle):
    values = {path: _strict(bundle[path]) for path in ARTIFACT_PATHS_V1 if not path.endswith(".py")}
    lowered = bundle["mlx/lowered-v1.py"]
    if type(lowered) is not bytes or not lowered.startswith(b"import mlx.core as mx\n"):
        raise TensorEvidenceErrorV1("invalid retained MLX source")
    dialect, abi = values["ir/dialect-v1.json"], values["ir/abi-shapes-bindings-v1.json"]
    oracle, transformer = values["oracle/stdlib-numpy-v1.json"], values["transformer/checkpoints-v1.json"]
    source, projection = values["mlx/source-inspection-v1.json"], values["projection/u8-resource-v1.json"]
    graph = values["execution/static-graph-alias-v1.json"]
    if not (dialect.get("schema") == "relativity.tensor-ir/v1" and dialect.get("immutable") is True and dialect.get("single_result_ssa") is True):
        raise TensorEvidenceErrorV1("TensorIR record/SSA evidence mismatch")
    if not (dialect.get("module_sha256") == abi.get("module_sha256") == transformer.get("module_sha256") and
            abi.get("program_sha256") == oracle.get("program_sha256") == transformer.get("program_sha256")):
        raise TensorEvidenceErrorV1("semantic identity cross-binding mismatch")
    if transformer.get("inputs_sha256") != oracle.get("inputs_sha256") or source.get("source_sha256") != transformer.get("mlx_source_sha256"):
        raise TensorEvidenceErrorV1("oracle/source identity mismatch")
    if projection.get("artifact_sha256") != graph.get("resource_projection_sha256"):
        raise TensorEvidenceErrorV1("projection/graph identity mismatch")
    module = values["ir/module-v1.json"]
    program = values["ir/bound-program-v1.json"]
    complete_oracle = values["oracle/complete-v1.json"]
    complete_projection = values["projection/u8-resource-complete-v1.json"]
    complete_graph = values["execution/static-graph-alias-complete-v1.json"]
    checkpoints = values["transformer/complete-v1.json"]
    fixtures = values["fixtures/inputs-constants-v1.json"]
    vectors = values["semantics/opcode-vectors-v1.json"]
    routes = values["routing/matrix-v1.json"]
    inspection = values["mlx/inspection-v1.json"]
    mlx_program = values["mlx/program-v1.json"]
    schemas = {
        "ir/module-v1.json": "relativity.tensor-ir/v1",
        "ir/bound-program-v1.json": "relativity.bound-tensor-program/v1",
        "fixtures/static-binding-v1.json": "relativity.tensor-static-binding-fixture/v1",
        "fixtures/symbolic-binding-v1.json": "relativity.tensor-symbolic-binding-fixture/v1",
        "fixtures/inputs-constants-v1.json": "relativity.tensor-input-constant-bytes/v1",
        "semantics/opcode-vectors-v1.json": "relativity.tensor-opcode-vectors/v1",
        "oracle/complete-v1.json": "relativity.tensor-oracle/v1",
        "transformer/complete-v1.json": "relativity.tensor-transformer-checkpoints/v1",
        "mlx/program-v1.json": "relativity.tensor-mlx-program/v1",
        "mlx/inspection-v1.json": "relativity.tensor-mlx-inspection/v1",
        "projection/u8-resource-complete-v1.json": "relativity.tensor-resource-projection/v1",
        "execution/static-graph-alias-complete-v1.json": "relativity.tensor-execution-graph-projection/v1",
        "routing/matrix-v1.json": "relativity.tensor-routing-matrix/v1",
    }
    if any(values[path].get("schema") != schema for path, schema in schemas.items()):
        raise TensorEvidenceErrorV1("retained artifact schema mismatch")
    if (_sha(bundle["ir/module-v1.json"]) != dialect["module_sha256"] or
            _sha(bundle["ir/bound-program-v1.json"]) != abi["program_sha256"] or
            program.get("module_sha256") != dialect["module_sha256"]):
        raise TensorEvidenceErrorV1("retained module/program identity mismatch")
    if (fixtures.get("module_sha256") != dialect["module_sha256"] or fixtures.get("program_sha256") != abi["program_sha256"] or
            checkpoints.get("module_sha256") != dialect["module_sha256"] or checkpoints.get("program_sha256") != abi["program_sha256"]):
        raise TensorEvidenceErrorV1("fixture/checkpoint cross-binding mismatch")
    expected_vectors = _opcode_vectors_v1()
    if vectors != expected_vectors:
        raise TensorEvidenceErrorV1(
            "opcode fixtures/modules/bindings/inputs/constants/attrs/shapes/results/policies mismatch")
    oracle_by_id = {x["value_id"]["value"]: x for x in complete_oracle.get("checkpoints", [])}
    if not checkpoints.get("checkpoints") or any(
            x.get("id") not in oracle_by_id or x.get("shape") != oracle_by_id[x["id"]]["shape"] or
            x.get("data_le_hex") != oracle_by_id[x["id"]]["data_le_bytes"]["bytes_le_hex"] or
            x.get("sha256") != oracle_by_id[x["id"]]["data_sha256"] or
            (x.get("max_abs"), x.get("max_rel"), x.get("first_failure")) != (0.0, 0.0, None)
            for x in checkpoints["checkpoints"]):
        raise TensorEvidenceErrorV1("checkpoint bytes/errors mismatch")
    if (_sha(bundle["projection/u8-resource-complete-v1.json"]) != projection["artifact_sha256"] or
            complete_graph.get("resource_projection_sha256") != projection["artifact_sha256"] or
            not complete_projection.get("rows") or not complete_graph.get("graph") or
            not complete_graph.get("resource_model_alias_resolution")):
        raise TensorEvidenceErrorV1("complete projection/graph mismatch")
    if (_sha(lowered) != source["source_sha256"] or _sha(bundle["mlx/program-v1.json"]) != source["program_sha256"] or
            inspection.get("source_sha256") != source["source_sha256"] or
            inspection.get("program_sha256") != source["program_sha256"] or not mlx_program.get("statements")):
        raise TensorEvidenceErrorV1("MLX retained source/program/inspection mismatch")
    if len(routes.get("rows", [])) != 9 or any(set(x) != {"platform", "mlx_available", "mode", "outcome", "phase", "mlx_executed"}
                                                   or x["phase"] != "PRE_IMPORT" or x["mlx_executed"] is not False
                                                   for x in routes.get("rows", [])):
        raise TensorEvidenceErrorV1("routing matrix mismatch")
    if [graph.get(x) for x in ("resources", "nodes", "edges", "stages", "alias_edges")] != [60, 48, 51, 15, 0]:
        raise TensorEvidenceErrorV1("static graph facts mismatch")
    if values["diagnostics-v1.json"].get("codes") != [*(f"TIR{i:03d}" for i in range(1, 17)), *(f"TMLX{i}" for i in range(100, 111))]:
        raise TensorEvidenceErrorV1("diagnostic closure mismatch")
    if values["nonclaims-v1.json"].get("claims") != dict(CLAIMS_V1) or any(values["nonclaims-v1.json"]["claims"].values()):
        raise TensorEvidenceErrorV1("mandatory nonclaims weakened")
    if source.get("mlx_imported") is not False or source.get("mlx_executed") is not False or source.get("generated_not_executed") is not True:
        raise TensorEvidenceErrorV1("fake MLX result")
    predecessor = "PASS_TENSORIR_V1_WINDOWS_SOURCE_ORACLE_JOIN"
    for gate in MAC_GATES_V1:
        packet = values[f"mac/{gate.lower()}-v1.json"]
        if packet != _mac_template(gate, predecessor): raise TensorEvidenceErrorV1("Mac predecessor template mismatch")
        predecessor = gate
    return values


def validate_tensor_evidence_bundle_v1(bundle, root: Path, trust):
    """Validate only caller bytes/current sources. Never rebuild or execute a backend."""
    if type(trust) is not TensorEvidenceTrustV1:
        raise TypeError("caller must supply exact immutable TensorEvidenceTrustV1")
    if type(bundle) is not MappingProxyType or tuple(bundle) != REQUIRED_RELATIVE_PATHS_V1:
        raise TensorEvidenceErrorV1("packet inventory/order mismatch")
    if any(type(path) is not str or type(data) is not bytes for path, data in bundle.items()):
        raise TypeError("packet must be exact immutable path/bytes mapping")
    if type(trust.manifest_sha256) is not str or len(trust.manifest_sha256) != 64:
        raise TensorEvidenceErrorV1("trusted manifest identity malformed")
    expected_artifacts = tuple(TensorArtifactTrustV1(path, media) for path, media in zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1))
    if trust.artifacts != expected_artifacts or any(type(x) is not TensorArtifactTrustV1 for x in trust.artifacts):
        raise TensorEvidenceErrorV1("caller artifact path/media trust mismatch")
    closure = derive_tensor_production_source_closure_v1(root)
    expected_sources = tuple(TensorProtectedSourceTrustV1(path, _sha((Path(root) / path).read_bytes())) for path in closure)
    if trust.protected_sources != expected_sources or any(type(x) is not TensorProtectedSourceTrustV1 for x in trust.protected_sources):
        raise TensorEvidenceErrorV1("caller independently frozen source trust mismatch")
    if _sha(bundle["manifest-v1.json"]) != trust.manifest_sha256:
        raise TensorEvidenceErrorV1("manifest differs from caller-reviewed identity")
    manifest = _strict(bundle["manifest-v1.json"])
    if set(manifest) != {"schema", "status", "review_state", "artifacts", "protected_sources", "trust", "claims"}:
        raise TensorEvidenceErrorV1("manifest shape mismatch")
    if (manifest["schema"] != "relativity.tensor-ir-reviewed-evidence-manifest/v1" or
            manifest["status"] != "READY_FOR_REVERIFICATION" or manifest["review_state"] != "READY_FOR_REVERIFICATION"):
        raise TensorEvidenceErrorV1("candidate status promotion/rewrite")
    if manifest["trust"] != dict(TRUST_FACTS_V1) or manifest["claims"] != dict(CLAIMS_V1) or any(manifest["claims"].values()):
        raise TensorEvidenceErrorV1("manifest trust/nonclaim mismatch")
    rows = manifest["artifacts"]
    expected_rows = [{"path": path, "media_type": media, "sha256": _sha(bundle[path]), "size": len(bundle[path])}
                     for path, media in zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1)]
    if rows != expected_rows: raise TensorEvidenceErrorV1("manifest artifact binding mismatch")
    protected = [{"path": x.path, "sha256": x.sha256} for x in trust.protected_sources]
    if manifest["protected_sources"] != protected: raise TensorEvidenceErrorV1("manifest protected closure mismatch")
    values = _validate_semantics(bundle)
    if values["protected/identities-v1.json"].get("protected_sources") != protected:
        raise TensorEvidenceErrorV1("protected identity artifact mismatch")
    return True


def validate_mac_tensor_packet_v1(packet, caller_trust=None, windows_bundle=None, mac_trust=None):
    if (type(packet) is not MappingProxyType or tuple(packet) not in (("packet",), ("packet", "predecessor_packets")) or
            type(packet["packet"]) is not bytes):
        raise TensorEvidenceErrorV1("invalid Mac packet")
    if type(caller_trust) is not TensorEvidenceTrustV1 or type(windows_bundle) is not MappingProxyType:
        raise TypeError("Mac continuation requires separate exact caller trust and ordered Windows bytes")
    if tuple(windows_bundle) != REQUIRED_RELATIVE_PATHS_V1 or _sha(windows_bundle["manifest-v1.json"]) != caller_trust.manifest_sha256:
        raise TensorEvidenceErrorV1("Windows predecessor packet/trust mismatch")
    manifest = _strict(windows_bundle["manifest-v1.json"])
    expected = [{"path": path, "media_type": media, "sha256": _sha(windows_bundle[path]), "size": len(windows_bundle[path])}
                for path, media in zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1)]
    if manifest.get("artifacts") != expected or caller_trust.artifacts != tuple(
            TensorArtifactTrustV1(p, m) for p, m in zip(ARTIFACT_PATHS_V1, ARTIFACT_MEDIA_V1)):
        raise TensorEvidenceErrorV1("Windows packet artifact binding mismatch")
    value = _strict(packet["packet"])
    if type(value) is not dict or value.get("gate") not in MAC_GATES_V1:
        raise TensorEvidenceErrorV1("invalid Mac packet schema")
    index = MAC_GATES_V1.index(value["gate"])
    predecessor = "PASS_TENSORIR_V1_WINDOWS_SOURCE_ORACLE_JOIN" if index == 0 else MAC_GATES_V1[index - 1]
    if value.get("status") == "NOT_RUN":
        if tuple(packet) != ("packet",) or value != _mac_template(value["gate"], predecessor):
            raise TensorEvidenceErrorV1("Mac NOT_RUN template mismatch")
        return True
    if value.get("status") != "PASS" or value.get("claim_satisfied") is not True or tuple(packet) != ("packet", "predecessor_packets"):
        raise TensorEvidenceErrorV1("incomplete Mac PASS promotion")
    predecessors = packet["predecessor_packets"]
    if (type(predecessors) is not tuple or len(predecessors) != index
            or any(type(x) is not bytes for x in predecessors)):
        raise TensorEvidenceErrorV1("missing, extra, reordered, duplicate, or standalone Mac predecessor chain")
    predecessor_bytes = windows_bundle["manifest-v1.json"] if index == 0 else predecessors[-1]
    for prior_index, prior_bytes in enumerate(predecessors):
        validate_mac_tensor_packet_v1(
            MappingProxyType({"packet": prior_bytes,
                              "predecessor_packets": predecessors[:prior_index]}),
            caller_trust, windows_bundle, mac_trust)
    windows_sha = _sha(b"".join(path.encode("ascii") + b"\0" + windows_bundle[path]
                                 for path in REQUIRED_RELATIVE_PATHS_V1))
    common = {"schema", "gate", "predecessor", "status", "claim_satisfied",
              "predecessor_packet_sha256", "windows_packet_sha256", "caller_trust_manifest_sha256",
              "tool", "harness_sha256", "environment", "observations", "errors"}
    environment = value.get("environment")
    if type(mac_trust) is not MacTensorEvidenceTrustV1:
        raise TypeError("Mac PASS requires exact caller-supplied Mac trust")
    trusted_environment = dict(mac_trust.environment) if type(mac_trust.environment) is tuple else {}
    if (set(value) != common or value.get("schema") != "relativity.tensor-mac-gate/v1" or
            value.get("predecessor") != predecessor or value.get("predecessor_packet_sha256") != _sha(predecessor_bytes) or
            value.get("windows_packet_sha256") != windows_sha or
            value.get("caller_trust_manifest_sha256") != caller_trust.manifest_sha256 or
            value.get("tool") != mac_trust.tool or value.get("harness_sha256") != mac_trust.harness_sha256 or
            type(mac_trust.tool) is not str or not mac_trust.tool or
            type(mac_trust.harness_sha256) is not str or len(mac_trust.harness_sha256) != 64 or
            type(mac_trust.environment) is not tuple or len(mac_trust.environment) != 4 or
            type(environment) is not dict or set(environment) != {"mlx_version", "python_version", "macos_version", "device"} or
            environment != trusted_environment or
            any(type(x) is not str or not x for x in environment.values()) or value.get("errors") != []):
        raise TensorEvidenceErrorV1("Mac PASS trust/environment schema mismatch")
    observations = value.get("observations")
    if type(observations) is not dict:
        raise TensorEvidenceErrorV1("Mac PASS observations missing")
    if value["gate"] == "PASS_MLX_IMPORT":
        valid = observations == {"imported": True, "module": "mlx.core"}
    elif value["gate"] == "PASS_MLX_FIRST_COMPILE":
        valid = observations == {"api": "mx.compile", "invocation": "first", "shapeless": False, "compiled": True}
    elif value["gate"] == "PASS_MLX_EVAL_EXPORT":
        expected = _strict(windows_bundle["transformer/complete-v1.json"])["checkpoints"]
        valid = (observations.get("api") == "mx.eval" and observations.get("host_copy") == "owned-bytes" and
                 observations.get("checkpoints") == [{"id": x["id"], "shape": x["shape"],
                    "data_le_hex": x["data_le_hex"], "sha256": x["sha256"]} for x in expected])
    elif value["gate"] == "PASS_MLX_STDLIB_PARITY":
        expected = _strict(windows_bundle["transformer/complete-v1.json"])["checkpoints"]
        rows = observations.get("checkpoints")
        valid = (observations.get("formula") == "abs<=1e-5+1e-4*abs(reference)" and
                 type(rows) is list and len(rows) == len(expected))
        if valid:
            for row, reference_row in zip(rows, expected):
                required = {"id", "shape", "reference_le_hex", "observed_le_hex",
                            "max_abs", "max_rel", "first_failure"}
                try:
                    references = tuple(x[0] for x in struct.iter_unpack(
                        "<f", bytes.fromhex(row["reference_le_hex"])))
                    observed = tuple(x[0] for x in struct.iter_unpack(
                        "<f", bytes.fromhex(row["observed_le_hex"])))
                except Exception:
                    valid = False
                    break
                errors = tuple(abs(actual - reference)
                               for actual, reference in zip(observed, references))
                failures = tuple(index for index, (error, reference) in enumerate(zip(errors, references))
                                 if error > 1e-5 + 1e-4 * abs(reference))
                max_abs = max(errors, default=0.0)
                max_rel = max((error / abs(reference) if reference else
                               (0.0 if error == 0.0 else 1.0e300))
                              for error, reference in zip(errors, references)) if errors else 0.0
                if (set(row) != required or row["id"] != reference_row["id"] or
                        row["shape"] != reference_row["shape"] or
                        row["reference_le_hex"] != reference_row["data_le_hex"] or
                        len(observed) != len(references) or type(row["max_abs"]) is not float or
                        type(row["max_rel"]) is not float or row["max_abs"] != max_abs or
                        row["max_rel"] != max_rel or
                        row["first_failure"] != (failures[0] if failures else None) or failures):
                    valid = False
                    break
    else:
        valid = observations == {"final_bridge": True, "all_prior_gates_complete": True,
                                  "windows_predecessor": "PASS_TENSORIR_V1_WINDOWS_SOURCE_ORACLE_JOIN"}
    if not valid:
        raise TensorEvidenceErrorV1("incomplete gate-specific Mac PASS evidence")
    return True


__all__ = ["ARTIFACT_MEDIA_V1", "ARTIFACT_PATHS_V1", "MAC_GATES_V1", "REQUIRED_RELATIVE_PATHS_V1",
    "MacTensorEvidenceTrustV1", "TensorArtifactTrustV1", "TensorEvidenceErrorV1", "TensorEvidenceTrustV1", "TensorProtectedSourceTrustV1",
    "build_tensor_evidence_manifest_v1", "build_tensor_evidence_observations_v1", "canonical_json_bytes_v1",
    "derive_tensor_production_source_closure_v1", "read_tensor_evidence_bundle_v1", "write_tensor_evidence_bundle_v1", "validate_mac_tensor_packet_v1",
    "validate_tensor_evidence_bundle_v1"]
