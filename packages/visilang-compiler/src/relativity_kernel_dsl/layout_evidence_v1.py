"""LayoutIR-v1 Slice 12 closed HEADLESS evidence and future-gate templates.

Validation is input-only.  It reads exact immutable bytes and trusted repository
source identities; it never rebuilds evidence, invokes tools, dispatches a
backend, allocates runtime resources, or promotes a gate.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
import hashlib
import json
import math
from pathlib import Path
import struct
from types import MappingProxyType

import numpy as np

from . import _ir_model as M
from .layout_decode_v1 import decode_layout_v1
from .layout_execution_graph_v1 import derive_layout_execution_graph_v1, dump_derived_layout_graph_v1
from .layout_fmm_csr_v1 import reconstruct_fmm_csr_v1, validate_fmm_csr_v1
from .layout_fmm_upward_v1 import execute_fmm_upward_v1, validate_fmm_upward_v1
from .layout_interpreter_v1 import execute_layout_ir_entry_v1
from .layout_ir_v1 import (
    EntryParameterExtentV1, FieldBundleV1, IndexDomainV1, LayoutIRModuleV1,
    StandaloneFieldV1, dump_layout_ir_v1, resolve_layout_domains_v1,
)
from .layout_physical_plan_v1 import (
    BundleLayoutRequestV1, StandaloneLayoutRequestV1, dump_physical_layout_v1,
    plan_physical_layout_v1,
)
from .layout_resource_projection_v1 import project_layout_resources_v1
from .layout_transform_runtime_v1 import execute_layout_transform_v1, plan_layout_transform_v1
from .layout_transform_v1 import pack_layout_v1
from .parser import parse
from .typed_ir import dump_module, lower_module, validate_module
from .typed_ir_interpreter_v1 import execute_typed_ir_entry_v1
from relativity_lpb import NBodyState
from relativity_lpb.fmm import build_fmm_tree, multi_indices

LAYOUT_VARIANTS_V1 = ("DENSE", "SOA", "AOS", "MORTON_SOA", "MORTON_AOS")
EXTENTS_V1 = (0, 1, 3, 65)
FUTURE_GATES_V1 = (
    "PASS_NATIVE_LAYOUT_SOURCE_AND_ABI",
    "PASS_METAL_LAYOUT_COMPILE_LINK",
    "PASS_METAL_LAYOUT_RUNTIME_PARITY",
    "PASS_LAYOUT_PERFORMANCE_MATCHED_WORKLOAD",
)
ARTIFACT_PATHS_V1 = (
    "logical/vector-source.rfrk",
    "logical/typed-ir-v1.json",
    "logical/layout-sidecars-v1.json",
    "logical/resolved-extents-v1.json",
    "physical/plans-v1.json",
    "physical/pack-decode-v1.json",
    "physical/morton-v1.json",
    "execution/interpreter-v1.json",
    "execution/resource-model-v1.json",
    "execution/execution-graph-v1.json",
    "transforms/atomic-evidence-v1.json",
    "transforms/failure-matrix-v1.json",
    "fmm/csr-v1.json",
    "fmm/csr-arrays-v1.bin",
    "fmm/upward-v1.json",
    "diagnostics/inventory-v1.json",
    "protected/identities-v1.json",
    "future/native-schema-v1.json",
    "future/performance-schema-v1.json",
    *(f"future/templates/{gate}.json" for gate in FUTURE_GATES_V1),
    "nonclaims-v1.json",
)
REQUIRED_RELATIVE_PATHS_V1 = (*ARTIFACT_PATHS_V1, "manifest-v1.json")

# Canonical frozen result of ``derive_layout_production_source_closure_v1``.
# NativeMSL is the sole explicit non-import root: the evidence packet retains an
# unchanged-NativeMSL identity claim, so its implementation closure is protected
# even though the HEADLESS author-time builder never dispatches that backend.
_SOURCE_CLOSURE_ROOT_MODULES_V1 = (
    "relativity_kernel_dsl.layout_evidence_v1",
    "relativity_kernel_dsl.native_msl_v1",
)
DYNAMIC_SOURCE_ADDITIONS_V1 = ()
PROTECTED_PATHS_V1 = (
    "src/relativity_kernel_dsl/__init__.py",
    "src/relativity_kernel_dsl/_ir_builder.py",
    "src/relativity_kernel_dsl/_ir_codegen_glsl.py",
    "src/relativity_kernel_dsl/_ir_dump.py",
    "src/relativity_kernel_dsl/_ir_lowering.py",
    "src/relativity_kernel_dsl/_ir_model.py",
    "src/relativity_kernel_dsl/_ir_poc0_adapter.py",
    "src/relativity_kernel_dsl/_ir_validation.py",
    "src/relativity_kernel_dsl/ast_nodes.py",
    "src/relativity_kernel_dsl/codegen_glsl.py",
    "src/relativity_kernel_dsl/compact_frontend.py",
    "src/relativity_kernel_dsl/compact_lowering.py",
    "src/relativity_kernel_dsl/compact_runtime.py",
    "src/relativity_kernel_dsl/compact_v1.py",
    "src/relativity_kernel_dsl/execution_graph_capabilities_v1.py",
    "src/relativity_kernel_dsl/execution_graph_hazards_v1.py",
    "src/relativity_kernel_dsl/execution_graph_legacy_adapter_v1.py",
    "src/relativity_kernel_dsl/execution_graph_resolver_v1.py",
    "src/relativity_kernel_dsl/execution_graph_v1.py",
    "src/relativity_kernel_dsl/fmm_compact_v1.py",
    "src/relativity_kernel_dsl/fmm_segmented_reduce_contract_v1.py",
    "src/relativity_kernel_dsl/layout_decode_v1.py",
    "src/relativity_kernel_dsl/layout_evidence_v1.py",
    "src/relativity_kernel_dsl/layout_execution_graph_v1.py",
    "src/relativity_kernel_dsl/layout_fmm_csr_v1.py",
    "src/relativity_kernel_dsl/layout_fmm_upward_v1.py",
    "src/relativity_kernel_dsl/layout_interpreter_v1.py",
    "src/relativity_kernel_dsl/layout_ir_v1.py",
    "src/relativity_kernel_dsl/layout_physical_plan_v1.py",
    "src/relativity_kernel_dsl/layout_resource_projection_v1.py",
    "src/relativity_kernel_dsl/layout_transform_runtime_v1.py",
    "src/relativity_kernel_dsl/layout_transform_v1.py",
    "src/relativity_kernel_dsl/lexer.py",
    "src/relativity_kernel_dsl/native_msl_v1.py",
    "src/relativity_kernel_dsl/parser.py",
    "src/relativity_kernel_dsl/resource_model_binding_v1.py",
    "src/relativity_kernel_dsl/resource_model_execution_graph_v1.py",
    "src/relativity_kernel_dsl/resource_model_v1.py",
    "src/relativity_kernel_dsl/segmented_reduce_oracle.py",
    "src/relativity_kernel_dsl/typed_ir.py",
    "src/relativity_kernel_dsl/typed_ir_interpreter_v1.py",
    "src/relativity_lpb/__init__.py",
    "src/relativity_lpb/barnes_hut.py",
    "src/relativity_lpb/core.py",
    "src/relativity_lpb/fixtures.py",
    "src/relativity_lpb/fmm.py",
    "src/relativity_lpb/harness.py",
    "src/relativity_lpb/metrics.py",
)

CLAIMS_V1 = MappingProxyType({
    "authentication": False, "automatic_layout_selection": False,
    "backend_layout_dispatch": False, "compiled_layout_awareness": False,
    "dynamic_sparse_allocation": False, "full_fmm_solve": False,
    "full_solver_migration": False, "native_execution": False,
    "overlap": False, "performance": False, "provenance": False,
    "residency": False, "uma": False, "zero_copy": False,
})
TRUST_V1 = MappingProxyType({
    "authentication": False, "closed_ordered_artifact_set": True,
    "external_review_required": True, "input_only_validation": True,
    "provenance_established": False, "self_sealed_integrity": False,
    "sha256_substitution_integrity_only": True, "test_time_regeneration": False,
    "validation_backend_dispatch": False, "validation_external_tools": False,
    "validation_runtime_allocation": False,
})


@dataclass(frozen=True, slots=True)
class LayoutArtifactTrustV1:
    path: str
    media_type: str


@dataclass(frozen=True, slots=True)
class LayoutProtectedSourceTrustV1:
    path: str
    sha256: str


@dataclass(frozen=True, slots=True)
class LayoutEvidenceTrustV1:
    manifest_sha256: str
    artifacts: tuple[LayoutArtifactTrustV1, ...]
    protected_sources: tuple[LayoutProtectedSourceTrustV1, ...]


_VECTOR_SOURCE = """\
field src: vec3[]
field dst: vec4[]
kernel vector(n: i32, offset: vec3):
    for i in range(n):
        dst[i] = vec4(src[i] + offset, 1.0)
"""
_DIAGNOSTIC_MEANINGS = (
    "invalid immutable sidecar shape", "TypedIR identity mismatch", "field assignment mismatch",
    "domain or logical type mismatch", "extent or checked-u64 failure", "stale resolution",
    "invalid physical plan or ABI", "invalid physical mapping/padding", "pack failure",
    "decode/permutation failure", "stale physical projection/interpreter input",
    "transform alias or atomicity failure", "FMM source/hierarchy mismatch",
    "FMM resource bound failure", "FMM invariant/oracle mismatch", "ResourceModel projection failure",
    "physical ExecutionGraph failure", "transform evidence mismatch", "unexpected fail-closed error",
)
_ABI = {"f32": [4, 4, 4], "i32": [4, 4, 4], "u32": [4, 4, 4],
        "vec2": [8, 8, 8], "vec3": [12, 16, 16], "vec4": [16, 16, 16]}


class LayoutEvidenceErrorV1(ValueError):
    pass


def derive_layout_production_source_closure_v1(root: Path) -> tuple[str, ...]:
    """Conservatively derive reachable repository ``src`` Python sources.

    This is deliberately a stdlib-AST import walk, independent of the frozen
    path inventory and of Python's import machinery.  It resolves package
    initializers, relative imports, ``from``-import child modules, cycles, and
    the one documented explicit source-contract root.
    """
    if not isinstance(root, Path):
        raise TypeError("root must be a Path")
    source_root = root / "src"
    modules = {}
    packages = set()
    try:
        production_sources = tuple(source_root.rglob("*.py"))
    except OSError as exc:
        raise LayoutEvidenceErrorV1("cannot inventory production sources") from exc
    for path in production_sources:
        try:
            relative = path.relative_to(source_root)
        except ValueError as exc:
            raise LayoutEvidenceErrorV1("production source escaped src root") from exc
        if relative.name == "__init__.py":
            module = ".".join(relative.parent.parts)
            packages.add(module)
        else:
            module = ".".join(relative.with_suffix("").parts)
        if not module or module in modules:
            raise LayoutEvidenceErrorV1("ambiguous production module inventory")
        modules[module] = path

    pending = list(_SOURCE_CLOSURE_ROOT_MODULES_V1)
    visited = set()
    dynamic_calls = []
    while pending:
        module = pending.pop()
        if module in visited:
            continue
        path = modules.get(module)
        if path is None:
            raise LayoutEvidenceErrorV1(f"required production module missing: {module}")
        visited.add(module)

        # Importing a submodule executes every repository package initializer.
        parts = module.split(".")
        for count in range(1, len(parts)):
            package = ".".join(parts[:count])
            if package in modules and package not in visited:
                pending.append(package)
        try:
            tree = ast.parse(path.read_bytes(), filename=path.as_posix())
        except (OSError, SyntaxError, ValueError) as exc:
            raise LayoutEvidenceErrorV1(
                f"invalid protected production source: {path.relative_to(root).as_posix()}") from exc
        package = module if module in packages else module.rpartition(".")[0]
        for node in ast.walk(tree):
            dependencies = []
            if isinstance(node, ast.Import):
                dependencies.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    package_parts = package.split(".") if package else []
                    keep = len(package_parts) - (node.level - 1)
                    if keep < 0:
                        raise LayoutEvidenceErrorV1("relative import escapes production package")
                    base = ".".join(package_parts[:keep])
                    target = ".".join(part for part in (base, node.module or "") if part)
                else:
                    target = node.module or ""
                if target:
                    dependencies.append(target)
                dependencies.extend(
                    ".".join(part for part in (target, alias.name) if part)
                    for alias in node.names if alias.name != "*"
                )
            elif isinstance(node, ast.Call):
                called = (node.func.id if isinstance(node.func, ast.Name) else
                          node.func.attr if isinstance(node.func, ast.Attribute) else "")
                if called in {"__import__", "import_module"}:
                    dynamic_calls.append((module, node.lineno))
            for dependency in dependencies:
                if dependency in modules and dependency not in visited:
                    pending.append(dependency)
    if dynamic_calls:
        calls = ", ".join(f"{module}:{line}" for module, line in sorted(dynamic_calls))
        raise LayoutEvidenceErrorV1(
            f"dynamic production imports require explicit justified additions: {calls}")
    closure = {
        modules[module].relative_to(root).as_posix()
        for module in visited
    }
    closure.update(DYNAMIC_SOURCE_ADDITIONS_V1)
    if any(not path.startswith("src/") or not path.endswith(".py")
           for path in closure):
        raise LayoutEvidenceErrorV1("protected closure contains non-production path")
    return tuple(sorted(closure))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _media_type(path: str) -> str:
    if path.endswith(".bin"):
        return "application/octet-stream"
    if path.endswith(".rfrk"):
        return "text/plain"
    return "application/json"


def canonical_json_bytes_v1(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, indent=2,
                       separators=(",", ": ")) + "\n").encode("ascii")


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if type(key) is not str or key in out:
            raise LayoutEvidenceErrorV1("duplicate/non-string JSON key")
        out[key] = value
    return out


def _reject_constant(token):
    raise LayoutEvidenceErrorV1(f"non-finite JSON constant {token}")


def _exact_json_node(value):
    if value is None or type(value) in (str, bool, int): return
    if type(value) is float:
        if not math.isfinite(value): raise LayoutEvidenceErrorV1("non-finite JSON number")
        return
    if type(value) is list:
        for item in value: _exact_json_node(item)
        return
    if type(value) is dict:
        for key, item in value.items():
            if type(key) is not str: raise TypeError("JSON keys must be exact strings")
            _exact_json_node(item)
        return
    raise TypeError("non-exact JSON node")


def _strict_json(data: bytes):
    if type(data) is not bytes: raise TypeError("evidence must be exact immutable bytes")
    try:
        value = json.loads(data.decode("ascii"), object_pairs_hook=_pairs,
                           parse_constant=_reject_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LayoutEvidenceErrorV1("invalid evidence JSON") from exc
    _exact_json_node(value)
    if type(value) is not dict or canonical_json_bytes_v1(value) != data:
        raise LayoutEvidenceErrorV1("JSON must be one exact canonical object")
    return value


def _plain(value):
    if value is None or type(value) in (str, int, bool): return value
    if type(value) is float:
        if not math.isfinite(value): raise ValueError("nonfinite evidence")
        return value
    if type(value) is bytes:
        return {"hex": value.hex(), "sha256": _sha(value), "size": len(value)}
    if type(value) is tuple: return [_plain(item) for item in value]
    if type(value) is MappingProxyType:
        return [[_plain(key), _plain(item)] for key, item in value.items()]
    if isinstance(value, Enum): return value.value
    if is_dataclass(value):
        return {field.name: _plain(getattr(value, field.name)) for field in fields(value)}
    if type(value) in (M.ResourceId, M.EntryId, M.SymbolId, M.FunctionId): return value.value
    raise TypeError(f"unsupported evidence value {type(value)!r}")


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _logical(n):
    edge = ((0.0, -0.0, math.ldexp(1.0, -149)),
            (math.ldexp(1.0, -126), -math.ldexp(1.0, -149), 1.00000006),
            (16777216.0, -16777216.0, 0.3333333432674408))
    src = tuple(tuple(_f32(x) for x in edge[i % 3]) for i in range(n))
    dst = tuple(tuple(_f32(-1000.0 - i * 4 - lane) for lane in range(4)) for i in range(n))
    return MappingProxyType({M.ResourceId("r0"): src, M.ResourceId("r1"): dst})


def _layout_case(module, typed_hash, n, layout_name):
    entry = module.entries[0]
    domain = IndexDomainV1("particles", EntryParameterExtentV1(entry.id, entry.parameters[0].id), 65)
    if layout_name == "DENSE":
        layout = LayoutIRModuleV1("relativity.layout-ir/v1", typed_hash, (domain,), (),
            (StandaloneFieldV1(M.ResourceId("r0"), "particles"),
             StandaloneFieldV1(M.ResourceId("r1"), "particles")), ())
        requests = (StandaloneLayoutRequestV1(M.ResourceId("r0"), "DENSE"),
                    StandaloneLayoutRequestV1(M.ResourceId("r1"), "DENSE"))
    else:
        layout = LayoutIRModuleV1("relativity.layout-ir/v1", typed_hash, (domain,),
            (FieldBundleV1("particles", "particles", (("src", M.ResourceId("r0")),
                                                        ("dst", M.ResourceId("r1")))),), (), ())
        requests = (BundleLayoutRequestV1("particles", layout_name),)
    resolved = resolve_layout_domains_v1(layout, module, entry.id, ((entry.parameters[0].id, n),))
    keys = (tuple((7, 1, 7)[i] if n == 3 else ((i * 2654435761) & 0xffffffff)
                  for i in range(n)) if layout_name.startswith("MORTON") else None)
    plan = plan_physical_layout_v1(module, layout, resolved, requests, keys)
    logical = _logical(n)
    buffers, pack_evidence = pack_layout_v1(module, layout, resolved, plan, logical, keys)
    return layout, requests, resolved, keys, plan, logical, buffers, pack_evidence


def _contiguous(module, n, logical, offset):
    src = b"".join(struct.pack("<3f", *row) + b"\0" * 4 for row in logical[M.ResourceId("r0")])
    dst = b"".join(struct.pack("<4f", *row) for row in logical[M.ResourceId("r1")])
    result = execute_typed_ir_entry_v1(module, M.EntryId("e0"), (n, offset),
        ((M.ResourceId("r0"), src), (M.ResourceId("r1"), dst)))
    raw = dict(result.resources)["r1"]
    return tuple(struct.unpack_from("<4f", raw, i * 16) for i in range(n))


def _oracle(src, offset):
    rounded = tuple(_f32(x) for x in offset)
    return tuple(tuple(_f32(_f32(v) + rounded[lane]) for lane, v in enumerate(row)) + (_f32(1.0),)
                 for row in src)


def _fmm_tree():
    positions = np.array(((-1.0, -0.8, -0.6), (0.9, 1.0, 0.7),
                          (-0.31, -0.17, -0.43), (0.28, 0.39, 0.11)), dtype=np.float64)
    masses = np.array((1.25, 2.5, 3.75, 5.5), dtype=np.float64)
    return build_fmm_tree(NBodyState(positions, np.zeros_like(positions), masses),
                          bucket_capacity=1, max_depth=4)[0]


def _future_schema():
    return {"schema": "relativity.layout-future-native-gates/v1", "gates": list(FUTURE_GATES_V1),
            "status_values": ["NOT_RUN", "PASS", "FAIL"],
            "trust_chain": "exact canonical predecessor packet bytes and output hashes; independently supplied reviewer/runtime facts",
            "packet_derived_trust": False, "authentication": False}


def _future_template(gate, predecessor):
    return {"schema": "relativity.layout-future-gate-packet/v1", "gate": gate,
            "predecessor_gate": predecessor, "predecessor_packet_sha256": None,
            "status": "NOT_RUN", "claim_satisfied": False,
            "evidence": {"environment": None, "tools": None, "reviewed_inputs": None,
                         "command": None, "raw_outputs": None, "parity": None}}


def build_layout_evidence_observations_v1(root: Path, workdir: Path):
    """Deterministically rebuild observations in memory; workdir is isolation-only."""
    if not isinstance(root, Path) or not isinstance(workdir, Path):
        raise TypeError("root/workdir must be Path values")
    module = lower_module(parse(_VECTOR_SOURCE), source_id="native-msl/vector-fixture.rfrk")
    if validate_module(module) != (): raise LayoutEvidenceErrorV1("canonical TypedIR invalid")
    typed_dump = dump_module(module); typed_hash = _sha(typed_dump.encode("ascii"))
    original_dump = typed_dump
    cases = []
    for layout_name in LAYOUT_VARIANTS_V1:
        for n in EXTENTS_V1:
            cases.append((layout_name, n, _layout_case(module, typed_hash, n, layout_name)))
    if dump_module(module) != original_dump: raise LayoutEvidenceErrorV1("TypedIR mutated during rebuild")

    sidecars = []; resolutions = []; plans = []; packed = []; morton = []
    interpreters = []; projections = []; graphs = []
    offset = (_f32(-0.0), _f32(math.ldexp(1.0, -149)), _f32(1.00000006))
    for layout_name, n, case in cases:
        layout, requests, resolved, keys, plan, logical, buffers, pack_evidence = case
        decoded = decode_layout_v1(module, layout, resolved, plan, buffers, keys)
        output, execution = execute_layout_ir_entry_v1(
            module, layout, resolved, plan, M.EntryId("e0"), (n, offset), buffers, keys)
        output_decoded = decode_layout_v1(module, layout, resolved, plan, output, keys)
        oracle = _oracle(logical[M.ResourceId("r0")], offset)
        contiguous = _contiguous(module, n, logical, offset)
        projection = project_layout_resources_v1(module, M.EntryId("e0"), (), layout, resolved, plan)
        graph = derive_layout_execution_graph_v1(module, M.EntryId("e0"), (), layout, resolved, plan, projection)
        sidecars.append({"layout": layout_name, "n": n, "sidecar": json.loads(dump_layout_ir_v1(layout, module))})
        resolutions.append({"layout": layout_name, "n": n, "domain_ids": list(resolved.domain_ids),
                            "extents": list(resolved.extents),
                            "resolution_sha256": resolved.resolution_sha256,
                            "empty": all(extent == 0 for extent in resolved.extents),
                            "zero_extent_semantics": _plain(resolved.zero_extent_semantics)})
        plan_document = json.loads(dump_physical_layout_v1(
            plan, module, layout, resolved, requests, keys))
        plans.append({"layout": layout_name, "n": n, "plan": plan_document,
                      "plan_sha256": _sha(canonical_json_bytes_v1(plan_document))})
        packed.append({"layout": layout_name, "n": n,
                       "buffers": [{"id": item.id, **_plain(buffers[item.id])} for item in plan.buffers],
                       "decoded": _plain(decoded), "pack_evidence": _plain(pack_evidence)})
        if keys is not None:
            permutation = next(access.permutation for access in plan.accesses if access.permutation is not None)
            morton.append({"layout": layout_name, "n": n, "keys": list(keys),
                           "physical_to_logical": list(permutation.physical_to_logical),
                           "logical_to_physical": list(permutation.logical_to_physical),
                           "metadata": _plain(permutation)})
        oracle_bytes = b"".join(struct.pack("<4f", *row) for row in oracle)
        decoded_bytes = b"".join(struct.pack("<4f", *row) for row in output_decoded[M.ResourceId("r1")])
        contiguous_bytes = b"".join(struct.pack("<4f", *row) for row in contiguous)
        interpreters.append({"layout": layout_name, "n": n, "evidence": _plain(execution),
                             "output_sha256": _sha(decoded_bytes), "oracle_sha256": _sha(oracle_bytes),
                             "contiguous_sha256": _sha(contiguous_bytes),
                             "oracle_parity": decoded_bytes == oracle_bytes,
                             "contiguous_parity": contiguous_bytes == oracle_bytes,
                             "canaries_preserved": execution.canaries_preserved,
                             "padding_zero": execution.padding_zero_before and execution.padding_zero_after})
        projections.append({"layout": layout_name, "n": n, "projection": _plain(projection)})
        graphs.append({"layout": layout_name, "n": n,
                       "graph": json.loads(dump_derived_layout_graph_v1(graph))})

    # Explicit successful PACK/UNPACK/REORDER records use real Slice-9 entry points.
    transform_rows = []
    by_key = {(layout, n): case for layout, n, case in cases}
    for layout_name in LAYOUT_VARIANTS_V1:
        case = by_key[(layout_name, 3)]
        layout, _, resolved, keys, plan, logical, _, _ = case
        pack_plan = plan_layout_transform_v1("PACK", module, layout, resolved, None, plan, None, keys, "layout_pack")
        pack_result = execute_layout_transform_v1(pack_plan, module, layout, resolved, logical,
                                                   target_plan=plan, target_morton_keys=keys)
        unpack_plan = plan_layout_transform_v1("UNPACK", module, layout, resolved, plan, None, keys, None, "layout_unpack")
        unpack_result = execute_layout_transform_v1(unpack_plan, module, layout, resolved, pack_result.buffers,
                                                     source_plan=plan, source_morton_keys=keys)
        transform_rows.extend(({"kind": "PACK", "layout": layout_name, "plan": _plain(pack_plan), "evidence": _plain(pack_result.evidence)},
                               {"kind": "UNPACK", "layout": layout_name, "plan": _plain(unpack_plan), "evidence": _plain(unpack_result.evidence)}))
    source_case = by_key[("SOA", 3)]; target_case = by_key[("MORTON_AOS", 3)]
    sl, _, sr, sk, sp, logical, sb, _ = source_case
    tl, _, tr, tk, tp, _, _, _ = target_case
    # Sidecar/resolution identity is layout-specific; REORDER requires one logical sidecar.
    target_plan = plan_physical_layout_v1(module, sl, sr, (BundleLayoutRequestV1("particles", "MORTON_AOS"),), tk)
    reorder = plan_layout_transform_v1("REORDER", module, sl, sr, sp, target_plan, sk, tk, "layout_reorder")
    reordered = execute_layout_transform_v1(reorder, module, sl, sr, sb, source_plan=sp,
        target_plan=target_plan, source_morton_keys=sk, target_morton_keys=tk)
    transform_rows.append({"kind": "REORDER", "layout": "SOA->MORTON_AOS",
                           "plan": _plain(reorder), "evidence": _plain(reordered.evidence)})

    tree = _fmm_tree(); hierarchy = reconstruct_fmm_csr_v1(tree, coefficient_count=20)
    if validate_fmm_csr_v1(tree, hierarchy) != (): raise LayoutEvidenceErrorV1("FMM CSR validation failed")
    byte_fields = [field.name for field in fields(type(hierarchy.artifact))
                   if type(getattr(hierarchy.artifact, field.name)) is bytes]
    csr_binary = b""; csr_index = []
    for name in byte_fields:
        payload = getattr(hierarchy.artifact, name); start = len(csr_binary); csr_binary += payload
        csr_index.append({"name": name, "offset": start, "size": len(payload), "sha256": _sha(payload)})
    upward_rows = []
    for order in (1, 2, 3):
        h = reconstruct_fmm_csr_v1(tree, coefficient_count=len(multi_indices(order)))
        result = execute_fmm_upward_v1(tree, h, masses=tree.masses, order=order,
                                       coefficient_abi=multi_indices(order))
        if validate_fmm_upward_v1(tree, h, tree.masses, result) != ():
            raise LayoutEvidenceErrorV1("FMM upward validation failed")
        stages = (result.p2m, *result.m2m_levels)
        upward_rows.append({"order": order, "coefficient_count": result.inputs.coefficient_count,
            "stage_hashes": [{"stage": row.stage, "level": row.level, "input_sha256": row.input_sha256,
                               "output_sha256": row.output_sha256, "oracle_sha256": row.oracle_sha256}
                              for row in stages],
            "max_abs_error": result.evidence.max_abs_error,
            "max_rel_error": result.evidence.max_rel_error,
            "conserved": result.evidence.mass_conserved_at_every_level,
            "result_sha256": result.evidence.result_sha256,
            "oracle_compared": result.evidence.oracle_compared,
            "segmented_reduce_contract_compared": result.evidence.segmented_reduce_contract_compared,
            "current_fmm_compared": result.evidence.current_fmm_compared})

    derived_closure = derive_layout_production_source_closure_v1(root)
    if derived_closure != PROTECTED_PATHS_V1:
        raise LayoutEvidenceErrorV1("protected production-source closure drift")
    protected = [{"path": path, "sha256": _sha((root / path).read_bytes())}
                 for path in derived_closure]
    observations = {
        "logical/vector-source.rfrk": _VECTOR_SOURCE.encode("ascii"),
        "logical/typed-ir-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-typed-ir-identity/v1",
            "source_sha256": _sha(_VECTOR_SOURCE.encode("ascii")), "typed_ir_sha256": typed_hash,
            "typed_ir_canonical_bytes_sha256": typed_hash, "typed_ir": json.loads(typed_dump), "unchanged": True}),
        "logical/layout-sidecars-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-sidecars/v1", "cases": sidecars}),
        "logical/resolved-extents-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-resolved-extents/v1", "cases": resolutions}),
        "physical/plans-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-physical-plans/v1", "abi": _ABI, "cases": plans}),
        "physical/pack-decode-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-pack-decode/v1", "cases": packed}),
        "physical/morton-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-morton/v1", "stable_order": "(u32 key, logical id)", "cases": morton}),
        "execution/interpreter-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-interpreter-evidence/v1", "cases": interpreters}),
        "execution/resource-model-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-resource-projections/v1", "cases": projections,
            "runtime_allocation": False, "recording_bindings_only": True}),
        "execution/execution-graph-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-physical-execution-graphs/v1", "cases": graphs,
            "runtime_execution": False, "headless_contract_only": True}),
        "transforms/atomic-evidence-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-transform-atomic-evidence/v1", "rows": transform_rows,
            "partial_publication": False, "adapter": "RECORDING_BYTES"}),
        "transforms/failure-matrix-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-transform-failure-matrix/v1", "rows": [
            {"failure": "invalid-or-stale-plan", "diagnostic": "LAY018", "publication": "NONE"},
            {"failure": "source-target-alias", "diagnostic": "LAY012", "publication": "NONE"},
            {"failure": "phase-injection", "diagnostic": "LAY018", "publication": "NONE"},
            {"failure": "forged-native-or-performance-claim", "diagnostic": "LAY999", "publication": "NONE"},
        ], "atomic": True}),
        "fmm/csr-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-fmm-csr-evidence/v1",
            "real_fmm_tree": True, "invariants_validated": True, "schema_record": _plain(hierarchy.schema),
            "artifact": _plain(hierarchy.artifact), "evidence": _plain(hierarchy.evidence),
            "binary_index": csr_index, "binary_sha256": _sha(csr_binary)}),
        "fmm/csr-arrays-v1.bin": csr_binary,
        "fmm/upward-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-fmm-upward-evidence/v1", "orders": upward_rows,
            "full_solve": False, "evaluation": False, "native_execution": False, "performance": False}),
        "diagnostics/inventory-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-diagnostics-inventory/v1",
            "codes": [f"LAY{i:03d}" for i in range(1, 19)] + ["LAY999"],
            "diagnostics": [{"code": (f"LAY{i:03d}" if i < 19 else "LAY999"), "meaning": meaning}
                            for i, meaning in enumerate(_DIAGNOSTIC_MEANINGS, 1)], "closed": True}),
        "protected/identities-v1.json": canonical_json_bytes_v1({"schema": "relativity.layout-protected-identities/v1", "identities": protected,
            "unchanged_typed_ir": True, "unchanged_execution_graph": True, "unchanged_resource_model": True,
            "unchanged_segmented_reduce": True, "unchanged_native_msl": True}),
        "future/native-schema-v1.json": canonical_json_bytes_v1(_future_schema()),
        "future/performance-schema-v1.json": canonical_json_bytes_v1({
            "schema": "relativity.layout-performance-packet/v1",
            "gate": "PASS_LAYOUT_PERFORMANCE_MATCHED_WORKLOAD",
            "predecessor_gate": "PASS_METAL_LAYOUT_RUNTIME_PARITY",
            "timings": ["plan", "pack", "reorder", "upload", "map", "dispatch", "download", "unpack", "end_to_end"],
            "requires": ["raw_samples", "environment", "matched_workload", "parity_prerequisite"],
            "winner_rules": {"intervals_overlap": "NO_WINNER", "parity_false": "NO_WINNER"},
            "status": "NOT_RUN", "claim_satisfied": False}),
    }
    predecessor = None
    for gate in FUTURE_GATES_V1:
        observations[f"future/templates/{gate}.json"] = canonical_json_bytes_v1(_future_template(gate, predecessor))
        predecessor = gate
    observations["nonclaims-v1.json"] = canonical_json_bytes_v1({
        "schema": "relativity.layout-headless-nonclaims/v1", "claims": dict(CLAIMS_V1),
        "explicit": ["HEADLESS bytes-backed representation evidence only",
                     "SHA-256 provides substitution integrity relative to trusted inputs, not authentication",
                     "no backend dispatch, runtime allocation, native execution, or performance result",
                     "future native/performance packets are NOT_RUN and cannot promote this candidate"]})
    if tuple(observations) != ARTIFACT_PATHS_V1:
        raise LayoutEvidenceErrorV1("builder inventory/order drift")
    return MappingProxyType(observations)


def build_layout_evidence_manifest_v1(observations, root: Path):
    if type(observations) is not MappingProxyType or tuple(observations) != ARTIFACT_PATHS_V1:
        raise TypeError("manifest input must be exact ordered immutable observations")
    derived_closure = derive_layout_production_source_closure_v1(root)
    if derived_closure != PROTECTED_PATHS_V1:
        raise LayoutEvidenceErrorV1("protected production-source closure drift")
    return canonical_json_bytes_v1({
        "schema": "relativity.layout-ir-reviewed-evidence-manifest/v1",
        "status": "READY_FOR_REVERIFICATION", "review_state": "READY_FOR_REVERIFICATION",
        "artifacts": [{"path": path, "sha256": _sha(observations[path]), "size": len(observations[path]),
                       "media_type": _media_type(path)}
                      for path in ARTIFACT_PATHS_V1],
        "protected_sources": [{"path": path, "sha256": _sha((root / path).read_bytes())}
                              for path in derived_closure],
        "trust": dict(TRUST_V1), "claims": dict(CLAIMS_V1),
    })


def read_layout_evidence_bundle_v1(golden: Path):
    if not isinstance(golden, Path): raise TypeError("golden must be Path")
    return MappingProxyType({path: (golden / path).read_bytes() for path in REQUIRED_RELATIVE_PATHS_V1})


def _validate_semantics(bundle):
    typed = _strict_json(bundle["logical/typed-ir-v1.json"])
    if typed.get("schema") != "relativity.layout-typed-ir-identity/v1" or typed.get("unchanged") is not True:
        raise LayoutEvidenceErrorV1("TypedIR identity artifact forged")
    plans = _strict_json(bundle["physical/plans-v1.json"])
    if plans.get("abi") != _ABI or {(x.get("layout"), x.get("n")) for x in plans.get("cases", []) if type(x) is dict} != {
            (layout, n) for layout in LAYOUT_VARIANTS_V1 for n in EXTENTS_V1}:
        raise LayoutEvidenceErrorV1("physical layout inventory/ABI forged")
    interpreter = _strict_json(bundle["execution/interpreter-v1.json"])
    if len(interpreter.get("cases", [])) != 20 or any(
        type(row) is not dict or not row.get("oracle_parity") or not row.get("contiguous_parity") or
        not row.get("canaries_preserved") or not row.get("padding_zero") for row in interpreter.get("cases", [])):
        raise LayoutEvidenceErrorV1("interpreter parity evidence forged")
    csr = _strict_json(bundle["fmm/csr-v1.json"])
    if csr.get("real_fmm_tree") is not True or csr.get("invariants_validated") is not True or csr.get("binary_sha256") != _sha(bundle["fmm/csr-arrays-v1.bin"]):
        raise LayoutEvidenceErrorV1("FMM hierarchy evidence forged")
    upward = _strict_json(bundle["fmm/upward-v1.json"])
    rows = upward.get("orders", [])
    if [x.get("order") for x in rows if type(x) is dict] != [1, 2, 3] or any(
        x.get("max_abs_error") != 0.0 or x.get("max_rel_error") != 0.0 or x.get("conserved") is not True for x in rows):
        raise LayoutEvidenceErrorV1("FMM upward evidence forged")
    diagnostics = _strict_json(bundle["diagnostics/inventory-v1.json"])
    if diagnostics.get("codes") != [f"LAY{i:03d}" for i in range(1, 19)] + ["LAY999"] or diagnostics.get("closed") is not True:
        raise LayoutEvidenceErrorV1("diagnostic inventory forged")
    nonclaims = _strict_json(bundle["nonclaims-v1.json"])
    if nonclaims.get("claims") != dict(CLAIMS_V1) or any(nonclaims.get("claims", {}).values()):
        raise LayoutEvidenceErrorV1("mandatory nonclaims weakened")
    expected = None
    for gate in FUTURE_GATES_V1:
        packet = _strict_json(bundle[f"future/templates/{gate}.json"])
        if packet.get("predecessor_gate") != expected or validate_future_layout_packet_v1(MappingProxyType(packet)) is not False:
            raise LayoutEvidenceErrorV1("future gate chain forged")
        expected = gate


def validate_layout_evidence_bundle_v1(bundle, root: Path, trust):
    """Validate checked-in bytes only; no rebuild, tools, backend, or runtime."""
    if type(bundle) is not MappingProxyType: raise TypeError("bundle must be read-only mapping proxy")
    if not isinstance(root, Path): raise TypeError("root must be a Path")
    if type(trust) is not LayoutEvidenceTrustV1:
        raise TypeError("caller must supply exact immutable LayoutEvidenceTrustV1")
    derived_closure = derive_layout_production_source_closure_v1(root)
    if derived_closure != PROTECTED_PATHS_V1:
        raise LayoutEvidenceErrorV1("protected production-source closure drift")
    if (type(trust.manifest_sha256) is not str or len(trust.manifest_sha256) != 64 or
            any(character not in "0123456789abcdef" for character in trust.manifest_sha256)):
        raise LayoutEvidenceErrorV1("trusted manifest SHA-256 is malformed")
    if type(trust.artifacts) is not tuple or len(trust.artifacts) != len(ARTIFACT_PATHS_V1):
        raise LayoutEvidenceErrorV1("trusted artifact contract is not exact")
    for row, path in zip(trust.artifacts, ARTIFACT_PATHS_V1, strict=True):
        if (type(row) is not LayoutArtifactTrustV1 or type(row.path) is not str or
                type(row.media_type) is not str or row.path != path or
                row.media_type != _media_type(path)):
            raise LayoutEvidenceErrorV1("trusted artifact path/media contract differs")
    if type(trust.protected_sources) is not tuple or len(trust.protected_sources) != len(derived_closure):
        raise LayoutEvidenceErrorV1("trusted protected-source contract is not exact")
    trusted_protected = {}
    for row, path in zip(trust.protected_sources, derived_closure, strict=True):
        if (type(row) is not LayoutProtectedSourceTrustV1 or type(row.path) is not str or
                type(row.sha256) is not str or row.path != path or len(row.sha256) != 64 or
                any(character not in "0123456789abcdef" for character in row.sha256)):
            raise LayoutEvidenceErrorV1("trusted protected-source path/hash differs")
        trusted_protected[path] = row.sha256
    if tuple(bundle) != REQUIRED_RELATIVE_PATHS_V1: raise LayoutEvidenceErrorV1("closed ordered inventory mismatch")
    if any(type(path) is not str or type(data) is not bytes for path, data in bundle.items()):
        raise TypeError("bundle paths/values require exact immutable types")
    if _sha(bundle["manifest-v1.json"]) != trust.manifest_sha256:
        raise LayoutEvidenceErrorV1("manifest differs from caller-supplied reviewed identity")
    manifest = _strict_json(bundle["manifest-v1.json"])
    if set(manifest) != {"schema", "status", "review_state", "artifacts", "protected_sources", "trust", "claims"}:
        raise LayoutEvidenceErrorV1("manifest shape mismatch")
    if manifest["schema"] != "relativity.layout-ir-reviewed-evidence-manifest/v1" or manifest["status"] != "READY_FOR_REVERIFICATION" or manifest["review_state"] != "READY_FOR_REVERIFICATION":
        raise LayoutEvidenceErrorV1("candidate status/schema mismatch")
    if manifest["trust"] != dict(TRUST_V1) or manifest["claims"] != dict(CLAIMS_V1) or any(manifest["claims"].values()):
        raise LayoutEvidenceErrorV1("trust/nonclaims mismatch")
    artifacts = manifest["artifacts"]
    if type(artifacts) is not list or [x.get("path") for x in artifacts if type(x) is dict] != list(ARTIFACT_PATHS_V1):
        raise LayoutEvidenceErrorV1("manifest artifact order mismatch")
    for item, contract in zip(artifacts, trust.artifacts, strict=True):
        path = contract.path
        if type(item) is not dict or set(item) != {"path", "sha256", "size", "media_type"} or type(item["size"]) is not int or type(item["sha256"]) is not str or type(item["media_type"]) is not str:
            raise LayoutEvidenceErrorV1("artifact schema/type mismatch")
        if (item["path"] != path or item["media_type"] != contract.media_type or
                item["sha256"] != _sha(bundle[path]) or item["size"] != len(bundle[path])):
            raise LayoutEvidenceErrorV1("artifact path/media/hash/size mismatch")
    protected = manifest["protected_sources"]
    if type(protected) is not list or [x.get("path") for x in protected if type(x) is dict] != list(derived_closure):
        raise LayoutEvidenceErrorV1("protected source inventory mismatch")
    for item, contract in zip(protected, trust.protected_sources, strict=True):
        path = contract.path
        current_sha256 = _sha((root / path).read_bytes())
        if (type(item) is not dict or set(item) != {"path", "sha256"} or
                type(item["sha256"]) is not str or item["path"] != path or
                item["sha256"] != contract.sha256 or current_sha256 != contract.sha256):
            raise LayoutEvidenceErrorV1("protected source identity mismatch")
    identities = _strict_json(bundle["protected/identities-v1.json"])
    if (set(identities) != {"schema", "identities", "unchanged_typed_ir",
                           "unchanged_execution_graph", "unchanged_resource_model",
                           "unchanged_segmented_reduce", "unchanged_native_msl"} or
            identities["schema"] != "relativity.layout-protected-identities/v1" or
            any(identities[name] is not True for name in (
                "unchanged_typed_ir", "unchanged_execution_graph",
                "unchanged_resource_model", "unchanged_segmented_reduce",
                "unchanged_native_msl")) or
            identities["identities"] != [
                {"path": path, "sha256": trusted_protected[path]}
                for path in derived_closure]):
        raise LayoutEvidenceErrorV1("protected identities artifact differs from caller trust/current bytes")
    _validate_semantics(bundle)
    return None


def validate_future_layout_packet_v1(packet):
    """NOT_RUN templates are false; PASS requires a future independent validator."""
    if type(packet) is not MappingProxyType: raise TypeError("future packet must be immutable")
    expected = {"schema", "gate", "predecessor_gate", "predecessor_packet_sha256", "status", "claim_satisfied", "evidence"}
    if set(packet) != expected or packet["schema"] != "relativity.layout-future-gate-packet/v1":
        raise LayoutEvidenceErrorV1("future packet schema mismatch")
    gate = packet["gate"]
    if gate not in FUTURE_GATES_V1: raise LayoutEvidenceErrorV1("unknown future gate")
    index = FUTURE_GATES_V1.index(gate)
    predecessor = None if index == 0 else FUTURE_GATES_V1[index - 1]
    if packet["predecessor_gate"] != predecessor: raise LayoutEvidenceErrorV1("future predecessor mismatch")
    if packet["status"] != "NOT_RUN" or packet["claim_satisfied"] is not False or packet["predecessor_packet_sha256"] is not None:
        raise LayoutEvidenceErrorV1("unreviewed future result cannot promote a claim")
    evidence = packet["evidence"]
    if type(evidence) is not dict or set(evidence) != {"environment", "tools", "reviewed_inputs", "command", "raw_outputs", "parity"} or any(value is not None for value in evidence.values()):
        raise LayoutEvidenceErrorV1("NOT_RUN evidence must remain exact null placeholders")
    return False


__all__ = (
    "ARTIFACT_PATHS_V1", "DYNAMIC_SOURCE_ADDITIONS_V1", "FUTURE_GATES_V1",
    "LAYOUT_VARIANTS_V1", "PROTECTED_PATHS_V1", "REQUIRED_RELATIVE_PATHS_V1",
    "LayoutArtifactTrustV1", "LayoutEvidenceErrorV1", "LayoutEvidenceTrustV1",
    "LayoutProtectedSourceTrustV1",
    "build_layout_evidence_manifest_v1", "build_layout_evidence_observations_v1",
    "canonical_json_bytes_v1", "derive_layout_production_source_closure_v1",
    "read_layout_evidence_bundle_v1",
    "validate_future_layout_packet_v1", "validate_layout_evidence_bundle_v1",
)
