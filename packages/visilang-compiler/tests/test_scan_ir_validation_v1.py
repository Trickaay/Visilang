from __future__ import annotations

from dataclasses import replace

import pytest

from relativity_kernel_dsl import ast_nodes as source_ast
from relativity_kernel_dsl._ir_codegen_glsl import DirectGLSLError, compile_scan_ir_kernel_direct
from relativity_kernel_dsl._ir_dump import IRDumpError, dump_module
from relativity_kernel_dsl._ir_model import (
    AccessMode,
    Call,
    ComputeProtocol,
    Constant,
    Effect,
    F32,
    FragmentProtocol,
    FunctionId,
    I32,
    IRModule,
    LegacyFold,
    Load,
    NodeId,
    Origin,
    OriginKind,
    ResourceId,
    ResourceKind,
    ScanIdentity,
    Stage,
    SymbolId,
    U32,
    ValueRef,
    buffer_type,
)
from relativity_kernel_dsl._ir_validation import validate_module
from relativity_kernel_dsl.reduce_frontend import parse_reduce_v1
from relativity_kernel_dsl.reduce_lowering import lower_reduce_module
from relativity_kernel_dsl.scan_frontend import parse_scan_v1
from relativity_kernel_dsl.scan_lowering import lower_scan_module


SOURCE = """\
field hist: u32[]
field prefix: u32[]

kernel radix_bucket_offsets_scan_v1(count: u32):
    scan exclusive input=hist output=prefix count=count operator=add type=u32 identity=0u scope=dispatch order=forward initialization=identity
"""
REDUCE_SOURCE = """\
kernel scalar_sum(n: i32):
    reduce i in range(n) ordering=unordered:
        result: f32 = add(identity=0.0) of values[i]
"""


def _canonical() -> IRModule:
    return lower_scan_module(parse_scan_v1(SOURCE, source_id="scan/canonical.rfrk"))


def _with_region(module: IRModule, region: object) -> IRModule:
    return replace(module, entries=(replace(module.entries[0], body=(region,)),))


def _change_region(module: IRModule, **changes: object) -> IRModule:
    return _with_region(module, replace(module.entries[0].body[0], **changes))


def _change_entry(module: IRModule, **changes: object) -> IRModule:
    return replace(module, entries=(replace(module.entries[0], **changes),))


def _attack(name: str) -> IRModule:
    module = _canonical()
    entry = module.entries[0]
    region = entry.body[0]
    count = region.count
    r0, r1 = module.resources
    parameter = entry.parameters[0]

    if name == "profile-extra":
        return replace(module, capabilities=module.capabilities + ("extra",))
    if name == "profile-raw":
        object.__setattr__(module, "capabilities", ["poc0", "scan_region_u32_add_v1"])
        return module
    if name == "resource-kind":
        return replace(module, resources=(replace(r0, kind=ResourceKind.LEGACY_FOLD), r1))
    if name == "resource-type":
        return replace(module, resources=(replace(r0, type=buffer_type(F32)), r1))
    if name == "resource-rank":
        return replace(module, resources=(replace(r0, type=replace(r0.type, rank=2)), r1))
    if name == "resource-id-same":
        return replace(module, resources=(r0, replace(r1, id=r0.id)))
    if name == "resource-declarations-reversed":
        return replace(module, resources=(r1, r0))
    if name == "resource-input-output-same":
        return _change_region(module, output_resource=region.input_resource)
    if name == "resource-input-output-reversed":
        changed = replace(region, input_resource=region.output_resource,
                          output_resource=region.input_resource,
                          effects=tuple(reversed(region.effects)),
                          resource_order=tuple(reversed(region.resource_order)))
        return _with_region(module, changed)
    if name == "count-constant":
        return _change_region(module, count=Constant(count.id, U32, count.origin, "1"))
    if name == "count-load":
        index = Constant(NodeId("n2"), U32, count.origin, "0")
        return _change_region(module, count=Load(count.id, U32, count.origin, r0.id, index))
    if name == "count-call":
        return _change_region(module, count=Call(count.id, U32, count.origin, FunctionId("f0"), ()))
    if name == "count-stale-symbol":
        return _change_region(module, count=replace(count, symbol=SymbolId("s1")))
    if name == "count-wrong-type":
        return _change_region(module, count=replace(count, type=I32))
    if name == "count-wrong-symbol-type":
        changed_parameter = replace(parameter, type=I32)
        changed_count = replace(count, type=I32)
        changed_region = replace(region, count=changed_count)
        return replace(module, entries=(replace(entry, parameters=(changed_parameter,), body=(changed_region,)),))
    if name == "count-wrong-scope":
        return replace(module, entries=(replace(entry, parameters=(replace(parameter, scope=ResourceId("r0")),)),))
    if name == "protocol-dispatch":
        return _change_entry(module, protocol=replace(entry.protocol, dispatch_symbol=SymbolId("s1")))
    if name == "protocol-raw":
        return _change_entry(module, protocol="compute")
    if name == "identity-type":
        return _change_region(module, identity=ScanIdentity(I32, "0"))
    if name == "identity-literal":
        return _change_region(module, identity=ScanIdentity(U32, "0u"))
    if name in {"mode-raw", "operator-raw", "scope-raw", "order-raw", "init-raw", "overflow-raw"}:
        field = {"mode-raw": "mode", "operator-raw": "operator", "scope-raw": "scope_kind",
                 "order-raw": "order", "init-raw": "initialization", "overflow-raw": "overflow"}[name]
        return _change_region(module, **{field: "unsupported"})
    if name == "region-effects-missing":
        return _change_region(module, effects=())
    if name == "region-effects-reversed":
        return _change_region(module, effects=tuple(reversed(region.effects)))
    if name == "region-effects-mode":
        return _change_region(module, effects=(Effect(r0.id, AccessMode.READWRITE), Effect(r1.id, AccessMode.WRITE)))
    if name == "entry-effects-stale":
        return _change_entry(module, effects=())
    if name == "entry-effects-reversed":
        return _change_entry(module, effects=tuple(reversed(entry.effects)))
    if name == "region-order-missing":
        return _change_region(module, resource_order=())
    if name == "region-order-reversed":
        return _change_region(module, resource_order=tuple(reversed(region.resource_order)))
    if name == "region-order-extra":
        return _change_region(module, resource_order=region.resource_order + (r0.id,))
    if name == "entry-order-stale":
        return _change_entry(module, resource_order=())
    if name == "extra-scan":
        return _change_entry(module, body=(region, replace(region, id=NodeId("n2"), count=replace(count, id=NodeId("n3")))))
    if name == "two-entries":
        return replace(module, entries=(entry, replace(entry, id=replace(entry.id, value="e1"), display_name="other")))
    if name == "mixed-reduce":
        reduce_module = lower_reduce_module(parse_reduce_v1(REDUCE_SOURCE, source_id="reduce.rfrk"))
        return _change_entry(module, body=(region, reduce_module.entries[0].body[0]))
    if name == "mixed-legacy-fold":
        fold = LegacyFold(NodeId("n2"), region.origin, region.scope, r1.id, count,
                          (Effect(r1.id, AccessMode.WRITE),))
        return _change_entry(module, body=(region, fold))
    if name == "fragment":
        return _change_entry(module, stage=Stage.FRAGMENT, protocol=FragmentProtocol(parameter, parameter))
    if name == "wrong-local-size":
        return _change_entry(module, protocol=ComputeProtocol(parameter.id, (1, 1, 1)))
    if name == "duplicate-node-id":
        return _change_region(module, count=replace(count, id=region.id))
    if name == "gapped-node-id":
        return _change_region(module, count=replace(count, id=NodeId("n2")))
    if name == "wrong-prefix-node-id":
        return _change_region(module, count=replace(count, id=NodeId("x1")))
    if name == "nonlexical-node-ids":
        return _with_region(module, replace(region, id=NodeId("n1"), count=replace(count, id=NodeId("n0"))))
    if name == "origin-guessed-column":
        return replace(module, origin=replace(module.origin, column=7))
    if name == "origin-wrong-line":
        return replace(module, origin=replace(module.origin, line=999))
    if name == "origin-zero-line":
        return replace(module, origin=replace(module.origin, line=0))
    if name == "origin-negative-line":
        return replace(module, origin=replace(module.origin, line=-1))
    if name == "origin-wrong-source":
        return replace(module, origin=replace(module.origin, source_id="other.rfrk"))
    if name == "origin-malformed-source":
        return replace(module, source_id="scan/../escape.rfrk")
    if name == "mutable-collection":
        object.__setattr__(module, "resources", list(module.resources))
        return module
    if name == "subclass-root":
        class SubclassedModule(IRModule):
            pass
        return SubclassedModule(module.resources, module.functions, module.entries, module.scopes,
                                module.source_id, module.origin, module.capabilities)
    if name == "cyclic-record":
        object.__setattr__(module, "origin", module)
        return module
    if name == "ast-object":
        object.__setattr__(module, "origin", source_ast.Module([], [], []))
        return module
    if name == "ast-backend-object":
        object.__setattr__(module, "origin", DirectGLSLError("backend object"))
        return module
    if name == "throwing-object":
        class Throwing:
            def __getattribute__(self, _name: str) -> object:
                raise RuntimeError("boom")
        object.__setattr__(module, "origin", Throwing())
        return module
    raise AssertionError(name)


ATTACKS = (
    "profile-extra", "profile-raw", "resource-kind", "resource-type", "resource-rank",
    "resource-id-same", "resource-declarations-reversed", "resource-input-output-same",
    "resource-input-output-reversed", "count-constant", "count-load", "count-call",
    "count-stale-symbol", "count-wrong-type", "count-wrong-symbol-type", "count-wrong-scope",
    "protocol-dispatch", "protocol-raw", "identity-type", "identity-literal", "mode-raw",
    "operator-raw", "scope-raw", "order-raw", "init-raw", "overflow-raw",
    "region-effects-missing", "region-effects-reversed", "region-effects-mode",
    "entry-effects-stale", "entry-effects-reversed", "region-order-missing",
    "region-order-reversed", "region-order-extra", "entry-order-stale", "extra-scan",
    "two-entries", "mixed-reduce", "mixed-legacy-fold", "fragment", "wrong-local-size", "duplicate-node-id",
    "gapped-node-id", "wrong-prefix-node-id", "nonlexical-node-ids", "origin-guessed-column",
    "origin-wrong-line", "origin-zero-line", "origin-negative-line", "origin-wrong-source",
    "origin-malformed-source", "mutable-collection", "subclass-root", "cyclic-record",
    "ast-object", "ast-backend-object", "throwing-object",
)


@pytest.mark.parametrize("name", ATTACKS)
def test_scan_validator_rejects_forged_ir_deterministically_without_crash_open(name: str) -> None:
    forged = _attack(name)
    first = validate_module(forged)
    second = validate_module(forged)
    assert first == second
    assert first, f"validator accepted forged Scan IR: {name}"
    assert all(diagnostic.code.startswith("IR") and len(diagnostic.code) == 5 for diagnostic in first)


def test_scan_canonical_validation_is_empty_and_backend_seams_validate_forgery() -> None:
    module = _canonical()
    assert validate_module(module) == ()

    forged = _attack("origin-guessed-column")
    with pytest.raises(IRDumpError, match=r"IR\d{3}"):
        dump_module(forged)
    with pytest.raises(DirectGLSLError, match=r"IR\d{3}"):
        compile_scan_ir_kernel_direct(forged, forged.entries[0])
