from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from relativity_kernel_dsl import ast_nodes as source_ast
from relativity_kernel_dsl._ir_codegen_glsl import (
    DirectGLSLError,
    compile_compact_ir_kernel_direct,
    compile_ir_kernel_direct,
)
from relativity_kernel_dsl._ir_dump import IRDumpError, dump_module
from relativity_kernel_dsl._ir_model import (
    AccessMode,
    Call,
    CompactOrder,
    CompactPredicate,
    CompactRegion,
    CompactScope,
    ComputeProtocol,
    Constant,
    Effect,
    EntryId,
    F32,
    FragmentProtocol,
    FunctionId,
    I32,
    IRModule,
    LegacyFold,
    Load,
    NodeId,
    Origin,
    ResourceId,
    ResourceKind,
    ScanRegion,
    Stage,
    SymbolId,
    U32,
    ValueRef,
    buffer_type,
)
from relativity_kernel_dsl._ir_poc0_adapter import IRAdapterError, compile_ir_kernel
from relativity_kernel_dsl._ir_validation import validate_module
from relativity_kernel_dsl.compact_frontend import (
    CompactEntry,
    CompactField,
    CompactParameter,
    CompactStatement,
    CompactSyntax,
    parse_compact_v1,
)
from relativity_kernel_dsl.compact_lowering import CompactLoweringError, lower_compact_module


SOURCE = """\
field candidate_cell_ids: u32[]
field occupancy: u32[]
field active_cell_ids: u32[]
field active_count: u32[]

kernel fmm_leaf_active_cells_compact_v1(count: u32):
    compact input=candidate_cell_ids selector=occupancy output=active_cell_ids result_count=active_count count=count type=u32 predicate=nonzero_u32 scope=dispatch order=source
"""


def _canonical() -> IRModule:
    return lower_compact_module(parse_compact_v1(SOURCE, source_id="compact/canonical.rfrk"))


def _with_region(module: IRModule, region: object) -> IRModule:
    return replace(module, entries=(replace(module.entries[0], body=(region,)),))


def _change_region(module: IRModule, **changes: object) -> IRModule:
    return _with_region(module, replace(module.entries[0].body[0], **changes))


def _change_entry(module: IRModule, **changes: object) -> IRModule:
    return replace(module, entries=(replace(module.entries[0], **changes),))


def _coherent_origins(module: IRModule, lines: tuple[int, int, int, int, int, int]) -> IRModule:
    resource_lines = lines[:4]
    entry_line, region_line = lines[4:]
    resources = tuple(replace(resource, origin=replace(resource.origin, line=line))
                      for resource, line in zip(module.resources, resource_lines))
    entry = module.entries[0]
    parameter = replace(entry.parameters[0], origin=replace(entry.parameters[0].origin, line=entry_line))
    region = entry.body[0]
    changed_region = replace(
        region,
        origin=replace(region.origin, line=region_line),
        count=replace(region.count, origin=replace(region.count.origin, line=region_line)),
    )
    changed_entry = replace(
        entry, origin=replace(entry.origin, line=entry_line), parameters=(parameter,), body=(changed_region,)
    )
    first_origin = resources[0].origin
    scope = replace(module.scopes[0], origin=first_origin)
    return replace(module, resources=resources, entries=(changed_entry,), scopes=(scope,),
                   origin=first_origin)


def _attack(name: str) -> IRModule:
    module = _canonical()
    entry = module.entries[0]
    region = entry.body[0]
    count = region.count
    r0, r1, r2, r3 = module.resources
    parameter = entry.parameters[0]

    if name == "profile-extra":
        return replace(module, capabilities=module.capabilities + ("extra",))
    if name == "profile-raw":
        object.__setattr__(module, "capabilities", ["poc0", "compact_region_u32_nonzero_v1"])
        return module
    if name == "functions-present":
        # A foreign object is sufficient: exact graph validation must fail before profile use.
        object.__setattr__(module, "functions", (source_ast.Module([], [], []),))
        return module
    if name == "resource-count":
        return replace(module, resources=module.resources[:3])
    if name == "resource-name":
        return replace(module, resources=(r0, replace(r1, display_name="selector"), r2, r3))
    if name == "resource-kind":
        return replace(module, resources=(replace(r0, kind=ResourceKind.LEGACY_FOLD), r1, r2, r3))
    if name == "resource-type":
        return replace(module, resources=(replace(r0, type=buffer_type(F32)), r1, r2, r3))
    if name == "resource-rank":
        return replace(module, resources=(replace(r0, type=replace(r0.type, rank=2)), r1, r2, r3))
    if name == "resource-host-init":
        return replace(module, resources=(replace(r0, host_initialized=True), r1, r2, r3))
    if name == "resource-id-same":
        return replace(module, resources=(r0, replace(r1, id=r0.id), r2, r3))
    if name == "resource-declarations-reversed":
        return replace(module, resources=(r1, r0, r2, r3))
    if name == "resource-roles-same":
        return _change_region(module, selector_resource=region.input_resource)
    if name == "resource-roles-reversed-with-summaries":
        effects = (Effect(r1.id, AccessMode.READ), Effect(r0.id, AccessMode.READ),
                   Effect(r2.id, AccessMode.WRITE), Effect(r3.id, AccessMode.WRITE))
        changed = replace(region, input_resource=r1.id, selector_resource=r0.id,
                          effects=effects, resource_order=(r1.id, r0.id, r2.id, r3.id))
        return replace(module, entries=(replace(entry, body=(changed,), effects=effects,
                                               resource_order=changed.resource_order),))
    if name == "count-constant":
        return _change_region(module, count=Constant(count.id, U32, count.origin, "1"))
    if name == "count-load":
        return _change_region(module, count=Load(count.id, U32, count.origin, r0.id,
                                                 Constant(NodeId("n2"), U32, count.origin, "0")))
    if name == "count-call":
        return _change_region(module, count=Call(count.id, U32, count.origin, FunctionId("f0"), ()))
    if name == "count-stale-symbol":
        return _change_region(module, count=replace(count, symbol=SymbolId("s1")))
    if name == "count-wrong-type":
        return _change_region(module, count=replace(count, type=I32))
    if name == "count-wrong-symbol-type":
        changed_parameter = replace(parameter, type=I32)
        changed_region = replace(region, count=replace(count, type=I32))
        return replace(module, entries=(replace(entry, parameters=(changed_parameter,),
                                               body=(changed_region,)),))
    if name == "protocol-dispatch":
        return _change_entry(module, protocol=replace(entry.protocol, dispatch_symbol=SymbolId("s1")))
    if name == "protocol-raw":
        return _change_entry(module, protocol="compute")
    if name == "protocol-size":
        return _change_entry(module, protocol=ComputeProtocol(parameter.id, (1, 1, 1)))
    if name == "type-raw":
        return _change_region(module, type="u32")
    if name == "selector-type":
        return _change_region(module, selector_type=I32)
    if name == "predicate":
        return _change_region(module, predicate="nonzero_u32")
    if name == "scope-kind":
        return _change_region(module, scope_kind="dispatch")
    if name == "order":
        return _change_region(module, order="source")
    if name == "region-scope":
        return _change_region(module, scope=ResourceId("r0"))
    if name == "region-effects-missing":
        return _change_region(module, effects=())
    if name == "region-effects-reversed":
        return _change_region(module, effects=tuple(reversed(region.effects)))
    if name == "region-effects-mode":
        return _change_region(module, effects=(Effect(r0.id, AccessMode.READWRITE), *region.effects[1:]))
    if name == "entry-effects-stale":
        return _change_entry(module, effects=())
    if name == "entry-effects-forged-to-region":
        effects = (Effect(r0.id, AccessMode.READ), Effect(r1.id, AccessMode.READ),
                   Effect(r2.id, AccessMode.WRITE), Effect(r3.id, AccessMode.READWRITE))
        changed = replace(region, effects=effects)
        return replace(module, entries=(replace(entry, body=(changed,), effects=effects),))
    if name == "region-order-missing":
        return _change_region(module, resource_order=())
    if name == "region-order-reversed":
        return _change_region(module, resource_order=tuple(reversed(region.resource_order)))
    if name == "entry-order-stale":
        return _change_entry(module, resource_order=())
    if name == "entry-order-forged-to-region":
        order = (r1.id, r0.id, r2.id, r3.id)
        changed = replace(region, resource_order=order)
        return replace(module, entries=(replace(entry, body=(changed,), resource_order=order),))
    if name == "extra-region":
        return _change_entry(module, body=(region, replace(region, id=NodeId("n2"),
                                                          count=replace(count, id=NodeId("n3")))))
    if name == "scan-region":
        scan = ScanRegion(region.id, region.origin, region.scope, r0.id, r2.id, count, U32,
                          "exclusive", "add", "identity", "dispatch", "forward", "identity",
                          "wrap_u32", (), ())
        return _change_entry(module, body=(scan,))
    if name == "legacy-fold":
        fold = LegacyFold(region.id, region.origin, region.scope, r3.id, count,
                          (Effect(r3.id, AccessMode.WRITE),))
        return _change_entry(module, body=(fold,))
    if name == "two-entries":
        return replace(module, entries=(entry, replace(entry, id=EntryId("e1"), display_name="other")))
    if name == "fragment":
        return _change_entry(module, stage=Stage.FRAGMENT,
                             protocol=FragmentProtocol(parameter, parameter))
    if name == "duplicate-node-id":
        return _change_region(module, count=replace(count, id=region.id))
    if name == "gapped-node-id":
        return _change_region(module, count=replace(count, id=NodeId("n2")))
    if name == "wrong-prefix-node-id":
        return _change_region(module, count=replace(count, id=NodeId("x1")))
    if name == "nonlexical-node-ids":
        return _with_region(module, replace(region, id=NodeId("n1"),
                                            count=replace(count, id=NodeId("n0"))))
    if name == "origin-guessed-column":
        return replace(module, origin=replace(module.origin, column=7))
    if name == "origin-wrong-source":
        return replace(module, origin=replace(module.origin, source_id="other.rfrk"))
    if name == "origin-malformed-source":
        return replace(module, source_id="compact/../escape.rfrk")
    if name == "origins-coherently-shifted":
        return _coherent_origins(module, (11, 12, 13, 14, 16, 17))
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
    if name == "backend-object":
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
    "profile-extra", "profile-raw", "functions-present", "resource-count", "resource-name",
    "resource-kind", "resource-type", "resource-rank", "resource-host-init", "resource-id-same",
    "resource-declarations-reversed", "resource-roles-same", "resource-roles-reversed-with-summaries",
    "count-constant", "count-load", "count-call", "count-stale-symbol", "count-wrong-type",
    "count-wrong-symbol-type", "protocol-dispatch", "protocol-raw", "protocol-size", "type-raw",
    "selector-type", "predicate", "scope-kind", "order", "region-scope", "region-effects-missing",
    "region-effects-reversed", "region-effects-mode", "entry-effects-stale",
    "entry-effects-forged-to-region", "region-order-missing", "region-order-reversed",
    "entry-order-stale", "entry-order-forged-to-region", "extra-region", "scan-region",
    "legacy-fold", "two-entries", "fragment", "duplicate-node-id", "gapped-node-id",
    "wrong-prefix-node-id", "nonlexical-node-ids", "origin-guessed-column", "origin-wrong-source",
    "origin-malformed-source", "origins-coherently-shifted", "mutable-collection", "subclass-root",
    "cyclic-record", "ast-object", "backend-object", "throwing-object",
)


@pytest.mark.parametrize("name", ATTACKS)
def test_compact_validator_rejects_forged_ir_deterministically_without_crash_open(name: str) -> None:
    forged = _attack(name)
    first = validate_module(forged)
    second = validate_module(forged)
    assert first == second
    assert first, f"validator accepted forged Compact IR: {name}"
    assert all(diagnostic.code.startswith("IR") and len(diagnostic.code) == 5 for diagnostic in first)


@pytest.mark.parametrize("name", [
    "resource-count", "resource-name", "resource-kind", "resource-type", "resource-roles-same",
    "resource-roles-reversed-with-summaries", "count-constant", "protocol-size", "selector-type",
    "predicate", "scope-kind", "order", "region-effects-reversed", "entry-effects-forged-to-region",
    "region-order-reversed", "entry-order-forged-to-region", "extra-region",
    "origins-coherently-shifted",
])
def test_compact_profile_failures_use_noncolliding_ir110_ir119_range(name: str) -> None:
    diagnostics = validate_module(_attack(name))
    assert any(110 <= int(item.code[2:]) <= 119 for item in diagnostics), (name, diagnostics)


def test_compact_dump_and_backend_validate_before_consuming_forged_graph() -> None:
    forged = _attack("entry-effects-forged-to-region")
    with pytest.raises(IRDumpError, match=r"IR\d{3}"):
        dump_module(forged)
    with pytest.raises(DirectGLSLError, match=r"IR\d{3}"):
        compile_compact_ir_kernel_direct(forged, forged.entries[0])

    forged_profile = _attack("profile-extra")
    with pytest.raises(DirectGLSLError, match=r"invalid TypedIR: IR\d{3}"):
        compile_compact_ir_kernel_direct(forged_profile, forged_profile.entries[0])


def test_standard_direct_and_adapter_reject_canonical_compact_without_fallback() -> None:
    module = _canonical()
    entry = module.entries[0]
    with pytest.raises(DirectGLSLError, match="unsupported TypedIR capability profile"):
        compile_ir_kernel_direct(module, entry)
    with pytest.raises(IRAdapterError, match="rejects Compact-v1 capability"):
        compile_ir_kernel(module, entry)


def test_compact_lowering_rejects_direct_syntax_laundering() -> None:
    canonical = parse_compact_v1(SOURCE, source_id="compact/canonical.rfrk")
    forged_values = (
        replace(canonical, source_id="compact/../escape.rfrk"),
        replace(canonical, fields=tuple(reversed(canonical.fields))),
        replace(canonical, fields=(replace(canonical.fields[0], line=0), *canonical.fields[1:])),
        replace(canonical, entries=(replace(canonical.entries[0], line=999),)),
        replace(canonical, entries=(replace(canonical.entries[0], statement=replace(
            canonical.entries[0].statement, line=canonical.entries[0].line)),)),
    )
    for forged in forged_values:
        with pytest.raises(CompactLoweringError):
            lower_compact_module(forged)

    object.__setattr__(canonical, "fields", list(canonical.fields))
    with pytest.raises(CompactLoweringError):
        lower_compact_module(canonical)


def test_compact_validation_and_codegen_are_concurrent_deterministic_and_private() -> None:
    module = _canonical()

    def compile_once(_index: int) -> tuple[tuple[object, ...], str, str]:
        return (validate_module(module), dump_module(module),
                compile_compact_ir_kernel_direct(module, module.entries[0]).glsl_source)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(compile_once, range(32)))
    assert len(set(results)) == 1
    assert CompactSyntax.__module__ == "relativity_kernel_dsl.compact_frontend"
