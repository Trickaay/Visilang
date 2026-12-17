from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from relativity_kernel_dsl._ir_model import Origin as SharedOrigin
from relativity_kernel_dsl.segmented_reduce_contract_ir import (
    AccessMode,
    DispatchPolicy,
    EffectV1,
    EmptyPolicy,
    Layout,
    Operator,
    Order,
    ScalarType,
    Scope,
    SegmentedReduceLoweringError,
    SegmentedReduceModuleV1,
    Stage,
    dump_segmented_reduce_module_v1,
    lower_segmented_reduce_module_v1,
)
from relativity_kernel_dsl.segmented_reduce_frontend import (
    SegmentedReduceField,
    parse_segmented_reduce_v1,
)


SOURCE = """\
field contributions: f64[]
field segment_offsets: u32[]
field segment_sums: f64[]

kernel fmm_segmented_sum_v1(value_count: u32, segment_count: u32):
    segmented_reduce input=contributions offsets=segment_offsets output=segment_sums value_count=value_count segment_count=segment_count type=f64 operator=add identity=0.0 layout=csr_offsets scope=dispatch order=source empty=identity
"""
SOURCE_ID = "segmented-reduce/canonical-v1.rfrk"


def _canonical() -> SegmentedReduceModuleV1:
    return lower_segmented_reduce_module_v1(parse_segmented_reduce_v1(SOURCE, source_id=SOURCE_ID))


def _entry(module: SegmentedReduceModuleV1, **changes: object) -> SegmentedReduceModuleV1:
    return replace(module, entries=(replace(module.entries[0], **changes),))


def _region(module: SegmentedReduceModuleV1, **changes: object) -> SegmentedReduceModuleV1:
    entry = module.entries[0]
    return replace(module, entries=(replace(entry, body=(replace(entry.body[0], **changes),)),))


def _attack(name: str) -> SegmentedReduceModuleV1:
    module = _canonical()
    entry = module.entries[0]
    region = entry.body[0]
    r0, r1, r2 = module.resources
    s0, s1 = entry.parameters
    effects = region.effects

    if name == "profile": return replace(module, profile=("poc0", "other"))
    if name == "profile-list": object.__setattr__(module, "profile", list(module.profile)); return module
    if name == "resource-count": return replace(module, resources=module.resources[:2])
    if name == "resource-types": return replace(module, resources=(replace(r0, element_type=ScalarType.U32), r1, r2))
    if name == "resource-roles": return _region(module, offsets_resource="r0")
    if name == "resource-order": return replace(module, resources=(r1, r0, r2))
    if name == "resource-ids": return replace(module, resources=(r0, replace(r1, id="r0"), r2))
    if name == "resource-rank": return replace(module, resources=(replace(r0, rank=2), r1, r2))
    if name == "value-ref": return _region(module, value_count=replace(region.value_count, symbol_id="s1"))
    if name == "segment-ref": return _region(module, segment_count=replace(region.segment_count, symbol_id="s0"))
    if name == "ref-type": return _region(module, value_count=replace(region.value_count, type=ScalarType.F64))
    if name == "parameters": return _entry(module, parameters=(s1, s0))
    if name == "protocol-policy": return _entry(module, protocol=replace(entry.protocol, policy="fixed_one_workgroup"))
    if name == "protocol-dispatch": return _entry(module, protocol=replace(entry.protocol, dispatch_symbol="s0"))
    if name == "protocol-shape": return _entry(module, protocol=replace(entry.protocol, local_size=(32, 1, 1)))
    if name == "value-type": return _region(module, value_type=ScalarType.U32)
    if name == "operator": return _region(module, operator="add")
    if name == "identity": return _region(module, identity="-0.0")
    if name == "layout": return _region(module, layout="csr_offsets")
    if name == "scope": return _region(module, scope="dispatch")
    if name == "order": return _region(module, order="source")
    if name == "empty": return _region(module, empty="identity")
    if name == "effects-mode": return _region(module, effects=(EffectV1("r0", AccessMode.WRITE), *effects[1:]))
    if name == "effects-order": return _region(module, effects=tuple(reversed(effects)))
    if name == "entry-effects": return _entry(module, effects=())
    if name == "semantic-order": return _region(module, resource_order=("r1", "r0", "r2"))
    if name == "entry-order": return _entry(module, resource_order=("r1", "r0", "r2"))
    if name == "csr-declaration-name": return replace(module, resources=(r0, replace(r1, name="offsets"), r2))
    if name == "extra-entry": return replace(module, entries=(entry, replace(entry, id="e1")))
    if name == "extra-region": return _entry(module, body=(region, replace(region, id="n3")))
    if name == "stage": return _entry(module, stage="compute")
    if name == "node-id-duplicate": return _region(module, value_count=replace(region.value_count, id="n0"))
    if name == "node-id-gap": return _region(module, segment_count=replace(region.segment_count, id="n3"))
    if name == "scope-id": return _region(module, scope_id="q1")
    if name == "origin-kind": return replace(module, origin=replace(module.origin, kind="generated"))
    if name == "origin-source": return replace(module, origin=replace(module.origin, source_id="other.rfrk"))
    if name == "origin-line": return replace(module, origin=replace(module.origin, line=2))
    if name == "origin-column": return replace(module, origin=replace(module.origin, column=1))
    if name == "source-id": return replace(module, source_id="../escape.rfrk")
    if name == "mutable": object.__setattr__(module, "resources", list(module.resources)); return module
    if name == "subclass":
        class Subclass(SegmentedReduceModuleV1): pass
        return Subclass(module.profile, module.source_id, module.origin, module.scopes, module.resources, module.entries)
    if name == "cycle": object.__setattr__(module, "origin", module); return module
    if name == "shared-object": object.__setattr__(module, "origin", SharedOrigin("source", SOURCE_ID, 1, None)); return module
    if name == "backend-object": object.__setattr__(module, "origin", RuntimeError("backend")); return module
    if name == "throwing":
        class Throwing:
            def __getattribute__(self, _name: str) -> object: raise RuntimeError("boom")
        object.__setattr__(module, "origin", Throwing()); return module
    raise AssertionError(name)


ATTACKS = (
    "profile", "profile-list", "resource-count", "resource-types", "resource-roles", "resource-order",
    "resource-ids", "resource-rank", "value-ref", "segment-ref", "ref-type", "parameters",
    "protocol-policy", "protocol-dispatch", "protocol-shape", "value-type", "operator", "identity",
    "layout", "scope", "order", "empty", "effects-mode", "effects-order", "entry-effects",
    "semantic-order", "entry-order", "csr-declaration-name", "extra-entry", "extra-region", "stage",
    "node-id-duplicate", "node-id-gap", "scope-id", "origin-kind", "origin-source", "origin-line",
    "origin-column", "source-id", "mutable", "subclass", "cycle", "shared-object", "backend-object",
    "throwing",
)


@pytest.mark.parametrize("name", ATTACKS)
def test_profile_local_dump_rejects_hostile_candidate_ir_before_consumption(name: str) -> None:
    forged = _attack(name)
    for _ in range(2):
        with pytest.raises(SegmentedReduceLoweringError, match="invalid SegmentedReduce-v1 candidate IR"):
            dump_segmented_reduce_module_v1(forged)


def test_validator_recomputes_entry_and_region_summaries_independently() -> None:
    module = _canonical()
    forged_effects = (
        EffectV1("r1", AccessMode.READ), EffectV1("r0", AccessMode.READ), EffectV1("r2", AccessMode.WRITE)
    )
    forged_region = replace(module.entries[0].body[0], effects=forged_effects,
                            resource_order=("r1", "r0", "r2"), input_resource="r1", offsets_resource="r0")
    forged_entry = replace(module.entries[0], body=(forged_region,), effects=forged_effects,
                           resource_order=("r1", "r0", "r2"))
    forged = replace(module, resources=(module.resources[1], module.resources[0], module.resources[2]),
                     entries=(forged_entry,))
    with pytest.raises(SegmentedReduceLoweringError, match="invalid SegmentedReduce-v1 candidate IR"):
        dump_segmented_reduce_module_v1(forged)


def test_lowering_rejects_constructor_laundered_syntax() -> None:
    canonical = parse_segmented_reduce_v1(SOURCE, source_id=SOURCE_ID)
    attacks = (
        replace(canonical, source_id="../escape.rfrk"),
        replace(canonical, profile=("poc0", "other")),
        replace(canonical, fields=tuple(reversed(canonical.fields))),
        replace(canonical, fields=(SegmentedReduceField("contributions", "f64[]", 0), *canonical.fields[1:])),
        replace(canonical, entries=(replace(canonical.entries[0], line=999),)),
        replace(canonical, entries=(replace(canonical.entries[0], statement=replace(canonical.entries[0].statement, line=5)),)),
    )
    for forged in attacks:
        with pytest.raises(SegmentedReduceLoweringError):
            lower_segmented_reduce_module_v1(forged)
    object.__setattr__(canonical, "fields", list(canonical.fields))
    with pytest.raises(SegmentedReduceLoweringError):
        lower_segmented_reduce_module_v1(canonical)


def test_validation_and_dump_are_concurrent_deterministic() -> None:
    canonical = _canonical()
    forged = _attack("effects-order")

    def once(_index: int) -> tuple[str, str]:
        good = dump_segmented_reduce_module_v1(canonical)
        with pytest.raises(SegmentedReduceLoweringError) as caught:
            dump_segmented_reduce_module_v1(forged)
        return good, str(caught.value)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(once, range(64)))
    assert len(set(results)) == 1
    assert ScalarType.F64 is not ScalarType.U32
