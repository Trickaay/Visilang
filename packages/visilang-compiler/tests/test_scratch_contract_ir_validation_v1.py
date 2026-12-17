from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from relativity_kernel_dsl._ir_codegen_glsl import DirectGLSLError
from relativity_kernel_dsl._ir_model import Origin as SharedOrigin
from relativity_kernel_dsl.scratch_contract_frontend_v1 import (
    CANONICAL_SCRATCH_SOURCE_V1,
    ScratchFieldV1,
    parse_scratch_contract_v1,
)
from relativity_kernel_dsl.scratch_contract_ir_v1 import (
    AccessMode,
    ScratchAccessMode,
    ScratchLoweringErrorV1,
    ScratchModuleV1,
    dump_scratch_module_v1,
    lower_scratch_module_v1,
    validate_scratch_module_v1,
)


SOURCE_ID = "scratch/canonical-v1.rfrk"


def _canonical() -> ScratchModuleV1:
    syntax = parse_scratch_contract_v1(CANONICAL_SCRATCH_SOURCE_V1, source_id=SOURCE_ID)
    return lower_scratch_module_v1(syntax)


def _entry(module: ScratchModuleV1, **changes: object) -> ScratchModuleV1:
    return replace(module, entries=(replace(module.entries[0], **changes),))


def _region(module: ScratchModuleV1, **changes: object) -> ScratchModuleV1:
    entry = module.entries[0]
    return replace(module, entries=(replace(entry, body=(replace(entry.body[0], **changes),)),))


def _scratch(module: ScratchModuleV1, **changes: object) -> ScratchModuleV1:
    return replace(module, scratch=(replace(module.scratch[0], **changes),))


def _attack_3a(name: str) -> ScratchModuleV1:
    module = _canonical()
    scope = module.scopes[0]
    r0, r1 = module.resources
    scratch = module.scratch[0]
    entry = module.entries[0]
    region = entry.body[0]
    s0, s1, s2 = entry.parameters

    if name == "profile": return replace(module, profile=("poc0", "other"))
    if name == "profile-mutable": object.__setattr__(module, "profile", list(module.profile)); return module
    if name == "scope-count": return replace(module, scopes=())
    if name == "scope-id": return replace(module, scopes=(replace(scope, id="q1"),))
    if name == "scope-parent": return replace(module, scopes=(replace(scope, parent="q0"),))
    if name == "resource-count": return replace(module, resources=(r0,))
    if name == "resource-order": return replace(module, resources=(r1, r0))
    if name == "resource-id": return replace(module, resources=(r0, replace(r1, id="r0")))
    if name == "resource-name": return replace(module, resources=(replace(r0, name="output"), r1))
    if name == "resource-type": return replace(module, resources=(replace(r0, element_type="u32"), r1))
    if name == "resource-rank": return replace(module, resources=(replace(r0, rank=2), r1))
    if name == "resource-binding": return replace(module, resources=(replace(r0, binding=1), r1))
    if name == "scratch-count": return replace(module, scratch=())
    if name == "scratch-id": return _scratch(module, id="r2")
    if name == "scratch-name": return _scratch(module, name="shared_bins")
    if name == "scratch-type": return _scratch(module, element_type="u32")
    if name == "scratch-rank": return _scratch(module, rank=2)
    if name == "scratch-extent": return _scratch(module, extent=255)
    if name == "scratch-bytes": return _scratch(module, byte_length=1023)
    if name == "scratch-alignment": return _scratch(module, element_alignment=8)
    if name == "scratch-scope": return _scratch(module, scope_id="q1")
    if name == "scratch-address-space":
        return _scratch(module, address_space="private") if hasattr(scratch, "address_space") else module
    if name == "scratch-lifetime":
        return _scratch(module, lifetime="dispatch") if hasattr(scratch, "lifetime") else module
    if name == "scratch-init": return _scratch(module, initialization="zeroed")
    if name == "scratch-access": return _scratch(module, access=ScratchAccessMode.WRITE)
    if name == "scratch-binding": return _scratch(module, binding=2)
    if name == "scratch-allocation": return _scratch(module, allocation_id="a0")
    if name == "parameter-order": return _entry(module, parameters=(s1, s0, s2))
    if name == "parameter-id": return _entry(module, parameters=(replace(s0, id="s1"), s1, s2))
    if name == "parameter-type": return _entry(module, parameters=(replace(s0, type="u32"), s1, s2))
    if name == "entry-id": return _entry(module, id="e1")
    if name == "entry-stage": return _entry(module, stage="compute")
    if name == "region-id": return _region(module, id="n1")
    if name == "region-role": return _region(module, hist_resource="r1")
    if name == "external-effect-mode":
        effects = (replace(region.external_effects[0], mode=AccessMode.READ), region.external_effects[1])
        return _region(module, external_effects=effects)
    if name == "external-effect-order": return _region(module, external_effects=tuple(reversed(region.external_effects)))
    if name == "external-summary": return _entry(module, external_effects=())
    if name == "external-order": return _region(module, external_order=("r1", "r0"))
    if name == "binding-order": return _entry(module, binding_order=("r1", "r0"))
    if name == "scratch-effect-mode":
        effects = (replace(region.scratch_effects[0], mode=ScratchAccessMode.READ), region.scratch_effects[1])
        return _region(module, scratch_effects=effects)
    if name == "scratch-effect-order": return _region(module, scratch_effects=tuple(reversed(region.scratch_effects)))
    if name == "scratch-summary": return _entry(module, scratch_effects=())
    if name == "scratch-order": return _region(module, scratch_order=("t0",))
    if name == "entry-scratch-order": return _entry(module, scratch_order=("t0",))
    if name == "cross-domain-resource": return _region(module, hist_resource="t0")
    if name == "cross-domain-scratch": return _region(module, scratch_id="r0")
    if name == "local-size": return _entry(module, protocol=replace(entry.protocol, local_size=(32, 1, 1)))
    if name == "workgroups": return _entry(module, protocol=replace(entry.protocol, workgroups=(2, 1, 1)))
    if name == "active-invocation": return _entry(module, protocol=replace(entry.protocol, active_invocation=(1, 0, 0)))
    if name == "barrier": return _entry(module, protocol=replace(entry.protocol, uses_barrier=True))
    if name == "atomic": return _entry(module, protocol=replace(entry.protocol, uses_atomic=True))
    if name == "origin-kind": return replace(module, origin=replace(module.origin, kind="synthetic"))
    if name == "origin-source": return replace(module, origin=replace(module.origin, source_id="other.rfrk"))
    if name == "origin-line": return replace(module, origin=replace(module.origin, line=2))
    if name == "origin-column": return replace(module, origin=replace(module.origin, column=1))
    if name == "source-id": return replace(module, source_id="../escape.rfrk")
    if name == "mutable": object.__setattr__(module, "resources", list(module.resources)); return module
    if name == "subclass":
        class Subclass(ScratchModuleV1): pass
        return Subclass(module.profile, module.source_id, module.origin, module.scopes, module.resources,
                        module.scratch, module.entries)
    if name == "cycle": object.__setattr__(module, "origin", module); return module
    if name == "shared-object": object.__setattr__(module, "origin", SharedOrigin("source", SOURCE_ID, 1, None)); return module
    if name == "backend-object": object.__setattr__(module, "origin", DirectGLSLError("backend")); return module
    if name == "throwing":
        class Throwing:
            def __getattribute__(self, _name: str) -> object: raise RuntimeError("boom")
        object.__setattr__(module, "origin", Throwing()); return module
    raise AssertionError(name)


ATTACKS_3A = (
    "profile", "profile-mutable", "scope-count", "scope-id", "scope-parent", "resource-count",
    "resource-order", "resource-id", "resource-name", "resource-type", "resource-rank",
    "resource-binding", "scratch-count", "scratch-id", "scratch-name", "scratch-type",
    "scratch-rank", "scratch-extent", "scratch-bytes", "scratch-alignment", "scratch-scope",
    "scratch-address-space", "scratch-lifetime", "scratch-init", "scratch-access",
    "scratch-binding", "scratch-allocation", "parameter-order", "parameter-id", "parameter-type",
    "entry-id", "entry-stage", "region-id", "region-role", "external-effect-mode",
    "external-effect-order", "external-summary", "external-order", "binding-order",
    "scratch-effect-mode", "scratch-effect-order", "scratch-summary", "scratch-order",
    "entry-scratch-order", "cross-domain-resource", "cross-domain-scratch", "local-size",
    "workgroups", "active-invocation", "barrier", "atomic", "origin-kind", "origin-source",
    "origin-line", "origin-column", "source-id", "mutable", "subclass", "cycle",
    "shared-object", "backend-object", "throwing",
)


@pytest.mark.parametrize("name", ATTACKS_3A)
def test_dump_rejects_hostile_scratch_ir_before_consumption(name: str) -> None:
    forged = _attack_3a(name)
    for consumer in (validate_scratch_module_v1, dump_scratch_module_v1):
        for _ in range(2):
            with pytest.raises(ScratchLoweringErrorV1, match="invalid Scratch-v1 candidate IR"):
                consumer(forged)


def test_scratch_representation_has_exact_workgroup_address_space_and_workgroup_lifetime() -> None:
    scratch = _canonical().scratch[0]
    assert scratch.address_space.value == "workgroup"
    assert scratch.lifetime.value == "workgroup_execution"


def test_validator_independently_rejects_coherently_forged_roles_effects_and_orders() -> None:
    module = _canonical()
    entry = module.entries[0]
    region = entry.body[0]
    external = tuple(reversed(region.external_effects))
    changed_region = replace(region, hist_resource="r1", morton_resource="r0",
                             external_effects=external, external_order=("r1", "r0"))
    changed_entry = replace(entry, body=(changed_region,), external_effects=external,
                            binding_order=("r1", "r0"))
    forged = replace(module, resources=tuple(reversed(module.resources)), entries=(changed_entry,))
    with pytest.raises(ScratchLoweringErrorV1, match="invalid Scratch-v1 candidate IR"):
        dump_scratch_module_v1(forged)


def test_lowering_rejects_constructor_laundering_fail_closed() -> None:
    syntax = parse_scratch_contract_v1(CANONICAL_SCRATCH_SOURCE_V1, source_id=SOURCE_ID)
    attacks = (
        replace(syntax, source_id="../escape.rfrk"),
        replace(syntax, profile=("poc0", "other")),
        replace(syntax, fields=tuple(reversed(syntax.fields))),
        replace(syntax, fields=(ScratchFieldV1("hist", "u32[]", 1, syntax.fields[0].origin), syntax.fields[1])),
        replace(syntax, entries=(replace(syntax.entries[0], origin=replace(syntax.entries[0].origin, line=99)),)),
    )
    for forged in attacks:
        with pytest.raises(ScratchLoweringErrorV1):
            lower_scratch_module_v1(forged)
    object.__setattr__(syntax, "fields", list(syntax.fields))
    with pytest.raises(ScratchLoweringErrorV1):
        lower_scratch_module_v1(syntax)


def test_validation_and_dump_are_concurrent_deterministic() -> None:
    canonical = _canonical()
    forged = _attack_3a("external-effect-order")

    def once(_index: int) -> tuple[str, str]:
        good = dump_scratch_module_v1(canonical)
        with pytest.raises(ScratchLoweringErrorV1) as caught:
            dump_scratch_module_v1(forged)
        return good, str(caught.value)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = tuple(pool.map(once, range(64)))
    assert len(set(results)) == 1


def _attack_3b(name: str) -> ScratchModuleV1:
    module = _canonical()
    entry = module.entries[0]
    region = entry.body[0]
    if not hasattr(region, "operations"):
        return module
    operations = region.operations
    initializers = operations[:256]
    histogram = operations[256]
    copy = operations[257]

    if name == "missing-initialization": changed = initializers[:-1] + operations[256:]
    elif name == "duplicate-initialization": changed = initializers + (replace(initializers[-1], id="n257"),) + operations[256:]
    elif name == "conditional-initialization": changed = (replace(initializers[0], conditional=True), *operations[1:])
    elif name == "uncertain-initialization": changed = (replace(initializers[0], definite=False), *operations[1:])
    elif name == "scratch-read-during-initialization": changed = (replace(initializers[0], reads_scratch=True), *operations[1:])
    elif name == "scratch-read-before-complete-initialization": changed = (*initializers[:-1], histogram, initializers[-1], copy)
    elif name == "index-negative": changed = (replace(initializers[0], index=-1), *operations[1:])
    elif name == "index-256": changed = (*initializers[:-1], replace(initializers[-1], index=256), *operations[256:])
    elif name == "index-signed": changed = (*initializers, replace(histogram, index_signed=True), copy)
    elif name == "index-unproven": changed = (*initializers, replace(histogram, index_proof="unknown"), copy)
    elif name == "index-lower-oob": changed = (*initializers, replace(histogram, index_lower=-1), copy)
    elif name == "index-upper-oob": changed = (*initializers, replace(histogram, index_upper=256), copy)
    elif name == "scratch-lane-1": changed = (replace(initializers[0], invocation=(1, 0, 0)), *operations[1:])
    elif name == "external-lane-63": changed = (*initializers, histogram, replace(copy, invocation=(63, 0, 0)))
    elif name == "n0-skips-initialization":
        return _region(module, initialization_independent_of_n=False)
    elif name == "inserted-helper": changed = (*operations, object())
    elif name == "barrier": return _entry(module, protocol=replace(entry.protocol, uses_barrier=True))
    elif name == "atomic": return _entry(module, protocol=replace(entry.protocol, uses_atomic=True))
    elif name == "subgroup":
        return _entry(module, protocol=replace(entry.protocol, uses_subgroup=True)) if hasattr(entry.protocol, "uses_subgroup") else module
    else: raise AssertionError(name)
    return _region(module, operations=tuple(changed))


ATTACKS_3B = (
    "missing-initialization", "duplicate-initialization", "conditional-initialization",
    "uncertain-initialization", "scratch-read-during-initialization",
    "scratch-read-before-complete-initialization", "index-negative", "index-256",
    "index-signed", "index-unproven", "index-lower-oob", "index-upper-oob",
    "scratch-lane-1", "external-lane-63", "n0-skips-initialization", "inserted-helper",
    "barrier", "atomic", "subgroup",
)


def test_canonical_operations_prove_invocation_zero_definite_initialization_then_histogram_then_copy() -> None:
    region = _canonical().entries[0].body[0]
    assert region.initialization_independent_of_n is True
    assert type(region.operations) is tuple and len(region.operations) == 258
    initializers = region.operations[:256]
    histogram, copy = region.operations[256:]
    assert tuple(operation.id for operation in region.operations) == tuple(f"n{index}" for index in range(1, 259))
    assert all(type(operation).__name__ == "ScratchInitializeElementV1" for operation in initializers)
    assert tuple(operation.index for operation in initializers) == tuple(range(256))
    assert all((operation.invocation, operation.value, operation.conditional, operation.definite,
                operation.reads_scratch) == ((0, 0, 0), 0, False, True, False)
               for operation in initializers)
    assert type(histogram).__name__ == "SourceOrderHistogramLoopV1"
    assert (histogram.invocation, histogram.morton_resource, histogram.scratch_id,
            histogram.n_symbol, histogram.shift_symbol, histogram.index_proof.value,
            histogram.index_signed, histogram.index_lower, histogram.index_upper,
            histogram.requires_complete_initialization) == (
        (0, 0, 0), "r1", "t0", "s1", "s2", "masked_u8_unsigned", False, 0, 255, True
    )
    assert type(copy).__name__ == "CopyAllScratchBinsV1"
    assert (copy.invocation, copy.scratch_id, copy.hist_resource, copy.extent,
            copy.requires_complete_initialization) == ((0, 0, 0), "t0", "r0", 256, True)
    assert all(operation.invocation == (0, 0, 0) for operation in region.operations)


@pytest.mark.parametrize("name", ATTACKS_3B)
def test_definite_initialization_lane_and_forbidden_operation_attacks_fail_closed(name: str) -> None:
    forged = _attack_3b(name)
    with pytest.raises(ScratchLoweringErrorV1, match="invalid Scratch-v1 candidate IR"):
        dump_scratch_module_v1(forged)
