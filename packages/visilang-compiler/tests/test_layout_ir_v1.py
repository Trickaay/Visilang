from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
import hashlib
import json

import pytest

from relativity_kernel_dsl._ir_model import (
    EntryId,
    ResourceId,
    SymbolId,
)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import dump_module, lower_module, validate_module
from relativity_kernel_dsl.layout_ir_v1 import (
    EntryParameterExtentV1,
    FieldBundleV1,
    IndexDomainV1,
    LayoutIRModuleV1,
    StandaloneFieldV1,
    StaticExtentV1,
    dump_layout_ir_v1,
    validate_layout_ir_v1,
)


SOURCE = """\
field src: vec3[]
field dst: vec4[]
field count_field: i32[]
kernel vector(n: i32, offset: vec3):
    for i in range(n):
        dst[i] = vec4(src[i] + offset, 1.0)
"""


def typed_ir():
    module = lower_module(parse(SOURCE), source_id="layout_slice1.rfrk")
    assert validate_module(module) == ()
    return module


def valid_layout(ir=None):
    ir = typed_ir() if ir is None else ir
    digest = hashlib.sha256(dump_module(ir).encode("utf-8")).hexdigest()
    domain = IndexDomainV1("particles", EntryParameterExtentV1(EntryId("e0"), SymbolId("s0")), 2**31 - 1)
    return LayoutIRModuleV1(
        "relativity.layout-ir/v1",
        digest,
        (domain,),
        (FieldBundleV1("particle_io", "particles", (("position", ResourceId("r0")), ("output", ResourceId("r1")))),),
        (StandaloneFieldV1(ResourceId("r2"), "particles"),),
        (),
    )


def codes(layout, ir=None):
    return tuple(item.code for item in validate_layout_ir_v1(layout, typed_ir() if ir is None else ir))


def test_slice1_sidecar_is_immutable_canonical_and_preserves_typed_ir_bytes_exactly():
    ir = typed_ir()
    before = dump_module(ir)
    before_hash = hashlib.sha256(before.encode("utf-8")).hexdigest()
    layout = valid_layout(ir)

    assert validate_layout_ir_v1(layout, ir) == ()
    assert dump_module(ir) == before
    assert hashlib.sha256(dump_module(ir).encode("utf-8")).hexdigest() == before_hash
    with pytest.raises(FrozenInstanceError):
        layout.schema = "changed"
    with pytest.raises((AttributeError, TypeError)):
        layout.domains.append(layout.domains[0])

    dumped = dump_layout_ir_v1(layout, ir)
    assert dumped == (
        '{"bundles":[{"domain_id":"particles","id":"particle_io","kind":"FieldBundleV1",'
        '"members":[["position",{"kind":"ResourceId","value":"r0"}],["output",'
        '{"kind":"ResourceId","value":"r1"}]]}],"domains":[{"extent_source":{"entry_id":'
        '{"kind":"EntryId","value":"e0"},"kind":"EntryParameterExtentV1","parameter_id":'
        '{"kind":"SymbolId","value":"s0"}},"id":"particles","kind":"IndexDomainV1",'
        '"upper_bound":2147483647}],"hierarchy_schemas":[],"kind":"LayoutIRModuleV1",'
        '"schema":"relativity.layout-ir/v1","standalone_fields":[{"domain_id":"particles",'
        '"kind":"StandaloneFieldV1","resource_id":{"kind":"ResourceId","value":"r2"}}],'
        f'"typed_ir_sha256":"{before_hash}"}}\n'
    )
    assert json.loads(dumped)["typed_ir_sha256"] == before_hash
    assert dumped.endswith("\n") and not dumped.endswith("\n\n") and "\r" not in dumped
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert set(pool.map(lambda _: dump_layout_ir_v1(layout, ir), range(64))) == {dumped}


@pytest.mark.parametrize("attack", [
    "wrong_root", "mutable_collection", "aliased_record", "cycle", "custom", "throwing",
    "bool_upper", "bad_schema", "nonempty_hierarchy", "bad_member_name", "duplicate_member_name",
])
def test_slice1_malformed_or_nonimmutable_sidecar_fails_closed_as_lay001(attack):
    layout = valid_layout()
    if attack == "wrong_root":
        bad = object()
    elif attack == "mutable_collection":
        bad = layout
        object.__setattr__(bad, "domains", list(bad.domains))
    elif attack == "aliased_record":
        member = layout.bundles[0].members[0]
        bad = replace(layout, bundles=(replace(layout.bundles[0], members=(member, member)),), standalone_fields=())
    elif attack == "cycle":
        bad = layout
        object.__setattr__(bad.domains[0], "extent_source", bad.domains[0])
    elif attack == "custom":
        bad = replace(layout, typed_ir_sha256=object())
    elif attack == "throwing":
        class Throwing:
            def __getattribute__(self, name):
                raise RuntimeError("boom")
        bad = replace(layout, typed_ir_sha256=Throwing())
    elif attack == "bool_upper":
        bad = replace(layout, domains=(replace(layout.domains[0], upper_bound=True),))
    elif attack == "bad_schema":
        bad = replace(layout, schema="relativity.layout-ir/v2")
    elif attack == "nonempty_hierarchy":
        bad = replace(layout, hierarchy_schemas=(object(),))
    elif attack == "bad_member_name":
        bad = replace(layout, bundles=(replace(layout.bundles[0], members=(("bad\x00name", ResourceId("r0")), ("output", ResourceId("r1")))),))
    else:
        bad = replace(layout, bundles=(replace(layout.bundles[0], members=(("same", ResourceId("r0")), ("same", ResourceId("r1")))),))
    assert codes(bad)[0] == "LAY001"


def test_slice1_hash_mismatch_is_lay002_and_dump_refuses_it():
    ir = typed_ir()
    bad = replace(valid_layout(ir), typed_ir_sha256="0" * 64)
    assert codes(bad, ir) == ("LAY002",)
    with pytest.raises(ValueError, match="LAY002"):
        dump_layout_ir_v1(bad, ir)


@pytest.mark.parametrize("attack", [
    "unknown", "missing", "nonfield", "duplicate_bundle_resource",
    "duplicate_standalone", "duplicate_assignment",
])
def test_slice1_resource_selection_errors_are_lay003(attack):
    ir = typed_ir()
    layout = valid_layout(ir)
    if attack == "unknown":
        bad = replace(layout, standalone_fields=(StandaloneFieldV1(ResourceId("r99"), "particles"),))
    elif attack == "missing":
        bad = replace(layout, standalone_fields=())
    elif attack == "nonfield":
        fold_ir = lower_module(parse(
            "field values: f32[]\nkernel k(n: i32):\n    fold total: f32 = 0.0\n"
            "    for i in range(n):\n        total += values[i]\n"), source_id="fold.rfrk")
        digest = hashlib.sha256(dump_module(fold_ir).encode()).hexdigest()
        domain = IndexDomainV1("d", StaticExtentV1(1), 1)
        bad = LayoutIRModuleV1(
            "relativity.layout-ir/v1", digest, (domain,), (),
            (StandaloneFieldV1(fold_ir.resources[0].id, "d"),
             StandaloneFieldV1(fold_ir.resources[1].id, "d")), ())
        assert set(codes(bad, fold_ir)) == {"LAY003"}
        return
    elif attack == "duplicate_bundle_resource":
        bad = replace(layout, bundles=(replace(layout.bundles[0], members=(("a", ResourceId("r0")), ("b", ResourceId("r0")))),), standalone_fields=(StandaloneFieldV1(ResourceId("r2"), "particles"),))
    elif attack == "duplicate_standalone":
        bad = replace(layout, standalone_fields=(layout.standalone_fields[0],
                      StandaloneFieldV1(ResourceId("r2"), "particles")))
    else:
        bad = replace(layout, standalone_fields=layout.standalone_fields + (StandaloneFieldV1(ResourceId("r0"), "particles"),))
    assert "LAY003" in codes(bad, ir)


@pytest.mark.parametrize("attack", [
    "unknown_domain", "duplicate_domain", "bad_domain_id", "static_negative", "static_over_u64",
    "static_over_bound", "entry_upper_too_large", "entry_unknown", "parameter_unknown", "parameter_wrong_entry",
    "parameter_not_i32", "unsupported_bool_field",
])
def test_slice1_closed_domains_and_field_types_are_lay004(attack):
    ir = typed_ir()
    layout = valid_layout(ir)
    domain = layout.domains[0]
    if attack == "unknown_domain":
        bad = replace(layout, standalone_fields=(StandaloneFieldV1(ResourceId("r2"), "missing"),))
    elif attack == "duplicate_domain":
        bad = replace(layout, domains=(domain, IndexDomainV1(
            "particles", EntryParameterExtentV1(EntryId("e0"), SymbolId("s0")), 2**31 - 1)))
    elif attack == "bad_domain_id":
        bad = replace(layout, domains=(replace(domain, id=""),))
    elif attack == "static_negative":
        bad = replace(layout, domains=(replace(domain, extent_source=StaticExtentV1(-1)),))
    elif attack == "static_over_u64":
        bad = replace(layout, domains=(replace(domain, extent_source=StaticExtentV1(2**64), upper_bound=2**64 - 1),))
    elif attack == "static_over_bound":
        bad = replace(layout, domains=(replace(domain, extent_source=StaticExtentV1(2), upper_bound=1),))
    elif attack == "entry_upper_too_large":
        bad = replace(layout, domains=(replace(domain, upper_bound=2**31),))
    elif attack == "entry_unknown":
        bad = replace(layout, domains=(replace(domain, extent_source=EntryParameterExtentV1(EntryId("e9"), SymbolId("s0"))),))
    elif attack == "parameter_unknown":
        bad = replace(layout, domains=(replace(domain, extent_source=EntryParameterExtentV1(EntryId("e0"), SymbolId("s99"))),))
    elif attack == "parameter_wrong_entry":
        two_entries = lower_module(parse(SOURCE + "\nkernel other(m: i32):\n    for j in range(m):\n        dst[j] = vec4(src[j], 1.0)\n"), source_id="two.rfrk")
        digest = hashlib.sha256(dump_module(two_entries).encode()).hexdigest()
        base = replace(valid_layout(two_entries), typed_ir_sha256=digest)
        bad = replace(base, domains=(replace(base.domains[0], extent_source=EntryParameterExtentV1(EntryId("e1"), SymbolId("s0"))),))
        assert codes(bad, two_entries) == ("LAY004",)
        return
    elif attack == "parameter_not_i32":
        bad = replace(layout, domains=(replace(domain, extent_source=EntryParameterExtentV1(EntryId("e0"), SymbolId("s1"))),))
    else:
        from relativity_kernel_dsl._ir_model import BOOL, buffer_type
        bool_ir = replace(ir, resources=(replace(ir.resources[0], type=buffer_type(BOOL)),) + ir.resources[1:])
        # TypedIR rejects the forged bool FIELD before LayoutIR can inherit it.
        digest = hashlib.sha256(b"invalid typed ir").hexdigest()
        bad = LayoutIRModuleV1("relativity.layout-ir/v1", digest,
                               layout.domains, layout.bundles, layout.standalone_fields, ())
        assert validate_module(bool_ir)
        assert codes(bad, bool_ir) == ("LAY004",)
        return
    assert "LAY004" in codes(bad, ir)


def test_slice1_requires_an_exact_separately_validated_typed_ir_module():
    layout = valid_layout()
    assert codes(layout, object()) == ("LAY004",)
    ir = typed_ir()
    object.__setattr__(ir, "resources", list(ir.resources))
    assert validate_module(ir)
    assert codes(layout, ir) == ("LAY004",)
