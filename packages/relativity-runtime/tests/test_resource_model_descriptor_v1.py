"""ResourceModel-v1 recording contract Slice 1: logical descriptors only."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, is_dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.resource_model_v1 import (
    AccessCapabilityV1,
    DeclarationOriginV1,
    DTypeV1,
    LayoutV1,
    LifetimeV1,
    LogicalResourceDescriptorV1,
    MemoryDomainV1,
    ProvenanceReferenceV1,
    RESOURCE_MODEL_DIAGNOSTIC_CODES_V1,
    ResourceModelDiagnosticV1,
    ResourceModelValidationErrorV1,
    U64_MAX,
    dump_logical_resource_descriptor_v1,
)


def _descriptor(**changes: object) -> LogicalResourceDescriptorV1:
    values: dict[str, object] = {
        "resource_id": "scan.hist",
        "debug_name": "Histogram \N{SNOWMAN}",
        "dtype": DTypeV1.U32,
        "shape": (256,),
        "layout": LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1,
        "access_capability": AccessCapabilityV1.READ_WRITE,
        "permitted_domains": (MemoryDomainV1.HOST, MemoryDomainV1.GPU),
        "lifetime": LifetimeV1.GRAPH,
        "origin": DeclarationOriginV1("dsl", "graphs/radix.rfrk", 7, 3),
        "provenance": ProvenanceReferenceV1("declaration", "radix/digit0/hist"),
    }
    values.update(changes)
    return LogicalResourceDescriptorV1(**values)  # type: ignore[arg-type]


def _assert_code(code: str, call) -> ResourceModelValidationErrorV1:
    with pytest.raises(ResourceModelValidationErrorV1) as caught:
        call()
    assert str(caught.value).startswith(f"{code}:")
    assert caught.value.diagnostic.code == code
    return caught.value


def _record_ids(value: object, active: set[int] | None = None):
    active = set() if active is None else active
    if type(value) is tuple:
        for item in value:
            yield from _record_ids(item, active)
        return
    if not is_dataclass(value):
        return
    identity = id(value)
    assert identity not in active
    active.add(identity)
    yield identity
    for field in fields(value):
        yield from _record_ids(getattr(value, field.name), active)
    active.remove(identity)


def test_diagnostic_vocabulary_is_exact_contiguous_and_constructible():
    expected = tuple(f"RM{number:03d}" for number in range(1, 19))
    assert RESOURCE_MODEL_DIAGNOSTIC_CODES_V1 == expected
    assert tuple(
        ResourceModelDiagnosticV1(code, "probe", "message").code
        for code in expected
    ) == expected



def test_exact_record_fields_are_frozen_slotted_and_recursively_owned():
    descriptor = _descriptor()
    expected = {
        DeclarationOriginV1: ("kind", "source_id", "line", "column"),
        ProvenanceReferenceV1: ("kind", "reference"),
        LogicalResourceDescriptorV1: (
            "resource_id", "debug_name", "dtype", "shape", "layout",
            "access_capability", "permitted_domains", "lifetime", "origin",
            "provenance",
        ),
    }
    for record_type, names in expected.items():
        assert tuple(field.name for field in fields(record_type)) == names
    assert not hasattr(descriptor, "__dict__")
    assert not hasattr(descriptor.origin, "__dict__")
    assert not hasattr(descriptor.provenance, "__dict__")
    identities = tuple(_record_ids(descriptor))
    assert len(identities) == len(set(identities))
    with pytest.raises(FrozenInstanceError):
        descriptor.shape = ()  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        descriptor.origin.line = 8  # type: ignore[misc]


def test_closed_enums_and_dtype_byte_widths_are_exact():
    assert tuple(DTypeV1) == (DTypeV1.U8, DTypeV1.U32, DTypeV1.I32, DTypeV1.F32, DTypeV1.F64)
    assert tuple(member.byte_width for member in DTypeV1) == (1, 4, 4, 4, 8)
    assert tuple(LayoutV1) == (LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1,)
    assert tuple(AccessCapabilityV1) == (
        AccessCapabilityV1.READ, AccessCapabilityV1.WRITE, AccessCapabilityV1.READ_WRITE,
    )
    assert tuple(MemoryDomainV1) == (MemoryDomainV1.HOST, MemoryDomainV1.GPU, MemoryDomainV1.COPY)
    assert tuple(LifetimeV1) == (
        LifetimeV1.TRANSIENT_NODE, LifetimeV1.GRAPH, LifetimeV1.ARENA, LifetimeV1.EXTERNAL,
    )


@pytest.mark.parametrize(
    ("shape", "count", "byte_length"),
    [
        ((), 1, 4),
        ((2, 3, 5), 30, 120),
        ((0,), 0, 0),
        ((9, 0, U64_MAX), 0, 0),
        ((U64_MAX,), U64_MAX, U64_MAX),
    ],
)
def test_checked_derived_element_count_and_logical_bytes(shape, count, byte_length):
    dtype = DTypeV1.U8 if shape == (U64_MAX,) else DTypeV1.U32
    descriptor = _descriptor(shape=shape, dtype=dtype)
    assert descriptor.element_count == count
    assert descriptor.logical_byte_length == byte_length


def test_no_caller_supplied_byte_length_or_physical_state_fields():
    names = tuple(field.name for field in fields(LogicalResourceDescriptorV1))
    forbidden = {
        "byte_length", "logical_byte_length", "element_count", "storage", "visibility",
        "binding", "handle", "allocation_id", "current_state", "last_writer", "residency",
    }
    assert forbidden.isdisjoint(names)
    with pytest.raises(TypeError):
        _descriptor(logical_byte_length=1024)


@pytest.mark.parametrize("resource_id", ["", "bad\x00id"])
def test_rm002_rejects_invalid_stable_identity(resource_id):
    _assert_code("RM002", lambda: _descriptor(resource_id=resource_id))


def test_debug_name_is_an_exact_string_but_may_be_empty():
    assert _descriptor(debug_name="").debug_name == ""
    for value in (None, 7, True):
        _assert_code("RM001", lambda value=value: _descriptor(debug_name=value))


class IntSubclass(int):
    pass


class TupleSubclass(tuple):
    pass


class StringSubclass(str):
    pass


class ThrowingValue:
    def __eq__(self, other):
        raise AssertionError("must not compare hostile values")

    def __iter__(self):
        raise AssertionError("must not iterate hostile values")

    def __str__(self):
        raise AssertionError("must not stringify hostile values")


@pytest.mark.parametrize(
    "shape",
    [
        [1], TupleSubclass((1,)), (True,), (IntSubclass(1),), (-1,), (1.0,), ("1",),
        (U64_MAX + 1,), (ThrowingValue(),),
    ],
)
def test_rm003_rejects_nonexact_or_out_of_range_shape_extents(shape):
    error = _assert_code("RM003", lambda: _descriptor(shape=shape))
    assert "shape" in error.diagnostic.path


@pytest.mark.parametrize("shape", [(U64_MAX, 2), ((U64_MAX // 4) + 1,)])
def test_rm003_rejects_element_product_or_logical_byte_overflow(shape):
    _assert_code("RM003", lambda: _descriptor(shape=shape, dtype=DTypeV1.U32))


def test_zero_extent_short_circuits_product_without_hiding_bad_extents():
    assert _descriptor(shape=(U64_MAX, 0, U64_MAX), dtype=DTypeV1.F64).logical_byte_length == 0
    _assert_code("RM003", lambda: _descriptor(shape=(0, -1)))


@pytest.mark.parametrize("dtype", ["U32", 4, ThrowingValue()])
def test_rm003_rejects_nonexact_dtype(dtype):
    _assert_code("RM003", lambda: _descriptor(dtype=dtype))


@pytest.mark.parametrize("layout", ["DENSE_ROW_MAJOR_CONTIGUOUS_V1", None, ThrowingValue()])
def test_rm004_is_reserved_for_layout_failures_only(layout):
    _assert_code("RM004", lambda: _descriptor(layout=layout))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("resource_id", StringSubclass("id")),
        ("access_capability", "READ"),
        ("lifetime", "GRAPH"),
        ("origin", ("dsl", "x", 1, 1)),
        ("provenance", {"kind": "declaration", "reference": "x"}),
        ("permitted_domains", [MemoryDomainV1.HOST]),
        ("permitted_domains", TupleSubclass((MemoryDomainV1.HOST,))),
        ("permitted_domains", ()),
        ("permitted_domains", (MemoryDomainV1.HOST, MemoryDomainV1.HOST)),
        ("permitted_domains", (MemoryDomainV1.GPU, MemoryDomainV1.HOST)),
        ("permitted_domains", ("HOST",)),
        ("permitted_domains", (ThrowingValue(),)),
    ],
)
def test_rm001_rejects_malformed_exact_types_and_domains(field, value):
    expected = "RM002" if field == "resource_id" else "RM001"
    _assert_code(expected, lambda: _descriptor(**{field: value}))


def test_rm001_rejects_bad_origin_and_provenance_members_without_coercion():
    bad_factories = (
        lambda: DeclarationOriginV1("dsl", "x", True, 1),
        lambda: DeclarationOriginV1("dsl", "x", 1, IntSubclass(1)),
        lambda: DeclarationOriginV1("dsl", "x", 0, 1),
        lambda: DeclarationOriginV1("dsl", "x\x00", 1, None),
        lambda: ProvenanceReferenceV1("", "x"),
        lambda: ProvenanceReferenceV1("declaration", "x\x00"),
        lambda: ProvenanceReferenceV1(ThrowingValue(), "x"),
    )
    for factory in bad_factories:
        _assert_code("RM001", factory)


def test_rm001_rejects_record_subclasses_aliases_cycles_and_mutable_injection():
    class OriginSubclass(DeclarationOriginV1):
        pass

    _assert_code("RM001", lambda: _descriptor(origin=OriginSubclass("dsl", "x", 1, 1)))

    origin = DeclarationOriginV1("dsl", "x", 1, 1)
    object.__setattr__(origin, "source_id", [])
    _assert_code("RM001", lambda: _descriptor(origin=origin))

    cyclic = object.__new__(DeclarationOriginV1)
    object.__setattr__(cyclic, "kind", "dsl")
    object.__setattr__(cyclic, "source_id", cyclic)
    object.__setattr__(cyclic, "line", 1)
    object.__setattr__(cyclic, "column", None)
    _assert_code("RM001", lambda: _descriptor(origin=cyclic))

    shared = ProvenanceReferenceV1("declaration", "x")
    # A malicious object-level alias replacing an unrelated exact record is rejected.
    _assert_code("RM001", lambda: _descriptor(origin=shared, provenance=shared))


def test_validation_error_and_diagnostic_are_immutable_slotted_records():
    error = _assert_code("RM002", lambda: _descriptor(resource_id=""))
    assert not hasattr(error, "__dict__")
    assert not hasattr(error.diagnostic, "__dict__")
    with pytest.raises((FrozenInstanceError, AttributeError)):
        error.diagnostic = error.diagnostic  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        error.diagnostic.path = "other"  # type: ignore[misc]


def test_canonical_json_is_exact_round_trippable_and_contains_only_logical_facts():
    text = dump_logical_resource_descriptor_v1(_descriptor())
    payload = json.loads(text)
    assert payload == {
        "access_capability": "READ_WRITE",
        "debug_name": "Histogram \N{SNOWMAN}",
        "dtype": "U32",
        "layout": "DENSE_ROW_MAJOR_CONTIGUOUS_V1",
        "lifetime": "GRAPH",
        "logical_byte_length": 1024,
        "element_count": 256,
        "origin": {"column": 3, "kind": "dsl", "line": 7, "source_id": "graphs/radix.rfrk"},
        "permitted_domains": ["HOST", "GPU"],
        "provenance": {"kind": "declaration", "reference": "radix/digit0/hist"},
        "resource_id": "scan.hist",
        "schema": "relativity.resource-model.logical-descriptor/v1",
        "shape": [256],
    }
    assert text == json.dumps(
        payload, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(",", ":")
    ) + "\n"
    assert not ({"storage", "visibility", "binding", "handle", "current_state", "last_writer"} & payload.keys())


def test_dump_requires_an_exact_valid_descriptor_and_never_observes_custom_values():
    class DescriptorSubclass(LogicalResourceDescriptorV1):
        pass

    subclass = object.__new__(DescriptorSubclass)
    sample = _descriptor()
    for field in fields(LogicalResourceDescriptorV1):
        object.__setattr__(subclass, field.name, getattr(sample, field.name))
    _assert_code("RM001", lambda: dump_logical_resource_descriptor_v1(subclass))

    descriptor = _descriptor()
    object.__setattr__(descriptor, "debug_name", ThrowingValue())
    _assert_code("RM001", lambda: dump_logical_resource_descriptor_v1(descriptor))


def test_canonical_dump_is_concurrent_and_hash_seed_deterministic():
    expected = dump_logical_resource_descriptor_v1(_descriptor())
    with ThreadPoolExecutor(max_workers=12) as pool:
        assert set(pool.map(lambda _: dump_logical_resource_descriptor_v1(_descriptor()), range(200))) == {expected}

    root = Path(__file__).resolve().parents[1]
    code = (
        f"import sys; sys.path.insert(0,{str(root / 'src')!r}); "
        "from relativity_kernel_dsl.resource_model_v1 import *; "
        "d=LogicalResourceDescriptorV1('scan.hist','Histogram \\N{SNOWMAN}',DTypeV1.U32,(256,),"
        "LayoutV1.DENSE_ROW_MAJOR_CONTIGUOUS_V1,AccessCapabilityV1.READ_WRITE,"
        "(MemoryDomainV1.HOST,MemoryDomainV1.GPU),LifetimeV1.GRAPH,"
        "DeclarationOriginV1('dsl','graphs/radix.rfrk',7,3),"
        "ProvenanceReferenceV1('declaration','radix/digit0/hist')); "
        "sys.stdout.write(dump_logical_resource_descriptor_v1(d))"
    )
    outputs = []
    for seed in ("1", "77", "999"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        outputs.append(subprocess.check_output([sys.executable, "-c", code], cwd=root, env=env, text=True))
    assert outputs == [expected, expected, expected]
