"""ExecutionGraph-v1 correction: deterministic EG013 legacy diagnostics."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields
import importlib.util
from pathlib import Path

import pytest

import relativity_kernel_dsl.execution_graph_legacy_adapter_v1 as adapter_module
import relativity_kernel_dsl.execution_graph_v1 as graph_module
from relativity_kernel_dsl.execution_graph_legacy_adapter_v1 import (
    LegacyGraphSnapshotV1,
    LegacyPassSnapshotV1,
    adapt_legacy_snapshot_v1,
    capture_legacy_frame_graph_v1,
)
from relativity_kernel_dsl.execution_graph_v1 import (
    ExecutionGraphDiagnosticV1,
    ExecutionGraphValidationErrorV1,
)


from _legacy_oracle import LEGACY_FRAME_GRAPH_LABEL, LEGACY_FRAME_GRAPH_SHA256, find_legacy_frame_graph, legacy_sha256, require_legacy_frame_graph


def _load_legacy():
    spec = importlib.util.spec_from_file_location("_trusted_frame_graph_eg013", require_legacy_frame_graph())
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _forge_field(record: object, field: str, value: object) -> object:
    object.__setattr__(record, field, value)
    return record


def _forge_pass_subclass(record: LegacyPassSnapshotV1) -> LegacyPassSnapshotV1:
    class PassSnapshotSubclass(LegacyPassSnapshotV1):
        __slots__ = ()

    forged = object.__new__(PassSnapshotSubclass)
    for field in fields(LegacyPassSnapshotV1):
        object.__setattr__(forged, field.name, getattr(record, field.name))
    return forged


def _valid_pass() -> LegacyPassSnapshotV1:
    return LegacyPassSnapshotV1("p", "compute", ("r",), ("w",), None, True)


def _assert_eg013(action) -> ExecutionGraphDiagnosticV1:
    observed = []
    for _ in range(2):
        with pytest.raises(ExecutionGraphValidationErrorV1) as caught:
            action()
        error = caught.value
        assert type(error) is ExecutionGraphValidationErrorV1
        assert not hasattr(error, "__dict__")
        assert type(error.diagnostics) is tuple and len(error.diagnostics) == 1
        diagnostic = error.diagnostics[0]
        assert type(diagnostic) is ExecutionGraphDiagnosticV1
        assert not hasattr(diagnostic, "__dict__")
        assert (diagnostic.code, diagnostic.path, diagnostic.message) == (
            "EG013", "legacy", "malformed legacy snapshot",
        )
        assert str(error) == "EG013: legacy: malformed legacy snapshot"
        observed.append((type(error), str(error), error.diagnostics))
    assert observed == [observed[0], observed[0]]
    return observed[0][2][0]


def test_eg013_error_reuses_exact_frozen_slotted_one_diagnostic_contract():
    diagnostic = _assert_eg013(lambda: adapt_legacy_snapshot_v1(object()))
    assert tuple(field.name for field in fields(diagnostic)) == ("code", "path", "message")
    with pytest.raises(FrozenInstanceError):
        diagnostic.code = "changed"  # type: ignore[misc]


def test_eg013_adaptation_rejects_every_malformed_snapshot_before_native_resolution(monkeypatch):
    class StringSubclass(str):
        pass

    class TupleSubclass(tuple):
        pass

    class Throwing:
        def __getattribute__(self, name: str):
            raise RuntimeError(name)

        def __hash__(self):
            raise RuntimeError("hash")

        def __eq__(self, other: object):
            raise RuntimeError("equality")

        def __repr__(self):
            raise RuntimeError("repr")

    candidates: list[object] = [object(), None, [], Throwing()]
    candidates.extend((
        _forge_field(LegacyGraphSnapshotV1((_valid_pass(),)), "passes", []),
        _forge_field(LegacyGraphSnapshotV1((_valid_pass(),)), "passes", TupleSubclass((_valid_pass(),))),
        _forge_field(LegacyGraphSnapshotV1((_valid_pass(),)), "passes", (object(),)),
        LegacyGraphSnapshotV1((_valid_pass(), _valid_pass())),
    ))
    nested_subclass = LegacyGraphSnapshotV1((_valid_pass(),))
    object.__setattr__(nested_subclass, "passes", (_forge_pass_subclass(_valid_pass()),))
    candidates.append(nested_subclass)

    aliased = _valid_pass()
    candidates.append(_forge_field(LegacyGraphSnapshotV1((aliased,)), "passes", (aliased, aliased)))

    malformed_fields = (
        ("name", ""), ("name", "bad\x00name"), ("name", StringSubclass("p")),
        ("name", Throwing()), ("kind", "host"), ("kind", StringSubclass("compute")),
        ("kind", Throwing()), ("reads", []), ("reads", TupleSubclass(("r",))),
        ("reads", ("bad\x00",)), ("reads", (Throwing(),)),
        ("writes", []), ("writes", TupleSubclass(("w",))),
        ("writes", ("",)), ("writes", (Throwing(),)),
        ("target", 1), ("target", "bad\x00target"), ("target", StringSubclass("t")),
        ("target", Throwing()), ("enabled", 1), ("enabled", "yes"),
    )
    for field, value in malformed_fields:
        stale = _forge_field(_valid_pass(), field, value)
        candidates.append(LegacyGraphSnapshotV1((_valid_pass(),)))
        object.__setattr__(candidates[-1], "passes", (stale,))

    duplicate = LegacyGraphSnapshotV1((
        LegacyPassSnapshotV1("same", "compute", (), (), None, True),
        LegacyPassSnapshotV1("same", "render", (), (), None, True),
    ))
    candidates.append(duplicate)

    def must_not_resolve(_graph):
        raise AssertionError("native resolution must not run for malformed legacy input")

    monkeypatch.setattr(adapter_module, "resolve_execution_graph_v1", must_not_resolve)
    for candidate in candidates:
        _assert_eg013(lambda candidate=candidate: adapt_legacy_snapshot_v1(candidate))  # type: ignore[arg-type]


def test_eg013_capture_rejects_malformed_live_snapshot_records_aliases_and_duplicates():
    legacy = _load_legacy()

    def base():
        graph = legacy.FrameGraph()
        graph.compute("p", "k", reads=("r",), writes=("w",))
        return graph, graph.passes[0]

    candidates = []
    duplicate = legacy.FrameGraph()
    duplicate.compute("same", "a")
    duplicate.compute("same", "b")
    candidates.append(duplicate)

    aliased, pass_ = base()
    aliased.passes.append(pass_)
    candidates.append(aliased)

    for field, value in (
        ("name", 1), ("name", "bad\x00name"), ("kind", "host"),
        ("reads", ["r"]), ("reads", ("",)), ("reads", (object(),)),
        ("writes", ["w"]), ("writes", ("bad\x00",)), ("writes", (object(),)),
        ("target", 1), ("target", "bad\x00target"),
        ("enabled", 1), ("enabled", "yes"),
    ):
        graph, pass_ = base()
        setattr(pass_, field, value)
        candidates.append(graph)

    mutable, _ = base()
    mutable.passes = tuple(mutable.passes)
    candidates.append(mutable)

    class PassSubclass(legacy.Pass):
        __slots__ = ()

    nested = legacy.FrameGraph()
    nested.passes.append(PassSubclass("p", "compute", "k"))
    candidates.append(nested)

    hostile_error = ExecutionGraphValidationErrorV1((
        ExecutionGraphDiagnosticV1("EG001", "hostile", "must be translated"),
    ))

    def hostile_getattribute(self, name: str):
        if name == "passes":
            raise hostile_error
        return object.__getattribute__(self, name)

    HostileFrameGraph = type("FrameGraph", (object,), {
        "__slots__": ("passes", "_order_cache", "_cache_key"),
        "__getattribute__": hostile_getattribute,
    })
    candidates.append(object.__new__(HostileFrameGraph))

    def hostile_pass_getattribute(self, name: str):
        if name == "name":
            raise hostile_error
        return object.__getattribute__(self, name)

    HostilePass = type("Pass", (object,), {
        "__slots__": (
            "name", "kind", "kernel", "reads", "writes", "target",
            "uniforms", "groups", "enabled",
        ),
        "__getattribute__": hostile_pass_getattribute,
    })
    hostile_pass = object.__new__(HostilePass)
    for field, value in (
        ("kind", "compute"), ("kernel", "k"), ("reads", ()), ("writes", ()),
        ("target", None), ("uniforms", None), ("groups", None), ("enabled", True),
    ):
        object.__setattr__(hostile_pass, field, value)
    hostile_nested = legacy.FrameGraph()
    hostile_nested.passes.append(hostile_pass)
    candidates.append(hostile_nested)

    for candidate in candidates:
        _assert_eg013(lambda candidate=candidate: capture_legacy_frame_graph_v1(candidate))


def test_well_formed_adaptation_does_not_translate_native_programmer_errors(monkeypatch):
    snapshot = LegacyGraphSnapshotV1((_valid_pass(),))

    def native_bug(_graph):
        raise RuntimeError("native resolver programmer error")

    monkeypatch.setattr(adapter_module, "resolve_execution_graph_v1", native_bug)
    with pytest.raises(RuntimeError, match="native resolver programmer error"):
        adapt_legacy_snapshot_v1(snapshot)


def test_execution_graph_diagnostic_inventory_is_contiguous_eg001_through_eg014():
    assert getattr(graph_module, "EXECUTION_GRAPH_DIAGNOSTIC_CODES_V1", None) == tuple(
        f"EG{index:03d}" for index in range(1, 15)
    )
