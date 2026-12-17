"""ExecutionScope Contract Slice 3A: hostile private-IR validation."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, is_dataclass, replace

import pytest

from relativity_kernel_dsl.execution_scope_contract_frontend_v1 import (
    CANONICAL_MORTON_SHADOW_SOURCE_V1,
    CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1,
    parse_execution_scope_contract_v1,
)
from relativity_kernel_dsl.execution_scope_contract_ir_v1 import (
    AccessIndexV1,
    AccessModeV1,
    AccessPathV1,
    CountLiteralV1,
    CountSymbolRefV1,
    ExecutionScopeIRLoweringErrorV1,
    ExecutionScopeSemanticDiagnosticV1,
    RequiredDispatchCountConstraintV1,
    SynchronizationV1,
    dump_execution_scope_module_v1,
    lower_execution_scope_module_v1,
    validate_execution_scope_module_v1,
)


SOURCE_ID = "execution-scope/canonical-v1.rfrk"
ERROR = "invalid ExecutionScope-v1 candidate IR"


def _lower(source: str = CANONICAL_MORTON_SHADOW_SOURCE_V1):
    return lower_execution_scope_module_v1(
        parse_execution_scope_contract_v1(source, source_id=SOURCE_ID)
    )


def _replace_dispatch(module, dispatch):
    entry = replace(module.entries[0], body=(dispatch,))
    return replace(module, entries=(entry,))


def _replace_operation(module, operation):
    dispatch = module.entries[0].body[0]
    return _replace_dispatch(module, replace(dispatch, body=(operation,)))


def _assert_structured_rejection(candidate: object) -> None:
    for action in (validate_execution_scope_module_v1, dump_execution_scope_module_v1):
        first = None
        for _ in range(2):
            with pytest.raises(ExecutionScopeIRLoweringErrorV1, match=ERROR) as caught:
                action(candidate)  # type: ignore[arg-type]
            observed = (type(caught.value), str(caught.value), type(caught.value.__cause__))
            first = observed if first is None else first
            assert observed == first


def _semantic_diagnostic(candidate: object) -> ExecutionScopeSemanticDiagnosticV1:
    observed = []
    for action in (validate_execution_scope_module_v1, dump_execution_scope_module_v1):
        for _ in range(2):
            with pytest.raises(ExecutionScopeIRLoweringErrorV1) as caught:
                action(candidate)  # type: ignore[arg-type]
            assert type(caught.value.diagnostics) is tuple
            assert len(caught.value.diagnostics) == 1
            diagnostic = caught.value.diagnostics[0]
            assert type(diagnostic) is ExecutionScopeSemanticDiagnosticV1
            assert not hasattr(diagnostic, "__dict__")
            observed.append(diagnostic)
    assert observed == [observed[0]] * 4
    return observed[0]


def _record_ids(value: object, active: set[int] | None = None):
    active = set() if active is None else active
    if type(value) is tuple:
        for item in value:
            yield from _record_ids(item, active)
        return
    if not is_dataclass(value):
        return
    identity = id(value)
    assert identity not in active, "canonical graph must be acyclic"
    active.add(identity)
    yield identity
    for field in fields(value):
        yield from _record_ids(getattr(value, field.name), active)
    active.remove(identity)


def test_lowering_reconstructs_an_exact_acyclic_graph_without_shared_records():
    for source in (CANONICAL_MORTON_SHADOW_SOURCE_V1, CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1):
        module = _lower(source)
        identities = tuple(_record_ids(module))
        assert len(identities) == len(set(identities))
        validate_execution_scope_module_v1(module)
        assert dump_execution_scope_module_v1(module).endswith("\n")


class _TupleSubclass(tuple):
    pass


class _StringSubclass(str):
    pass


class _Throwing:
    def __getattribute__(self, name: str):
        raise RuntimeError(f"hostile getattr: {name}")

    def __hash__(self):
        raise RuntimeError("hostile hash")

    def __eq__(self, other: object):
        raise RuntimeError("hostile equality")


class _BackendLike:
    def emit(self):
        raise RuntimeError("backend must never be consulted")


def _hostile_candidates():
    # Each attack starts from an independently lowered graph so object.__setattr__
    # mutations cannot contaminate a later case.
    module = _lower()
    dispatch = module.entries[0].body[0]
    operation = dispatch.body[0]
    yield "profile value", replace(module, profile=("poc0", "forged"))
    yield "profile tuple subclass", replace(module, profile=_TupleSubclass(module.profile))
    yield "module source-id subclass", replace(module, source_id=_StringSubclass(module.source_id))
    yield "record type", replace(module, origin=_BackendLike())
    yield "resource record type", replace(module, resources=(module.resources[0], _BackendLike(), module.resources[2]))
    yield "node kind", _replace_operation(module, replace(operation, kind="atomic_escape_hatch"))
    yield "operation scope", _replace_operation(module, replace(operation, scope_id="q0"))
    yield "operation id", _replace_operation(module, replace(operation, id="n999"))
    yield "operation origin", _replace_operation(module, replace(operation, origin=replace(operation.origin, line=99)))
    yield "operation effects", _replace_operation(module, replace(operation, resource_references=(("r1", AccessModeV1.READ),)))
    yield "dispatch index type", _replace_dispatch(module, replace(dispatch, index=replace(dispatch.index, type=module.entries[0].parameters[1].type)))
    yield "dispatch index ref", _replace_dispatch(module, replace(dispatch, index=replace(dispatch.index, id="s0")))
    yield "dispatch index scope", _replace_dispatch(module, replace(dispatch, index=replace(dispatch.index, scope_id="q0")))
    yield "dispatch count type", _replace_dispatch(module, replace(dispatch, count=replace(dispatch.count, type=module.entries[0].parameters[1].type)))
    yield "dispatch count ref", _replace_dispatch(module, replace(dispatch, count=replace(dispatch.count, symbol_id="s1")))
    yield "dispatch count record", _replace_dispatch(module, replace(dispatch, count=CountLiteralV1(1, "1", dispatch.count.type, dispatch.count.origin)))
    yield "dispatch body scope", _replace_dispatch(module, replace(dispatch, body_scope_id="q0"))
    yield "dispatch origin", _replace_dispatch(module, replace(dispatch, origin=replace(dispatch.origin, line=14)))
    yield "dispatch loop origin", _replace_dispatch(module, replace(dispatch, loop_origin=replace(dispatch.loop_origin, line=13)))
    yield "dispatch effects", _replace_dispatch(module, replace(dispatch, effects=()))
    yield "dispatch resource order", _replace_dispatch(module, replace(dispatch, resource_order=tuple(reversed(dispatch.resource_order))))
    yield "entry id", replace(module, entries=(replace(module.entries[0], id="e1"),))
    yield "entry scope", replace(module, entries=(replace(module.entries[0], scope_id="q1"),))
    yield "entry synchronization", replace(module, entries=(replace(module.entries[0], synchronization="none"),))
    yield "resource order", replace(module, resources=tuple(reversed(module.resources)))
    yield "scope parent", replace(module, scopes=(module.scopes[0], replace(module.scopes[1], parent=None)))
    yield "scope kind", replace(module, scopes=(module.scopes[0], replace(module.scopes[1], kind="serial")))
    yield "resource id", replace(module, resources=(replace(module.resources[0], id="r1"), *module.resources[1:]))
    yield "resource binding", replace(module, resources=(replace(module.resources[0], binding=1), *module.resources[1:]))
    yield "resource rank bool", replace(module, resources=(replace(module.resources[0], rank=True), *module.resources[1:]))

    mutable = _lower()
    object.__setattr__(mutable, "resources", list(mutable.resources))
    yield "mutable collection", mutable

    cycle = _lower()
    object.__setattr__(cycle, "entries", (cycle,))
    yield "cycle", cycle

    shared = _lower()
    # These origins have the same canonical value but belong to distinct graph
    # positions; aliasing them launders a shared record through structural equality.
    yield "shared record", replace(
        shared,
        resources=(replace(shared.resources[0], origin=shared.origin), *shared.resources[1:]),
    )

    throwing = _lower()
    throwing_dispatch = throwing.entries[0].body[0]
    throwing_operation = throwing_dispatch.body[0]
    yield "throwing reference", _replace_operation(
        throwing,
        replace(throwing_operation, resource_references=((_Throwing(), AccessModeV1.READ),)),
    )
    yield "backend object", _BackendLike()

    laundered = _lower()
    laundered_dispatch = laundered.entries[0].body[0]
    yield "constructor-laundered count origin", _replace_dispatch(
        laundered,
        replace(
            laundered_dispatch,
            count=CountSymbolRefV1(
                laundered_dispatch.count.symbol_id,
                laundered_dispatch.count.type,
                replace(laundered_dispatch.count.origin, kind="backend"),
            ),
        ),
    )

    radix = _lower(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1)
    radix_dispatch = radix.entries[0].body[0]
    serial = radix_dispatch.body[0]
    bad_serial = replace(serial, count=CountLiteralV1(256, "0256", serial.count.type, serial.count.origin))
    yield "serial literal spelling", _replace_dispatch(radix, replace(radix_dispatch, body=(bad_serial, *radix_dispatch.body[1:])))


@pytest.mark.parametrize("label,candidate", tuple(_hostile_candidates()), ids=lambda value: value if type(value) is str else None)
def test_hostile_profile_records_nodes_refs_scopes_ids_origins_effects_order_and_objects_fail_closed(label: str, candidate: object):
    _assert_structured_rejection(candidate)


def _with_paths(module, paths: tuple[AccessPathV1, ...]):
    operation = module.entries[0].body[0].body[0]
    return _replace_operation(module, replace(operation, access_paths=paths))


def _index(kind: str, *symbol_ids: str, offset: int = 0) -> AccessIndexV1:
    return AccessIndexV1(kind, tuple(symbol_ids), offset)


def test_canonical_morton_has_exact_disjoint_dispatch_writes_while_reads_are_unrestricted():
    module = _lower()
    operation = module.entries[0].body[0].body[0]
    assert tuple((path.resource_id, path.mode, path.index.kind, path.index.symbol_ids, path.index.offset) for path in operation.access_paths) == (
        ("r0", AccessModeV1.READ, "symbol", ("s3",), 0),
        ("r1", AccessModeV1.WRITE, "symbol", ("s3",), 0),
        ("r2", AccessModeV1.WRITE, "symbol", ("s3",), 0),
    )

    # Read-only paths carry no cross-invocation write hazard and are deliberately
    # unrestricted by the access proof.
    changed_read = replace(operation.access_paths[0], index=_index("opaque", "helper_result", offset=7))
    candidate = _with_paths(module, (changed_read, *operation.access_paths[1:]))
    validate_execution_scope_module_v1(candidate)
    assert dump_execution_scope_module_v1(candidate).endswith("\n")


@pytest.mark.parametrize(
    "label,index",
    (
        ("constant write", _index("constant", offset=0)),
        ("modulo/colliding write", _index("modulo", "s3", offset=64)),
        ("data-dependent write", _index("data_dependent", "s3")),
        ("opaque write", _index("opaque", "s3")),
        ("helper-derived write", _index("helper", "s3")),
        ("shifted write", _index("symbol", "s3", offset=1)),
        ("neighbor write", _index("symbol", "s3", offset=-1)),
        ("wrong dispatch symbol", _index("symbol", "s0")),
        ("scatter write", _index("scatter", "s3")),
    ),
)
def test_generic_dispatch_rejects_every_unproven_or_colliding_write_path(label: str, index: AccessIndexV1):
    module = _lower()
    paths = module.entries[0].body[0].body[0].access_paths
    _assert_structured_rejection(_with_paths(module, (paths[0], replace(paths[1], index=index), paths[2])))


def test_es012_reports_unresolved_cross_invocation_write_hazard_at_ir_validation_seam():
    module = _lower()
    paths = module.entries[0].body[0].body[0].access_paths
    candidate = _with_paths(
        module,
        (paths[0], replace(paths[1], index=_index("data_dependent", "s3")), paths[2]),
    )
    diagnostic = _semantic_diagnostic(candidate)
    assert (diagnostic.code, diagnostic.phase, diagnostic.message) == (
        "ES012", "private-ir", "unresolved cross-invocation write hazard",
    )


def test_es016_reports_forbidden_synchronization_or_cooperation_implication_at_ir_seam():
    module = _lower()
    candidate = replace(module, entries=(replace(module.entries[0], synchronization="barrier"),))
    diagnostic = _semantic_diagnostic(candidate)
    assert (diagnostic.code, diagnostic.phase, diagnostic.message) == (
        "ES016", "private-ir", "forbidden synchronization or cooperation implication",
    )


def test_neighbor_raw_same_resource_unproven_readwrite_and_atomics_are_not_escape_hatches():
    module = _lower()
    operation = module.entries[0].body[0].body[0]
    readwrite_refs = (("r0", AccessModeV1.READ), ("r1", AccessModeV1.READWRITE), ("r2", AccessModeV1.WRITE))
    neighbor_raw = replace(
        operation,
        resource_references=readwrite_refs,
        access_paths=(
            operation.access_paths[0],
            replace(operation.access_paths[1], mode=AccessModeV1.READWRITE, index=_index("symbol", "s3", offset=-1)),
            operation.access_paths[2],
        ),
    )
    _assert_structured_rejection(_replace_operation(module, neighbor_raw))
    _assert_structured_rejection(_replace_operation(module, replace(operation, kind="atomic_morton_encode_item")))


def test_missing_duplicate_and_summary_only_write_claims_do_not_supply_access_proof():
    module = _lower()
    operation = module.entries[0].body[0].body[0]
    paths = operation.access_paths
    _assert_structured_rejection(_with_paths(module, paths[:-1]))
    _assert_structured_rejection(_with_paths(module, (paths[0], paths[1], paths[1], paths[2])))
    _assert_structured_rejection(_with_paths(module, (paths[0],)))


def test_one_dispatch_radix_serial_accesses_are_accepted_but_dispatch_index_drift_is_rejected():
    module = _lower(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1)
    validate_execution_scope_module_v1(module)
    dispatch = module.entries[0].body[0]
    assert dispatch.count.symbol_id == "s0"
    assert module.entries[0].parameters[0].name == "one"

    serial = dispatch.body[0]
    operation = serial.body[0]
    drift = replace(operation.access_paths[0], index=_index("symbol", dispatch.index.id, offset=1))
    bad_operation = replace(operation, access_paths=(drift, *operation.access_paths[1:]))
    bad_serial = replace(serial, body=(bad_operation,))
    candidate = _replace_dispatch(module, replace(dispatch, body=(bad_serial, *dispatch.body[1:])))
    _assert_structured_rejection(candidate)


def test_canonical_radix_carries_an_independently_reconstructed_exact_singleton_constraint():
    first = _lower(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1)
    second = _lower(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1)
    constraint = first.required_dispatch_count
    assert type(constraint) is RequiredDispatchCountConstraintV1
    assert not hasattr(constraint, "__dict__")
    assert (constraint.direct_symbol_id, constraint.direct_symbol, constraint.required_value) == (
        "s0", "one", 1,
    )
    assert second.required_dispatch_count == constraint
    assert second.required_dispatch_count is not constraint
    assert '"required_dispatch_count"' in dump_execution_scope_module_v1(first)
    with pytest.raises(FrozenInstanceError):
        constraint.required_value = 2  # type: ignore[misc]
    assert _lower().required_dispatch_count is None


class _IntSubclass(int):
    pass


@pytest.mark.parametrize("attack", ("missing", "forged-symbol-id", "name-only", "wrong-value", "bool", "int-subclass"))
def test_radix_rejects_missing_forged_name_only_or_nonexact_singleton_constraints(attack: str):
    module = _lower(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1)
    constraint = module.required_dispatch_count
    assert type(constraint) is RequiredDispatchCountConstraintV1
    if attack == "missing":
        forged = None
    elif attack == "forged-symbol-id":
        forged = replace(constraint, direct_symbol_id="s1")
    elif attack == "name-only":
        forged = replace(constraint, direct_symbol_id="")
    elif attack == "wrong-value":
        forged = replace(constraint, required_value=2)
    elif attack == "bool":
        forged = replace(constraint, required_value=True)
    else:
        forged = replace(constraint, required_value=_IntSubclass(1))
    _assert_structured_rejection(replace(module, required_dispatch_count=forged))


def test_serial_loops_retain_enclosing_dispatch_index_and_stale_effects_or_order_still_fail():
    module = _lower(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1)
    dispatch = module.entries[0].body[0]
    scatter = dispatch.body[-1]
    operation = scatter.body[0]
    helper_path = replace(operation.access_paths[-1], index=_index("helper", dispatch.index.id))
    bad_operation = replace(operation, access_paths=(*operation.access_paths[:-1], helper_path))
    bad_scatter = replace(scatter, body=(bad_operation,))
    _assert_structured_rejection(_replace_dispatch(module, replace(dispatch, body=(*dispatch.body[:-1], bad_scatter))))

    stale_dispatch = replace(dispatch, effects=(), resource_order=())
    _assert_structured_rejection(_replace_dispatch(module, stale_dispatch))
