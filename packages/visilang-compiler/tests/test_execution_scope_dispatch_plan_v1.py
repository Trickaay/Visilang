"""ExecutionScope Contract Slice 4: pure dispatch planning and guard evidence."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass, replace

import pytest

from relativity_kernel_dsl.execution_scope_contract_frontend_v1 import (
    CANONICAL_MORTON_SHADOW_SOURCE_V1,
    CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1,
    parse_execution_scope_contract_v1,
)
from relativity_kernel_dsl.execution_scope_contract_ir_v1 import (
    ExecutionScopeIRLoweringErrorV1,
    ExecutionScopeSemanticDiagnosticV1,
    ScalarTypeV1,
    lower_execution_scope_module_v1,
)
from relativity_kernel_dsl.execution_scope_dispatch_plan_v1 import (
    DispatchPlanV1,
    DispatchPlanningErrorV1,
    plan_dispatch_v1,
)


SOURCE_ID = "execution-scope/dispatch-plan-v1.rfrk"
PROFILE = ("poc0", "execution_scope_ir_v1")
MAX_U32 = 0xFFFFFFFF


def _module(source: str = CANONICAL_MORTON_SHADOW_SOURCE_V1):
    return lower_execution_scope_module_v1(
        parse_execution_scope_contract_v1(source, source_id=SOURCE_ID)
    )


def _artifact_contract(module, local_size=(64, 1, 1), *, max_groups=MAX_U32):
    dispatch = module.entries[0].body[0]
    constraint = module.required_dispatch_count
    return (
        module.profile,
        dispatch.count.symbol_id,
        local_size,
        1024,
        max_groups,
        None if constraint is None else constraint.required_value,
    )


def _planning_diagnostic(*args) -> ExecutionScopeSemanticDiagnosticV1:
    observed = []
    for _ in range(2):
        with pytest.raises(DispatchPlanningErrorV1) as caught:
            plan_dispatch_v1(*args)
        assert type(caught.value.diagnostics) is tuple
        assert len(caught.value.diagnostics) == 1
        diagnostic = caught.value.diagnostics[0]
        assert type(diagnostic) is ExecutionScopeSemanticDiagnosticV1
        assert not hasattr(diagnostic, "__dict__")
        observed.append(diagnostic)
    assert observed[0] == observed[1]
    return observed[0]


@pytest.mark.parametrize(
    "count,groups_x",
    (
        (0, 0),
        (1, 1),
        (63, 1),
        (64, 1),
        (65, 2),
        (127, 2),
        (128, 2),
        (255, 4),
        (256, 4),
        (MAX_U32 - 1, 1 << 26),
        (MAX_U32, 1 << 26),
    ),
)
def test_checked_one_dimensional_boundary_plans_are_exact(count: int, groups_x: int):
    module = _module()
    plan = plan_dispatch_v1(module, count, (64, 1, 1))

    assert type(plan) is DispatchPlanV1
    assert not hasattr(plan, "__dict__")
    assert plan.profile == PROFILE
    assert plan.count_symbol == "s0"
    assert plan.logical_count == count
    assert plan.local_size == (64, 1, 1)
    assert plan.groups == (groups_x, 1, 1)
    assert plan.bounds_guard == "global_id.x >= logical_count: return-before-effects"
    assert plan.zero_count_adapter_policy == "no-call"
    assert plan.ordering_claim is None
    assert plan.synchronization_claim is None


def test_zero_count_forbids_adapter_call_but_keeps_the_semantic_guard():
    plan = plan_dispatch_v1(_module(), 0, (64, 1, 1))
    assert plan.groups == (0, 1, 1)
    assert plan.adapter_call_required is False
    assert plan.must_return_before_effects(0) is True
    assert plan.must_return_before_effects(MAX_U32) is True


def test_padded_physical_lanes_return_before_effects_and_active_lanes_do_not():
    plan = plan_dispatch_v1(_module(), 65, (64, 1, 1))
    assert plan.groups == (2, 1, 1)
    assert plan.adapter_call_required is True
    assert plan.must_return_before_effects(0) is False
    assert plan.must_return_before_effects(64) is False
    assert plan.must_return_before_effects(65) is True
    assert plan.must_return_before_effects(127) is True


def test_serial_children_do_not_change_cardinality_or_physical_plan():
    morton = plan_dispatch_v1(_module(), 1, (64, 1, 1))
    radix_module = _module(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1)
    radix = plan_dispatch_v1(
        radix_module,
        1,
        (64, 1, 1),
        _artifact_contract(radix_module),
    )
    assert len(radix_module.entries[0].body[0].body) == 4
    assert (radix.logical_count, radix.local_size, radix.groups) == (
        morton.logical_count,
        morton.local_size,
        morton.groups,
    )


def test_radix_singleton_constraint_rejects_logical_count_two_before_artifact_observation():
    module = _module(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1)
    with pytest.raises(DispatchPlanningErrorV1) as caught:
        plan_dispatch_v1(module, 2, (64, 1, 1), _ObservationForbidden())
    assert caught.value.diagnostics[0].code == "ES013"


def test_radix_artifact_required_count_must_agree_while_morton_remains_unconstrained():
    radix = _module(CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1)
    valid = _artifact_contract(radix)
    assert plan_dispatch_v1(radix, 1, (64, 1, 1), valid).logical_count == 1
    for forged in ((*valid[:-1], 2), valid[:-1], (*valid[:-1], True)):
        with pytest.raises(DispatchPlanningErrorV1):
            plan_dispatch_v1(radix, 1, (64, 1, 1), forged)
    morton = _module()
    assert plan_dispatch_v1(
        morton, MAX_U32, (64, 1, 1), _artifact_contract(morton),
    ).logical_count == MAX_U32


@pytest.mark.parametrize(
    "count",
    (True, False, -1, MAX_U32 + 1, 1.0, "1", object()),
)
def test_nonexact_or_non_u32_logical_counts_fail_closed(count: object):
    with pytest.raises(DispatchPlanningErrorV1, match="logical_count"):
        plan_dispatch_v1(_module(), count, (64, 1, 1))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "local_size",
    (
        [64, 1, 1],
        (64, 1),
        (64, 1, 1, 1),
        (True, 1, 1),
        (64.0, 1, 1),
        (0, 1, 1),
        (-1, 1, 1),
        (MAX_U32 + 1, 1, 1),
        (64, 2, 1),
        (64, 1, 2),
        (1025, 1, 1),
    ),
)
def test_local_size_is_an_exact_positive_u32_tuple3_with_v1_yz_and_x_bound(local_size: object):
    with pytest.raises(DispatchPlanningErrorV1, match="local_size"):
        plan_dispatch_v1(_module(), 65, local_size)  # type: ignore[arg-type]


def test_artifact_profile_count_symbol_local_size_and_backend_limits_agree_exactly():
    module = _module()
    valid = _artifact_contract(module)
    assert plan_dispatch_v1(module, 65, (64, 1, 1), valid).groups == (2, 1, 1)

    attacks = (
        (("forged", "profile"), *valid[1:]),
        (valid[0], "s999", *valid[2:]),
        (valid[0], valid[1], (32, 1, 1), *valid[3:]),
        (*valid[:3], 63, valid[4]),
        (*valid[:4], 1),
        list(valid),
    )
    for attack in attacks:
        with pytest.raises(DispatchPlanningErrorV1, match="artifact_contract|limit"):
            plan_dispatch_v1(module, 65, (64, 1, 1), attack)  # type: ignore[arg-type]


def test_es013_reports_dispatch_protocol_count_symbol_mismatch_at_planner_seam():
    module = _module()
    artifact = _artifact_contract(module)
    forged = (artifact[0], "s999", *artifact[2:])
    diagnostic = _planning_diagnostic(module, 65, (64, 1, 1), forged)
    assert (diagnostic.code, diagnostic.phase, diagnostic.message) == (
        "ES013", "planner", "dispatch protocol and count mismatch",
    )


def test_es014_reports_plan_artifact_local_size_or_group_mismatch_at_planner_seam():
    module = _module()
    artifact = _artifact_contract(module, local_size=(32, 1, 1))
    diagnostic = _planning_diagnostic(module, 65, (64, 1, 1), artifact)
    assert (diagnostic.code, diagnostic.phase, diagnostic.message) == (
        "ES014", "planner", "plan, artifact, local-size, or group mismatch",
    )

    limited = _artifact_contract(module, max_groups=1)
    diagnostic = _planning_diagnostic(module, 65, (64, 1, 1), limited)
    assert diagnostic.code == "ES014"

    forged_plan = plan_dispatch_v1(module, 65, (64, 1, 1))
    object.__setattr__(forged_plan, "groups", (1, 1, 1))
    with pytest.raises(DispatchPlanningErrorV1) as caught:
        forged_plan.must_return_before_effects(0)
    assert caught.value.diagnostics[0].code == "ES014"


def test_es015_reports_unsupported_multidimensional_scope_at_planner_seam():
    diagnostic = _planning_diagnostic(_module(), 65, (64, 2, 1))
    assert (diagnostic.code, diagnostic.phase, diagnostic.message) == (
        "ES015", "planner", "unsupported multidimensional execution scope",
    )


class _Throwing:
    def __getattribute__(self, name: str):
        raise RuntimeError(f"hostile getattr: {name}")

    def __eq__(self, other: object):
        raise RuntimeError("hostile equality")

    def __index__(self):
        raise RuntimeError("hostile conversion")


class _ObservationForbidden:
    def __getattribute__(self, name: str):
        raise AssertionError(f"planner sink observed before validation: {name}")


def test_ir_and_direct_inputs_validate_before_any_optional_adapter_like_sink_observation():
    module = _module()
    dispatch = module.entries[0].body[0]
    invalid_module = replace(
        module,
        entries=(replace(module.entries[0], body=(replace(dispatch, count=replace(dispatch.count, type=ScalarTypeV1.F32)),)),),
    )
    with pytest.raises(ExecutionScopeIRLoweringErrorV1, match="invalid ExecutionScope-v1 candidate IR"):
        plan_dispatch_v1(invalid_module, 1, (64, 1, 1), _ObservationForbidden())
    with pytest.raises(DispatchPlanningErrorV1, match="logical_count"):
        plan_dispatch_v1(module, True, (64, 1, 1), _ObservationForbidden())
    with pytest.raises(DispatchPlanningErrorV1, match="local_size"):
        plan_dispatch_v1(module, 1, (64, 2, 1), _ObservationForbidden())


def test_throwing_count_local_size_and_artifact_objects_fail_closed():
    module = _module()
    for position in ("count", "local_size", "artifact"):
        value = _Throwing()
        args = {
            "count": (module, value, (64, 1, 1)),
            "local_size": (module, 1, value),
            "artifact": (module, 1, (64, 1, 1), value),
        }[position]
        with pytest.raises(DispatchPlanningErrorV1):
            plan_dispatch_v1(*args)  # type: ignore[arg-type]


def test_plan_is_frozen_slotted_exact_and_self_rejects_forgery_or_mutation():
    plan = plan_dispatch_v1(_module(), 65, (64, 1, 1))
    with pytest.raises(FrozenInstanceError):
        plan.logical_count = 1  # type: ignore[misc]

    @dataclass(frozen=True, slots=True)
    class ForgedPlan(DispatchPlanV1):
        pass

    with pytest.raises(TypeError, match="subclasses"):
        ForgedPlan(**{field: getattr(plan, field) for field in plan.__dataclass_fields__})

    object.__setattr__(plan, "groups", (1, 1, 1))
    with pytest.raises(DispatchPlanningErrorV1, match="plan"):
        plan.must_return_before_effects(64)


def test_guard_rejects_nonexact_or_out_of_physical_range_global_ids():
    plan = plan_dispatch_v1(_module(), 65, (64, 1, 1))
    for global_id in (True, -1, 128, 1.0, _Throwing()):
        with pytest.raises(DispatchPlanningErrorV1, match="global_id"):
            plan.must_return_before_effects(global_id)  # type: ignore[arg-type]
