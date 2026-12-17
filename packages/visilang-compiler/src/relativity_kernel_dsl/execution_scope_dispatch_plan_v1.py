"""Private pure dispatch planner for ADR-0019 ExecutionScope Contract Slice 4.

This module plans only one-dimensional physical dispatch and records the
mandatory padded-lane guard.  It does not execute a backend, observe an adapter,
or claim ordering or synchronization.
"""
from __future__ import annotations

from dataclasses import dataclass

from .execution_scope_contract_ir_v1 import (
    CountSymbolRefV1,
    DispatchForV1,
    ExecutionScopeModuleV1,
    ExecutionScopeSemanticDiagnosticV1,
    ParameterV1,
    RequiredDispatchCountConstraintV1,
    ScalarTypeV1,
    validate_execution_scope_module_v1,
)


_MAX_U32 = 0xFFFFFFFF
_PROFILE = ("poc0", "execution_scope_ir_v1")
_MAX_LOCAL_SIZE_X_V1 = 1024
_BOUNDS_GUARD = "global_id.x >= logical_count: return-before-effects"
_ZERO_COUNT_ADAPTER_POLICY = "no-call"


class DispatchPlanningErrorV1(ValueError):
    """An ExecutionScope-v1 dispatch input or plan failed closed."""

    def __init__(
        self,
        message: str,
        diagnostics: tuple[ExecutionScopeSemanticDiagnosticV1, ...] = (),
    ) -> None:
        if type(diagnostics) is not tuple or any(
            type(item) is not ExecutionScopeSemanticDiagnosticV1 for item in diagnostics
        ):
            raise TypeError("diagnostics must contain exact semantic diagnostic records")
        self.diagnostics = diagnostics
        super().__init__(message)


def _semantic_plan_fail(code: str, message: str, context: str) -> None:
    diagnostic = ExecutionScopeSemanticDiagnosticV1(code, "planner", message)
    raise DispatchPlanningErrorV1(f"{code}: {context}: {message}", (diagnostic,))


def _checked_ceil_div_u32(count: int, divisor: int) -> int:
    """Compute ceil(count/divisor) without a count+divisor-1 overflow."""
    quotient, remainder = divmod(count, divisor)
    result = quotient + (1 if remainder else 0)
    if result > _MAX_U32:
        raise DispatchPlanningErrorV1("dispatch group count overflows u32")
    return result


def _validate_local_size(local_size: object, max_local_size_x: int) -> tuple[int, int, int]:
    if (
        type(local_size) is not tuple
        or len(local_size) != 3
        or any(type(value) is not int or not 1 <= value <= _MAX_U32 for value in local_size)
        or local_size[0] > max_local_size_x
    ):
        raise DispatchPlanningErrorV1(
            "local_size must be an exact positive u32 tuple3 with y=z=1 and bounded x"
        )
    if local_size[1:] != (1, 1):
        _semantic_plan_fail(
            "ES015",
            "unsupported multidimensional execution scope",
            "local_size must remain one-dimensional",
        )
    return local_size


def _validate_plan(plan: object) -> "DispatchPlanV1":
    message = "invalid DispatchPlanV1 plan"
    try:
        if type(plan) is not DispatchPlanV1:
            raise DispatchPlanningErrorV1(message)
        if type(plan.profile) is not tuple or plan.profile != _PROFILE:
            raise DispatchPlanningErrorV1(message)
        if type(plan.count_symbol) is not str or not plan.count_symbol:
            raise DispatchPlanningErrorV1(message)
        if type(plan.logical_count) is not int or not 0 <= plan.logical_count <= _MAX_U32:
            raise DispatchPlanningErrorV1(message)
        if (
            type(plan.max_local_size_x) is not int
            or not 1 <= plan.max_local_size_x <= _MAX_LOCAL_SIZE_X_V1
            or type(plan.max_group_count_x) is not int
            or not 0 <= plan.max_group_count_x <= _MAX_U32
        ):
            raise DispatchPlanningErrorV1(message)
        local_size = _validate_local_size(plan.local_size, plan.max_local_size_x)
        groups_x = _checked_ceil_div_u32(plan.logical_count, local_size[0])
        if groups_x > plan.max_group_count_x:
            raise DispatchPlanningErrorV1(message)
        if type(plan.groups) is not tuple or plan.groups != (groups_x, 1, 1):
            _semantic_plan_fail(
                "ES014", "plan, artifact, local-size, or group mismatch", message,
            )
        if type(plan.bounds_guard) is not str or plan.bounds_guard != _BOUNDS_GUARD:
            raise DispatchPlanningErrorV1(message)
        if (
            type(plan.zero_count_adapter_policy) is not str
            or plan.zero_count_adapter_policy != _ZERO_COUNT_ADAPTER_POLICY
        ):
            raise DispatchPlanningErrorV1(message)
        if plan.ordering_claim is not None or plan.synchronization_claim is not None:
            raise DispatchPlanningErrorV1(message)
    except DispatchPlanningErrorV1:
        raise
    except Exception as exc:
        raise DispatchPlanningErrorV1(message) from exc
    return plan


@dataclass(frozen=True, slots=True)
class DispatchPlanV1:
    """Exact immutable physical plan with no ordering/synchronization claim."""

    profile: tuple[str, str]
    count_symbol: str
    logical_count: int
    local_size: tuple[int, int, int]
    groups: tuple[int, int, int]
    bounds_guard: str
    zero_count_adapter_policy: str
    ordering_claim: None
    synchronization_claim: None
    max_local_size_x: int
    max_group_count_x: int

    def __post_init__(self) -> None:
        if type(self) is not DispatchPlanV1:
            raise TypeError("DispatchPlanV1 subclasses are unsupported")
        _validate_plan(self)

    @property
    def adapter_call_required(self) -> bool:
        _validate_plan(self)
        return self.logical_count != 0

    def must_return_before_effects(self, global_id_x: int) -> bool:
        """Evaluate the required guard for one physical x invocation."""
        _validate_plan(self)
        if type(global_id_x) is not int or not 0 <= global_id_x <= _MAX_U32:
            raise DispatchPlanningErrorV1("global_id.x must be an exact u32 int")
        if self.logical_count and global_id_x >= self.groups[0] * self.local_size[0]:
            raise DispatchPlanningErrorV1("global_id.x lies outside the physical dispatch")
        return global_id_x >= self.logical_count


def _artifact_limits_and_agreement(
    artifact_contract: object,
    *,
    profile: tuple[str, str],
    count_symbol: str,
    local_size: tuple[int, int, int],
    required_dispatch_count: int | None,
) -> tuple[int, int]:
    message = "invalid or disagreeing artifact_contract or backend limit"
    try:
        if type(artifact_contract) is not tuple or len(artifact_contract) != 6:
            _semantic_plan_fail("ES014", "plan, artifact, local-size, or group mismatch", message)
        (
            artifact_profile, artifact_count_symbol, artifact_local_size,
            max_local_x, max_groups_x, artifact_required_dispatch_count,
        ) = artifact_contract
        if type(artifact_count_symbol) is not str or artifact_count_symbol != count_symbol:
            _semantic_plan_fail("ES013", "dispatch protocol and count mismatch", message)
        if (
            type(artifact_profile) is not tuple
            or artifact_profile != profile
            or type(artifact_local_size) is not tuple
            or artifact_local_size != local_size
            or type(max_local_x) is not int
            or not 1 <= max_local_x <= _MAX_LOCAL_SIZE_X_V1
            or type(max_groups_x) is not int
            or not 0 <= max_groups_x <= _MAX_U32
        ):
            _semantic_plan_fail("ES014", "plan, artifact, local-size, or group mismatch", message)
        if (
            type(artifact_required_dispatch_count) is not type(required_dispatch_count)
            or artifact_required_dispatch_count != required_dispatch_count
        ):
            _semantic_plan_fail("ES013", "dispatch protocol and count mismatch", message)
    except DispatchPlanningErrorV1:
        raise
    except Exception as exc:
        raise DispatchPlanningErrorV1(message) from exc
    return max_local_x, max_groups_x


def plan_dispatch_v1(
    module: ExecutionScopeModuleV1,
    logical_count: int,
    local_size: tuple[int, int, int],
    artifact_contract: object | None = None,
) -> DispatchPlanV1:
    """Validate the candidate IR first, then return its pure 1D dispatch plan.

    ``artifact_contract``, when supplied, is the immutable tuple
    ``(profile, count_symbol, local_size, max_local_size_x,
    max_group_count_x, required_dispatch_count)``.  It is deliberately not
    observed until IR and direct scalar inputs have validated; it is metadata
    only, never an execution sink.
    """
    # This ordering is contractual: no optional artifact/adapter-like object is
    # observed when the authoritative private IR is invalid.
    validate_execution_scope_module_v1(module)

    try:
        if type(logical_count) is not int or not 0 <= logical_count <= _MAX_U32:
            raise DispatchPlanningErrorV1("logical_count must be an exact nonbool u32 int")
        checked_local_size = _validate_local_size(local_size, _MAX_LOCAL_SIZE_X_V1)

        entry = module.entries[0]
        dispatch = entry.body[0]
        if type(dispatch) is not DispatchForV1 or type(dispatch.count) is not CountSymbolRefV1:
            raise DispatchPlanningErrorV1("dispatch count-symbol contract disagreement")
        count_symbol = dispatch.count.symbol_id
        parameters = tuple(
            parameter for parameter in entry.parameters
            if type(parameter) is ParameterV1 and parameter.id == count_symbol
        )
        if (
            len(parameters) != 1
            or parameters[0].type is not ScalarTypeV1.U32
            or dispatch.count.type is not ScalarTypeV1.U32
        ):
            raise DispatchPlanningErrorV1("dispatch count-symbol contract disagreement")

        constraint = module.required_dispatch_count
        required_dispatch_count = None
        if constraint is not None:
            if type(constraint) is not RequiredDispatchCountConstraintV1:
                _semantic_plan_fail(
                    "ES013", "dispatch protocol and count mismatch",
                    "invalid dispatch constraint",
                )
            required_dispatch_count = constraint.required_value
            if logical_count != required_dispatch_count:
                _semantic_plan_fail(
                    "ES013", "dispatch protocol and count mismatch",
                    "logical_count disagrees with required dispatch count",
                )

        max_local_x = _MAX_LOCAL_SIZE_X_V1
        max_groups_x = _MAX_U32
        if artifact_contract is not None:
            max_local_x, max_groups_x = _artifact_limits_and_agreement(
                artifact_contract,
                profile=module.profile,
                count_symbol=count_symbol,
                local_size=checked_local_size,
                required_dispatch_count=required_dispatch_count,
            )
            try:
                checked_local_size = _validate_local_size(checked_local_size, max_local_x)
            except DispatchPlanningErrorV1 as exc:
                raise DispatchPlanningErrorV1(
                    "artifact_contract local-size limit disagreement"
                ) from exc

        groups_x = _checked_ceil_div_u32(logical_count, checked_local_size[0])
        if groups_x > max_groups_x:
            _semantic_plan_fail(
                "ES014", "plan, artifact, local-size, or group mismatch",
                "dispatch exceeds artifact backend group limit",
            )
        return DispatchPlanV1(
            profile=module.profile,
            count_symbol=count_symbol,
            logical_count=logical_count,
            local_size=checked_local_size,
            groups=(groups_x, 1, 1),
            bounds_guard=_BOUNDS_GUARD,
            zero_count_adapter_policy=_ZERO_COUNT_ADAPTER_POLICY,
            ordering_claim=None,
            synchronization_claim=None,
            max_local_size_x=max_local_x,
            max_group_count_x=max_groups_x,
        )
    except DispatchPlanningErrorV1:
        raise
    except Exception as exc:
        raise DispatchPlanningErrorV1("invalid ExecutionScope-v1 dispatch planning input") from exc


__all__ = ("DispatchPlanV1", "DispatchPlanningErrorV1", "plan_dispatch_v1")
