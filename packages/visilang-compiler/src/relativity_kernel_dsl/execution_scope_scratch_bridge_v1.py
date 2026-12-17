"""Exact Scratch invocation-zero compatibility bridge for ExecutionScope Slice 7.

This private module proves only that the frozen Scratch-v1 representation remains
compatible with one purpose-bounded ExecutionScope dispatch plan.  It does not
execute anything and makes no principal scope, runtime, native, cooperative,
synchronization, or performance claim.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import hashlib

from .execution_scope_dispatch_plan_v1 import DispatchPlanV1
from .scratch_contract_artifact_v1 import (
    ScratchContractArtifactMetadataV1,
    ScratchContractArtifactV1,
    validate_scratch_contract_artifact_v1,
)
from .scratch_contract_frontend_v1 import CANONICAL_SCRATCH_SOURCE_V1
from .scratch_contract_ir_v1 import (
    ScratchModuleV1,
    dump_scratch_module_v1,
    validate_scratch_module_v1,
)


_ERROR = "invalid exact invocation-zero compatibility bridge"
_BRIDGE_PROFILE = ("poc0", "execution_scope_scratch_bridge_v1")
_SCRATCH_PROFILE = ("poc0", "scratch_workgroup_u32x256_serial_v1")
_PURPOSE = "scratch-v1-invocation-zero-representation-compatibility-only"
_SCHEMA = "relativity.execution-scope-scratch-bridge-evidence/v1"
_GOLDEN_PATHS = (
    "canonical/scratch_v1.rfrk",
    "canonical/scratch_v1.private-ir.json",
    "canonical/scratch_v1.comp.glsl",
    "canonical/scratch_v1.spv",
    "canonical/scratch_v1.spirv-dis.txt",
    "canonical/scratch_v1.translated-only.msl",
    "canonical/scratch_v1.metadata.json",
    "semantic/histogram-vectors-v1.bin",
    "semantic/histogram-vectors-v1.json",
)
_GOLDEN_SHA256 = (
    "9e82ed9b07021b9912b695e45218fbd96f2878f8765975d525ad4fa03d5ff3b2",
    "b2994e7ec0e6e98163c480518a79fb90cef978331d4eca5f2285aa04e3e1bf2b",
    "f3b159cc6013c5cfc954d3d878aa8d757f058947454476255c29436043b4325b",
    "e9d92bea177664219d1cb808eabc774ce6bc56498fee90496c4dca408c950c2d",
    "ff8f61dfbca5ba7ddac6dbf55b29e6f8a61b0ab7f08dc87bb36cb1d448b8f732",
    "071a3201dcc2645ad83a45e4bab14f8c80e2c4847d206ebf69a9dd4daa81be0d",
    "16d868947a91fed2aff1ebd56d238d6693a8d644360a994a4f4bc7fceba07fd5",
    "2d599c8a22bd8b13ea86ff5e9f18b933d79385369439354447ca3e5d64523262",
    "baf45dfe92ed3c8e266fa6142b7e169686d05388c8dd203630aa09024de68a79",
)


class ScratchBridgeErrorV1(ValueError):
    """A Scratch or ExecutionScope compatibility fact failed closed."""


def _fail() -> None:
    raise ScratchBridgeErrorV1(_ERROR)


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _exact_int_tuple(value: object, expected: tuple[int, ...]) -> bool:
    return (
        type(value) is tuple and len(value) == len(expected)
        and all(type(item) is int and item == wanted for item, wanted in zip(value, expected))
    )


def _exact_tree_matches(value: object, expected: object) -> bool:
    """Compare only after recursively proving every record/container/scalar type."""
    if type(value) is not type(expected):
        return False
    if type(expected) is tuple:
        return len(value) == len(expected) and all(  # type: ignore[arg-type]
            _exact_tree_matches(observed, wanted)
            for observed, wanted in zip(value, expected)  # type: ignore[arg-type]
        )
    if is_dataclass(expected):
        return all(
            _exact_tree_matches(getattr(value, field.name), getattr(expected, field.name))
            for field in fields(expected)
        )
    if type(expected) in {str, int, bool, bytes, type(None)}:
        return value == expected
    return False


@dataclass(frozen=True, slots=True)
class ScratchGoldenBundleV1:
    """Exact immutable Scratch source/IR/artifact/oracle bytes under review."""

    scratch_source: bytes
    scratch_private_ir: bytes
    glsl: bytes
    spirv: bytes
    spirv_disassembly: bytes
    msl: bytes
    metadata_json: bytes
    histogram_oracle_bytes: bytes
    histogram_oracle_json: bytes

    def __post_init__(self) -> None:
        if type(self) is not ScratchGoldenBundleV1:
            raise TypeError("ScratchGoldenBundleV1 subclasses are unsupported")
        _validate_bundle(self)


@dataclass(frozen=True, slots=True)
class ScratchDispatchRepresentationV1:
    """Purpose-bounded physical/logical representation; never an execution API."""

    profile: tuple[str, str]
    purpose: str
    logical_invocations: tuple[int, ...]
    physical_invocations: tuple[int, ...]
    physical_workgroups: tuple[tuple[int, int, int], ...]
    active_logical_invocation: int
    active_physical_invocation: tuple[int, int, int]
    effect_invocations: tuple[int, ...]
    scratch_access_invocations: tuple[int, ...]
    initialization_indices: tuple[int, ...]
    initialization_unconditional: bool
    initialization_before_first_load: bool
    second_scratch_declared: bool
    nonzero_lane_access: bool
    uses_barrier: bool
    uses_atomic: bool
    uses_subgroup: bool
    generalized_multi_invocation: bool

    def __post_init__(self) -> None:
        if type(self) is not ScratchDispatchRepresentationV1:
            raise TypeError("ScratchDispatchRepresentationV1 subclasses are unsupported")
        _validate_representation(self)


@dataclass(frozen=True, slots=True)
class ScratchCompatibilityEvidenceV1:
    """Immutable compatibility evidence carrying explicit nonclaims."""

    schema: str
    scratch_profile: tuple[str, str]
    execution_scope_profile: tuple[str, str]
    purpose: str
    logical_count: int
    local_size: tuple[int, int, int]
    groups: tuple[int, int, int]
    active_invocation: tuple[int, int, int]
    frozen_hashes: tuple[tuple[str, str], ...]
    compatible: bool
    representation_compatibility_only: bool
    principal_execution_scope_evidence: bool
    runtime_verified: bool
    native_execution_verified: bool
    cooperative_execution_verified: bool
    performance_verified: bool
    synchronization_claim: None

    def __post_init__(self) -> None:
        if type(self) is not ScratchCompatibilityEvidenceV1:
            raise TypeError("ScratchCompatibilityEvidenceV1 subclasses are unsupported")
        _validate_evidence(self)


def _validate_bundle(bundle: object) -> ScratchGoldenBundleV1:
    try:
        if type(bundle) is not ScratchGoldenBundleV1:
            _fail()
        values = tuple(getattr(bundle, field.name) for field in fields(bundle))
        if len(values) != len(_GOLDEN_SHA256) or any(type(value) is not bytes for value in values):
            _fail()
        if tuple(_sha(value) for value in values) != _GOLDEN_SHA256:
            _fail()
    except ScratchBridgeErrorV1:
        raise
    except Exception as exc:
        raise ScratchBridgeErrorV1(_ERROR) from exc
    return bundle


def _validate_representation(value: object) -> ScratchDispatchRepresentationV1:
    try:
        if type(value) is not ScratchDispatchRepresentationV1:
            _fail()
        exact = {
            "profile": _BRIDGE_PROFILE,
            "purpose": _PURPOSE,
            "logical_invocations": (0,),
            "physical_invocations": tuple(range(64)),
            "physical_workgroups": ((0, 0, 0),),
            "active_logical_invocation": 0,
            "active_physical_invocation": (0, 0, 0),
            "effect_invocations": (0,),
            "scratch_access_invocations": (0,),
            "initialization_indices": tuple(range(256)),
            "initialization_unconditional": True,
            "initialization_before_first_load": True,
            "second_scratch_declared": False,
            "nonzero_lane_access": False,
            "uses_barrier": False,
            "uses_atomic": False,
            "uses_subgroup": False,
            "generalized_multi_invocation": False,
        }
        for name, expected in exact.items():
            observed = getattr(value, name)
            if not _exact_tree_matches(observed, expected):
                _fail()
        if (
            not _exact_int_tuple(value.logical_invocations, (0,))
            or not _exact_int_tuple(value.physical_invocations, tuple(range(64)))
            or not _exact_int_tuple(value.active_physical_invocation, (0, 0, 0))
            or not _exact_int_tuple(value.effect_invocations, (0,))
            or not _exact_int_tuple(value.scratch_access_invocations, (0,))
            or not _exact_int_tuple(value.initialization_indices, tuple(range(256)))
            or type(value.active_logical_invocation) is not int
            or type(value.physical_workgroups) is not tuple
            or len(value.physical_workgroups) != 1
            or not _exact_int_tuple(value.physical_workgroups[0], (0, 0, 0))
        ):
            _fail()
        tuple_fields = (
            value.profile, value.logical_invocations, value.physical_invocations,
            value.physical_workgroups, value.active_physical_invocation,
            value.effect_invocations, value.scratch_access_invocations,
            value.initialization_indices,
        )
        if any(type(item) is not tuple for item in tuple_fields):
            _fail()
        bool_fields = (
            value.initialization_unconditional, value.initialization_before_first_load,
            value.second_scratch_declared, value.nonzero_lane_access, value.uses_barrier,
            value.uses_atomic, value.uses_subgroup, value.generalized_multi_invocation,
        )
        if any(type(item) is not bool for item in bool_fields):
            _fail()
    except ScratchBridgeErrorV1:
        raise
    except Exception as exc:
        raise ScratchBridgeErrorV1(_ERROR) from exc
    return value


def _validate_plan(plan: object) -> DispatchPlanV1:
    try:
        if type(plan) is not DispatchPlanV1:
            _fail()
        if (
            plan.profile != ("poc0", "execution_scope_ir_v1")
            or type(plan.logical_count) is not int or plan.logical_count != 1
            or not _exact_int_tuple(plan.local_size, (64, 1, 1))
            or not _exact_int_tuple(plan.groups, (1, 1, 1))
            or plan.ordering_claim is not None or plan.synchronization_claim is not None
            or plan.adapter_call_required is not True
            or plan.must_return_before_effects(0) is not False
            or any(plan.must_return_before_effects(lane) is not True for lane in range(1, 64))
        ):
            _fail()
    except ScratchBridgeErrorV1:
        raise
    except Exception as exc:
        raise ScratchBridgeErrorV1(_ERROR) from exc
    return plan


def _validate_scratch_facts(
    module: object,
    artifact: object,
    metadata: object,
    bundle: ScratchGoldenBundleV1,
) -> None:
    try:
        validate_scratch_module_v1(module)
        validate_scratch_contract_artifact_v1(artifact)
        if (
            type(module) is not ScratchModuleV1
            or module.profile != _SCRATCH_PROFILE
            or type(artifact) is not ScratchContractArtifactV1
            or type(metadata) is not ScratchContractArtifactMetadataV1
            or metadata is not artifact.metadata
        ):
            _fail()

        entry = module.entries[0]
        region = entry.body[0]
        scratch = module.scratch[0]
        initializers = region.operations[:256]
        if (
            scratch.id != "t0" or scratch.name != "bins"
            or scratch.address_space.value != "workgroup"
            or scratch.lifetime.value != "workgroup_execution"
            or scratch.access.value != "readwrite"
            or scratch.binding is not None or scratch.allocation_id is not None
            or entry.protocol.local_size != (64, 1, 1)
            or entry.protocol.workgroups != (1, 1, 1)
            or entry.protocol.active_invocation != (0, 0, 0)
            or entry.protocol.uses_barrier or entry.protocol.uses_atomic or entry.protocol.uses_subgroup
            or region.external_order != ("r0", "r1")
            or region.scratch_order != ("t0", "t0")
            or len(initializers) != 256
            or tuple(operation.index for operation in initializers) != tuple(range(256))
            or any(operation.invocation != (0, 0, 0) or operation.conditional
                   or not operation.definite or operation.reads_scratch for operation in initializers)
            or any(operation.invocation != (0, 0, 0) for operation in region.operations)
        ):
            _fail()

        if (
            metadata.scratch_id != "t0" or metadata.address_space != "workgroup"
            or metadata.storage_class != "static_shader"
            or metadata.lifetime != "one_workgroup_execution"
            or metadata.host_binding is not None or metadata.host_allocation_id is not None
            or metadata.host_prefill or metadata.host_readback or metadata.dynamic_bytes != 0
            or metadata.local_size != (64, 1, 1) or metadata.workgroups != (1, 1, 1)
            or metadata.active_invocation != (0, 0, 0)
            or metadata.execution_mode != "serial_invocation_zero"
            or metadata.external_binding_change != 0
            or metadata.uses_barrier or metadata.uses_atomic or metadata.uses_subgroup
            or metadata.native_execution_verified or metadata.cooperative_execution_verified
            or metadata.performance_verified
        ):
            _fail()

        if CANONICAL_SCRATCH_SOURCE_V1.encode("ascii") != bundle.scratch_source:
            _fail()
        if dump_scratch_module_v1(module).encode("ascii") != bundle.scratch_private_ir:
            _fail()
        artifact_bytes = (
            artifact.glsl_source.encode("utf-8"), artifact.spirv,
            artifact.spirv_disassembly.encode("utf-8"), artifact.msl_source.encode("utf-8"),
            artifact.metadata_json.encode("ascii"),
        )
        golden_artifact_bytes = (
            bundle.glsl, bundle.spirv, bundle.spirv_disassembly, bundle.msl, bundle.metadata_json,
        )
        if artifact_bytes != golden_artifact_bytes:
            _fail()
    except ScratchBridgeErrorV1:
        raise
    except Exception as exc:
        raise ScratchBridgeErrorV1(_ERROR) from exc


def _validate_evidence(value: object) -> ScratchCompatibilityEvidenceV1:
    try:
        if type(value) is not ScratchCompatibilityEvidenceV1:
            _fail()
        expected = {
            "schema": _SCHEMA,
            "scratch_profile": _SCRATCH_PROFILE,
            "execution_scope_profile": _BRIDGE_PROFILE,
            "purpose": _PURPOSE,
            "logical_count": 1,
            "local_size": (64, 1, 1),
            "groups": (1, 1, 1),
            "active_invocation": (0, 0, 0),
            "frozen_hashes": tuple(zip(_GOLDEN_PATHS, _GOLDEN_SHA256)),
            "compatible": True,
            "representation_compatibility_only": True,
            "principal_execution_scope_evidence": False,
            "runtime_verified": False,
            "native_execution_verified": False,
            "cooperative_execution_verified": False,
            "performance_verified": False,
            "synchronization_claim": None,
        }
        for name, expected_value in expected.items():
            observed = getattr(value, name)
            if not _exact_tree_matches(observed, expected_value):
                _fail()
    except ScratchBridgeErrorV1:
        raise
    except Exception as exc:
        raise ScratchBridgeErrorV1(_ERROR) from exc
    return value


def validate_execution_scope_scratch_bridge_v1(
    scratch_module: ScratchModuleV1,
    scratch_artifact: ScratchContractArtifactV1,
    scratch_metadata: ScratchContractArtifactMetadataV1,
    dispatch_representation: ScratchDispatchRepresentationV1,
    dispatch_plan: DispatchPlanV1,
    golden_bundle: ScratchGoldenBundleV1,
) -> ScratchCompatibilityEvidenceV1:
    """Validate exact frozen Scratch compatibility and return immutable evidence.

    Invalid direct representation or plan facts fail before Scratch artifacts are
    accepted.  The function is pure: it neither dispatches nor writes artifacts.
    """
    try:
        checked_representation = _validate_representation(dispatch_representation)
        checked_plan = _validate_plan(dispatch_plan)
        checked_bundle = _validate_bundle(golden_bundle)
        _validate_scratch_facts(
            scratch_module, scratch_artifact, scratch_metadata, checked_bundle,
        )
        return ScratchCompatibilityEvidenceV1(
            schema=_SCHEMA, scratch_profile=_SCRATCH_PROFILE,
            execution_scope_profile=checked_representation.profile,
            purpose=checked_representation.purpose, logical_count=checked_plan.logical_count,
            local_size=checked_plan.local_size, groups=checked_plan.groups,
            active_invocation=checked_representation.active_physical_invocation,
            frozen_hashes=tuple(zip(_GOLDEN_PATHS, _GOLDEN_SHA256)),
            compatible=True, representation_compatibility_only=True,
            principal_execution_scope_evidence=False, runtime_verified=False,
            native_execution_verified=False, cooperative_execution_verified=False,
            performance_verified=False, synchronization_claim=None,
        )
    except ScratchBridgeErrorV1:
        raise
    except Exception as exc:
        raise ScratchBridgeErrorV1(_ERROR) from exc


__all__ = (
    "ScratchBridgeErrorV1",
    "ScratchCompatibilityEvidenceV1",
    "ScratchDispatchRepresentationV1",
    "ScratchGoldenBundleV1",
    "validate_execution_scope_scratch_bridge_v1",
)
