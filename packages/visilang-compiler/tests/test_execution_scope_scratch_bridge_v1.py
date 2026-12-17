"""ExecutionScope Contract Slice 7: exact Scratch invocation-zero bridge."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
from pathlib import Path

import pytest

from relativity_kernel_dsl.execution_scope_contract_frontend_v1 import (
    CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1,
    parse_execution_scope_contract_v1,
)
from relativity_kernel_dsl.execution_scope_contract_ir_v1 import lower_execution_scope_module_v1
from relativity_kernel_dsl.execution_scope_dispatch_plan_v1 import (
    DispatchPlanV1,
    plan_dispatch_v1,
)
from relativity_kernel_dsl.execution_scope_scratch_bridge_v1 import (
    ScratchBridgeErrorV1,
    ScratchCompatibilityEvidenceV1,
    ScratchDispatchRepresentationV1,
    ScratchGoldenBundleV1,
    validate_execution_scope_scratch_bridge_v1,
)
from relativity_kernel_dsl.scratch_contract_artifact_v1 import (
    ExternalBindingMetadataV1,
    ScratchContractArtifactMetadataV1,
    ScratchContractArtifactV1,
)
from relativity_kernel_dsl.scratch_contract_frontend_v1 import (
    CANONICAL_SCRATCH_SOURCE_V1,
    parse_scratch_contract_v1,
)
from relativity_kernel_dsl.scratch_contract_ir_v1 import lower_scratch_module_v1


ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/scratch-contract-v1"
SCRATCH_SOURCE_ID = "scratch/canonical-v1.rfrk"
SCOPE_SOURCE_ID = "execution-scope/scratch-bridge-v1.rfrk"
GOLDEN_PATHS = (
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


def _scratch_module():
    return lower_scratch_module_v1(
        parse_scratch_contract_v1(CANONICAL_SCRATCH_SOURCE_V1, source_id=SCRATCH_SOURCE_ID)
    )


def _scope_module():
    return lower_execution_scope_module_v1(
        parse_execution_scope_contract_v1(
            CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1, source_id=SCOPE_SOURCE_ID,
        )
    )


def _plan(count: int = 1) -> DispatchPlanV1:
    return plan_dispatch_v1(_scope_module(), count, (64, 1, 1))


def _golden_bytes(path: str) -> bytes:
    return (GOLDEN / path).read_bytes()


def _metadata() -> ScratchContractArtifactMetadataV1:
    document = json.loads(_golden_bytes("canonical/scratch_v1.metadata.json"))
    scratch = document["scratch"]
    execution = document["execution"]
    tools = document["tools"]
    artifacts = document["artifacts"]
    claims = document["claims"]
    forbidden = document["forbidden_features"]
    return ScratchContractArtifactMetadataV1(
        schema=document["schema"], scratch_id=scratch["id"],
        element_type=scratch["element_type"], rank=scratch["rank"], extent=scratch["extent"],
        byte_length=scratch["byte_length"], element_alignment=scratch["element_alignment"],
        address_space=scratch["address_space"], storage_class=scratch["storage_class"],
        lifetime=scratch["lifetime"], initialization=scratch["initialization"],
        access=scratch["access"], host_binding=scratch["host_binding"],
        host_allocation_id=scratch["host_allocation_id"], host_prefill=scratch["host_prefill"],
        host_readback=scratch["host_readback"], dynamic_bytes=scratch["dynamic_bytes"],
        local_size=tuple(execution["local_size"]), workgroups=tuple(execution["workgroups"]),
        active_invocation=tuple(execution["active_invocation"]), execution_mode=execution["mode"],
        external_bindings=tuple(
            ExternalBindingMetadataV1(item["resource_id"], item["name"], item["binding"], item["access"])
            for item in document["external_bindings"]
        ),
        external_binding_change=document["external_binding_change"],
        glslang_version=tools["glslangValidator"]["version"],
        glslang_sha256=tools["glslangValidator"]["sha256"],
        spirv_dis_version=tools["spirv-dis"]["version"],
        spirv_dis_sha256=tools["spirv-dis"]["sha256"],
        spirv_cross_version=tools["spirv-cross"]["version"],
        spirv_cross_sha256=tools["spirv-cross"]["sha256"],
        glsl_sha256=artifacts["glsl_sha256"], spirv_sha256=artifacts["spirv_sha256"],
        spirv_disassembly_sha256=artifacts["spirv_disassembly_sha256"],
        msl_sha256=artifacts["msl_sha256"],
        native_execution_verified=claims["native_execution_verified"],
        cooperative_execution_verified=claims["cooperative_execution_verified"],
        performance_verified=claims["performance_verified"],
        uses_barrier=forbidden["uses_barrier"], uses_atomic=forbidden["uses_atomic"],
        uses_subgroup=forbidden["uses_subgroup"],
    )


def _artifact(metadata: ScratchContractArtifactMetadataV1 | None = None) -> ScratchContractArtifactV1:
    metadata = _metadata() if metadata is None else metadata
    return ScratchContractArtifactV1(
        source_id=SCRATCH_SOURCE_ID,
        glsl_source=_golden_bytes("canonical/scratch_v1.comp.glsl").decode("utf-8"),
        spirv=_golden_bytes("canonical/scratch_v1.spv"),
        spirv_disassembly=_golden_bytes("canonical/scratch_v1.spirv-dis.txt").decode("utf-8"),
        msl_source=_golden_bytes("canonical/scratch_v1.translated-only.msl").decode("utf-8"),
        metadata=metadata,
        metadata_json=_golden_bytes("canonical/scratch_v1.metadata.json").decode("ascii"),
    )


def _bundle() -> ScratchGoldenBundleV1:
    return ScratchGoldenBundleV1(*(_golden_bytes(path) for path in GOLDEN_PATHS))


def _representation() -> ScratchDispatchRepresentationV1:
    return ScratchDispatchRepresentationV1(
        profile=("poc0", "execution_scope_scratch_bridge_v1"),
        purpose="scratch-v1-invocation-zero-representation-compatibility-only",
        logical_invocations=(0,), physical_invocations=tuple(range(64)),
        physical_workgroups=((0, 0, 0),), active_logical_invocation=0,
        active_physical_invocation=(0, 0, 0), effect_invocations=(0,),
        scratch_access_invocations=(0,), initialization_indices=tuple(range(256)),
        initialization_unconditional=True, initialization_before_first_load=True,
        second_scratch_declared=False, nonzero_lane_access=False,
        uses_barrier=False, uses_atomic=False, uses_subgroup=False,
        generalized_multi_invocation=False,
    )


def _bridge(module=None, artifact=None, metadata=None, representation=None, plan=None, bundle=None):
    artifact = _artifact() if artifact is None else artifact
    return validate_execution_scope_scratch_bridge_v1(
        _scratch_module() if module is None else module,
        artifact,
        artifact.metadata if metadata is None else metadata,
        _representation() if representation is None else representation,
        _plan() if plan is None else plan,
        _bundle() if bundle is None else bundle,
    )


def _forge(value, **changes):
    forged = object.__new__(type(value))
    for name in value.__dataclass_fields__:
        object.__setattr__(forged, name, changes.get(name, getattr(value, name)))
    return forged


class _StringSubclass(str):
    pass


class _IntSubclass(int):
    pass


class _ThrowingString(str):
    compared = False

    def __eq__(self, other: object) -> bool:
        type(self).compared = True
        raise AssertionError("hostile nested equality must not be observed")

    def __ne__(self, other: object) -> bool:
        type(self).compared = True
        raise AssertionError("hostile nested inequality must not be observed")


def test_exact_bridge_produces_only_frozen_representation_compatibility_evidence() -> None:
    evidence = _bridge()
    assert type(evidence) is ScratchCompatibilityEvidenceV1
    assert not hasattr(evidence, "__dict__")
    with pytest.raises(FrozenInstanceError):
        evidence.compatible = False
    assert evidence.schema == "relativity.execution-scope-scratch-bridge-evidence/v1"
    assert evidence.scratch_profile == ("poc0", "scratch_workgroup_u32x256_serial_v1")
    assert evidence.execution_scope_profile == ("poc0", "execution_scope_scratch_bridge_v1")
    assert evidence.logical_count == 1 and evidence.local_size == (64, 1, 1)
    assert evidence.groups == (1, 1, 1) and evidence.active_invocation == (0, 0, 0)
    assert evidence.compatible is True and evidence.representation_compatibility_only is True
    assert (evidence.principal_execution_scope_evidence, evidence.runtime_verified,
            evidence.native_execution_verified, evidence.cooperative_execution_verified,
            evidence.performance_verified) == (False, False, False, False, False)
    assert evidence.synchronization_claim is None
    assert tuple(path for path, _digest in evidence.frozen_hashes) == GOLDEN_PATHS


def test_nested_str_subclasses_in_representation_profile_and_evidence_hashes_fail_closed() -> None:
    representation = _forge(
        _representation(),
        profile=(_StringSubclass("poc0"), "execution_scope_scratch_bridge_v1"),
    )
    with pytest.raises(ScratchBridgeErrorV1, match="exact invocation-zero compatibility"):
        _bridge(representation=representation)

    evidence = _bridge()
    poisoned_hashes = (
        (_StringSubclass(evidence.frozen_hashes[0][0]), evidence.frozen_hashes[0][1]),
        *evidence.frozen_hashes[1:],
    )
    with pytest.raises(ScratchBridgeErrorV1, match="exact invocation-zero compatibility"):
        replace(evidence, frozen_hashes=poisoned_hashes)


def test_recursive_exact_checks_reject_nested_scalar_tuple_mutable_and_throwing_values_before_comparison() -> None:
    for field, value in (
        ("physical_workgroups", ((_IntSubclass(0), 0, 0),)),
        ("physical_workgroups", ((False, 0, 0),)),
        ("profile", (["poc0"], "execution_scope_scratch_bridge_v1")),
    ):
        representation = _forge(_representation(), **{field: value})
        with pytest.raises(ScratchBridgeErrorV1, match="exact invocation-zero compatibility"):
            _bridge(representation=representation)

    _ThrowingString.compared = False
    throwing = _forge(
        _representation(),
        profile=(_ThrowingString("poc0"), "execution_scope_scratch_bridge_v1"),
    )
    with pytest.raises(ScratchBridgeErrorV1, match="exact invocation-zero compatibility"):
        _bridge(representation=throwing)
    assert _ThrowingString.compared is False


@pytest.mark.parametrize("count", (0, 2, 64))
def test_count_zero_or_more_than_one_rejects_scratch_generalization(count: int) -> None:
    valid = _plan()
    groups_x = 0 if count == 0 else 1
    forged = _forge(valid, logical_count=count, groups=(groups_x, 1, 1))
    with pytest.raises(ScratchBridgeErrorV1, match="exact invocation-zero compatibility"):
        _bridge(plan=forged)


@pytest.mark.parametrize("field,value", (
    ("local_size", (32, 1, 1)),
    ("local_size", (True, 1, 1)),
    ("groups", (0, 1, 1)),
    ("groups", (2, 1, 1)),
    ("groups", (True, 1, 1)),
    ("logical_count", 2),
    ("logical_count", True),
    ("ordering_claim", "ordered"),
    ("synchronization_claim", "barrier"),
))
def test_plan_local_group_count_ordering_and_sync_drift_fail_closed(field: str, value: object) -> None:
    plan = _forge(_plan(), **{field: value})
    with pytest.raises(ScratchBridgeErrorV1, match="exact invocation-zero compatibility"):
        _bridge(plan=plan)


@pytest.mark.parametrize("field,value", (
    ("logical_invocations", (0, 1)),
    ("logical_invocations", (False,)),
    ("physical_invocations", tuple(range(63))),
    ("physical_invocations", (False, *range(1, 64))),
    ("physical_workgroups", ((0, 0, 0), (1, 0, 0))),
    ("active_logical_invocation", 1),
    ("active_physical_invocation", (1, 0, 0)),
    ("effect_invocations", (0, 1)),
    ("scratch_access_invocations", (0, 1)),
    ("initialization_indices", tuple(range(255))),
    ("initialization_unconditional", False),
    ("initialization_before_first_load", False),
    ("second_scratch_declared", True),
    ("nonzero_lane_access", True),
    ("uses_barrier", True),
    ("uses_atomic", True),
    ("uses_subgroup", True),
    ("generalized_multi_invocation", True),
))
def test_multi_invocation_partial_conditional_access_and_sync_attacks_fail_closed(field: str, value: object) -> None:
    representation = _forge(_representation(), **{field: value})
    with pytest.raises(ScratchBridgeErrorV1, match="exact invocation-zero compatibility"):
        _bridge(representation=representation)


@pytest.mark.parametrize("attack", ("second-scratch", "address", "lifetime", "effect", "id", "binding", "allocation", "partial-init"))
def test_scratch_ir_address_lifetime_effect_id_and_initialization_drift_fail_closed(attack: str) -> None:
    module = _scratch_module()
    entry = module.entries[0]
    region = entry.body[0]
    if attack == "second-scratch":
        forged = replace(module, scratch=(module.scratch[0], module.scratch[0]))
    elif attack == "address":
        forged = replace(module, scratch=(replace(module.scratch[0], address_space="private"),))
    elif attack == "lifetime":
        forged = replace(module, scratch=(replace(module.scratch[0], lifetime="dispatch"),))
    elif attack == "effect":
        forged_region = replace(region, scratch_effects=())
        forged = replace(module, entries=(replace(entry, body=(forged_region,)),))
    elif attack == "id":
        forged = replace(module, scratch=(replace(module.scratch[0], id="t1"),))
    elif attack == "binding":
        forged = replace(module, scratch=(replace(module.scratch[0], binding=2),))
    elif attack == "allocation":
        forged = replace(module, scratch=(replace(module.scratch[0], allocation_id="a0"),))
    else:
        forged_region = replace(region, operations=region.operations[:255] + region.operations[256:])
        forged = replace(module, entries=(replace(entry, body=(forged_region,)),))
    with pytest.raises(Exception, match="invalid Scratch-v1 candidate IR|exact invocation-zero compatibility"):
        _bridge(module=forged)


@pytest.mark.parametrize("field", (
    "scratch_source", "scratch_private_ir", "glsl", "spirv", "spirv_disassembly",
    "msl", "metadata_json", "histogram_oracle_bytes", "histogram_oracle_json",
))
def test_every_frozen_source_ir_artifact_metadata_and_oracle_byte_drift_fails(field: str) -> None:
    bundle = _bundle()
    forged = _forge(bundle, **{field: getattr(bundle, field) + b"\x00"})
    with pytest.raises(ScratchBridgeErrorV1, match="exact invocation-zero compatibility"):
        _bridge(bundle=forged)


def test_artifact_metadata_prefill_readback_claim_and_payload_drift_fail_closed() -> None:
    artifact = _artifact()
    for field, value in (
        ("host_prefill", True), ("host_readback", True),
        ("native_execution_verified", True), ("uses_barrier", True),
    ):
        metadata = _forge(artifact.metadata, **{field: value})
        forged = _forge(artifact, metadata=metadata)
        with pytest.raises(ScratchBridgeErrorV1, match="exact invocation-zero compatibility"):
            _bridge(artifact=forged, metadata=metadata)
    forged_payload = _forge(artifact, spirv=artifact.spirv + b"\x00")
    with pytest.raises(ScratchBridgeErrorV1, match="exact invocation-zero compatibility"):
        _bridge(artifact=forged_payload, metadata=artifact.metadata)


def test_metadata_must_be_the_exact_artifact_metadata_record() -> None:
    artifact = _artifact()
    equal_but_distinct = _metadata()
    assert equal_but_distinct == artifact.metadata and equal_but_distinct is not artifact.metadata
    with pytest.raises(ScratchBridgeErrorV1, match="exact invocation-zero compatibility"):
        _bridge(artifact=artifact, metadata=equal_but_distinct)


def test_bridge_never_changes_scratch_source_ir_artifacts_or_oracle_goldens() -> None:
    before = {path: (_golden_bytes(path), (GOLDEN / path).stat().st_mtime_ns) for path in GOLDEN_PATHS}
    first = _bridge()
    second = _bridge()
    after = {path: (_golden_bytes(path), (GOLDEN / path).stat().st_mtime_ns) for path in GOLDEN_PATHS}
    assert first == second
    assert after == before
