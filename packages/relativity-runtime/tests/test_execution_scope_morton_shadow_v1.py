"""ExecutionScope Contract Slice 5: explicit multi-workgroup Morton shadow."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import math
from pathlib import Path
import random
import re

import pytest

from relativity_kernel_dsl.execution_scope_contract_frontend_v1 import (
    CANONICAL_MORTON_SHADOW_SOURCE_V1,
    parse_execution_scope_contract_v1,
)
from relativity_kernel_dsl.execution_scope_contract_ir_v1 import (
    ExecutionScopeIRLoweringErrorV1,
    ScalarTypeV1,
    lower_execution_scope_module_v1,
)
from relativity_kernel_dsl.execution_scope_dispatch_plan_v1 import DispatchPlanV1
from relativity_kernel_dsl.execution_scope_morton_shadow_v1 import (
    MortonShadowArtifactErrorV1,
    MortonShadowArtifactMetadataV1,
    MortonShadowArtifactV1,
    MortonShadowExecutionErrorV1,
    MortonShadowExecutionV1,
    RecordingMortonCPUAdapterV1,
    compile_execution_scope_morton_shadow_v1,
    execute_execution_scope_morton_shadow_v1,
    validate_execution_scope_morton_shadow_artifact_v1,
)


SOURCE_ID = "execution-scope/morton-shadow-v1.rfrk"
COUNTS = (0, 1, 63, 64, 65, 127, 128, 255, 256)
SENTINEL = 0xDEADBEEF


def _module():
    return lower_execution_scope_module_v1(
        parse_execution_scope_contract_v1(CANONICAL_MORTON_SHADOW_SOURCE_V1, source_id=SOURCE_ID)
    )


def _f32(value: float) -> float:
    import struct
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _expand_clean(value: int) -> int:
    value = (value * 0x00010001) & 0xFF0000FF
    value = (value * 0x00000101) & 0x0F00F00F
    value = (value * 0x00000011) & 0xC30C30C3
    return (value * 0x00000005) & 0x49249249


def _oracle(rows: list[tuple[float, float, float, float]], count: int,
            scene_min: tuple[float, float, float], scene_max: tuple[float, float, float]):
    extents = tuple(_f32(_f32(scene_max[a]) - _f32(scene_min[a])) for a in range(3))
    extent = max(extents)
    scale = _f32(_f32(1023.0) / extent) if extent > _f32(1e-9) else _f32(1.0)
    keys = []
    for row in rows[:count]:
        lanes = tuple(_f32(_f32(_f32(row[a]) - _f32(scene_min[a])) * scale) for a in range(3))
        x, y, z = (int(min(max(value, _f32(0.0)), _f32(1023.0))) for value in lanes)
        keys.append(((_expand_clean(x) << 2) | (_expand_clean(y) << 1) | _expand_clean(z)) & 0xFFFFFFFF)
    return tuple(keys), tuple(range(count))


def _case(count: int, kind: str = "random"):
    rng = random.Random(0xC200000 + count)
    if kind == "equal":
        rows = [(3.25, -7.5, 11.0, float((i % 5) + 1) / 8.0) for i in range(count)]
    elif kind == "coincident":
        rows = [(0.0, -0.0, 0.0, 0.0) for _ in range(count)]
    elif kind == "deterministic":
        rows = [
            (_f32((i * 17 % 29) - 14), _f32((i * 7 % 31) - 15),
             _f32((i * 13 % 37) - 18), _f32((i % 9) * 0.125))
            for i in range(count)
        ]
    else:
        rows = [
            (_f32(rng.uniform(-50, 75)), _f32(rng.uniform(-80, 40)),
             _f32(rng.uniform(-20, 90)), _f32(rng.uniform(0, 3)))
            for _ in range(count)
        ]
        if count:
            for i in range(0, count, 11):
                rows[i] = rows[0]
    rows.extend([(999.0, 999.0, 999.0, 999.0), (-999.0, -999.0, -999.0, 999.0)])
    if count:
        lows = [[_f32(row[a] - row[3]) for row in rows[:count]] for a in range(3)]
        highs = [[_f32(row[a] + row[3]) for row in rows[:count]] for a in range(3)]
        scene_min = tuple(_f32(min(axis)) for axis in lows)
        scene_max = tuple(_f32(max(axis)) for axis in highs)
    else:
        scene_min, scene_max = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    return rows, scene_min, scene_max


@pytest.fixture(scope="module")
def artifact_pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("execution-scope-morton-shadow-v1")
    return (
        compile_execution_scope_morton_shadow_v1(_module(), root / "first"),
        compile_execution_scope_morton_shadow_v1(_module(), root / "second"),
    )


def test_real_artifact_is_exact_deterministic_and_guarded(artifact_pair):
    first, second = artifact_pair
    assert first == second
    assert type(first) is MortonShadowArtifactV1
    assert not hasattr(first, "__dict__") and not hasattr(first.metadata, "__dict__")
    with pytest.raises(FrozenInstanceError):
        first.glsl_source = "forged"
    glsl = first.glsl_source
    assert glsl.startswith("#version 450\n\nlayout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;")
    assert "uint i = gl_GlobalInvocationID.x;\n    if (i >= ubo.n) return;" in glsl
    guard = glsl.index("if (i >= ubo.n) return;")
    assert guard < glsl.index("positions[i]") < glsl.index("morton[i]") < glsl.index("prim_index[i]")
    assert "readonly buffer Positions" in glsl
    assert "buffer Morton" in glsl and "buffer PrimIndex" in glsl
    assert "positions[i].xyz" in glsl
    assert first.spirv.startswith(b"\x03\x02#\x07")
    assert "OpEntryPoint GLCompute" in first.spirv_disassembly
    assert "OpExecutionMode" in first.spirv_disassembly and "LocalSize 64 1 1" in first.spirv_disassembly
    assert "kernel void main0" in first.msl_source
    branch = first.spirv_disassembly.index("OpBranchConditional")
    position_name = re.search(r'OpMemberName (%\w+) 0 "positions"', first.spirv_disassembly)
    assert position_name is not None
    first_position_access = first.spirv_disassembly.index("OpAccessChain %_ptr_StorageBuffer", branch)
    assert branch < first_position_access
    msl_guard = first.msl_source.index("if (i >= ubo.n)")
    assert msl_guard < first.msl_source.index(".positions[i]", msl_guard)


def test_artifact_has_no_sync_order_native_or_performance_claim(artifact_pair):
    artifact = artifact_pair[0]
    forbidden_spirv = ("OpControlBarrier", "OpMemoryBarrier", "OpAtomic", "GroupNonUniform", "Subgroup")
    forbidden_text = ("barrier", "atomic", "simdgroup", "subgroup")
    assert all(token not in artifact.spirv_disassembly for token in forbidden_spirv)
    assert all(token not in artifact.glsl_source.lower() for token in forbidden_text)
    assert all(token not in artifact.msl_source.lower() for token in forbidden_text)
    metadata = artifact.metadata
    assert type(metadata) is MortonShadowArtifactMetadataV1
    assert metadata.schema == "relativity.execution-scope-morton-shadow-artifact/v1"
    assert metadata.profile == ("poc0", "execution_scope_ir_v1")
    assert metadata.entry_name == "morton_encode"
    assert metadata.count_symbol == "s0"
    assert metadata.local_size == (64, 1, 1)
    assert metadata.bindings == (
        ("r0", "positions", 0, "readonly", "vec4"),
        ("r1", "morton", 1, "writeonly", "u32"),
        ("r2", "prim_index", 2, "writeonly", "u32"),
    )
    assert (metadata.uses_barrier, metadata.uses_atomic, metadata.uses_subgroup) == (False, False, False)
    assert (metadata.ordering_claim, metadata.synchronization_claim) == (None, None)
    assert (metadata.native_execution_verified, metadata.performance_verified) == (False, False)
    document = json.loads(artifact.metadata_json)
    assert document["claims"] == {
        "native_execution_verified": False,
        "ordering": None,
        "performance_verified": False,
        "synchronization": None,
    }
    assert metadata.glsl_sha256 == hashlib.sha256(artifact.glsl_source.encode()).hexdigest()
    assert metadata.spirv_sha256 == hashlib.sha256(artifact.spirv).hexdigest()
    assert metadata.msl_sha256 == hashlib.sha256(artifact.msl_source.encode()).hexdigest()


@pytest.mark.parametrize("count", COUNTS)
@pytest.mark.parametrize("kind", ("deterministic", "random", "equal", "coincident"))
def test_recording_execution_matches_clean_room_morton_and_covers_physical_lanes(
    artifact_pair, count, kind,
):
    rows, scene_min, scene_max = _case(count, kind)
    rows_before = tuple(rows)
    suffix = [SENTINEL, SENTINEL ^ 1, SENTINEL ^ 2]
    morton = [SENTINEL] * count + suffix.copy()
    prim_index = [SENTINEL] * count + suffix.copy()
    adapter = RecordingMortonCPUAdapterV1()

    execution = execute_execution_scope_morton_shadow_v1(
        _module(), artifact_pair[0], count, (64, 1, 1), rows,
        scene_min, scene_max, morton, prim_index, adapter,
    )
    expected_morton, expected_prim = _oracle(rows, count, scene_min, scene_max)
    assert type(execution) is MortonShadowExecutionV1
    assert type(execution.plan) is DispatchPlanV1
    assert execution.plan.groups == ((count + 63) // 64, 1, 1)
    assert tuple(morton[:count]) == expected_morton
    assert tuple(prim_index[:count]) == expected_prim
    assert morton[count:] == suffix and prim_index[count:] == suffix
    assert tuple(rows) == rows_before

    if count == 0:
        assert adapter.dispatch_calls == 0 and adapter.events == ()
        assert execution.adapter_completion is None
    else:
        physical = execution.plan.groups[0] * 64
        assert adapter.dispatch_calls == 1
        assert execution.adapter_completion == "completed"
        assert adapter.physical_invocations == tuple(range(physical))
        assert adapter.active_invocations == tuple(range(count))
        assert adapter.padded_invocations == tuple(range(count, physical))
        assert adapter.read_indices == tuple(range(count))
        assert adapter.morton_write_indices == tuple(range(count))
        assert adapter.prim_index_write_indices == tuple(range(count))
        assert adapter.completed_dispatches == (execution.plan.groups,)
        assert all(i < count for i in adapter.read_indices)
        if count > 64:
            assert max(adapter.active_invocations) >= 64


def test_poisoned_existing_morton_compiler_emitter_oracle_and_host_are_not_used(
    artifact_pair, monkeypatch,
):
    def poison(*_args, **_kwargs):
        raise AssertionError("poisoned pre-existing Morton path was observed")

    import relativity_kernel_dsl.compiler as compiler
    import relativity_kernel_dsl.gpu_bvh_pipeline_reduce_v1 as host
    import relativity_kernel_dsl.scratch_histogram_oracle_v1 as oracle
    monkeypatch.setattr(compiler, "compile_module", poison)
    monkeypatch.setattr(host.GPUBVHPipelineReduceV1, "_dispatch", poison)
    monkeypatch.setattr(oracle, "_expand_bits_clean_room", poison)

    rows, scene_min, scene_max = _case(65)
    morton, prim = [SENTINEL] * 67, [SENTINEL] * 67
    adapter = RecordingMortonCPUAdapterV1()
    execute_execution_scope_morton_shadow_v1(
        _module(), artifact_pair[0], 65, (64, 1, 1), rows,
        scene_min, scene_max, morton, prim, adapter,
    )
    assert tuple(morton[:65]) == _oracle(rows, 65, scene_min, scene_max)[0]


class _ObservationForbidden:
    def __getattribute__(self, name):
        raise AssertionError(f"forbidden observation: {name}")

    def __len__(self):
        raise AssertionError("forbidden len")

    def __iter__(self):
        raise AssertionError("forbidden iter")


@pytest.mark.parametrize("attack", ("artifact", "count", "local_size", "plan", "capacity", "alias", "adapter"))
def test_all_preconditions_fail_before_adapter_dispatch_or_resource_mutation(artifact_pair, attack):
    artifact = artifact_pair[0]
    module = _module()
    rows, scene_min, scene_max = _case(65)
    morton, prim = [SENTINEL] * 68, [SENTINEL] * 68
    adapter = RecordingMortonCPUAdapterV1()
    args = [module, artifact, 65, (64, 1, 1), rows, scene_min, scene_max, morton, prim, adapter]
    if attack == "artifact":
        forged = object.__new__(MortonShadowArtifactV1)
        for field in artifact.__dataclass_fields__:
            object.__setattr__(forged, field, getattr(artifact, field))
        object.__setattr__(forged, "glsl_source", artifact.glsl_source + "\n// forged")
        args[1] = forged
    elif attack == "count": args[2] = True
    elif attack == "local_size": args[3] = (32, 1, 1)
    elif attack == "plan":
        bad_dispatch = replace(
            module.entries[0].body[0],
            count=replace(module.entries[0].body[0].count, type=ScalarTypeV1.F32),
        )
        args[0] = replace(module, entries=(replace(module.entries[0], body=(bad_dispatch,)),))
    elif attack == "capacity": args[7] = [SENTINEL] * 64
    elif attack == "alias": args[8] = args[7]
    else: args[9] = _ObservationForbidden()
    before_morton, before_prim = tuple(morton), tuple(prim)
    with pytest.raises((MortonShadowArtifactErrorV1, MortonShadowExecutionErrorV1, ExecutionScopeIRLoweringErrorV1)):
        execute_execution_scope_morton_shadow_v1(*args)
    assert adapter.events == ()
    assert tuple(morton) == before_morton and tuple(prim) == before_prim


def test_invalid_module_count_and_local_size_fail_before_artifact_observation():
    module = _module()
    bad_dispatch = replace(
        module.entries[0].body[0],
        count=replace(module.entries[0].body[0].count, type=ScalarTypeV1.F32),
    )
    invalid = replace(module, entries=(replace(module.entries[0], body=(bad_dispatch,)),))
    for candidate_module, count, local_size in (
        (invalid, 1, (64, 1, 1)),
        (module, True, (64, 1, 1)),
        (module, 1, (32, 1, 1)),
    ):
        with pytest.raises((ExecutionScopeIRLoweringErrorV1, MortonShadowExecutionErrorV1)):
            execute_execution_scope_morton_shadow_v1(
                candidate_module, _ObservationForbidden(), count, local_size,
                _ObservationForbidden(), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0),
                _ObservationForbidden(), _ObservationForbidden(), _ObservationForbidden(),
            )


def test_artifact_validation_rejects_hash_metadata_local_size_and_translation_drift(artifact_pair):
    artifact = artifact_pair[0]
    attacks = []
    for field, value in (
        ("spirv", artifact.spirv + b"x"),
        ("glsl_source", artifact.glsl_source.replace("local_size_x = 64", "local_size_x = 32")),
        ("msl_source", artifact.msl_source + "\n// atomic"),
    ):
        forged = object.__new__(MortonShadowArtifactV1)
        for name in artifact.__dataclass_fields__:
            object.__setattr__(forged, name, getattr(artifact, name))
        object.__setattr__(forged, field, value)
        attacks.append(forged)
    metadata = object.__new__(MortonShadowArtifactMetadataV1)
    for name in artifact.metadata.__dataclass_fields__:
        object.__setattr__(metadata, name, getattr(artifact.metadata, name))
    object.__setattr__(metadata, "native_execution_verified", True)
    forged = object.__new__(MortonShadowArtifactV1)
    for name in artifact.__dataclass_fields__:
        object.__setattr__(forged, name, getattr(artifact, name))
    object.__setattr__(forged, "metadata", metadata)
    attacks.append(forged)
    for attack in attacks:
        with pytest.raises(MortonShadowArtifactErrorV1, match="invalid Morton shadow artifact"):
            validate_execution_scope_morton_shadow_artifact_v1(attack)


def test_bounded_scene_and_resource_hardening_rejects_before_dispatch(artifact_pair):
    valid_rows, scene_min, scene_max = _case(1)
    attacks = (
        ([], scene_min, scene_max, [SENTINEL], [SENTINEL]),
        (valid_rows, (math.nan, 0.0, 0.0), scene_max, [SENTINEL], [SENTINEL]),
        (valid_rows, scene_min, (math.inf, 1.0, 1.0), [SENTINEL], [SENTINEL]),
        (valid_rows, (2.0, 0.0, 0.0), (1.0, 1.0, 1.0), [SENTINEL], [SENTINEL]),
        (valid_rows, scene_min, scene_max, [SENTINEL], [SENTINEL + (1 << 32)]),
    )
    for rows, low, high, morton, prim in attacks:
        adapter = RecordingMortonCPUAdapterV1()
        before = (tuple(morton), tuple(prim))
        with pytest.raises(MortonShadowExecutionErrorV1):
            execute_execution_scope_morton_shadow_v1(
                _module(), artifact_pair[0], 1, (64, 1, 1), rows,
                low, high, morton, prim, adapter,
            )
        assert adapter.events == () and before == (tuple(morton), tuple(prim))
