"""ExecutionScope Contract Slice 6: one-dispatch nested-serial stable radix."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import random
import re

import pytest

from relativity_kernel_dsl.execution_scope_contract_frontend_v1 import (
    CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1,
    parse_execution_scope_contract_v1,
)
from relativity_kernel_dsl.execution_scope_contract_ir_v1 import (
    ExecutionScopeIRLoweringErrorV1,
    ScalarTypeV1,
    lower_execution_scope_module_v1,
)
from relativity_kernel_dsl.execution_scope_dispatch_plan_v1 import DispatchPlanV1
from relativity_kernel_dsl.execution_scope_radix_serial_v1 import (
    RadixSerialArtifactErrorV1,
    RadixSerialArtifactMetadataV1,
    RadixSerialArtifactV1,
    RadixSerialExecutionErrorV1,
    RadixSerialExecutionV1,
    RadixSerialPassRecordV1,
    RecordingRadixSerialCPUAdapterV1,
    compile_execution_scope_radix_serial_v1,
    execute_execution_scope_radix_serial_v1,
    validate_execution_scope_radix_serial_artifact_v1,
)


SOURCE_ID = "execution-scope/radix-serial-v1.rfrk"
COUNTS = (0, 1, 63, 64, 65, 255, 256)
SENTINEL = 0xDEADBEEF
SHIFTS = (0, 8, 16, 24)


def _module():
    return lower_execution_scope_module_v1(
        parse_execution_scope_contract_v1(
            CANONICAL_RADIX_PASS_SHADOW_SOURCE_V1, source_id=SOURCE_ID,
        )
    )


def _oracle_pass(rows: tuple[tuple[int, int], ...], shift: int):
    hist = [0] * 256
    for key, _incoming in rows:
        hist[(key >> shift) & 0xFF] += 1
    prefix, running = [], 0
    for count in hist:
        prefix.append(running)
        running += count
    output = tuple(sorted(rows, key=lambda row: (row[0] >> shift) & 0xFF))
    cursors = prefix.copy()
    destinations = []
    for key, _incoming in rows:
        digit = (key >> shift) & 0xFF
        destinations.append(cursors[digit])
        cursors[digit] += 1
    return tuple(hist), tuple(prefix), tuple(destinations), output


def _oracle(keys: list[int], incoming: list[int], n: int):
    rows = tuple(zip(keys[:n], incoming[:n]))
    records = []
    for shift in SHIFTS:
        hist, prefix, destinations, rows = _oracle_pass(rows, shift)
        records.append((hist, prefix, destinations, rows))
    return tuple(records), rows


def _case(n: int, kind: str):
    rng = random.Random(0x6AD10000 + n * 17 + sum(map(ord, kind)))
    if kind == "all_equal":
        keys = [0xA5A5A5A5] * n
    elif kind == "equal_byte":
        keys = [((i * 0x01010100) ^ (i << 24) ^ 0x5A) & 0xFFFFFFFF for i in range(n)]
    elif kind == "prefixes":
        keys = [((i % 5) << 24) | ((i % 7) << 16) | ((i % 3) << 8) | (i % 2) for i in range(n)]
    elif kind == "reversed":
        keys = list(reversed(range(n)))
    elif kind == "adversarial":
        base = (0xFFFFFFFF, 0, 0x80000000, 0x7FFFFFFF, 0x01000000, 0x00010000, 0x00000100, 1)
        keys = [base[i % len(base)] ^ ((i % 4) * 0x00010001) for i in range(n)]
    else:
        keys = [rng.randrange(1 << 32) for _ in range(n)]
        for i in range(1, n, 11):
            keys[i] = keys[0]
    incoming = list(range(n))
    rng.shuffle(incoming)
    return keys + [SENTINEL, SENTINEL ^ 1], incoming + [SENTINEL ^ 2, SENTINEL ^ 3]


@pytest.fixture(scope="module")
def artifact_pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("execution-scope-radix-serial-v1")
    return (
        compile_execution_scope_radix_serial_v1(_module(), root / "first"),
        compile_execution_scope_radix_serial_v1(_module(), root / "second"),
    )


def test_real_artifact_is_exact_deterministic_one_dispatch_and_invocation_zero_guarded(artifact_pair):
    first, second = artifact_pair
    assert first == second and type(first) is RadixSerialArtifactV1
    assert not hasattr(first, "__dict__") and not hasattr(first.metadata, "__dict__")
    with pytest.raises(FrozenInstanceError):
        first.glsl_source = "forged"
    glsl = first.glsl_source
    assert glsl.startswith("#version 450\n\nlayout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;")
    assert "uint invocation = gl_GlobalInvocationID.x;\n    if (invocation >= ubo.one) return;" in glsl
    assert glsl.count("for (uint clear_bin = 0u; clear_bin < 256u; ++clear_bin)") == 4
    assert glsl.count("for (uint item = 0u; item < ubo.n; ++item)") == 4
    assert glsl.count("for (uint prefix_bin = 0u; prefix_bin < 256u; ++prefix_bin)") == 4
    assert glsl.count("for (uint scatter_item = 0u; scatter_item < ubo.n; ++scatter_item)") == 4
    positions = [glsl.index(token) for token in (
        "// pass shift 0", "// pass shift 8", "// pass shift 16", "// pass shift 24",
    )]
    assert positions == sorted(positions)
    assert first.spirv.startswith(b"\x03\x02#\x07")
    assert "OpEntryPoint GLCompute" in first.spirv_disassembly
    assert "LocalSize 64 1 1" in first.spirv_disassembly
    assert "kernel void main0" in first.msl_source
    branch = first.spirv_disassembly.index("OpBranchConditional")
    assert branch < first.spirv_disassembly.index("OpAccessChain %_ptr_StorageBuffer", branch)
    msl_guard = first.msl_source.index("if (invocation >= ubo.one)")
    assert msl_guard < first.msl_source.index(".hist[", msl_guard)


def test_artifact_metadata_denies_sync_native_and_performance_claims(artifact_pair):
    artifact = artifact_pair[0]
    forbidden_spirv = ("OpControlBarrier", "OpMemoryBarrier", "OpAtomic", "GroupNonUniform", "Subgroup")
    forbidden_text = ("barrier", "atomic", "simdgroup", "subgroup")
    assert all(token not in artifact.spirv_disassembly for token in forbidden_spirv)
    assert all(token not in artifact.glsl_source.lower() for token in forbidden_text)
    assert all(token not in artifact.msl_source.lower() for token in forbidden_text)
    metadata = artifact.metadata
    assert type(metadata) is RadixSerialArtifactMetadataV1
    assert metadata.schema == "relativity.execution-scope-radix-serial-artifact/v1"
    assert metadata.profile == ("poc0", "execution_scope_ir_v1")
    assert metadata.entry_name == "radix_sort_pass"
    assert metadata.count_symbol == "s0"
    assert metadata.local_size == (64, 1, 1)
    assert metadata.logical_dispatch_count == 1
    assert metadata.groups == (1, 1, 1)
    assert metadata.shifts == SHIFTS
    assert metadata.final_key_role == "morton" and metadata.final_index_role == "prim_index"
    assert metadata.zero_data_count_policy == "dispatch-one-for-explicit-four-pass-role-completion"
    assert metadata.bindings == (
        ("r0", "hist", 0, "readwrite", "u32"),
        ("r1", "morton", 1, "readwrite", "u32"),
        ("r2", "prefix", 2, "readwrite", "u32"),
        ("r3", "morton_tmp", 3, "readwrite", "u32"),
        ("r4", "prim_index_tmp", 4, "readwrite", "u32"),
        ("r5", "prim_index", 5, "readwrite", "u32"),
    )
    assert (metadata.uses_barrier, metadata.uses_atomic, metadata.uses_subgroup) == (False, False, False)
    assert (metadata.native_execution_verified, metadata.performance_verified) == (False, False)
    assert metadata.synchronization_claim is None
    document = json.loads(artifact.metadata_json)
    assert document["claims"] == {
        "native_execution_verified": False,
        "performance_verified": False,
        "synchronization": None,
    }
    assert metadata.glsl_sha256 == hashlib.sha256(artifact.glsl_source.encode()).hexdigest()
    assert metadata.spirv_sha256 == hashlib.sha256(artifact.spirv).hexdigest()
    assert metadata.msl_sha256 == hashlib.sha256(artifact.msl_source.encode()).hexdigest()


@pytest.mark.parametrize("n", COUNTS)
@pytest.mark.parametrize("kind", ("all_equal", "equal_byte", "prefixes", "reversed", "adversarial", "random"))
def test_one_completion_dispatch_matches_independent_four_pass_stable_oracle(
    artifact_pair, n, kind,
):
    keys, incoming = _case(n, kind)
    keys_before, incoming_before = tuple(keys), tuple(incoming)
    key_tmp = [SENTINEL] * n + [SENTINEL ^ 4, SENTINEL ^ 5]
    index_tmp = [SENTINEL] * n + [SENTINEL ^ 6, SENTINEL ^ 7]
    hist = [SENTINEL] * 256 + [SENTINEL ^ 8]
    prefix = [SENTINEL] * 256 + [SENTINEL ^ 9]
    suffixes = tuple(map(tuple, (keys[n:], incoming[n:], key_tmp[n:], index_tmp[n:], hist[256:], prefix[256:])))
    expected_passes, expected_final = _oracle(keys, incoming, n)
    adapter = RecordingRadixSerialCPUAdapterV1()

    execution = execute_execution_scope_radix_serial_v1(
        _module(), artifact_pair[0], n, (64, 1, 1),
        hist, keys, prefix, key_tmp, index_tmp, incoming, adapter,
    )

    assert type(execution) is RadixSerialExecutionV1
    assert type(execution.plan) is DispatchPlanV1
    assert execution.plan.logical_count == 1
    assert execution.plan.groups == (1, 1, 1)
    assert execution.adapter_completion == "completed"
    assert adapter.dispatch_calls == 1
    assert adapter.physical_invocations == tuple(range(64))
    assert adapter.active_invocations == (0,)
    assert adapter.padded_invocations == tuple(range(1, 64))
    assert adapter.completed_dispatches == ((1, 1, 1),)
    assert len(execution.passes) == 4
    assert tuple(zip(keys[:n], incoming[:n])) == expected_final
    assert tuple(zip(key_tmp[:n], index_tmp[:n])) == expected_passes[2][3]
    assert keys_before[:n] == tuple(_case(n, kind)[0][:n])
    assert incoming_before[:n] == tuple(_case(n, kind)[1][:n])
    assert tuple(map(tuple, (keys[n:], incoming[n:], key_tmp[n:], index_tmp[n:], hist[256:], prefix[256:]))) == suffixes

    for record, shift, expected in zip(execution.passes, SHIFTS, expected_passes):
        exp_hist, exp_prefix, exp_destinations, exp_output = expected
        assert type(record) is RadixSerialPassRecordV1
        assert record.shift == shift
        assert record.histogram == exp_hist and sum(record.histogram) == n
        assert record.exclusive_prefix == exp_prefix
        assert record.exclusive_prefix[0] == 0
        assert all(record.exclusive_prefix[b + 1] == record.exclusive_prefix[b] + record.histogram[b] for b in range(255))
        assert record.destinations == exp_destinations
        assert sorted(record.destinations) == list(range(n))
        assert record.output == exp_output
        assert sorted(value for _key, value in record.output) == sorted(incoming[:n])
        assert len({destination for destination in record.destinations}) == n
    assert tuple(hist[:256]) == expected_passes[-1][0]
    final_cursors = tuple(expected_passes[-1][1][b] + expected_passes[-1][0][b] for b in range(256))
    assert tuple(prefix[:256]) == final_cursors


def test_n_zero_is_still_one_dispatch_and_is_not_generic_zero_dispatch(artifact_pair):
    hist, prefix = [SENTINEL] * 257, [SENTINEL] * 257
    keys, key_tmp, incoming, index_tmp = [SENTINEL], [SENTINEL ^ 1], [SENTINEL ^ 2], [SENTINEL ^ 3]
    adapter = RecordingRadixSerialCPUAdapterV1()
    execution = execute_execution_scope_radix_serial_v1(
        _module(), artifact_pair[0], 0, (64, 1, 1),
        hist, keys, prefix, key_tmp, index_tmp, incoming, adapter,
    )
    assert execution.plan.logical_count == 1 and execution.plan.groups == (1, 1, 1)
    assert adapter.dispatch_calls == 1 and execution.adapter_completion == "completed"
    assert all(record.output == () and record.destinations == () for record in execution.passes)
    assert hist[:256] == [0] * 256 and prefix[:256] == [0] * 256
    assert (keys, key_tmp, incoming, index_tmp) == ([SENTINEL], [SENTINEL ^ 1], [SENTINEL ^ 2], [SENTINEL ^ 3])


def test_poisoned_existing_radix_scan_oracle_compiler_and_hosts_are_not_used(artifact_pair, monkeypatch):
    def poison(*_args, **_kwargs):
        raise AssertionError("poisoned pre-existing radix/Scan path was observed")

    import relativity_kernel_dsl.compiler as compiler
    import relativity_kernel_dsl.gpu_bvh_pipeline_reduce_v1 as reduce_host
    import relativity_kernel_dsl.scratch_histogram_oracle_v1 as histogram_oracle
    monkeypatch.setattr(compiler, "compile_module", poison)
    monkeypatch.setattr(reduce_host.GPUBVHPipelineReduceV1, "_dispatch", poison)
    monkeypatch.setattr(histogram_oracle, "radix_histogram_oracle_v1", poison)
    try:
        import relativity_kernel_dsl.gpu_bvh_pipeline_scan_v1 as scan_host
        monkeypatch.setattr(scan_host.GPUBVHPipelineScanV1, "_dispatch", poison)
    except ImportError:
        pass

    keys, incoming = _case(65, "adversarial")
    execute_execution_scope_radix_serial_v1(
        _module(), artifact_pair[0], 65, (64, 1, 1), [0] * 256, keys,
        [0] * 256, [0] * 65, [0] * 65, incoming, RecordingRadixSerialCPUAdapterV1(),
    )
    assert tuple(zip(keys[:65], incoming[:65])) == _oracle(*_case(65, "adversarial"), 65)[1]


@pytest.mark.parametrize("mutation", ("reversed_prefix", "scatter_before_prefix", "unstable_scatter", "duplicate_write", "missing_write"))
def test_observational_contract_rejects_order_and_write_mutations_before_commit(artifact_pair, monkeypatch, mutation):
    adapter = RecordingRadixSerialCPUAdapterV1()
    keys, incoming = _case(65, "equal_byte")
    resources = ([SENTINEL] * 256, keys, [SENTINEL] * 256, [SENTINEL] * 67, [SENTINEL] * 67, incoming)
    before = tuple(tuple(resource) for resource in resources)
    cls = RecordingRadixSerialCPUAdapterV1
    if mutation == "reversed_prefix":
        original = cls._serial_indices
        monkeypatch.setattr(cls, "_serial_indices", staticmethod(lambda phase, count: tuple(reversed(range(count))) if phase == "prefix" else original(phase, count)))
    elif mutation == "scatter_before_prefix":
        monkeypatch.setattr(cls, "_phase_order", staticmethod(lambda: ("clear", "histogram", "scatter", "prefix")))
    elif mutation == "unstable_scatter":
        original = cls._serial_indices
        monkeypatch.setattr(cls, "_serial_indices", staticmethod(lambda phase, count: tuple(reversed(range(count))) if phase == "scatter" else original(phase, count)))
    elif mutation == "duplicate_write":
        monkeypatch.setattr(cls, "_destination", staticmethod(lambda cursor, source, n: 0 if source == n - 1 and n else cursor))
    else:
        monkeypatch.setattr(cls, "_write_enabled", staticmethod(lambda source, n: source != n - 1))
    with pytest.raises(RadixSerialExecutionErrorV1, match="recording|invariant|complete"):
        execute_execution_scope_radix_serial_v1(
            _module(), artifact_pair[0], 65, (64, 1, 1), *resources, adapter,
        )
    assert tuple(tuple(resource) for resource in resources) == before


class _ObservationForbidden:
    def __getattribute__(self, name):
        raise AssertionError(f"forbidden observation: {name}")
    def __len__(self):
        raise AssertionError("forbidden len")
    def __iter__(self):
        raise AssertionError("forbidden iter")


@pytest.mark.parametrize("attack", ("artifact", "n", "local", "module", "capacity", "domain", "alias", "adapter"))
def test_preconditions_fail_before_dispatch_and_all_resource_mutation(artifact_pair, attack):
    artifact, module = artifact_pair[0], _module()
    keys, incoming = _case(65, "random")
    resources = [[SENTINEL] * 256, keys, [SENTINEL] * 256, [SENTINEL] * 67, [SENTINEL] * 67, incoming]
    adapter = RecordingRadixSerialCPUAdapterV1()
    args = [module, artifact, 65, (64, 1, 1), *resources, adapter]
    if attack == "artifact":
        forged = object.__new__(RadixSerialArtifactV1)
        for field in artifact.__dataclass_fields__: object.__setattr__(forged, field, getattr(artifact, field))
        object.__setattr__(forged, "glsl_source", artifact.glsl_source + "\n// forged")
        args[1] = forged
    elif attack == "n": args[2] = True
    elif attack == "local": args[3] = (32, 1, 1)
    elif attack == "module":
        dispatch = module.entries[0].body[0]
        bad = replace(dispatch, count=replace(dispatch.count, type=ScalarTypeV1.F32))
        args[0] = replace(module, entries=(replace(module.entries[0], body=(bad,)),))
    elif attack == "capacity": args[7] = [SENTINEL] * 64
    elif attack == "domain": args[5][0] = 1 << 32
    elif attack == "alias": args[9] = args[5]
    else: args[10] = _ObservationForbidden()
    before = tuple(tuple(resource) for resource in resources)
    with pytest.raises((RadixSerialArtifactErrorV1, RadixSerialExecutionErrorV1, ExecutionScopeIRLoweringErrorV1)):
        execute_execution_scope_radix_serial_v1(*args)
    assert adapter.dispatch_calls == 0 and adapter.events == ()
    assert tuple(tuple(resource) for resource in resources) == before


def test_invalid_direct_inputs_fail_before_artifact_observation():
    module = _module()
    dispatch = module.entries[0].body[0]
    invalid = replace(module, entries=(replace(module.entries[0], body=(replace(dispatch, count=replace(dispatch.count, type=ScalarTypeV1.F32)),)),))
    for candidate, n, local in ((invalid, 1, (64, 1, 1)), (module, True, (64, 1, 1)), (module, 1, (32, 1, 1))):
        with pytest.raises((ExecutionScopeIRLoweringErrorV1, RadixSerialExecutionErrorV1)):
            execute_execution_scope_radix_serial_v1(
                candidate, _ObservationForbidden(), n, local,
                *([_ObservationForbidden()] * 6), _ObservationForbidden(),
            )


def test_artifact_validation_rejects_integrity_metadata_capacity_and_translation_drift(artifact_pair):
    artifact = artifact_pair[0]
    attacks = []
    for field, value in (
        ("spirv", artifact.spirv + b"x"),
        ("glsl_source", artifact.glsl_source.replace("local_size_x = 64", "local_size_x = 32")),
        ("msl_source", artifact.msl_source + "\n// atomic"),
    ):
        forged = object.__new__(RadixSerialArtifactV1)
        for name in artifact.__dataclass_fields__: object.__setattr__(forged, name, getattr(artifact, name))
        object.__setattr__(forged, field, value)
        attacks.append(forged)
    metadata = object.__new__(RadixSerialArtifactMetadataV1)
    for name in artifact.metadata.__dataclass_fields__: object.__setattr__(metadata, name, getattr(artifact.metadata, name))
    object.__setattr__(metadata, "groups", (2, 1, 1))
    forged = object.__new__(RadixSerialArtifactV1)
    for name in artifact.__dataclass_fields__: object.__setattr__(forged, name, getattr(artifact, name))
    object.__setattr__(forged, "metadata", metadata)
    attacks.append(forged)
    for attack in attacks:
        with pytest.raises(RadixSerialArtifactErrorV1, match="invalid radix serial artifact"):
            validate_execution_scope_radix_serial_artifact_v1(attack)
