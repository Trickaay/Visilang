"""ResourceModel recording Slice 11: exact Scan-v1 BVH digit-0 trace."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
import struct

import pytest

from relativity_kernel_dsl.resource_model_v1 import DTypeV1, MemoryDomainV1
from relativity_kernel_dsl.resource_model_binding_v1 import (
    AdapterKindV1, StorageModeV1, VisibilityV1,
)
from relativity_kernel_dsl.resource_model_recording_arena_v1 import PoisonedIntervalV1
from relativity_kernel_dsl.resource_model_telemetry_v1 import (
    CopyLegKindV1, OperationFactV1, OperationKindV1,
    aggregate_resource_model_telemetry_v1,
)
from relativity_kernel_dsl.resource_model_bvh_digit0_v1 import (
    BVHDigit0FailureStageV1,
    BVHDigit0RecordingTraceV1,
    RecordingClaimEvidenceV1,
    TraceAccessV1,
    TraceOperationV1,
    build_bvh_digit0_recording_trace_v1,
    validate_bvh_digit0_recording_trace_v1,
)

MORTON = (0x01020304, 0x01020301, 0x01020304)
INDEX = (0, 1, 2)
SORTED_MORTON = (0x01020301, 0x01020304, 0x01020304)
SORTED_INDEX = (1, 0, 2)
RESOURCE_IDS = (
    "hist", "prefix", "morton", "morton_tmp", "prim_index", "prim_index_tmp",
)


def _u32(values):
    return struct.pack(f"<{len(values)}I", *values)


def _i32(values):
    return struct.pack(f"<{len(values)}i", *values)


def _clean_histogram(keys):
    bins = [0] * 256
    for key in keys:
        bins[key & 0xFF] += 1
    return tuple(bins)


def _clean_scan(hist):
    out, total = [], 0
    for count in hist:
        out.append(total)
        total += count
    return tuple(out)


def _clean_scatter(keys, indices, prefix):
    cursor = list(prefix)
    out_keys, out_indices = [0] * 3, [0] * 3
    for key, index in zip(keys, indices):
        bucket = key & 0xFF
        destination = cursor[bucket]
        cursor[bucket] += 1
        out_keys[destination] = key
        out_indices[destination] = index
    return tuple(cursor), tuple(out_keys), tuple(out_indices)


def test_exact_six_descriptors_bindings_and_recording_opaque_not_native_classification():
    trace = build_bvh_digit0_recording_trace_v1(MORTON, INDEX)
    assert type(trace) is BVHDigit0RecordingTraceV1
    assert tuple(item.resource_id for item in trace.descriptors) == RESOURCE_IDS
    expected = {
        "hist": (DTypeV1.U32, (256,), 1024),
        "prefix": (DTypeV1.U32, (256,), 1024),
        "morton": (DTypeV1.U32, (3,), 12),
        "morton_tmp": (DTypeV1.U32, (3,), 12),
        "prim_index": (DTypeV1.I32, (3,), 12),
        "prim_index_tmp": (DTypeV1.I32, (3,), 12),
    }
    assert {d.resource_id: (d.dtype, d.shape, d.logical_byte_length) for d in trace.descriptors} == expected
    assert len(trace.bindings) == 6
    assert tuple(row.bindings[0].resource_id for row in trace.bindings) == RESOURCE_IDS
    assert tuple(row.requested_capacity_bytes for row in trace.bindings) == (1024, 1024, 12, 12, 12, 12)
    assert all(row.adapter_kind is AdapterKindV1.RECORDING_BYTES for row in trace.bindings)
    assert all(row.storage_mode is StorageModeV1.HOST for row in trace.bindings)
    assert all(row.visibility is VisibilityV1.CPU_GPU for row in trace.bindings)
    assert all(row.adapter_evidence == () for row in trace.bindings)
    assert trace.aliases == ()
    assert trace.evidence == RecordingClaimEvidenceV1(
        recording_simulation=True,
        gpu_execution_observed=False,
        native_storage_observed=False,
        physical_residency_observed=False,
        zero_copy_observed=False,
        opaque_handle_is_native=False,
    )


def test_exact_upload_histogram_scan_download_validate_scatter_chain_and_tokens():
    trace = build_bvh_digit0_recording_trace_v1(MORTON, INDEX)
    assert tuple(op.operation_id for op in trace.operations) == (
        "upload_morton", "upload_prim_index", "histogram_submit", "histogram_complete",
        "scan_submit", "scan_complete", "download_hist", "download_prefix",
        "validate_prefix", "scatter_submit", "scatter_complete",
    )
    assert tuple(op.kind for op in trace.operations) == (
        "UPLOAD", "UPLOAD", "SUBMIT", "COMPLETE", "SUBMIT", "COMPLETE",
        "DOWNLOAD", "DOWNLOAD", "HOST_VALIDATE", "SUBMIT", "COMPLETE",
    )
    by_id = {op.operation_id: op for op in trace.operations}
    assert by_id["histogram_submit"].accesses == (
        TraceAccessV1("morton", "READ"), TraceAccessV1("hist", "WRITE"),
    )
    assert by_id["scan_submit"].accesses == (
        TraceAccessV1("hist", "READ"), TraceAccessV1("prefix", "WRITE"),
    )
    assert by_id["scatter_submit"].accesses == (
        TraceAccessV1("morton", "READ"), TraceAccessV1("prim_index", "READ"),
        TraceAccessV1("prefix", "READ_WRITE"), TraceAccessV1("morton_tmp", "WRITE"),
        TraceAccessV1("prim_index_tmp", "WRITE"),
    )
    assert by_id["histogram_submit"].dependencies == ("upload_morton", "upload_prim_index")
    assert by_id["histogram_complete"].dependencies == ("histogram_submit",)
    assert by_id["scan_submit"].dependencies == ("histogram_complete",)
    assert by_id["scan_complete"].dependencies == ("scan_submit",)
    assert by_id["download_hist"].dependencies == ("scan_complete",)
    assert by_id["download_prefix"].dependencies == ("download_hist",)
    assert by_id["validate_prefix"].dependencies == ("download_prefix",)
    assert by_id["scatter_submit"].dependencies == ("validate_prefix",)
    assert by_id["scatter_complete"].dependencies == ("scatter_submit",)
    assert tuple(token.operation_id for token in trace.tokens) == tuple(
        by_id[name].token.operation_id for name in ("histogram_submit", "scan_submit", "scatter_submit")
    )
    assert all(op.outcome == "SUCCEEDED" for op in trace.operations)


def test_clean_room_bytes_match_scan_v1_host_digit0_semantics_and_prefix_is_used_as_cursor():
    hist = _clean_histogram(MORTON)
    prefix = _clean_scan(hist)
    cursor, keys, indices = _clean_scatter(MORTON, INDEX, prefix)
    trace = build_bvh_digit0_recording_trace_v1(MORTON, INDEX)
    assert trace.uploaded_morton_bytes == _u32(MORTON)
    assert trace.uploaded_prim_index_bytes == _i32(INDEX)
    assert trace.histogram_bytes == _u32(hist)
    assert trace.prefix_validation_bytes == _u32(prefix)
    assert trace.final_prefix_cursor_bytes == _u32(cursor)
    assert trace.final_morton_tmp_bytes == _u32(keys) == _u32(SORTED_MORTON)
    assert trace.final_prim_index_tmp_bytes == _i32(indices) == _i32(SORTED_INDEX)
    assert trace.final_pairs == tuple(zip(SORTED_MORTON, SORTED_INDEX))
    assert sum(hist) == 3 and prefix[0] == 0
    assert all(prefix[i + 1] == prefix[i] + hist[i] for i in range(255))
    assert prefix[-1] + hist[-1] == 3
    assert trace.insertion_cursor_publication == "GPU_READ_WRITE_EXISTING_SCAN_OUTPUT"


def test_writer_versions_handoffs_copy_legs_and_hand_calculated_telemetry_are_exact():
    trace = build_bvh_digit0_recording_trace_v1(MORTON, INDEX)
    writers = {row.resource_id: tuple(
        (stamp.start, stamp.end, stamp.last_writer_domain, stamp.writer_node_id,
         stamp.version, stamp.publication_sequence)
        for stamp in row.sync_snapshot.writer_versions
    ) for row in trace.final_resources}
    assert writers == {
        "hist": ((0, 1024, MemoryDomainV1.GPU, "radix_histogram_pass", 1, 1),),
        "prefix": ((0, 1024, MemoryDomainV1.GPU, "radix_scatter_pass", 2, 2),),
        "morton": ((0, 12, MemoryDomainV1.HOST, trace.upload_writer_ids[0], 1, 1),),
        "morton_tmp": ((0, 12, MemoryDomainV1.GPU, "radix_scatter_pass", 1, 1),),
        "prim_index": ((0, 12, MemoryDomainV1.HOST, trace.upload_writer_ids[1], 1, 1),),
        "prim_index_tmp": ((0, 12, MemoryDomainV1.GPU, "radix_scatter_pass", 1, 1),),
    }
    assert trace.handoff_count == 2
    assert trace.copy_legs == (
        (CopyLegKindV1.HOST_MATERIALIZE, 12), (CopyLegKindV1.HOST_MAP_WRITE, 12),
        (CopyLegKindV1.HOST_MATERIALIZE, 12), (CopyLegKindV1.HOST_MAP_WRITE, 12),
        (CopyLegKindV1.HOST_OWNED_BYTES_COPY, 1024),
        (CopyLegKindV1.HOST_OWNED_BYTES_COPY, 1024),
    )
    telemetry = trace.telemetry
    assert telemetry.requested_bytes_allocated == 2096
    assert telemetry.peak_live_requested_capacity == 2096
    assert dict(telemetry.operation_counts) == {
        "COMPLETE": 3, "DOWNLOAD": 2, "HANDOFF": 2, "PUBLICATION": 7,
        "SUBMIT": 3, "UPLOAD": 2,
    }
    assert (telemetry.submission_count, telemetry.completion_count,
            telemetry.handoff_count, telemetry.publication_count) == (3, 3, 2, 7)
    assert telemetry.transition_outcomes == (19, 0, 0, 0)
    assert telemetry.durations.measured_count == 0
    assert telemetry.durations.unavailable_count == 31
    assert telemetry.durations.unavailable_reasons == ("RECORDING_NO_CLOCK",)


def test_retained_complete_ledger_exactly_reconstructs_telemetry_and_rejects_mutation():
    trace = build_bvh_digit0_recording_trace_v1(MORTON, INDEX)
    ledger = trace.operation_ledger
    assert aggregate_resource_model_telemetry_v1(ledger) == trace.telemetry
    operation_facts = tuple(
        fact for fact in ledger.facts if type(fact) is OperationFactV1
    )
    reconstructed: dict[str, int] = {}
    for fact in operation_facts:
        reconstructed[fact.kind.value] = reconstructed.get(fact.kind.value, 0) + 1
    assert reconstructed == dict(trace.telemetry.operation_counts)
    assert sum(fact.kind is OperationKindV1.HANDOFF for fact in operation_facts) == 2
    assert sum(fact.kind is OperationKindV1.PUBLICATION for fact in operation_facts) == 7

    attacks = (
        replace(ledger, facts=ledger.facts[:-1]),
        replace(ledger, facts=(ledger.facts[1], ledger.facts[0], *ledger.facts[2:])),
        replace(ledger, facts=(*ledger.facts, ledger.facts[-1])),
        replace(ledger, facts=(replace(ledger.facts[0], transition_id=2), *ledger.facts[1:])),
    )
    for attacked in attacks:
        with pytest.raises(ValueError, match="digit-0 recording evidence mismatch"):
            validate_bvh_digit0_recording_trace_v1(
                replace(trace, operation_ledger=attacked)
            )



def test_poisoning_current_host_helpers_and_production_style_helpers_cannot_change_trace(monkeypatch):
    import relativity_kernel_dsl.gpu_bvh_pipeline_scan_v1 as host
    import relativity_kernel_dsl.resource_model_recording_arena_v1 as arena_module

    expected = build_bvh_digit0_recording_trace_v1(MORTON, INDEX)
    def poison(*_args, **_kwargs):
        raise AssertionError("poisoned external helper was called")
    monkeypatch.setattr(host.GPUBVHPipelineScanV1, "_validate_radix_prefix", poison)
    monkeypatch.setattr(arena_module, "publish_write_v1", poison)
    assert build_bvh_digit0_recording_trace_v1(MORTON, INDEX) == expected


@pytest.mark.parametrize("stage,expected_ids,poison", (
    (BVHDigit0FailureStageV1.HISTOGRAM,
     ("upload_morton", "upload_prim_index", "histogram_submit", "histogram_complete"),
     (("hist", PoisonedIntervalV1(0, 1024, "INJECTED_HISTOGRAM_FAILURE")),)),
    (BVHDigit0FailureStageV1.SCAN,
     ("upload_morton", "upload_prim_index", "histogram_submit", "histogram_complete",
      "scan_submit", "scan_complete"),
     (("prefix", PoisonedIntervalV1(0, 1024, "INJECTED_SCAN_FAILURE")),)),
    (BVHDigit0FailureStageV1.DOWNLOAD,
     ("upload_morton", "upload_prim_index", "histogram_submit", "histogram_complete",
      "scan_submit", "scan_complete", "download_hist"), ()),
    (BVHDigit0FailureStageV1.VALIDATION,
     ("upload_morton", "upload_prim_index", "histogram_submit", "histogram_complete",
      "scan_submit", "scan_complete", "download_hist", "download_prefix", "validate_prefix"), ()),
    (BVHDigit0FailureStageV1.SCATTER,
     ("upload_morton", "upload_prim_index", "histogram_submit", "histogram_complete",
      "scan_submit", "scan_complete", "download_hist", "download_prefix", "validate_prefix",
      "scatter_submit", "scatter_complete"),
     (("prefix", PoisonedIntervalV1(0, 1024, "INJECTED_SCATTER_FAILURE")),
      ("morton_tmp", PoisonedIntervalV1(0, 12, "INJECTED_SCATTER_FAILURE")),
      ("prim_index_tmp", PoisonedIntervalV1(0, 12, "INJECTED_SCATTER_FAILURE")))),
))
def test_failure_closure_has_no_later_operations_no_partial_result_exact_poison_and_no_staging(
    stage, expected_ids, poison,
):
    trace = build_bvh_digit0_recording_trace_v1(MORTON, INDEX, fail_at=stage)
    assert tuple(op.operation_id for op in trace.operations) == expected_ids
    assert trace.failure is not None and trace.failure.stage is stage
    assert trace.final_pairs is None
    assert trace.final_prefix_cursor_bytes is None
    assert trace.final_morton_tmp_bytes is None
    assert trace.final_prim_index_tmp_bytes is None
    assert trace.poisoned_ranges == poison
    assert trace.retained_staging_ids == ()
    assert trace.failure.partial_payload is None
    final = {row.resource_id: row for row in trace.final_resources}
    assert final["morton"].sync_snapshot.initialized_intervals
    assert final["prim_index"].sync_snapshot.initialized_intervals
    if stage is not BVHDigit0FailureStageV1.HISTOGRAM:
        assert final["hist"].sync_snapshot.writer_versions[0].writer_node_id == "radix_histogram_pass"
    if stage in {BVHDigit0FailureStageV1.DOWNLOAD,
                 BVHDigit0FailureStageV1.VALIDATION,
                 BVHDigit0FailureStageV1.SCATTER}:
        assert final["prefix"].sync_snapshot.writer_versions[0].writer_node_id == "radix_bucket_offsets_scan_v1"
    assert final["morton_tmp"].sync_snapshot.writer_versions == ()
    assert final["prim_index_tmp"].sync_snapshot.writer_versions == ()


def test_records_are_frozen_slotted_exact_validation_rejects_hostile_mutations_and_aliases():
    trace = build_bvh_digit0_recording_trace_v1(MORTON, INDEX)
    assert tuple(field.name for field in fields(TraceOperationV1)) == (
        "ordinal", "operation_id", "kind", "node_id", "accesses", "dependencies",
        "token", "outcome", "owned_payload", "copy_legs",
    )
    for value in (trace, trace.evidence, trace.operations[0], trace.operations[2].accesses[0]):
        assert not hasattr(value, "__dict__")
        with pytest.raises(FrozenInstanceError):
            setattr(value, fields(value)[0].name, None)
    validate_bvh_digit0_recording_trace_v1(trace)
    with pytest.raises(ValueError, match="digit-0 recording evidence mismatch"):
        validate_bvh_digit0_recording_trace_v1(replace(trace, aliases=(("hist", "prefix"),)))
    with pytest.raises(ValueError, match="digit-0 recording evidence mismatch"):
        validate_bvh_digit0_recording_trace_v1(replace(
            trace, operations=(trace.operations[0], trace.operations[0], *trace.operations[2:])
        ))
    with pytest.raises(ValueError, match="digit-0 recording evidence mismatch"):
        validate_bvh_digit0_recording_trace_v1(replace(
            trace, final_morton_tmp_bytes=bytes(reversed(trace.final_morton_tmp_bytes))
        ))


def test_inputs_are_exact_trusted_vectors_only_and_do_not_alias_caller_mutation():
    with pytest.raises((TypeError, ValueError)):
        build_bvh_digit0_recording_trace_v1(list(MORTON), INDEX)  # type: ignore[arg-type]
    with pytest.raises((TypeError, ValueError)):
        build_bvh_digit0_recording_trace_v1(MORTON, (0, 0, 2))
    with pytest.raises((TypeError, ValueError)):
        build_bvh_digit0_recording_trace_v1((True, *MORTON[1:]), INDEX)
    trace = build_bvh_digit0_recording_trace_v1(MORTON, INDEX)
    assert trace.uploaded_morton_bytes == _u32(MORTON)
    assert trace.uploaded_prim_index_bytes == _i32(INDEX)
