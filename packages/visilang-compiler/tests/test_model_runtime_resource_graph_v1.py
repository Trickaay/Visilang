from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

from relativity_kernel_dsl.execution_graph_hazards_v1 import DependencyReasonV1
from relativity_kernel_dsl.model_runtime_execution_graph_v1 import (
    ModelRuntimeCommandLedgerV1,
    ModelRuntimeResourceGraphErrorV1,
    bind_model_runtime_command_ledger_v1,
    build_model_runtime_command_plan_v1,
    derive_model_runtime_resource_graph_telemetry_v1,
    dump_model_runtime_command_ledger_v1,
    validate_model_runtime_command_bundle_v1,
)
from relativity_kernel_dsl.model_runtime_session_ownership_v1 import (
    CommandPlanOwnershipV1,
    ModelGenerationOwnershipV1,
    ModelSessionOwnershipErrorV1,
    ModelSessionOwnershipV1,
    OwnershipStateV1,
    PersistentResourceStatusV1,
    dump_model_session_ownership_v1,
    validate_model_session_ownership_v1,
)
from relativity_kernel_dsl.model_runtime_resource_projection_v1 import (
    ModelRuntimeResourceProjectionV1,
    dump_model_runtime_resource_projection_v1,
    project_model_runtime_resources_v1,
    validate_model_runtime_resource_projection_v1,
)
from relativity_kernel_dsl.model_runtime_transactions_v1 import (
    CancellationObservationV1,
    CommandControlV1,
    CommandNameV1,
    CommandStageV1,
    ProviderOutcomeV1,
)
from relativity_kernel_dsl.resource_model_execution_graph_v1 import (
    AliasDependencyReasonV1,
    ResourceModelDependencyEdgeV1,
    resolve_resource_model_execution_graph_v1,
)
from relativity_kernel_dsl.resource_model_v1 import (
    AccessCapabilityV1,
    DTypeV1,
    LifetimeV1,
    ResourceModelValidationErrorV1,
)
from tests.test_model_runtime_session_decode_v1 import fixture


def _control(command: CommandNameV1, stage: CommandStageV1, *, cancellation=CancellationObservationV1.NONE,
             outcome=ProviderOutcomeV1.SUCCESS, partial_layers=0):
    return CommandControlV1(command, stage, cancellation, outcome, partial_layers)


def _open_two():
    runtime, provider, package, model, open_plan = fixture(epoch=91)
    one = runtime.open_session(model, open_plan)
    two = runtime.open_session(model, open_plan)
    return runtime, provider, package, model, one, two


def _success_prefill(runtime, session, tokens):
    plan = build_model_runtime_command_plan_v1(
        project_model_runtime_resources_v1(runtime, runtime.loaded_models[0], (session,)),
        session.session_id, "PREFILL", tokens,
    )
    result = runtime.prefill_session(
        session, tokens, expected_revision=session.revision,
        control=_control(CommandNameV1.PREFILL, CommandStageV1.PREFILL_COMMIT),
    )
    resolution = resolve_resource_model_execution_graph_v1(
        plan.graph, plan.logical_descriptors, plan.physical_snapshots,
    )
    ledger = bind_model_runtime_command_ledger_v1(runtime, plan, resolution, result)
    validate_model_runtime_command_bundle_v1(runtime, plan, resolution, result, ledger)
    return result, plan, resolution, ledger


def test_slice9_projection_exact_weights_aliases_and_two_disjoint_sessions():
    runtime, _, package, model, one, two = _open_two()
    projection = project_model_runtime_resources_v1(runtime, model, (one, two))
    assert type(projection) is ModelRuntimeResourceProjectionV1
    assert len(projection.weight_facts) == len(projection.weight_resource_ids) == 28
    assert sum(t.alias_of is None for t in package.tensors) == 28
    assert projection.logical_weight_aliases == (("lm_head.weight", projection.weight_resource_ids[0]),)
    assert tuple(f.tensor_name for f in projection.weight_facts) == tuple(
        t.name for t in package.tensors if t.alias_of is None
    )
    assert sum(f.requested_bytes for f in projection.weight_facts) == len(package.payload_bytes) == 15552
    assert all(f.dtype == "F32" and f.shape and len(f.sha256) == 64 and f.orientation for f in projection.weight_facts)

    descriptors = {item.resource_id: item for item in projection.logical_descriptors}
    snapshots = {binding.resource_id: snapshot for snapshot in projection.physical_snapshots
                 for binding in snapshot.bindings}
    assert all(descriptors[r].dtype is DTypeV1.U8 and descriptors[r].access_capability is AccessCapabilityV1.READ
               and descriptors[r].lifetime is LifetimeV1.ARENA for r in projection.weight_resource_ids)
    assert len(projection.session_facts) == 2
    mutable_ids = []
    for facts in projection.session_facts:
        assert facts.context_companion_dtype == "U32" and facts.context_companion_shape == (8,)
        assert facts.kv_companion_dtype == "F32" and facts.kv_companion_shape == (2, 8, 4)
        assert facts.logits_companion_dtype == "F32" and facts.logits_companion_shape == (258,)
        assert len(facts.kv_resource_ids) == 4
        ids = (facts.context_resource_id,) + facts.kv_resource_ids + (facts.logits_resource_id,)
        mutable_ids.extend(ids)
        assert tuple(descriptors[r].logical_byte_length for r in ids) == (32, 256, 256, 256, 256, 1032)
        assert all(descriptors[r].access_capability is AccessCapabilityV1.READ_WRITE
                   and descriptors[r].lifetime is LifetimeV1.ARENA for r in ids)
        assert type(facts.ownership) is ModelSessionOwnershipV1
        assert facts.ownership.ownership_state is OwnershipStateV1.OPEN
        assert all(entry.status is PersistentResourceStatusV1.LIVE
                   for entry in facts.ownership.persistent_resource_entries)
        validate_model_session_ownership_v1(runtime, model, facts.capability, facts.ownership)
        assert dump_model_session_ownership_v1(facts.ownership).endswith("\n")
        for empty in (facts.adapter_resource_id, facts.memory_resource_id):
            assert descriptors[empty].logical_byte_length == 0
            assert snapshots[empty].allocation_id is snapshots[empty].generation is None
        assert facts.revision == 0 and facts.context_initialized_ranges == ()
        assert facts.kv_initialized_ranges == ((), (), (), ())
    assert len(mutable_ids) == len(set(mutable_ids)) == 12
    allocations = [(snapshots[r].allocation_id, snapshots[r].generation,
                    snapshots[r].handle_reference.token) for r in mutable_ids]
    assert len(allocations) == len(set(allocations))
    validate_model_runtime_resource_projection_v1(runtime, model, (one, two), projection)
    assert dump_model_runtime_resource_projection_v1(projection).endswith("\n")


def test_slice9_prefill_decode_graphs_have_exact_four_singleton_stages_and_effect_closure():
    runtime, _, _, model, one, two = _open_two()
    first, prefill, prefill_resolution, prefill_ledger = _success_prefill(runtime, one, (256, 3))
    projection = project_model_runtime_resources_v1(runtime, model, (first.capability_after, two))
    decode = build_model_runtime_command_plan_v1(projection, one.session_id, "DECODE_ONE", (7,))
    assert tuple(node.operation_ref for node in prefill.graph.nodes) == (
        "HOST_VALIDATE_PREFILL", "COMPUTE_MODEL_PREFILL", "HOST_EXPORT_NEXT_LOGITS", "HOST_COMMIT_SESSION",
    )
    assert tuple(node.operation_ref for node in decode.graph.nodes) == (
        "HOST_VALIDATE_DECODE_ONE", "COMPUTE_MODEL_DECODE_ONE", "HOST_EXPORT_NEXT_LOGITS", "HOST_COMMIT_SESSION",
    )
    for plan in (prefill, decode):
        assert len(plan.graph.nodes) == 4
        assert tuple(node.depends_on for node in plan.graph.nodes) == ((), (plan.graph.nodes[0].id,),
                                                                      (plan.graph.nodes[1].id,),
                                                                      (plan.graph.nodes[2].id,))
        compute = plan.graph.nodes[1]
        weight_reads = tuple(e.resource_id for e in compute.effects if e.resource_id in projection.weight_resource_ids)
        assert weight_reads == projection.weight_resource_ids and all(
            e.mode == "READ" for e in compute.effects if e.resource_id in projection.weight_resource_ids)
        assert plan.execution_class == "HEADLESS_REFERENCE_ONLY" and plan.native_execution is False
        resolution = resolve_resource_model_execution_graph_v1(
            plan.graph, plan.logical_descriptors, plan.physical_snapshots)
        assert tuple(stage.node_ids for stage in resolution.stages) == tuple((node.id,) for node in plan.graph.nodes)
        assert not any(type(reason) is AliasDependencyReasonV1 for edge in resolution.edges for reason in edge.reasons)
    assert prefill_ledger.command == "PREFILL" and prefill_ledger.outcome == "SUCCESS"


def test_slice9_interleaved_success_cancel_clean_fail_poison_and_close_bind_existing_ledgers():
    runtime, _, _, model, one, two = _open_two()
    success, plan1, resolution1, ledger1 = _success_prefill(runtime, one, (256, 1))

    before_two = project_model_runtime_resources_v1(runtime, model, (two,))
    plan2 = build_model_runtime_command_plan_v1(before_two, two.session_id, "PREFILL", (4,))
    cancelled = runtime.prefill_session(two, (4,), expected_revision=0, control=_control(
        CommandNameV1.PREFILL, CommandStageV1.PREFILL_STAGING,
        cancellation=CancellationObservationV1.BEFORE_COMMIT))
    resolution2 = resolve_resource_model_execution_graph_v1(plan2.graph, plan2.logical_descriptors, plan2.physical_snapshots)
    ledger2 = bind_model_runtime_command_ledger_v1(runtime, plan2, resolution2, cancelled)
    assert ledger2.outcome == "CANCELLED" and ledger2.revision_after == ledger2.revision_before == 0

    plan3 = build_model_runtime_command_plan_v1(
        project_model_runtime_resources_v1(runtime, model, (two,)), two.session_id, "PREFILL", (5,))
    failed = runtime.prefill_session(two, (5,), expected_revision=0, control=_control(
        CommandNameV1.PREFILL, CommandStageV1.PREFILL_PROVIDER,
        outcome=ProviderOutcomeV1.FAILED_CLEAN))
    resolution3 = resolve_resource_model_execution_graph_v1(plan3.graph, plan3.logical_descriptors, plan3.physical_snapshots)
    ledger3 = bind_model_runtime_command_ledger_v1(runtime, plan3, resolution3, failed)
    assert ledger3.outcome == "FAILED_CLEAN" and ledger3.provider_outcome == "FAILED_CLEAN"

    plan4 = build_model_runtime_command_plan_v1(
        project_model_runtime_resources_v1(runtime, model, (success.capability_after,)),
        one.session_id, "DECODE_ONE", (8,))
    poisoned = runtime.decode_one(success.capability_after, (8,), expected_revision=1, control=_control(
        CommandNameV1.DECODE, CommandStageV1.DECODE_PROVIDER,
        outcome=ProviderOutcomeV1.FAILED_MUTATION_POSSIBLE, partial_layers=1))
    resolution4 = resolve_resource_model_execution_graph_v1(plan4.graph, plan4.logical_descriptors, plan4.physical_snapshots)
    ledger4 = bind_model_runtime_command_ledger_v1(runtime, plan4, resolution4, poisoned)
    assert ledger4.outcome == "POISONED" and ledger4.revision_after == 2
    closed = runtime.close_session(poisoned.capability_after)
    close_ledger = bind_model_runtime_command_ledger_v1(runtime, None, None, closed)
    assert close_ledger.command == "CLOSE" and close_ledger.outcome == "SUCCESS"

    telemetry = derive_model_runtime_resource_graph_telemetry_v1((ledger1, ledger2, ledger3, ledger4, close_ledger))
    assert telemetry.requested_weight_bytes_logical == 15552
    assert telemetry.weight_read_commands == 4
    assert (telemetry.successes, telemetry.cancelled, telemetry.failed_clean, telemetry.poisoned,
            telemetry.closed) == (2, 1, 1, 1, 1)
    assert telemetry.physical_bytes is telemetry.rss_bytes is telemetry.resident_bytes is telemetry.copy_bytes is None


def test_slice9_validator_rejects_projection_graph_resolution_and_ledger_mutants():
    runtime, _, _, model, one, _ = _open_two()
    projection = project_model_runtime_resources_v1(runtime, model, (one,))
    with pytest.raises(ModelSessionOwnershipErrorV1, match="MSO004"):
        validate_model_runtime_resource_projection_v1(
            runtime, model, (one,), replace(projection, weight_facts=projection.weight_facts[:-1]))
    duplicate = replace(projection, weight_resource_ids=projection.weight_resource_ids[:-1] +
                        (projection.weight_resource_ids[0],))
    with pytest.raises(ModelSessionOwnershipErrorV1, match="MSO004"):
        validate_model_runtime_resource_projection_v1(runtime, model, (one,), duplicate)
    forged_alias = replace(projection, logical_weight_aliases=(("lm_head.weight", "lm-head-second-payload"),))
    with pytest.raises(ModelSessionOwnershipErrorV1, match="MSO011"):
        validate_model_runtime_resource_projection_v1(runtime, model, (one,), forged_alias)

    result, plan, resolution, ledger = _success_prefill(runtime, one, (256, 2))
    attacks = (
        replace(plan, graph=replace(plan.graph, nodes=plan.graph.nodes[:-1])),
        replace(plan, graph=replace(plan.graph, nodes=(plan.graph.nodes[0], replace(
            plan.graph.nodes[1], effects=plan.graph.nodes[1].effects[1:])) + plan.graph.nodes[2:])),
        replace(plan, graph=replace(plan.graph, nodes=plan.graph.nodes[:1] + (replace(
            plan.graph.nodes[1], depends_on=()),) + plan.graph.nodes[2:])),
    )
    for mutant in attacks:
        with pytest.raises(ModelRuntimeResourceGraphErrorV1, match="MSO014"):
            validate_model_runtime_command_bundle_v1(runtime, mutant, resolution, result, ledger)
    bad_ledger = replace(ledger, outcome="CANCELLED")
    with pytest.raises(ModelRuntimeResourceGraphErrorV1, match="MSO014"):
        validate_model_runtime_command_bundle_v1(runtime, plan, resolution, result, bad_ledger)
    bad_hash = replace(ledger, projection_sha256="0" * 64)
    with pytest.raises(ModelRuntimeResourceGraphErrorV1, match="MSO014"):
        validate_model_runtime_command_bundle_v1(runtime, plan, resolution, result, bad_hash)
    bad_claim = replace(ledger, claims=ledger.claims + ("PHYSICAL_SINGLE_COPY",))
    with pytest.raises(ModelRuntimeResourceGraphErrorV1, match="MSO016"):
        validate_model_runtime_command_bundle_v1(runtime, plan, resolution, result, bad_claim)


def test_slice9_real_overlap_adds_alias_reason_but_lm_alias_and_empty_views_do_not():
    runtime, _, _, _, one, _ = _open_two()
    projection = project_model_runtime_resources_v1(runtime, runtime.loaded_models[0], (one,))
    plan = build_model_runtime_command_plan_v1(projection, one.session_id, "PREFILL", (256,))
    left, right = plan.staging_kv_resource_ids[:2]
    snapshots = list(plan.physical_snapshots)
    by_resource = {b.resource_id: (i, s, b) for i, s in enumerate(snapshots) for b in s.bindings}
    li, ls, lb = by_resource[left]
    ri, rs, rb = by_resource[right]
    object.__setattr__(rs, "allocation_id", ls.allocation_id)
    object.__setattr__(rs, "generation", ls.generation)
    object.__setattr__(rs, "handle_reference", ls.handle_reference)
    object.__setattr__(lb, "alias_group_id", "mutant-overlap")
    object.__setattr__(lb, "alias_root_resource_id", left)
    object.__setattr__(rb, "alias_group_id", "mutant-overlap")
    object.__setattr__(rb, "alias_root_resource_id", left)
    object.__setattr__(rb, "view_parent_resource_id", left)
    resolution = resolve_resource_model_execution_graph_v1(plan.graph, plan.logical_descriptors, tuple(snapshots))
    alias_reasons = tuple(reason for edge in resolution.edges for reason in edge.reasons
                          if type(reason) is AliasDependencyReasonV1)
    assert alias_reasons and all({r.earlier_resource_id, r.later_resource_id} == {left, right}
                                 for r in alias_reasons)
    assert not any("lm_head" in (r.earlier_resource_id + r.later_resource_id) for r in alias_reasons)
    assert not any("adapter" in (r.earlier_resource_id + r.later_resource_id) or
                   "memory" in (r.earlier_resource_id + r.later_resource_id) for r in alias_reasons)


def test_slice9_records_are_frozen_private_and_fresh_process_deterministic():
    runtime, _, _, model, one, _ = _open_two()
    projection = project_model_runtime_resources_v1(runtime, model, (one,))
    with pytest.raises(FrozenInstanceError):
        projection.projection_sha256 = "x"  # type: ignore[misc]
    root = Path(__file__).resolve().parents[1]
    script = """
from tests.test_model_runtime_resource_graph_v1 import _open_two
from relativity_kernel_dsl.model_runtime_resource_projection_v1 import project_model_runtime_resources_v1,dump_model_runtime_resource_projection_v1
r,_,_,m,a,b=_open_two(); print(dump_model_runtime_resource_projection_v1(project_model_runtime_resources_v1(r,m,(a,b))),end='')
"""
    outputs = []
    for seed in ("1", "999"):
        env = os.environ.copy(); env["PYTHONHASHSEED"] = seed; env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = os.pathsep.join((str(root / "src"), str(root)))
        outputs.append(subprocess.run([sys.executable, "-c", script], cwd=root, env=env,
                                      check=True, capture_output=True, text=True).stdout)
    assert outputs[0] == outputs[1]
    assert "model_runtime_resource_projection_v1" not in (root / "src/relativity_kernel_dsl/__init__.py").read_text("utf-8")
    assert dump_model_runtime_command_ledger_v1


def test_slice9_mso001_mso010_authoritative_ownership_attacks():
    runtime, _, _, model, one, _ = _open_two()
    projection = project_model_runtime_resources_v1(runtime, model, (one,))
    owner = projection.session_facts[0].ownership
    entries = owner.persistent_resource_entries
    attacks = (
        ("MSO001", replace(owner, persistent_resource_entries=entries[:-1] + (entries[0],))),
        ("MSO002", replace(owner, session_arena_id="foreign-arena")),
        ("MSO003", owner),
        ("MSO004", replace(owner, persistent_resource_entries=entries[:-1])),
        ("MSO006", replace(owner, observed_session_state="ACTIVE")),
        ("MSO007", replace(owner, ownership_state=OwnershipStateV1.POISONED)),
        ("MSO008", replace(owner, ownership_state=OwnershipStateV1.CLOSED)),
        ("MSO010", replace(owner, persistent_resource_entries=entries[:-1] +
                           (replace(entries[-1], allocation_id=entries[0].allocation_id,
                                    allocation_generation=entries[0].allocation_generation),))),
    )
    for code, mutant in attacks:
        capability = replace(one) if code == "MSO003" else one
        with pytest.raises(ModelSessionOwnershipErrorV1, match=code):
            validate_model_session_ownership_v1(runtime, model, capability, mutant)


def test_slice9_mso005_mso011_mso012_mso014_projection_attacks():
    runtime, _, _, model, one, _ = _open_two()
    projection = project_model_runtime_resources_v1(runtime, model, (one,))
    persistent = projection.session_facts[0].context_resource_id
    descriptors = tuple(replace(d, lifetime=LifetimeV1.GRAPH) if d.resource_id == persistent else d
                        for d in projection.logical_descriptors)
    with pytest.raises(ModelSessionOwnershipErrorV1, match="MSO005"):
        validate_model_runtime_resource_projection_v1(runtime, model, (one,),
                                                       replace(projection, logical_descriptors=descriptors))
    with pytest.raises(ModelSessionOwnershipErrorV1, match="MSO011"):
        validate_model_runtime_resource_projection_v1(runtime, model, (one,), replace(
            projection, logical_weight_aliases=(("lm_head.weight", projection.weight_resource_ids[1]),)))
    snapshots = list(projection.physical_snapshots)
    empty_id = projection.session_facts[0].adapter_resource_id
    index = next(i for i, snap in enumerate(snapshots) if snap.bindings[0].resource_id == empty_id)
    snapshots[index] = replace(snapshots[index], allocation_id="forged-empty-allocation")
    with pytest.raises(ModelSessionOwnershipErrorV1, match="MSO012"):
        validate_model_runtime_resource_projection_v1(runtime, model, (one,),
                                                       replace(projection, physical_snapshots=tuple(snapshots)))
    with pytest.raises(ModelSessionOwnershipErrorV1, match="MSO014"):
        validate_model_runtime_resource_projection_v1(runtime, model, (one,),
                                                       replace(projection, projection_sha256="0" * 64))


def test_slice9_mso009_mso013_retirement_requires_exact_successful_close():
    runtime, _, _, model, one, _ = _open_two()
    cancelled = runtime.close_session(one, control=_control(
        CommandNameV1.CLOSE, CommandStageV1.CLOSE_PROVIDER,
        cancellation=CancellationObservationV1.BEFORE_PROVIDER))
    assert cancelled.outcome == "CANCELLED"
    still_open = project_model_runtime_resources_v1(runtime, model, (one,)).session_facts[0].ownership
    assert still_open.ownership_state is OwnershipStateV1.OPEN
    closed = runtime.close_session(one)
    projection = project_model_runtime_resources_v1(runtime, model, (closed.capability_after,))
    owner = projection.session_facts[0].ownership
    assert owner.ownership_state is OwnershipStateV1.CLOSED
    assert all(e.status is PersistentResourceStatusV1.RETIRED for e in owner.persistent_resource_entries)
    with pytest.raises(ModelSessionOwnershipErrorV1, match="MSO009"):
        validate_model_session_ownership_v1(runtime, model, closed.capability_after,
                                            replace(owner, close_fact_sequence=owner.close_fact_sequence + 2))
    with pytest.raises(ModelRuntimeResourceGraphErrorV1, match="MSO013"):
        build_model_runtime_command_plan_v1(projection, one.session_id, "PREFILL", (1,))
    replay = runtime.close_session(closed.capability_after)
    assert replay is closed


def test_slice9_mso015_mso016_plan_storage_and_nonclaim_attacks():
    runtime, _, _, model, one, _ = _open_two()
    result, plan, resolution, ledger = _success_prefill(runtime, one, (256, 6))
    staging = frozenset(plan.staging_kv_resource_ids + (plan.staging_logits_resource_id,))
    assert all(d.lifetime is LifetimeV1.GRAPH for d in plan.logical_descriptors if d.resource_id in staging)
    transient = tuple(replace(d, lifetime=LifetimeV1.TRANSIENT_NODE) if d.resource_id in staging else d
                      for d in plan.logical_descriptors)
    with pytest.raises(ModelRuntimeResourceGraphErrorV1, match="MSO015"):
        validate_model_runtime_command_bundle_v1(runtime, replace(plan, logical_descriptors=transient),
                                                 resolution, result, ledger)
    with pytest.raises(ModelRuntimeResourceGraphErrorV1, match="MSO016"):
        validate_model_runtime_command_bundle_v1(runtime, plan, resolution, result,
                                                 replace(ledger, claims=("ZERO_COPY",)))


def test_slice9_ownership_validation_precedes_projection_checks(monkeypatch):
    runtime, _, _, model, one, _ = _open_two()
    projection = project_model_runtime_resources_v1(runtime, model, (one,))
    import relativity_kernel_dsl.model_runtime_resource_projection_v1 as module
    def sentinel(*args, **kwargs):
        raise RuntimeError("OWNERSHIP_SENTINEL")
    monkeypatch.setattr(module, "validate_model_session_ownership_v1", sentinel)
    with pytest.raises(RuntimeError, match="OWNERSHIP_SENTINEL"):
        module.validate_model_runtime_resource_projection_v1(
            runtime, model, (one,), replace(projection, weight_resource_ids=()))


def test_slice9_exact_closed_ownership_tree_and_canonical_entry_order():
    runtime, _, _, model, one, _ = _open_two()
    projection = project_model_runtime_resources_v1(runtime, model, (one,))
    owner = projection.session_facts[0].ownership
    entries = owner.persistent_resource_entries
    class TextSubclass(str):
        pass
    attacks = (
        replace(owner, runtime_epoch=True),
        replace(owner, opened_fact_sequence=True),
        replace(owner, owner_capability_digest=TextSubclass(owner.owner_capability_digest)),
        replace(owner, persistent_resource_entries=(entries[1], entries[0]) + entries[2:]),
        replace(owner, persistent_resource_entries=entries[:-1] + (replace(entries[-1], role="SESSION_LOGITS"),)),
        replace(owner, persistent_resource_entries=entries[:-1] + (replace(entries[-1], allocation_generation=True),)),
    )
    for mutant in attacks:
        with pytest.raises(ModelSessionOwnershipErrorV1, match="MSO001|MSO004"):
            validate_model_session_ownership_v1(runtime, model, one, mutant)


def test_slice9_projection_reconstructs_exact_model_owner_and_all_resource_classes():
    runtime, _, _, model, one, _ = _open_two()
    projection = project_model_runtime_resources_v1(runtime, model, (one,))
    owner = projection.model_ownership
    attacks = (
        replace(projection, model_ownership=replace(owner, resource_ids=owner.resource_ids[::-1])),
        replace(projection, model_ownership=replace(owner, ownership_sha256="0" * 64)),
        replace(projection, model_ownership=replace(owner, model_arena_id=projection.session_facts[0].ownership.session_arena_id)),
        replace(projection, logical_descriptors=projection.logical_descriptors[:-1]),
        replace(projection, physical_snapshots=projection.physical_snapshots[:-1]),
    )
    for mutant in attacks:
        with pytest.raises(ModelSessionOwnershipErrorV1):
            validate_model_runtime_resource_projection_v1(runtime, model, (one,), mutant)


def test_slice9_plan_and_ledger_seams_are_ownership_first(monkeypatch):
    runtime, _, _, model, one, _ = _open_two()
    projection = project_model_runtime_resources_v1(runtime, model, (one,))
    plan = build_model_runtime_command_plan_v1(projection, one.session_id, "PREFILL", (1,))
    result = runtime.prefill_session(one, (1,), expected_revision=0, control=_control(
        CommandNameV1.PREFILL, CommandStageV1.PREFILL_COMMIT))
    resolution = resolve_resource_model_execution_graph_v1(plan.graph, plan.logical_descriptors, plan.physical_snapshots)
    import relativity_kernel_dsl.model_runtime_execution_graph_v1 as module
    def sentinel(*args, **kwargs):
        raise RuntimeError("OWNERSHIP_SENTINEL")
    monkeypatch.setattr(module, "validate_projection_ownership_catalog_v1", sentinel)
    with pytest.raises(RuntimeError, match="OWNERSHIP_SENTINEL"):
        module.build_model_runtime_command_plan_v1(replace(projection, weight_resource_ids=()), one.session_id, "PREFILL", (1,))
    with pytest.raises(RuntimeError, match="OWNERSHIP_SENTINEL"):
        module.validate_model_runtime_command_bundle_v1(runtime, replace(plan, graph=replace(plan.graph, nodes=())), resolution, result,
                                                        module.bind_model_runtime_command_ledger_v1(runtime, plan, resolution, result))
    with pytest.raises(RuntimeError, match="OWNERSHIP_SENTINEL"):
        module.bind_model_runtime_command_ledger_v1(runtime, replace(plan, graph=replace(plan.graph, nodes=())), resolution, result)


def test_slice9_plan_exact_structure_and_ledger_binds_full_authoritative_fact():
    runtime, _, _, _, one, _ = _open_two()
    result, plan, resolution, ledger = _success_prefill(runtime, one, (256, 7))
    for mutant in (
        replace(plan, command="DECODE_ONE"),
        replace(plan, session_id=plan.session_id + 1),
        replace(plan, token_ids=(7, 256)),
        replace(plan, logical_descriptors=plan.logical_descriptors[::-1]),
        replace(plan, physical_snapshots=plan.physical_snapshots[::-1]),
        replace(plan, plan_ownership=replace(plan.plan_ownership, ownership_sha256="f" * 64)),
    ):
        with pytest.raises(ModelRuntimeResourceGraphErrorV1):
            validate_model_runtime_command_bundle_v1(runtime, mutant, resolution, result, ledger)
    fact = result.fact
    assert ledger.token_ids == plan.token_ids
    assert ledger.token_position == result.snapshot.valid_length - 1
    assert ledger.context_sha256 == result.snapshot.context_sha256
    assert ledger.kv_full_sha256s == tuple(item.full_sha256 for item in result.snapshot.kv_buffers)
    assert ledger.kv_initialized_prefix_sha256s == tuple(item.initialized_prefix_sha256 for item in result.snapshot.kv_buffers)
    assert ledger.logits_sha256 == result.snapshot.logits_sha256
    assert ledger.provider_build_sha256 == result.snapshot.provider_build_sha256
    assert ledger.provider_source_sha256 == result.snapshot.provider_source_sha256
    assert ledger.parity_passed is True and ledger.physical_single_copy is False
    assert ledger.uma is False and ledger.zero_copy is False and ledger.native_execution is False


def test_slice9_frozen_resource_model_source_and_lifetime_enum_are_explicit():
    root = Path(__file__).resolve().parents[1]
    source = root / "src/relativity_kernel_dsl/resource_model_v1.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "23ab4d2b8ca8005a9bc6aad407a5cc8219cbc86ded847bd794ee5847ec4d8011"
    assert tuple((item.name, item.value) for item in LifetimeV1) == (
        ("TRANSIENT_NODE", "TRANSIENT_NODE"), ("GRAPH", "GRAPH"),
        ("ARENA", "ARENA"), ("EXTERNAL", "EXTERNAL"),
    )
