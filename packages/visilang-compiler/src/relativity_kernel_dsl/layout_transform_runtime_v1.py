"""Explicit atomic RECORDING_BYTES LayoutIR transforms (HEADLESS Slice 9)."""
from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json
import struct
from types import MappingProxyType
from typing import Callable

from . import _ir_model as M
from .layout_decode_v1 import decode_layout_v1, validate_packed_layout_v1
from .layout_ir_v1 import LayoutIRModuleV1, ResolvedLayoutDomainsV1
from .layout_physical_plan_v1 import PhysicalLayoutPlanV1, dump_physical_layout_v1
from .layout_transform_v1 import (
    LayoutTransformErrorV1, _element_kinds, _encode, _fail, _requests_from_plan,
    _validate_contract, _validated_content, pack_layout_v1,
)

_SCHEMA = "relativity.layout-transform/v1"
_EVIDENCE = "relativity.layout-transform-evidence/v1"
_NODES = {"PACK": "layout_pack", "UNPACK": "layout_unpack", "REORDER": "layout_reorder"}


@dataclass(frozen=True, slots=True)
class LayoutTransformV1:
    schema: str
    kind: str
    typed_ir_sha256: str
    layout_ir_sha256: str
    resolution_sha256: str
    source_plan_sha256: str | None
    target_plan_sha256: str | None
    domain_extents: tuple[int, ...]
    read_buffer_ids: tuple[str, ...]
    write_buffer_ids: tuple[str, ...]
    scratch_policy: str
    adapter: str
    graph_node_id: str
    source_permutation_sha256: tuple[str, ...]
    target_permutation_sha256: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TransformOperationFactV1:
    ordinal: int
    graph_node_id: str
    source_buffer_id: str | None
    target_buffer_id: str | None
    bytes_count: int


@dataclass(frozen=True, slots=True)
class LayoutTransformEvidenceV1:
    schema: str
    transform_sha256: str
    typed_ir_sha256: str
    layout_ir_sha256: str
    resolution_sha256: str
    source_plan_sha256: str | None
    target_plan_sha256: str | None
    domain_extents: tuple[int, ...]
    canonical_input_sha256: str
    canonical_output_sha256: str
    source_buffer_sha256: tuple[tuple[str, str], ...]
    target_buffer_sha256: tuple[tuple[str, str], ...]
    source_permutation_sha256: tuple[str, ...]
    target_permutation_sha256: tuple[str, ...]
    read_buffer_ids: tuple[str, ...]
    write_buffer_ids: tuple[str, ...]
    scratch_policy: str
    adapter: str
    graph_node_id: str
    operation_facts: tuple[TransformOperationFactV1, ...]
    runtime_operation_count: int
    completion: str
    native_claim: bool
    performance_claim: bool
    overlap_claim: bool
    provenance_authentication_claim: bool


@dataclass(frozen=True, slots=True)
class LayoutTransformResultV1:
    buffers: MappingProxyType
    logical_content: MappingProxyType
    evidence: LayoutTransformEvidenceV1

    def __hash__(self) -> int:
        return hash((tuple(self.buffers.items()), tuple(self.logical_content.items()), self.evidence))


def _plan_hash(module, layout_ir, resolved, plan, keys):
    text = dump_physical_layout_v1(
        plan, module, layout_ir, resolved, _requests_from_plan(layout_ir, plan), keys)
    return hashlib.sha256(text.encode("ascii")).hexdigest()


def _perms(plan):
    if plan is None:
        return ()
    out, seen = [], set()
    for access in plan.accesses:
        p = access.permutation
        if p is not None and id(p) not in seen:
            seen.add(id(p)); out.append(p.permutation_sha256)
    return tuple(out)


def _logical_ids(plan, output):
    return tuple(f"logical-host:{rid.value}:v{1 if output else 0}" for rid in plan.logical_resource_order)


def _target_ids(plan_hash, plan):
    return tuple(f"transform-target:{plan_hash}:{b.id}" for b in plan.buffers)


def _transform_hash(transform):
    plain = {f.name: list(v) if type(v) is tuple else v
             for f in fields(LayoutTransformV1) for v in (getattr(transform, f.name),)}
    raw = json.dumps(plain, sort_keys=True, separators=(",", ":")).encode("ascii") + b"\n"
    return hashlib.sha256(raw).hexdigest()


def _canonical_hash(module, plan, content):
    kinds = _element_kinds(module)
    values = _validated_content(content, plan, kinds)
    digest = hashlib.sha256()
    for rid in plan.canonical_content_order:
        name = rid.value.encode()
        digest.update(struct.pack("<Q", len(name))); digest.update(name)
        kind = kinds[rid].value.encode("ascii")
        digest.update(struct.pack("<Q", len(kind))); digest.update(kind)
        digest.update(struct.pack("<Q", len(values[rid])))
        for value in values[rid]:
            raw = _encode(kinds[rid], value)
            digest.update(struct.pack("<Q", len(raw))); digest.update(raw)
    return digest.hexdigest()


def _buffer_hashes(plan, buffers):
    if plan is None or buffers is None:
        return ()
    return tuple((b.id, hashlib.sha256(buffers[b.id]).hexdigest()) for b in plan.buffers)


def plan_layout_transform_v1(kind, module, layout_ir, resolved, source_plan=None,
                             target_plan=None, source_morton_keys=None,
                             target_morton_keys=None, graph_node_id=None):
    try:
        if type(kind) is not str or kind not in _NODES:
            _fail("LAY018", "kind must be exactly PACK, UNPACK, or REORDER")
        if (type(module) is not M.IRModule or type(layout_ir) is not LayoutIRModuleV1 or
                type(resolved) is not ResolvedLayoutDomainsV1 or
                type(graph_node_id) is not str or graph_node_id != _NODES[kind]):
            _fail("LAY018", "transform inputs or graph-node binding are noncanonical")
        source = target = None
        source_hash = target_hash = None
        if kind in ("UNPACK", "REORDER"):
            if type(source_plan) is not PhysicalLayoutPlanV1: _fail("LAY018", "source plan required")
            source = source_plan
            _validate_contract(module, layout_ir, resolved, source, source_morton_keys)
            source_hash = _plan_hash(module, layout_ir, resolved, source, source_morton_keys)
        elif source_plan is not None or source_morton_keys is not None:
            _fail("LAY018", "PACK cannot hide a source plan")
        if kind in ("PACK", "REORDER"):
            if type(target_plan) is not PhysicalLayoutPlanV1: _fail("LAY018", "target plan required")
            target = target_plan
            _validate_contract(module, layout_ir, resolved, target, target_morton_keys)
            target_hash = _plan_hash(module, layout_ir, resolved, target, target_morton_keys)
        elif target_plan is not None or target_morton_keys is not None:
            _fail("LAY018", "UNPACK cannot hide a target plan")
        if kind == "REORDER" and source_hash == target_hash:
            _fail("LAY012", "REORDER source and target plans must differ")
        if kind == "PACK":
            reads, writes, scratch = _logical_ids(target, False), tuple(b.id for b in target.buffers), "NONE"
        elif kind == "UNPACK":
            reads, writes, scratch = tuple(b.id for b in source.buffers), _logical_ids(source, True), "NONE"
        else:
            reads, writes, scratch = tuple(b.id for b in source.buffers), _target_ids(target_hash, target), "DISTINCT_TARGET"
        if len(set(reads)) != len(reads) or len(set(writes)) != len(writes) or set(reads) & set(writes):
            _fail("LAY012", "read/write physical identities must be disjoint")
        return LayoutTransformV1(
            _SCHEMA, kind, resolved.typed_ir_sha256, resolved.layout_ir_sha256,
            resolved.resolution_sha256, source_hash, target_hash, tuple(resolved.extents),
            reads, writes, scratch, "RECORDING_BYTES", graph_node_id,
            _perms(source), _perms(target))
    except LayoutTransformErrorV1:
        raise
    except Exception:
        _fail("LAY999", "transform planning failed closed")


def _check_plan(transform, module, layout_ir, resolved, source, target, skeys, tkeys):
    if type(transform) is not LayoutTransformV1:
        _fail("LAY018", "transform must be exact immutable record")
    try:
        expected = plan_layout_transform_v1(
            transform.kind, module, layout_ir, resolved, source, target, skeys, tkeys,
            transform.graph_node_id)
    except LayoutTransformErrorV1:
        raise
    if transform == expected:
        return expected
    if (transform.scratch_policy != expected.scratch_policy or
            set(transform.read_buffer_ids) & set(transform.write_buffer_ids) or
            len(transform.read_buffer_ids) > len(expected.read_buffer_ids) or
            len(transform.write_buffer_ids) > len(expected.write_buffer_ids)):
        _fail("LAY012", "hidden scratch/copy or overlap")
    _fail("LAY018", "stale transform identity, extent, permutation, or effect set")


def _inject(injector, phase, context):
    if injector is not None: injector(phase, context)


def _facts(transform, source, target, source_buffers, target_buffers, injector):
    if transform.kind == "PACK":
        pairs = tuple((None, b.id, len(target_buffers[b.id])) for b in target.buffers)
    elif transform.kind == "UNPACK":
        pairs = tuple((b.id, None, len(source_buffers[b.id])) for b in source.buffers)
    else:
        pairs = tuple((source.buffers[i].id if i < len(source.buffers) else None,
                       transform.write_buffer_ids[i], len(target_buffers[b.id]))
                      for i, b in enumerate(target.buffers))
    out = []
    for i, (src, dst, size) in enumerate(pairs):
        context = (i, src, dst, size)
        for phase in ("buffer_compute_before", "buffer_compute_after", "copy_before", "copy_after", "fact_before"):
            _inject(injector, f"{phase}:{i}", context)
        fact = TransformOperationFactV1(i, transform.graph_node_id, src, dst, size)
        _inject(injector, f"fact_after:{i}", fact)
        out.append(fact)
    return tuple(out)


def _make_evidence(transform, source, target, source_buffers, target_buffers, cin, cout, facts):
    return LayoutTransformEvidenceV1(
        _EVIDENCE, _transform_hash(transform), transform.typed_ir_sha256,
        transform.layout_ir_sha256, transform.resolution_sha256,
        transform.source_plan_sha256, transform.target_plan_sha256,
        transform.domain_extents, cin, cout, _buffer_hashes(source, source_buffers),
        _buffer_hashes(target, target_buffers), transform.source_permutation_sha256,
        transform.target_permutation_sha256, transform.read_buffer_ids,
        transform.write_buffer_ids, transform.scratch_policy, transform.adapter,
        transform.graph_node_id, facts, len(facts), "SUCCEEDED", False, False, False, False)


def validate_layout_transform_evidence_v1(result, transform, module, layout_ir, resolved,
                                           source_plan=None, target_plan=None,
                                           source_morton_keys=None, target_morton_keys=None,
                                           source_buffers=None, canonical_logical_input=None):
    try:
        checked = _check_plan(transform, module, layout_ir, resolved, source_plan,
                              target_plan, source_morton_keys, target_morton_keys)
        if (type(result) is not LayoutTransformResultV1 or type(result.buffers) is not MappingProxyType or
                type(result.logical_content) is not MappingProxyType or
                type(result.evidence) is not LayoutTransformEvidenceV1):
            _fail("LAY018", "partial or mutable result/evidence")
        if result.buffers is result.logical_content:
            _fail("LAY018", "result surfaces must not alias")
        if checked.kind == "UNPACK":
            if len(result.buffers) != 0:
                _fail("LAY018", "UNPACK published hidden bytes")
        elif len(result.logical_content) != 0:
            _fail("LAY018", "PACK/REORDER published hidden logical content")
        e = result.evidence
        if e.native_claim or e.performance_claim: _fail("LAY999", "headless evidence cannot make native/performance claims")
        if e.overlap_claim or e.provenance_authentication_claim: _fail("LAY018", "forged overlap/authentication claim")
        if e.completion != "SUCCEEDED" or e.schema != _EVIDENCE:
            _fail("LAY018", "completion is not exact SUCCEEDED")
        bindings = (
            e.transform_sha256 == _transform_hash(checked) and
            e.typed_ir_sha256 == checked.typed_ir_sha256 and
            e.layout_ir_sha256 == checked.layout_ir_sha256 and
            e.resolution_sha256 == checked.resolution_sha256 and
            e.source_plan_sha256 == checked.source_plan_sha256 and
            e.target_plan_sha256 == checked.target_plan_sha256 and
            e.domain_extents == checked.domain_extents and
            e.source_permutation_sha256 == checked.source_permutation_sha256 and
            e.target_permutation_sha256 == checked.target_permutation_sha256 and
            e.read_buffer_ids == checked.read_buffer_ids and e.write_buffer_ids == checked.write_buffer_ids and
            e.scratch_policy == checked.scratch_policy and e.adapter == "RECORDING_BYTES" and
            e.graph_node_id == checked.graph_node_id and
            e.runtime_operation_count == len(e.operation_facts))
        if not bindings: _fail("LAY018", "evidence bindings are missing or stale")
        zero = all(n == 0 for n in checked.domain_extents)
        if zero:
            expected_facts = ()
        elif checked.kind == "PACK":
            expected_facts = tuple(
                TransformOperationFactV1(i, checked.graph_node_id, None, buffer.id,
                                         len(result.buffers[buffer.id]))
                for i, buffer in enumerate(target_plan.buffers))
        elif checked.kind == "UNPACK":
            if type(source_buffers) is not MappingProxyType:
                _fail("LAY018", "source bytes are required for independent evidence validation")
            expected_facts = tuple(
                TransformOperationFactV1(i, checked.graph_node_id, buffer.id, None,
                                         len(source_buffers[buffer.id]))
                for i, buffer in enumerate(source_plan.buffers))
        else:
            if type(source_buffers) is not MappingProxyType:
                _fail("LAY018", "source bytes are required for independent evidence validation")
            expected_facts = tuple(
                TransformOperationFactV1(
                    i, checked.graph_node_id,
                    source_plan.buffers[i].id if i < len(source_plan.buffers) else None,
                    checked.write_buffer_ids[i], len(result.buffers[buffer.id]))
                for i, buffer in enumerate(target_plan.buffers))
        if len(e.operation_facts) != len(expected_facts) or any(
                type(fact) is not TransformOperationFactV1 or
                type(fact.ordinal) is not int or
                type(fact.graph_node_id) is not str or
                (fact.source_buffer_id is not None and type(fact.source_buffer_id) is not str) or
                (fact.target_buffer_id is not None and type(fact.target_buffer_id) is not str) or
                type(fact.bytes_count) is not int or fact != expected
                for fact, expected in zip(e.operation_facts, expected_facts, strict=True)):
            _fail("LAY018", "operation facts are partial, forged, reordered, or hide a transform")
        if checked.kind in ("UNPACK", "REORDER"):
            if type(source_buffers) is not MappingProxyType:
                # Execution always supplies the exact immutable source so validation
                # cannot certify provenance from hashes alone.
                _fail("LAY018", "source bytes are required for independent evidence validation")
            if validate_packed_layout_v1(module, layout_ir, resolved, source_plan,
                                         source_buffers, source_morton_keys):
                _fail("LAY018", "source bytes fail independent validation")
            source_logical = decode_layout_v1(
                module, layout_ir, resolved, source_plan, source_buffers, source_morton_keys)
            if (e.source_buffer_sha256 != _buffer_hashes(source_plan, source_buffers) or
                    e.canonical_input_sha256 != _canonical_hash(module, source_plan, source_logical)):
                _fail("LAY018", "source buffer or canonical input hashes are stale")
        if checked.kind in ("PACK", "REORDER"):
            if validate_packed_layout_v1(module, layout_ir, resolved, target_plan, result.buffers, target_morton_keys):
                _fail("LAY018", "target bytes fail independent validation")
            logical = decode_layout_v1(module, layout_ir, resolved, target_plan, result.buffers, target_morton_keys)
            cout = _canonical_hash(module, target_plan, logical)
            if e.target_buffer_sha256 != _buffer_hashes(target_plan, result.buffers):
                _fail("LAY018", "target hashes are stale")
        else:
            if result.buffers: _fail("LAY018", "UNPACK published hidden bytes")
            cout = _canonical_hash(module, source_plan, result.logical_content)
        if e.canonical_output_sha256 != cout or (checked.kind == "REORDER" and e.canonical_input_sha256 != cout):
            _fail("LAY018", "canonical content binding differs")
        if checked.kind == "PACK":
            if type(canonical_logical_input) is not MappingProxyType:
                _fail("LAY018", "PACK exact canonical logical input is required")
            if e.canonical_input_sha256 != _canonical_hash(
                    module, target_plan, canonical_logical_input):
                _fail("LAY018", "PACK canonical input binding differs")
            if e.source_buffer_sha256:
                _fail("LAY018", "PACK forged source hashes")
        elif canonical_logical_input is not None:
            _fail("LAY018", "non-PACK transform cannot hide a logical input")
        if checked.kind == "UNPACK" and e.target_buffer_sha256: _fail("LAY018", "UNPACK forged target hashes")
        return result
    except LayoutTransformErrorV1:
        raise
    except Exception:
        _fail("LAY999", "evidence validation failed closed")


def execute_layout_transform_v1(transform, module, layout_ir, resolved, input_value, *,
                                source_plan=None, target_plan=None,
                                source_morton_keys=None, target_morton_keys=None,
                                failure_injector: Callable[[str, object], None] | None = None):
    try:
        if failure_injector is not None and not callable(failure_injector): _fail("LAY018", "bad failure injector")
        checked = _check_plan(transform, module, layout_ir, resolved, source_plan,
                              target_plan, source_morton_keys, target_morton_keys)
        source_buffers = target_buffers = None
        empty = MappingProxyType({})
        if checked.kind == "PACK":
            logical = input_value
            cin = _canonical_hash(module, target_plan, logical)
            target_buffers, _ = pack_layout_v1(module, layout_ir, resolved, target_plan, logical, target_morton_keys)
            decoded = decode_layout_v1(module, layout_ir, resolved, target_plan, target_buffers, target_morton_keys)
        elif checked.kind == "UNPACK":
            source_buffers = input_value
            decoded = decode_layout_v1(module, layout_ir, resolved, source_plan, source_buffers, source_morton_keys)
            cin = _canonical_hash(module, source_plan, decoded)
        else:
            source_buffers = input_value
            logical = decode_layout_v1(module, layout_ir, resolved, source_plan, source_buffers, source_morton_keys)
            cin = _canonical_hash(module, source_plan, logical)
            target_buffers, _ = pack_layout_v1(module, layout_ir, resolved, target_plan, logical, target_morton_keys)
            decoded = decode_layout_v1(module, layout_ir, resolved, target_plan, target_buffers, target_morton_keys)
        anchor = target_plan if target_plan is not None else source_plan
        cout = _canonical_hash(module, anchor, decoded)
        if cin != cout: _fail("LAY018", "logical content changed during transform")
        zero = all(n == 0 for n in checked.domain_extents)
        facts = () if zero else _facts(checked, source_plan, target_plan, source_buffers, target_buffers, failure_injector)
        if not zero: _inject(failure_injector, "evidence_before", checked)
        evidence = _make_evidence(checked, source_plan, target_plan, source_buffers,
                                  target_buffers, cin, cout, facts)
        if not zero: _inject(failure_injector, "evidence_after", evidence)
        result = LayoutTransformResultV1(target_buffers or empty, decoded if checked.kind == "UNPACK" else empty, evidence)
        if not zero: _inject(failure_injector, "result_after", result)
        return validate_layout_transform_evidence_v1(
            result, checked, module, layout_ir, resolved, source_plan, target_plan,
            source_morton_keys, target_morton_keys, source_buffers,
            logical if checked.kind == "PACK" else None)
    except LayoutTransformErrorV1:
        raise
    except Exception:
        _fail("LAY999", "transform execution failed atomically")


__all__ = (
    "LayoutTransformV1", "TransformOperationFactV1", "LayoutTransformEvidenceV1",
    "LayoutTransformResultV1", "plan_layout_transform_v1", "execute_layout_transform_v1",
    "validate_layout_transform_evidence_v1",
)
