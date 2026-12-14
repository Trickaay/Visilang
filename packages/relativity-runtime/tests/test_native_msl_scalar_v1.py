from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, fields, is_dataclass, replace
import hashlib
import subprocess

import pytest

from relativity_kernel_dsl import _ir_model as M
import relativity_kernel_dsl.native_msl_v1 as native
from relativity_kernel_dsl.native_msl_v1 import (
    NativeMSLArtifactV1,
    NativeMSLCompileErrorV1,
    NativeMSLDispatchPlanV1,
    compile_native_msl_v1,
    plan_native_msl_dispatch_v1,
)
from relativity_kernel_dsl.parser import parse
from relativity_kernel_dsl.typed_ir import dump_module, lower_module


SOURCE = (
    "field src: f32[]\n"
    "field dst: f32[]\n"
    "kernel copy(n: i32):\n"
    "    for i in range(n):\n"
    "        dst[i] = src[i]\n"
)
SOURCE_ID = "native-msl/scalar-copy.rfrk"
GOLDEN = """#include <metal_stdlib>
using namespace metal;

struct UBO {
    int p_s0;
    uchar _pad0[12];
};

struct B_r0 {
    float data[1];
};

struct B_r1 {
    float data[1];
};

kernel void main0(constant UBO& ubo [[buffer(0)]], const device B_r0& buf_r0 [[buffer(1)]], device B_r1& buf_r1 [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {
    int i_s1 = int(gid.x);
    if (i_s1 < 0 || i_s1 >= ubo.p_s0) {
        return;
    }
    float v_n3 = buf_r0.data[i_s1];
    buf_r1.data[i_s1] = v_n3;
}
"""


def scalar_module(source: str = SOURCE, *, source_id: str = SOURCE_ID) -> M.IRModule:
    return lower_module(parse(source), source_id=source_id)


def compile_scalar(module: M.IRModule | None = None) -> NativeMSLArtifactV1:
    return compile_native_msl_v1(module or scalar_module(), M.EntryId("e0"))


def test_slice2_scalar_copy_exact_source_and_immutable_artifact_metadata():
    module = scalar_module()
    artifact = compile_scalar(module)

    assert type(artifact) is NativeMSLArtifactV1
    assert is_dataclass(artifact) and type(artifact).__dataclass_params__.frozen
    assert not hasattr(artifact, "__dict__")
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        artifact.route = "forged"

    dumped = dump_module(module)
    assert artifact.schema == "relativity.native-msl-source/v1"
    assert artifact.route == "typed-ir-direct-native-msl-v1"
    assert artifact.source_id == SOURCE_ID
    assert artifact.entry_id == "e0"
    assert artifact.typed_ir_dump == dumped
    assert artifact.typed_ir_sha256 == hashlib.sha256(dumped.encode("utf-8")).hexdigest()
    assert artifact.msl_source == GOLDEN
    assert artifact.msl_utf8 == GOLDEN.encode("utf-8")
    assert b"\r" not in artifact.msl_utf8 and artifact.msl_utf8.endswith(b"\n")
    assert artifact.logical_resource_order == ("r1", "r0")

    assert type(artifact.uniform_members) is tuple
    assert tuple((u.parameter_id, u.type, u.offset, u.size, u.alignment) for u in artifact.uniform_members) == (
        ("s0", "i32", 0, 4, 4),
    )
    assert artifact.uniform_total_size == 16
    assert tuple(
        (r.resource_id, r.logical_index, r.semantic_mode, r.element_type,
         r.element_stride, r.metal_category, r.metal_index, r.sdl_category, r.sdl_slot)
        for r in artifact.resources
    ) == (
        ("r1", 0, "write", "f32", 4, "readwrite", 2, "readwrite", 0),
        ("r0", 1, "read", "f32", 4, "readonly", 1, "readonly", 0),
    )
    assert artifact.dispatch.count_parameter_id == "s0"
    assert artifact.dispatch.local_size == (64, 1, 1)
    assert artifact.dispatch.host_plan == "plan_native_msl_dispatch_v1"
    assert artifact.dispatch.zero_count_policy == "no-dispatch"
    assert artifact.dispatch.padded_lane_guard == "signed-index-before-access"


def test_slice2_artifact_metadata_rejects_mutable_or_inexact_reconstruction():
    artifact = compile_scalar()
    attacks = (
        {"resources": list(artifact.resources)},
        {"uniform_members": list(artifact.uniform_members)},
        {"logical_resource_order": list(artifact.logical_resource_order)},
        {"msl_utf8": bytearray(artifact.msl_utf8)},
        {"uniform_total_size": True},
    )
    for changes in attacks:
        with pytest.raises((TypeError, ValueError)):
            replace(artifact, **changes)
    with pytest.raises((TypeError, ValueError)):
        replace(artifact.dispatch, local_size=[64, 1, 1])


def test_slice2_guard_precedes_exactly_one_load_and_one_store():
    source = compile_scalar().msl_source
    guard = source.index("if (i_s1 < 0 || i_s1 >= ubo.p_s0)")
    load = source.index("float v_n3 = buf_r0.data[i_s1];")
    store = source.index("buf_r1.data[i_s1] = v_n3;")
    assert guard < load < store
    assert source.count("buf_r0.data[") == 1
    assert source.count("buf_r1.data[") == 1


@pytest.mark.parametrize("n,groups,call", ((0, 0, False), (1, 1, True), (63, 1, True), (64, 1, True), (65, 2, True), (0x7FFFFFFF, 1 << 25, True)))
def test_slice2_host_dispatch_plan_boundaries(n: int, groups: int, call: bool):
    plan = plan_native_msl_dispatch_v1(n, compile_scalar().dispatch)
    assert type(plan) is NativeMSLDispatchPlanV1
    assert not hasattr(plan, "__dict__")
    assert (plan.logical_count, plan.local_size, plan.groups, plan.adapter_call_required) == (
        n, (64, 1, 1), (groups, 1, 1), call,
    )
    assert plan.count_parameter_id == "s0"
    assert plan.padded_lane_guard == "signed-index-before-access"


@pytest.mark.parametrize("n", (True, False, -1, 0x80000000, 0xFFFFFFFF, 0x100000000, 1.0, "1", None, object()))
def test_slice2_dispatch_rejects_non_exact_i32_domain(n: object):
    with pytest.raises((TypeError, ValueError)):
        plan_native_msl_dispatch_v1(n, compile_scalar().dispatch)  # type: ignore[arg-type]


def test_slice2_dispatch_planner_requires_validated_artifact_metadata():
    metadata = compile_scalar().dispatch
    with pytest.raises(TypeError):
        plan_native_msl_dispatch_v1(1)  # type: ignore[call-arg]
    for invalid in (None, object()):
        with pytest.raises((TypeError, ValueError)):
            plan_native_msl_dispatch_v1(1, invalid)  # type: ignore[arg-type]


def test_slice2_u32_parallel_count_is_rejected_before_artifact_emission():
    module = scalar_module(SOURCE.replace("n: i32", "n: u32"))
    eligibility = native.check_native_msl_eligibility_v1(module, M.EntryId("e0"))
    assert eligibility.status == "INVALID"
    assert eligibility.diagnostics[0].code == "NMSL105"
    with pytest.raises(NativeMSLCompileErrorV1) as caught:
        compile_scalar(module)
    assert caught.value.diagnostics[0].code == "NMSL105"


def test_slice2_buffer_categories_ignore_logical_effect_order_and_indices_are_unique():
    artifact = compile_scalar()
    by_id = {item.resource_id: item for item in artifact.resources}
    assert artifact.logical_resource_order == ("r1", "r0")
    assert by_id["r0"].metal_index == 1 and by_id["r0"].sdl_slot == 0
    assert by_id["r1"].metal_index == 2 and by_id["r1"].sdl_slot == 0
    assert len({0, *(item.metal_index for item in artifact.resources)}) == 3

    swapped_source = (
        "field dst: f32[]\n"
        "field src: f32[]\n"
        "kernel copy(n: i32):\n"
        "    for i in range(n):\n"
        "        dst[i] = src[i]\n"
    )
    swapped = compile_native_msl_v1(scalar_module(swapped_source), M.EntryId("e0"))
    swapped_by_id = {item.resource_id: item for item in swapped.resources}
    assert swapped.logical_resource_order == ("r0", "r1")
    assert swapped_by_id["r1"].semantic_mode == "read" and swapped_by_id["r1"].metal_index == 1
    assert swapped_by_id["r0"].semantic_mode == "write" and swapped_by_id["r0"].metal_index == 2
    guard = swapped.msl_source.index("if (i_s1 < 0 || i_s1 >= ubo.p_s0)")
    load = swapped.msl_source.index("float v_n3 = buf_r1.data[i_s1];")
    store = swapped.msl_source.index("buf_r0.data[i_s1] = v_n3;")
    assert guard < load < store
    assert "const device B_r1& buf_r1 [[buffer(1)]]" in swapped.msl_source
    assert "device B_r0& buf_r0 [[buffer(2)]]" in swapped.msl_source


def test_slice2_hostile_display_names_never_reach_source_or_metadata():
    base = scalar_module(source_id="native-msl/hostile.rfrk")
    entry = base.entries[0]
    loop = entry.body[0]
    hostile_entry = replace(
        entry,
        display_name="kernel_reserved_名",
        parameters=(replace(entry.parameters[0], display_name="hostile参数"),),
        body=(replace(loop, index=replace(loop.index, display_name="using_namespace_恶")),),
    )
    module = replace(
        base,
        resources=(
            replace(base.resources[0], display_name="Ωreserved_main0"),
            replace(base.resources[1], display_name="using_namespace_恶"),
        ),
        entries=(hostile_entry,),
    )
    artifact = compile_native_msl_v1(module, M.EntryId("e0"))
    for token in ("Ωreserved_main0", "using_namespace_恶", "kernel_reserved_名", "hostile参数"):
        assert token not in artifact.msl_source
        assert all(token not in item.resource_id for item in artifact.resources)
    assert artifact.msl_source == GOLDEN


def test_slice2_is_deterministic_under_concurrency():
    module = scalar_module()
    with ThreadPoolExecutor(max_workers=8) as pool:
        artifacts = tuple(pool.map(lambda _: compile_native_msl_v1(module, M.EntryId("e0")), range(64)))
    assert all(item == artifacts[0] for item in artifacts)
    assert len({item.msl_utf8 for item in artifacts}) == 1


def test_slice2_never_invokes_glsl_spirv_or_subprocess_tools(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("direct NativeMSL source slice invoked an external tool")
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(subprocess, "check_output", forbidden)
    assert compile_scalar().msl_source == GOLDEN


def test_slice2_does_not_change_public_compiler_surface():
    import relativity_kernel_dsl as public
    assert not hasattr(public, "compile_native_msl_v1")
    assert not hasattr(public, "plan_native_msl_dispatch_v1")


def test_slice2_formerly_deferred_shapes_are_admitted_by_slice4_anf_emission():
    extensions = (
        SOURCE.replace("f32[]", "u32[]"),
        SOURCE.replace("dst[i] = src[i]", "dst[i] = src[i] + 1.0"),
        SOURCE.replace("dst[i] = src[i]", "x = src[i]\n        dst[i] = x"),
    )
    for source in extensions:
        artifact = compile_native_msl_v1(scalar_module(source), M.EntryId("e0"))
        assert artifact.emitted_operations
        assert artifact.msl_source.endswith("\n")


def test_slice2_abi_and_emitter_defects_are_nmsl109_110_with_no_artifact(monkeypatch):
    module = scalar_module()
    original_plan = native._plan_scalar_copy_abi_v1
    original_emit = native._emit_scalar_copy_msl_v1

    monkeypatch.setattr(native, "_plan_scalar_copy_abi_v1", lambda *args: replace(original_plan(*args), uniform_total_size=15))
    with pytest.raises(NativeMSLCompileErrorV1) as abi:
        compile_native_msl_v1(module, M.EntryId("e0"))
    assert tuple(item.code for item in abi.value.diagnostics) == ("NMSL109",)
    assert not hasattr(abi.value, "artifact")

    monkeypatch.setattr(native, "_plan_scalar_copy_abi_v1", original_plan)
    monkeypatch.setattr(native, "_emit_scalar_copy_msl_v1", lambda *args: original_emit(*args).replace("return;", "// missing return"))
    with pytest.raises(NativeMSLCompileErrorV1) as emitted:
        compile_native_msl_v1(module, M.EntryId("e0"))
    assert tuple(item.code for item in emitted.value.diagnostics) == ("NMSL110",)
    assert not hasattr(emitted.value, "artifact")


def test_slice2_eligibility_failure_precedes_emitter_and_has_no_artifact(monkeypatch):
    monkeypatch.setattr(native, "_emit_scalar_copy_msl_v1", lambda *args: (_ for _ in ()).throw(AssertionError("emitter observed invalid input")))
    bad = replace(scalar_module(), capabilities=("other",))
    with pytest.raises(NativeMSLCompileErrorV1) as caught:
        compile_native_msl_v1(bad, M.EntryId("e0"))
    assert caught.value.diagnostics[0].code != "NMSL110"
    assert not hasattr(caught.value, "artifact")
