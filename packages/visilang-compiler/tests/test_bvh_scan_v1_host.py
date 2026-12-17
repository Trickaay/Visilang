"""Slice 7 strict-TDD contract for private BVH Scan-v1 orchestration."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import pytest

from relativity_kernel_dsl.bvh_scan_v1 import BVHScanV1Program, compile_bvh_scan_v1
from relativity_kernel_dsl.gpu_bvh_pipeline_scan_v1 import GPUBVHPipelineScanV1
from relativity_kernel_dsl.scan_runtime import ScanRuntimeError

ROOT = Path(__file__).resolve().parents[1]
C2_SOURCE = ROOT / "src/relativity_kernel_dsl/kernels/bvh_pipeline_reduce_v1_downstream.rfrk"
C2_COMPILER = ROOT / "src/relativity_kernel_dsl/bvh_reduce_v1.py"
C2_HOST = ROOT / "src/relativity_kernel_dsl/gpu_bvh_pipeline_reduce_v1.py"
SCAN_SOURCE = ROOT / "src/relativity_kernel_dsl/kernels/bvh_pipeline_scan_v1.rfrk"
DOWNSTREAM_SOURCE = ROOT / "src/relativity_kernel_dsl/kernels/bvh_pipeline_scan_v1_downstream.rfrk"
C2_HASHES = {
    C2_SOURCE: "36ba7904f979b2da6ade90071c68ebfad7a21d29bad12a150468fd8c07cef76e",
    C2_COMPILER: "2d0907b6ac15d0480ba2fa5612c861f65ff3bfb5ff0a5ec6b77975d77b4f560d",
    C2_HOST: "447bdcc2d782ce1bb79f13271a50eb5a2ef85485663466e8b3df33fa1f74a133",
}
DOWNSTREAM = (
    "morton_encode", "radix_histogram_pass", "radix_scatter_pass", "karras_build",
    "init_leaves", "bounds_build_iter", "escape_index_iter", "raytrace",
)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Buffer:
    def __init__(self, label, nbytes, graphics_readable):
        self.label, self.nbytes = label, nbytes
        self.graphics_readable = graphics_readable
        self.data = bytes(nbytes)


class RecordingRenderer:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.events, self.buffers = [], []
        self.fail_scan_number = None
        self.scan_number = 0
        self.closed = 0

    def create_storage_buffer(self, nbytes, initial_data=None, graphics_readable=False):
        value = Buffer(f"b{len(self.buffers)}", nbytes, graphics_readable)
        self.buffers.append(value)
        self.events.append(("create_buffer", value, nbytes, graphics_readable))
        return value

    def create_compute_pipeline(self, path, **kwargs):
        name = Path(path).stem
        self.events.append(("create_pipeline", name, kwargs, Path(path).read_text(encoding="utf-8")))
        return name

    def load_shader_pair(self, vert, frag, **kwargs):
        self.events.append(("shader_pair", Path(frag).stem, kwargs))

    def upload_buffer_data(self, buffer, data):
        raw = data if type(data) is bytes else np.ascontiguousarray(data).tobytes()
        buffer.data = bytes(raw)
        self.events.append(("upload", buffer, bytes(raw)))

    def dispatch_compute(self, pipeline, _ro, _rw, groups, uniform_bytes=None, storage_buffers=None):
        buffers = tuple(storage_buffers or ())
        self.events.append(("dispatch_begin", pipeline, buffers, uniform_bytes, tuple(groups)))
        if pipeline == "scene_bounds":
            n = struct.unpack("<i", uniform_bytes)[0]
            p = np.frombuffer(buffers[0].data, dtype=np.float32).reshape(-1, 4)[:n]
            low, high = p[:, :3] - p[:, 3, None], p[:, :3] + p[:, 3, None]
            # Reduce runtime decodes ordered-float u32 words.
            def ordered(x):
                word = int(np.float32(x).view(np.uint32))
                return word ^ (0xFFFFFFFF if word & 0x80000000 else 0x80000000)
            buffers[1].data = struct.pack("<3I", *(ordered(np.min(low[:, i])) for i in range(3)))
            buffers[2].data = struct.pack("<3I", *(ordered(np.max(high[:, i])) for i in range(3)))
        if pipeline == "radix_histogram_pass":
            _one, n, shift = struct.unpack_from("<iii", uniform_bytes)
            keys = np.frombuffer(buffers[1].data, dtype=np.uint32)[:n]
            hist = np.zeros(256, dtype=np.uint32)
            for value in keys:
                hist[(int(value) >> shift) & 0xFF] += np.uint32(1)
            buffers[0].data = hist.tobytes()
        if pipeline == "radix_bucket_offsets_scan_v1":
            self.scan_number += 1
            if self.fail_scan_number == self.scan_number:
                self.events.append(("dispatch_fail", pipeline, self.scan_number))
                raise RuntimeError("injected scan failure")
            hist = np.frombuffer(buffers[0].data, dtype=np.uint32)
            prefix = np.zeros(256, dtype=np.uint32)
            prefix[1:] = np.cumsum(hist[:-1], dtype=np.uint64).astype(np.uint32)
            buffers[1].data = prefix.tobytes()
        self.events.append(("dispatch_complete", pipeline))

    def download_buffer(self, buffer, nbytes, dtype=np.float32):
        self.events.append(("download", buffer, nbytes, np.dtype(dtype)))
        return np.frombuffer(buffer.data[:nbytes], dtype=dtype).copy()

    def render_frame(self, **kwargs):
        self.events.append(("render", kwargs))
        return np.zeros((self.height, self.width, 4), dtype=np.uint8)

    def close(self):
        self.closed += 1
        self.events.append(("close",))


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    return compile_bvh_scan_v1(tmp_path_factory.mktemp("bvh-scan-v1") / "compiled")


@pytest.fixture
def pipeline(program, tmp_path):
    renderer = RecordingRenderer(80, 60)
    value = GPUBVHPipelineScanV1(
        3, render_width=80, render_height=60,
        renderer_factory=lambda *_: renderer,
        compiler=lambda path: program,
        workdir=tmp_path / "host",
    )
    yield value, renderer
    value.close()


def test_compiler_is_direct_reduce_plus_direct_exclusive_scan_and_corrected_sibling(program):
    assert type(program) is BVHScanV1Program
    assert program.scene_bounds.shader.name == "scene_bounds"
    assert program.scene_integrity.compiler_route == "reduce-v1-direct"
    assert program.scan.shader.name == "radix_bucket_offsets_scan_v1"
    assert program.scan_integrity.compiler_route == "scan-v1-direct"
    assert json.loads(program.scan.metadata_json)["mode"] == "exclusive"
    assert program.scan.source == SCAN_SOURCE.read_text(encoding="utf-8")
    assert tuple(shader.name for shader in program.downstream) == DOWNSTREAM
    source = DOWNSTREAM_SOURCE.read_text(encoding="utf-8")
    assert "kernel scene_bounds" not in source
    assert "kernel radix_sort_pass" not in source
    assert "kernel radix_histogram_pass(one: i32, n: i32, shift: i32):" in source
    assert "kernel radix_scatter_pass(one: i32, n: i32, shift: i32):" in source
    histogram, scatter = source.split("kernel radix_histogram_pass", 1)[1].split("kernel radix_scatter_pass", 1)
    assert "prefix[" not in histogram
    assert "sum =" not in source and "prefix[b] = sum" not in source
    assert "for i in range(n):" in scatter
    assert "r = prefix[key]" in scatter and "prefix[key] = r + 1u" in scatter


def test_manifest_is_deterministic_exact_routed_and_has_no_fallback(tmp_path):
    first = compile_bvh_scan_v1(tmp_path / "first")
    second = compile_bvh_scan_v1(tmp_path / "second")
    assert first == second
    manifest = json.loads(first.manifest_json)
    assert manifest["schema"] == "relativity.bvh-scan-v1.hybrid-manifest/v1"
    assert [row["logical_name"] for row in manifest["shaders"]] == [
        "scene_bounds", "radix_bucket_offsets_scan_v1", *DOWNSTREAM,
    ]
    assert [row["compiler_route"] for row in manifest["shaders"]] == [
        "reduce-v1-direct", "scan-v1-direct", *(["c2-scan-v1-corrected-sibling"] * len(DOWNSTREAM)),
    ]
    assert manifest["trust_boundary"] == {
        "direct_reduce_no_fallback": True,
        "direct_scan_no_fallback": True,
        "gpu_runtime_verified": False,
        "headless_glsl_spirv_msl_verified": True,
        "native_metal_runtime_verified": False,
        "portable_artifacts_authenticated": False,
        "provenance_authenticated": False,
        "public_cutover": False,
        "stable_scatter_semantics_verified": False,
        "versioned_downstream_corrected": True,
    }
    assert manifest["sources"]["scan"]["path"] == SCAN_SOURCE.relative_to(ROOT).as_posix()
    assert manifest["sources"]["corrected_downstream"]["path"] == DOWNSTREAM_SOURCE.relative_to(ROOT).as_posix()
    assert "fallback" not in Path(ROOT / "src/relativity_kernel_dsl/bvh_scan_v1.py").read_text(encoding="utf-8").lower().replace("no_fallback", "")


def test_exact_shader_contracts_and_constructor_resources(program, pipeline):
    value, renderer = pipeline
    shaders = {shader.name: shader for shader in program.downstream}
    assert tuple((p.name, p.type) for p in shaders["radix_histogram_pass"].uniform_params) == (
        ("one", "i32"), ("n", "i32"), ("shift", "i32"),
    )
    assert tuple(b.name for b in shaders["radix_histogram_pass"].bindings) == ("hist", "morton")
    assert tuple((p.name, p.type) for p in shaders["radix_scatter_pass"].uniform_params) == (
        ("one", "i32"), ("n", "i32"), ("shift", "i32"),
    )
    assert tuple(b.name for b in shaders["radix_scatter_pass"].bindings) == (
        "morton", "prefix", "morton_tmp", "prim_index_tmp", "prim_index",
    )
    assert [event[2] for event in renderer.events if event[0] == "create_buffer"] == [
        48, 12, 12, 12, 12, 1024, 1024, 80, 80, 20, 20, 20, 12, 12,
    ]
    assert [event[1] for event in renderer.events if event[0] == "create_pipeline"] == [
        "scene_bounds", "radix_bucket_offsets_scan_v1", "morton_encode",
        "radix_histogram_pass", "radix_scatter_pass", "karras_build", "init_leaves",
        "bounds_build_iter", "escape_index_iter",
    ]
    assert value._scan_hist.allocation_id == "bvh-scan-v1:hist"
    assert value._scan_prefix.allocation_id == "bvh-scan-v1:prefix"
    assert value._scan_hist.byte_length == value._scan_prefix.byte_length == 1024


def test_four_digits_are_histogram_complete_scan_complete_scatter_complete_in_exact_order(program, pipeline):
    value, renderer = pipeline
    value.set_spheres([[0, 0, 0], [1, 2, 3], [-2, 1, 4]], [0.0, 0.5, 1.0])
    start = len(renderer.events)
    value.build()
    events = renderer.events[start:]
    dispatches = [event for event in events if event[0] == "dispatch_begin"]
    names = [event[1] for event in dispatches]
    assert names == [
        "scene_bounds", "morton_encode",
        *(["radix_histogram_pass", "radix_bucket_offsets_scan_v1", "radix_scatter_pass"] * 4),
        "karras_build", "init_leaves", *(["bounds_build_iter"] * value.n2),
        *(["escape_index_iter"] * value.n2),
    ]
    scan_events = [event for event in dispatches if event[1] == "radix_bucket_offsets_scan_v1"]
    assert len(scan_events) == 4
    for event in scan_events:
        assert event[2] == (value.buffers["hist"], value.buffers["prefix"])
        assert event[3] == struct.pack("<I", 256)
        assert event[4] == (1, 1, 1)
    completed = [(event[0], event[1]) for event in events if event[0] in ("dispatch_begin", "dispatch_complete")]
    radix_completed = completed[4:4 + 24]
    for digit in range(4):
        triple = ["radix_histogram_pass", "radix_bucket_offsets_scan_v1", "radix_scatter_pass"]
        assert radix_completed[digit * 6:(digit + 1) * 6] == [
            item for name in triple
            for item in (("dispatch_begin", name), ("dispatch_complete", name))
        ]
    radix = [event for event in dispatches if event[1] in ("radix_histogram_pass", "radix_scatter_pass")]
    for digit in range(4):
        histogram, scatter = radix[2 * digit:2 * digit + 2]
        assert struct.unpack_from("<iii", histogram[3]) == (1, 3, digit * 8)
        assert struct.unpack_from("<iii", scatter[3]) == (1, 3, digit * 8)
        assert histogram[4] == scatter[4] == (1, 1, 1)
        current = digit % 2
        code_in = value.buffers[("morton", "morton_tmp")[current]]
        code_out = value.buffers[("morton_tmp", "morton")[current]]
        idx_in = value.buffers[("prim_index", "prim_index_tmp")[current]]
        idx_out = value.buffers[("prim_index_tmp", "prim_index")[current]]
        assert histogram[2] == (value.buffers["hist"], code_in)
        assert scatter[2] == (code_in, value.buffers["prefix"], code_out, idx_out, idx_in)
    assert value._built_generation == value._uploaded_generation


def test_scan_failure_invalidates_build_and_prevents_scatter_and_all_downstream(pipeline):
    value, renderer = pipeline
    value.set_spheres([[0, 0, 0], [1, 2, 3], [-2, 1, 4]], [0.0, 0.5, 1.0])
    renderer.fail_scan_number = 2
    start = len(renderer.events)
    with pytest.raises(ScanRuntimeError, match="Scan-v1 dispatch failed"):
        value.build()
    events = renderer.events[start:]
    begins = [event[1] for event in events if event[0] == "dispatch_begin"]
    assert begins == [
        "scene_bounds", "morton_encode", "radix_histogram_pass",
        "radix_bucket_offsets_scan_v1", "radix_scatter_pass",
        "radix_histogram_pass", "radix_bucket_offsets_scan_v1",
    ]
    assert value._built_generation is None
    marker = len(renderer.events)
    with pytest.raises(RuntimeError, match="successful build"):
        value.render((0, 0, 5), (0, 0, -1), (1, 0, 0), (0, 1, 0))
    assert renderer.events[marker:] == []


def test_lifecycle_domain_and_accepted_c2_are_inherited_without_modification(program, tmp_path):
    for path, digest in C2_HASHES.items():
        assert _sha(path) == digest
    with pytest.raises((TypeError, ValueError)):
        GPUBVHPipelineScanV1(True, compiler=lambda _: program)
    renderer = RecordingRenderer(8, 8)
    value = GPUBVHPipelineScanV1(
        1, render_width=8, render_height=8, renderer_factory=lambda *_: renderer,
        compiler=lambda _: program, workdir=tmp_path / "lifecycle",
    )
    with pytest.raises(RuntimeError, match="successful sphere upload"):
        value.build()
    value.set_spheres([[1, 2, 3]], [0.5])
    value.build()
    value.set_spheres([[4, 5, 6]], [1.0])
    with pytest.raises(RuntimeError, match="successful build"):
        value.download_nodes()
    root = value._workroot
    value.close()
    value.close()
    assert renderer.closed == 1 and not root.exists()
