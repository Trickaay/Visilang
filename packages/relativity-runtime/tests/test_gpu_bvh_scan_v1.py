"""Native SDL3/Metal Slice-9 acceptance for only GPUBVHPipelineScanV1.

Under the repository dummy-driver policy every case is an explicit UNVERIFIED
skip.  A skip is acceptance-artifact coverage, never headless GREEN evidence.
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("SDL_VIDEODRIVER") == "dummy",
    reason="UNVERIFIED: GPUBVHPipelineScanV1 needs a real SDL3 Metal windowing connection, not dummy",
)


def _expand_bits(value: int) -> int:
    value = (value * 0x00010001) & 0xFF0000FF
    value = (value * 0x00000101) & 0x0F00F00F
    value = (value * 0x00000011) & 0xC30C30C3
    value = (value * 0x00000005) & 0x49249249
    return value


def _morton_oracle(centers: np.ndarray, radii: np.ndarray) -> np.ndarray:
    scene_min = np.min(centers - radii[:, None], axis=0).astype(np.float32)
    scene_max = np.max(centers + radii[:, None], axis=0).astype(np.float32)
    extent = np.float32(np.max(np.subtract(scene_max, scene_min, dtype=np.float32)))
    scale = (
        np.divide(np.float32(1023), extent, dtype=np.float32)
        if extent > np.float32(1e-9) else np.float32(1)
    )
    result = []
    for center in centers:
        lanes = np.asarray((center - scene_min) * scale, dtype=np.float32)
        x, y, z = (
            int(np.uint32(np.clip(value, np.float32(0), np.float32(1023))))
            for value in lanes
        )
        result.append((_expand_bits(x) << 2) | (_expand_bits(y) << 1) | _expand_bits(z))
    return np.asarray(result, dtype=np.uint32)


def _cases():
    rng64 = np.random.default_rng(0x5CA164)
    rng256 = np.random.default_rng(0x5CA256)
    return (
        ("n1", np.array([[1, -2, 3]], dtype=np.float32), np.array([0.5], dtype=np.float32)),
        ("equal", np.zeros((8, 3), dtype=np.float32), np.zeros(8, dtype=np.float32)),
        (
            "repeated",
            np.tile(np.array([[3, 1, -2], [-4, 5, 6]], dtype=np.float32), (16, 1)),
            np.tile(np.array([0.25, 0.75], dtype=np.float32), 16),
        ),
        (
            "random64",
            rng64.uniform(-30, 40, (64, 3)).astype(np.float32),
            rng64.uniform(0, 1.5, 64).astype(np.float32),
        ),
        (
            "random256",
            rng256.uniform(-100, 125, (256, 3)).astype(np.float32),
            rng256.uniform(0, 2, 256).astype(np.float32),
        ),
    )


@pytest.fixture
def make_pipeline():
    from relativity_kernel_dsl.gpu_bvh_pipeline_scan_v1 import GPUBVHPipelineScanV1

    created = []

    def make(centers, radii, *, width=160, height=120):
        centers = np.asarray(centers, dtype=np.float32)
        radii = np.asarray(radii, dtype=np.float32)
        pipeline = GPUBVHPipelineScanV1(
            len(centers), render_width=width, render_height=height,
        )
        created.append(pipeline)
        pipeline.set_spheres(centers, radii)
        pipeline.build()
        return pipeline

    yield make
    for pipeline in created:
        pipeline.close()


@pytest.mark.parametrize("_name,centers,radii", _cases(), ids=lambda value: value if type(value) is str else None)
def test_native_stable_morton_and_original_primitive_order(_name, centers, radii, make_pipeline):
    pipeline = make_pipeline(centers, radii)
    expected_keys = _morton_oracle(centers, radii)
    expected_order = np.asarray(
        sorted(range(len(expected_keys)), key=lambda index: int(expected_keys[index])),
        dtype=np.int32,
    )
    morton, order = pipeline.download_sorted_morton_and_primitive_order()
    np.testing.assert_array_equal(order, expected_order)
    np.testing.assert_array_equal(morton, expected_keys[expected_order])
    assert not morton.flags.writeable and not order.flags.writeable


def test_native_histogram_scan_scatter_final_digit_integration(make_pipeline):
    _name, centers, radii = _cases()[-1]
    pipeline = make_pipeline(centers, radii)
    morton, order = pipeline.download_sorted_morton_and_primitive_order()
    hist = pipeline.renderer.download_buffer(
        pipeline.buffers["hist"], 256 * 4, dtype=np.uint32,
    )
    cursors = pipeline.renderer.download_buffer(
        pipeline.buffers["prefix"], 256 * 4, dtype=np.uint32,
    )
    expected_hist = np.bincount((morton >> np.uint32(24)).astype(np.int64), minlength=256)
    expected_ends = np.cumsum(expected_hist, dtype=np.uint64).astype(np.uint32)
    np.testing.assert_array_equal(hist, expected_hist.astype(np.uint32))
    np.testing.assert_array_equal(cursors, expected_ends)
    assert int(cursors[-1]) == pipeline.n
    np.testing.assert_array_equal(np.sort(order), np.arange(pipeline.n, dtype=np.int32))


@pytest.mark.parametrize("case_index", [0, 1, 3, 4])
def test_native_corrected_topology_and_sorted_leaf_mapping(case_index, make_pipeline):
    _name, centers, radii = _cases()[case_index]
    pipeline = make_pipeline(centers, radii)
    _morton, order = pipeline.download_sorted_morton_and_primitive_order()
    bmin, bmax, left, right, escape = pipeline.download_nodes()
    np.testing.assert_allclose(bmin[:pipeline.n], centers[order] - radii[order, None], atol=1e-4)
    np.testing.assert_allclose(bmax[:pipeline.n], centers[order] + radii[order, None], atol=1e-4)
    if pipeline.n == 1:
        assert left[0] == right[0] == -1 and escape[0] == -1
        return
    root, n2 = pipeline.n, pipeline.n2
    parents = np.zeros(n2, dtype=np.int32)
    for node in range(pipeline.n, n2):
        for child in (int(left[node]), int(right[node])):
            assert 0 <= child < n2 and child != node
            parents[child] += 1
            assert np.all(bmin[node] <= bmin[child] + 1e-4)
            assert np.all(bmax[node] >= bmax[child] - 1e-4)
    assert parents[root] == 0 and np.all(np.delete(parents, root) == 1)
    seen, stack = set(), [root]
    while stack:
        node = stack.pop()
        assert node not in seen
        seen.add(node)
        if node >= pipeline.n:
            stack.extend((int(right[node]), int(left[node])))
    assert seen == set(range(n2))


def test_native_scene_bounds_and_render(make_pipeline):
    _name, centers, radii = _cases()[3]
    pipeline = make_pipeline(centers, radii)
    np.testing.assert_allclose(
        pipeline.scene_min, np.min(centers - radii[:, None], axis=0), atol=1e-3,
    )
    np.testing.assert_allclose(
        pipeline.scene_max, np.max(centers + radii[:, None], axis=0), atol=1e-3,
    )
    pixels = pipeline.render(
        np.array([0, 0, 80], dtype=np.float32),
        np.array([0, 0, -1], dtype=np.float32),
        np.array([1, 0, 0], dtype=np.float32),
        np.array([0, 1, 0], dtype=np.float32),
        fov_y_degrees=50,
    )
    assert pixels.shape == (120, 160, 4)
    background = np.array([0.02, 0.02, 0.05]) * 255.0
    assert (np.linalg.norm(pixels[:, :, :3].astype(np.float32) - background, axis=-1) > 15).any()


@pytest.mark.parametrize(
    "mode,expected",
    (
        ("exclusive", [0, 0xFFFFFFFF, 0]),
        ("inclusive", [0xFFFFFFFF, 0, 2]),
    ),
)
def test_native_isolated_scan_modes_and_u32_overflow(mode, expected, tmp_path):
    """Use the existing private SDL completion adapter; no fake native adapter."""
    from relativity_kernel_dsl.gpu_bvh_pipeline_reduce_v1 import _default_renderer
    from relativity_kernel_dsl.gpu_bvh_pipeline_scan_v1 import _SDLScanAdapter
    from relativity_kernel_dsl.scan_runtime import ScanBuffer, execute_scan_v1
    from relativity_kernel_dsl.scan_v1 import compile_scan_v1, seal_scan_v1_artifact

    source = """\
field hist: u32[]
field prefix: u32[]

kernel radix_bucket_offsets_scan_v1(count: u32):
    scan MODE input=hist output=prefix count=count operator=add type=u32 identity=0u scope=dispatch order=forward initialization=identity
""".replace("MODE", mode)
    renderer = _default_renderer(16, 16)
    try:
        artifact = compile_scan_v1(
            source, source_id=f"native/{mode}.rfrk", workdir=tmp_path / f"compile-{mode}",
        )
        msl_path = Path(tmp_path) / f"{mode}.msl"
        msl_path.write_text(artifact.msl_source, encoding="utf-8")
        pipeline = renderer.create_compute_pipeline(
            str(msl_path), num_readwrite_storage_buffers=2,
            num_uniform_buffers=1, threadcount=(64, 1, 1),
        )
        source_buffer = renderer.create_storage_buffer(12)
        output_buffer = renderer.create_storage_buffer(12)
        renderer.upload_buffer_data(source_buffer, np.asarray([0xFFFFFFFF, 1, 2], dtype=np.uint32))
        renderer.upload_buffer_data(output_buffer, np.asarray([0xA5A5A5A5] * 3, dtype=np.uint32))
        execute_scan_v1(
            artifact, 3,
            ScanBuffer(source_buffer, 12, f"native:{mode}:input"),
            ScanBuffer(output_buffer, 12, f"native:{mode}:output"),
            _SDLScanAdapter(renderer, pipeline),
            integrity=seal_scan_v1_artifact(artifact),
        )
        observed = renderer.download_buffer(output_buffer, 12, dtype=np.uint32)
        np.testing.assert_array_equal(observed, np.asarray(expected, dtype=np.uint32))
    finally:
        renderer.close()
