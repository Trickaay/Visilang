"""Native SDL3/Metal C2.3 acceptance for only the versioned Reduce-v1 BVH host.

This suite intentionally remains unverified when the dummy SDL video driver is active.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("SDL_VIDEODRIVER") == "dummy",
    reason="SDL3's Metal GPU backend needs a real windowing system connection, not the dummy driver",
)


@pytest.fixture
def make_pipeline():
    from relativity_kernel_dsl.gpu_bvh_pipeline_reduce_v1 import GPUBVHPipelineReduceV1

    created = []

    def make(n=64, seed=4203, render_width=160, render_height=120, centers=None, radii=None):
        rng = np.random.default_rng(seed)
        if centers is None:
            centers = rng.uniform(-5.0, 5.0, (n, 3)).astype(np.float32)
        else:
            centers = np.asarray(centers, dtype=np.float32)
        if radii is None:
            radii = rng.uniform(0.2, 0.6, n).astype(np.float32)
        else:
            radii = np.asarray(radii, dtype=np.float32)
        pipeline = GPUBVHPipelineReduceV1(n, render_width=render_width, render_height=render_height)
        created.append(pipeline)
        pipeline.set_spheres(centers, radii)
        pipeline.build()
        return pipeline, centers, radii

    yield make
    for pipeline in created:
        pipeline.close()


def test_versioned_host_leaf_geometry_and_scene_bounds_match_numpy(make_pipeline):
    pipeline, centers, radii = make_pipeline()
    bmin, bmax, _left, _right, _escape = pipeline.download_nodes()
    order = pipeline.download_primitive_order()
    np.testing.assert_allclose(bmin[:pipeline.n], centers[order] - radii[order, None], atol=1e-4)
    np.testing.assert_allclose(bmax[:pipeline.n], centers[order] + radii[order, None], atol=1e-4)
    np.testing.assert_allclose(pipeline.scene_min, np.min(centers - radii[:, None], axis=0), atol=1e-3)
    np.testing.assert_allclose(pipeline.scene_max, np.max(centers + radii[:, None], axis=0), atol=1e-3)


def test_versioned_host_internal_nodes_recursively_contain_children(make_pipeline):
    pipeline, _centers, _radii = make_pipeline()
    bmin, bmax, left, right, _escape = pipeline.download_nodes()
    for node in range(pipeline.n, pipeline.n2):
        for child in (left[node], right[node]):
            assert np.all(bmin[node] <= bmin[child] + 1e-4)
            assert np.all(bmax[node] >= bmax[child] - 1e-4)


def test_versioned_host_reaches_every_primitive_exactly_once(make_pipeline):
    pipeline, _centers, _radii = make_pipeline()
    _bmin, _bmax, left, _right, escape = pipeline.download_nodes()
    visited = []
    node = pipeline.n if pipeline.n > 1 else 0
    for _ in range(pipeline.n2 + 1):
        if node < 0:
            break
        if left[node] < 0:
            visited.append(int(node))
            node = int(escape[node])
        else:
            node = int(left[node])
    assert node == -1
    assert len(visited) == pipeline.n
    assert len(set(visited)) == pipeline.n
    assert set(visited) == set(range(pipeline.n))


@pytest.mark.parametrize("n", [1, 3, 4, 8])
def test_versioned_host_single_and_equal_code_zero_radius_topology_is_safe(make_pipeline, n):
    centers = np.zeros((n, 3), dtype=np.float32)
    radii = np.zeros(n, dtype=np.float32)
    pipeline, centers, radii = make_pipeline(n=n, centers=centers, radii=radii)
    bmin, bmax, left, right, _escape = pipeline.download_nodes()
    order = pipeline.download_primitive_order()
    np.testing.assert_array_equal(np.sort(order), np.arange(n, dtype=np.int32))
    np.testing.assert_allclose(bmin[:n], centers[order] - radii[order, None], atol=0)
    np.testing.assert_allclose(bmax[:n], centers[order] + radii[order, None], atol=0)
    root = n if n > 1 else 0
    if n == 1:
        assert left[0] == right[0] == -1
        return
    n2 = 2 * n - 1
    parents = {}
    for parent in range(n, n2):
        for child in (int(left[parent]), int(right[parent])):
            assert 0 <= child < n2
            assert child != parent
            assert child not in parents
            parents[child] = parent
    assert [node for node in range(n, n2) if node not in parents] == [root]
    seen, leaves, stack = set(), [], [root]
    while stack:
        node = stack.pop()
        assert node not in seen
        seen.add(node)
        if node < n:
            leaves.append(node)
        else:
            stack.extend((int(right[node]), int(left[node])))
    assert seen == set(range(n2))
    assert sorted(leaves) == list(range(n))


def test_versioned_host_sorted_primitive_permutation_drives_leaf_spheres(make_pipeline):
    centers = np.array([[7, 0, 0], [-7, 0, 0], [2, 0, 0], [-2, 0, 0]], dtype=np.float32)
    radii = np.array([0.7, 0.1, 0.5, 0.3], dtype=np.float32)
    pipeline, centers, radii = make_pipeline(n=4, centers=centers, radii=radii)
    order = pipeline.download_primitive_order()
    assert order.dtype == np.int32
    np.testing.assert_array_equal(np.sort(order), np.arange(4, dtype=np.int32))
    assert not np.array_equal(order, np.arange(4, dtype=np.int32))
    bmin, bmax, _left, _right, _escape = pipeline.download_nodes()
    np.testing.assert_allclose(bmin[:4], centers[order] - radii[order, None], atol=1e-4)
    np.testing.assert_allclose(bmax[:4], centers[order] + radii[order, None], atol=1e-4)


def test_versioned_host_renders_spheres_near_projected_positions(make_pipeline):
    pipeline, centers, radii = make_pipeline(n=8)
    order = pipeline.download_primitive_order()
    sorted_centers = centers[order]
    sorted_radii = radii[order]
    assert np.all(sorted_radii > 0)
    cam_pos = np.array([0.0, 0.0, 20.0], dtype=np.float32)
    cam_forward = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    cam_right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    cam_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    pixels = pipeline.render(cam_pos, cam_forward, cam_right, cam_up, fov_y_degrees=40.0)
    assert pixels.shape == (120, 160, 4)
    rgb = pixels[:, :, :3].astype(np.float32)
    sphere_pixels = np.linalg.norm(rgb - np.array([0.02, 0.02, 0.05]) * 255.0, axis=-1) > 15.0
    assert sphere_pixels.any()

    hits = 0
    tan_half = math.tan(math.radians(40.0) / 2.0)
    for center in sorted_centers:
        relative = center - cam_pos
        forward = float(np.dot(relative, cam_forward))
        if forward <= 0:
            continue
        px = float(np.dot(relative, cam_right)) / (forward * (160 / 120) * tan_half)
        py = float(np.dot(relative, cam_up)) / (forward * tan_half)
        x = int((px * 0.5 + 0.5) * 160)
        y = int((1.0 - (py * 0.5 + 0.5)) * 120)
        if 0 <= x < 160 and 0 <= y < 120 and sphere_pixels[max(0, y-6):min(120, y+7), max(0, x-6):min(160, x+7)].any():
            hits += 1
    assert hits >= len(centers) // 2
