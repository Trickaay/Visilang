"""Slice 8 independent CPU semantic gate for the private BVH Scan-v1 path."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np
import pytest

from relativity_kernel_dsl.bvh_scan_v1 import compile_bvh_scan_v1
from relativity_kernel_dsl.gpu_bvh_pipeline_scan_v1 import GPUBVHPipelineScanV1


@dataclass(eq=False)
class Buffer:
    nbytes: int
    data: bytes


def _u32(buffer: Buffer, count: int | None = None) -> np.ndarray:
    value = np.frombuffer(buffer.data, dtype=np.uint32)
    return value if count is None else value[:count]


def _i32(buffer: Buffer, count: int | None = None) -> np.ndarray:
    value = np.frombuffer(buffer.data, dtype=np.int32)
    return value if count is None else value[:count]


def _f32x4(buffer: Buffer) -> np.ndarray:
    return np.frombuffer(buffer.data, dtype=np.float32).reshape(-1, 4)


def _store(buffer: Buffer, values, dtype) -> None:
    raw = np.ascontiguousarray(values, dtype=dtype).tobytes()
    assert len(raw) <= buffer.nbytes
    buffer.data = raw + bytes(buffer.nbytes - len(raw))


def _ordered(value: np.float32) -> int:
    word = int(value.view(np.uint32))
    return word ^ (0xFFFFFFFF if word & 0x80000000 else 0x80000000)


def _expand_bits(value: int) -> int:
    value = (value * 0x00010001) & 0xFF0000FF
    value = (value * 0x00000101) & 0x0F00F00F
    value = (value * 0x00000011) & 0xC30C30C3
    value = (value * 0x00000005) & 0x49249249
    return value


def _morton_from_positions(positions: np.ndarray, scene_min: np.ndarray, scale: np.float32) -> np.ndarray:
    result = []
    for row in positions:
        lanes = np.asarray((row[:3] - scene_min) * scale, dtype=np.float32)
        x, y, z = (int(np.uint32(np.clip(v, np.float32(0), np.float32(1023)))) for v in lanes)
        result.append((_expand_bits(x) << 2) | (_expand_bits(y) << 1) | _expand_bits(z))
    return np.asarray(result, dtype=np.uint32)


def _stable_lsd_oracle(keys: np.ndarray):
    """Independent tuple oracle: never calls production sorting helpers."""
    records = [(int(np.uint32(key)), original) for original, key in enumerate(keys)]
    passes = []
    for shift in (0, 8, 16, 24):
        records = sorted(records, key=lambda row: (row[0] >> shift) & 0xFF)
        passes.append(tuple(records))
    final = tuple(sorted(((int(np.uint32(key)), i) for i, key in enumerate(keys)), key=lambda row: row[0]))
    assert passes[-1] == final
    return tuple(passes), final


class SemanticCPURenderer:
    """Concrete completion renderer independently scalar-executes every BVH build stage."""

    def __init__(self, width: int, height: int, *, forced_morton=None, malformed_scan_pass=None):
        self.width, self.height = width, height
        self.forced_morton = None if forced_morton is None else np.asarray(forced_morton, dtype=np.uint32)
        self.malformed_scan_pass = malformed_scan_pass
        self.buffers = []
        self.events = []
        self.radix_passes = []
        self.scan_count = 0
        self.closed = 0

    def create_storage_buffer(self, nbytes, initial_data=None, graphics_readable=False):
        buffer = Buffer(nbytes, bytes(nbytes))
        self.buffers.append(buffer)
        if initial_data is not None:
            self.upload_buffer_data(buffer, initial_data)
        return buffer

    def create_compute_pipeline(self, path, **_kwargs):
        return Path(path).stem

    def load_shader_pair(self, *_args, **_kwargs):
        return None

    def upload_buffer_data(self, buffer, data):
        raw = data if type(data) is bytes else np.ascontiguousarray(data).tobytes()
        assert len(raw) <= buffer.nbytes
        buffer.data = bytes(raw) + bytes(buffer.nbytes - len(raw))

    def download_buffer(self, buffer, nbytes, dtype=np.float32):
        self.events.append(("download", buffer, nbytes, np.dtype(dtype)))
        return np.frombuffer(buffer.data[:nbytes], dtype=dtype).copy()

    def dispatch_compute(self, pipeline, _ro, _rw, groups, uniform_bytes=None, storage_buffers=None):
        buffers = tuple(storage_buffers or ())
        self.events.append(("dispatch", pipeline, buffers, uniform_bytes, tuple(groups)))
        getattr(self, f"_run_{pipeline}")(buffers, uniform_bytes)

    def _run_scene_bounds(self, buffers, uniform):
        n = struct.unpack_from("<i", uniform)[0]
        p = _f32x4(buffers[0])[:n]
        low, high = p[:, :3] - p[:, 3, None], p[:, :3] + p[:, 3, None]
        _store(buffers[1], [_ordered(np.min(low[:, lane])) for lane in range(3)], np.uint32)
        _store(buffers[2], [_ordered(np.max(high[:, lane])) for lane in range(3)], np.uint32)

    def _run_morton_encode(self, buffers, uniform):
        n = struct.unpack_from("<i", uniform, 0)[0]
        scene_min = np.asarray(struct.unpack_from("<3f", uniform, 16), dtype=np.float32)
        scale = np.float32(struct.unpack_from("<f", uniform, 28)[0])
        keys = (self.forced_morton.copy() if self.forced_morton is not None
                else _morton_from_positions(_f32x4(buffers[0])[:n], scene_min, scale))
        assert keys.shape == (n,)
        _store(buffers[1], keys, np.uint32)
        _store(buffers[2], np.arange(n, dtype=np.int32), np.int32)

    def _run_radix_histogram_pass(self, buffers, uniform):
        _one, n, shift = struct.unpack_from("<iii", uniform)
        keys = _u32(buffers[1], n)
        hist = np.zeros(256, dtype=np.uint32)
        for key in keys:
            hist[(int(key) >> shift) & 0xFF] += np.uint32(1)
        _store(buffers[0], hist, np.uint32)
        self._pending = {"shift": shift, "hist": hist.copy(), "input_keys": keys.copy()}

    def _run_radix_bucket_offsets_scan_v1(self, buffers, uniform):
        count = struct.unpack_from("<I", uniform)[0]
        assert count == 256
        hist = _u32(buffers[0], count)
        prefix = np.zeros(count, dtype=np.uint32)
        running = 0
        for i, value in enumerate(hist):
            prefix[i] = running
            running = (running + int(value)) & 0xFFFFFFFF
        self.scan_count += 1
        if self.malformed_scan_pass == self.scan_count:
            prefix[1] = np.uint32(int(prefix[1]) + 1)
        _store(buffers[1], prefix, np.uint32)
        self._pending["prefix"] = prefix.copy()

    def _run_radix_scatter_pass(self, buffers, uniform):
        _one, n, shift = struct.unpack_from("<iii", uniform)
        keys_in, prefix, keys_out, indices_out, indices_in = buffers
        keys = _u32(keys_in, n).copy()
        indices = _i32(indices_in, n).copy()
        cursors = _u32(prefix, 256).copy()
        output_keys = np.full(n, np.uint32(0xDEADBEEF), dtype=np.uint32)
        output_indices = np.full(n, -1, dtype=np.int32)
        destinations = []
        for source in range(n):
            digit = (int(keys[source]) >> shift) & 0xFF
            destination = int(cursors[digit])
            destinations.append(destination)
            if not 0 <= destination < n:
                raise RuntimeError("CPU scatter destination out of range")
            output_keys[destination] = keys[source]
            output_indices[destination] = indices[source]
            cursors[digit] += np.uint32(1)
        _store(keys_out, output_keys, np.uint32)
        _store(indices_out, output_indices, np.int32)
        _store(prefix, cursors, np.uint32)
        self.radix_passes.append({
            **self._pending,
            "output": tuple((int(k), int(i)) for k, i in zip(output_keys, output_indices)),
            "destinations": tuple(destinations),
        })

    @staticmethod
    def _delta(keys, a, b):
        n = len(keys)
        if b < 0 or b >= n:
            return -1
        xor = int(keys[a]) ^ int(keys[b])
        if xor:
            return 32 - xor.bit_length()
        slot_xor = a ^ b
        return 32 + (32 - slot_xor.bit_length())

    def _run_karras_build(self, buffers, uniform):
        n, n_internal = struct.unpack_from("<ii", uniform)
        keys = _u32(buffers[0], n)
        left = _i32(buffers[1]).copy()
        right = _i32(buffers[2]).copy()
        for i in range(n_internal):
            direction = -1 if self._delta(keys, i, i - 1) > self._delta(keys, i, i + 1) else 1
            delta_min = self._delta(keys, i, i - direction)
            length = 0
            for _ in range(n):
                if self._delta(keys, i, i + (length + 1) * direction) > delta_min:
                    length += 1
            j = i + length * direction
            delta_node = self._delta(keys, i, j)
            split = 0
            for _ in range(length):
                if self._delta(keys, i, i + (split + 1) * direction) > delta_node:
                    split += 1
            gamma = i + split * direction - (1 if direction < 0 else 0)
            lo, hi = min(i, j), max(i, j)
            left[n + i] = gamma if gamma == lo else n + gamma
            right[n + i] = gamma + 1 if gamma + 1 == hi else n + gamma + 1
        _store(buffers[1], left, np.int32)
        _store(buffers[2], right, np.int32)

    def _run_init_leaves(self, buffers, uniform):
        n = struct.unpack_from("<i", uniform)[0]
        left, right = _i32(buffers[0]).copy(), _i32(buffers[1]).copy()
        left[:n] = -1
        right[:n] = -1
        _store(buffers[0], left, np.int32)
        _store(buffers[1], right, np.int32)

    def _run_bounds_build_iter(self, buffers, uniform):
        n2 = struct.unpack_from("<i", uniform)[0]
        left, order, positions = _i32(buffers[0], n2), _i32(buffers[1]), _f32x4(buffers[2])
        bmin, bmax, right = _f32x4(buffers[3]).copy(), _f32x4(buffers[4]).copy(), _i32(buffers[5], n2)
        for i in range(n2):
            if left[i] < 0:
                primitive = int(order[i])
                bmin[i, :3] = positions[primitive, :3] - positions[primitive, 3]
                bmax[i, :3] = positions[primitive, :3] + positions[primitive, 3]
            else:
                bmin[i, :3] = np.minimum(bmin[left[i], :3], bmin[right[i], :3])
                bmax[i, :3] = np.maximum(bmax[left[i], :3], bmax[right[i], :3])
        _store(buffers[3], bmin, np.float32)
        _store(buffers[4], bmax, np.float32)

    def _run_escape_index_iter(self, buffers, uniform):
        n2 = struct.unpack_from("<i", uniform)[0]
        left, right, escape = _i32(buffers[0], n2), _i32(buffers[1], n2), _i32(buffers[2], n2).copy()
        for i in range(n2):
            if left[i] >= 0:
                escape[right[i]] = escape[i]
                escape[left[i]] = right[i]
        _store(buffers[2], escape, np.int32)

    def render_frame(self, **_kwargs):
        return np.zeros((self.height, self.width, 4), dtype=np.uint8)

    def close(self):
        self.closed += 1


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    return compile_bvh_scan_v1(tmp_path_factory.mktemp("scan8-program") / "compiled")


def _make_pipeline(tmp_path, program, keys, *, malformed_scan_pass=None):
    renderer = SemanticCPURenderer(16, 16, forced_morton=keys, malformed_scan_pass=malformed_scan_pass)
    pipeline = GPUBVHPipelineScanV1(
        len(keys), render_width=16, render_height=16,
        renderer_factory=lambda *_: renderer, compiler=lambda _: program,
        workdir=tmp_path / "host",
    )
    positions = np.column_stack((
        np.arange(len(keys), dtype=np.float32),
        -np.arange(len(keys), dtype=np.float32),
        np.arange(len(keys), dtype=np.float32) * np.float32(0.25),
    ))
    radii = (np.arange(len(keys), dtype=np.float32) % np.float32(7)) * np.float32(0.125)
    pipeline.set_spheres(positions, radii)
    return pipeline, renderer, positions, radii


def _key_cases():
    rng = np.random.default_rng(0x5CA18)
    cases = [
        np.array([0xFFFFFFFF], dtype=np.uint32),
        np.full(8, 0xA5A5A5A5, dtype=np.uint32),
        np.array([0x1200FF01, 0x1200AA01, 0x1200FF00, 0x1200AA00] * 2, dtype=np.uint32),
        np.array([0xFFFFFFFF, 0, 0x80000000, 0x7FFFFFFF, 0x01000000, 0x00010000, 0x00000100, 1], dtype=np.uint32),
    ]
    for n in (63, 64, 65, 255, 256):
        values = rng.integers(0, 2**32, size=n, dtype=np.uint32)
        values[::7] &= np.uint32(0xFFFF00FF)
        values[1::11] = values[0]
        cases.append(values[::-1].copy())
    return cases


@pytest.mark.parametrize("keys", _key_cases(), ids=lambda value: f"n{len(value)}")
def test_four_pass_stable_key_index_semantics_and_final_residency(keys, program, tmp_path):
    expected_passes, expected_final = _stable_lsd_oracle(keys)
    pipeline, renderer, positions, radii = _make_pipeline(tmp_path, program, keys)
    try:
        pipeline.build()
        morton, primitive_order = pipeline.download_sorted_morton_and_primitive_order()
        assert type(morton) is np.ndarray and morton.dtype == np.dtype(np.uint32)
        assert type(primitive_order) is np.ndarray and primitive_order.dtype == np.dtype(np.int32)
        assert not morton.flags.writeable and not primitive_order.flags.writeable
        with pytest.raises(ValueError):
            morton.flags.writeable = True
        with pytest.raises(ValueError):
            primitive_order.flags.writeable = True
        assert tuple(zip(map(int, morton), map(int, primitive_order))) == expected_final
        assert len(renderer.radix_passes) == 4
        for record, shift, expected in zip(renderer.radix_passes, (0, 8, 16, 24), expected_passes):
            hist, prefix = record["hist"], record["prefix"]
            assert record["shift"] == shift and int(hist.sum(dtype=np.uint64)) == len(keys)
            assert int(prefix[0]) == 0
            assert all(int(prefix[b + 1]) == int(prefix[b]) + int(hist[b]) for b in range(255))
            assert all(int(prefix[b]) <= int(prefix[b + 1]) <= len(keys) for b in range(255))
            assert sorted(record["destinations"]) == list(range(len(keys)))
            assert record["output"] == expected
            assert sorted(index for _, index in record["output"]) == list(range(len(keys)))
        assert _u32(pipeline.buffers["morton"], len(keys)).tolist() == list(map(int, morton))
        assert _i32(pipeline.buffers["prim_index"], len(keys)).tolist() == list(map(int, primitive_order))
        third_pass_keys = [key for key, _index in renderer.radix_passes[2]["output"]]
        assert _u32(pipeline.buffers["morton_tmp"], len(keys)).tolist() == third_pass_keys
        bmin, bmax, left, right, escape = pipeline.download_nodes()
        for slot, primitive in enumerate(primitive_order):
            np.testing.assert_array_equal(bmin[slot], positions[primitive] - radii[primitive])
            np.testing.assert_array_equal(bmax[slot], positions[primitive] + radii[primitive])
        if len(keys) == 1:
            assert int(escape[0]) == -1
        else:
            n, n2, root = len(keys), pipeline.n2, len(keys)
            parents = np.zeros(n2, dtype=np.int32)
            for node in range(n, n2):
                children = (int(left[node]), int(right[node]))
                assert all(0 <= child < n2 and child != node for child in children)
                for child in children:
                    parents[child] += 1
                assert np.all(bmin[node] <= bmin[children[0]])
                assert np.all(bmin[node] <= bmin[children[1]])
                assert np.all(bmax[node] >= bmax[children[0]])
                assert np.all(bmax[node] >= bmax[children[1]])
            assert parents[root] == 0
            assert np.all(np.delete(parents, root) == 1)
            visited = set()
            expected_escape = {root: -1}
            stack = [root]
            while stack:
                node = stack.pop()
                assert node not in visited
                visited.add(node)
                if node >= n:
                    l, r = int(left[node]), int(right[node])
                    expected_escape[l] = r
                    expected_escape[r] = expected_escape[node]
                    stack.extend((r, l))
            assert visited == set(range(n2))
            assert all(int(escape[node]) == target for node, target in expected_escape.items())
    finally:
        pipeline.close()


def test_fixed_random_positions_and_radii_use_independent_morton_oracle(program, tmp_path):
    rng = np.random.default_rng(20260826)
    n = 65
    positions = rng.uniform(-50, 75, size=(n, 3)).astype(np.float32)
    positions[::9] = positions[0]
    radii = rng.uniform(0, 2, size=n).astype(np.float32)
    renderer = SemanticCPURenderer(16, 16)
    pipeline = GPUBVHPipelineScanV1(
        n, render_width=16, render_height=16, renderer_factory=lambda *_: renderer,
        compiler=lambda _: program, workdir=tmp_path / "host",
    )
    try:
        pipeline.set_spheres(positions, radii)
        pipeline.build()
        scene_min = np.min(positions - radii[:, None], axis=0).astype(np.float32)
        scene_max = np.max(positions + radii[:, None], axis=0).astype(np.float32)
        extent = np.float32(np.max(np.subtract(scene_max, scene_min, dtype=np.float32)))
        scale = np.divide(np.float32(1023), extent, dtype=np.float32) if extent > np.float32(1e-9) else np.float32(1)
        encoded = _morton_from_positions(positions, scene_min, scale)
        _, expected = _stable_lsd_oracle(encoded)
        morton, order = pipeline.download_sorted_morton_and_primitive_order()
        assert tuple(zip(map(int, morton), map(int, order))) == expected
    finally:
        pipeline.close()


def test_guarded_readback_rejects_corrupted_final_records(program, tmp_path):
    keys = np.array([3, 1, 2], dtype=np.uint32)
    pipeline, _renderer, _positions, _radii = _make_pipeline(tmp_path, program, keys)
    try:
        pipeline.build()
        good_morton = pipeline.buffers["morton"].data
        pipeline.buffers["morton"].data = np.array([3, 2, 1], dtype=np.uint32).tobytes()
        with pytest.raises(RuntimeError, match="records are malformed"):
            pipeline.download_sorted_morton_and_primitive_order()
        pipeline.buffers["morton"].data = good_morton
        pipeline.buffers["prim_index"].data = np.array([0, 0, 2], dtype=np.int32).tobytes()
        with pytest.raises(RuntimeError, match="records are malformed"):
            pipeline.download_sorted_morton_and_primitive_order()
    finally:
        pipeline.close()


def test_malformed_scan_prefix_invalidates_build_before_scatter_or_karras(program, tmp_path):
    keys = np.array([0x00000000, 0x00000001, 0x00000100, 0x01000000, 0xFFFFFFFF], dtype=np.uint32)
    pipeline, renderer, _positions, _radii = _make_pipeline(tmp_path, program, keys, malformed_scan_pass=1)
    try:
        with pytest.raises(RuntimeError, match="exclusive prefix"):
            pipeline.build()
        names = [event[1] for event in renderer.events if event[0] == "dispatch"]
        assert names[-1] == "radix_bucket_offsets_scan_v1"
        assert "radix_scatter_pass" not in names and "karras_build" not in names
        assert pipeline._built_generation is None
        with pytest.raises(RuntimeError, match="successful build"):
            pipeline.download_sorted_morton_and_primitive_order()
    finally:
        pipeline.close()
