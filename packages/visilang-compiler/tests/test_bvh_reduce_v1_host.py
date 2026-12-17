"""C2.3 strict-TDD contract for the private versioned Reduce BVH host."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
import struct

import numpy as np
import pytest

import relativity_kernel_dsl.gpu_bvh_pipeline_reduce_v1 as host_module
from relativity_kernel_dsl.bvh_reduce_v1 import BVHReduceV1Program, compile_bvh_reduce_v1
from relativity_kernel_dsl.reduce_runtime import ReduceRuntimeError
from relativity_kernel_dsl.gpu_bvh_pipeline_reduce_v1 import GPUBVHPipelineReduceV1

ROOT = Path(__file__).resolve().parents[1]
HOST = ROOT / "src/relativity_kernel_dsl/gpu_bvh_pipeline_reduce_v1.py"
LEGACY_HOST = ROOT / "src/relativity_kernel_dsl/gpu_bvh_pipeline.py"
LEGACY_HOST_SHA256 = "a09a2179eb6a076942663edcdcf0e4ae760b9334db5b30a9892d2a721faa3c32"


class Buffer:
    def __init__(self, label: str, nbytes: int, graphics_readable: bool):
        self.label = label
        self.nbytes = nbytes
        self.graphics_readable = graphics_readable
        self.data = bytes(nbytes)


def _pack_expected_ubo(params, values) -> bytes:
    cursor = 0
    chunks = []
    sizes = {"f32": (4, 4), "i32": (4, 4), "u32": (4, 4), "vec3": (12, 16), "vec4": (16, 16)}
    for param in params:
        size, alignment = sizes[param.type]
        aligned = (cursor + alignment - 1) // alignment * alignment
        chunks.append(bytes(aligned - cursor))
        cursor = aligned
        value = values[param.name]
        formats = {"f32": "<f", "i32": "<i", "u32": "<I", "vec3": "<3f", "vec4": "<4f"}
        sequence = value if param.type in ("vec3", "vec4") else (value,)
        chunks.append(struct.pack(formats[param.type], *sequence))
        cursor += size
    chunks.append(bytes((cursor + 15) // 16 * 16 - cursor))
    return b"".join(chunks)


def _ordered_word(value: np.float32) -> int:
    word = int(value.view(np.uint32))
    return word ^ (0xFFFFFFFF if word & 0x80000000 else 0x80000000)


def _encoded_reduce(values: np.ndarray, choose_min: bool) -> bytes:
    words = []
    identity = np.float32(np.inf if choose_min else -np.inf)
    for lane in range(3):
        candidates = [np.float32(v) for v in values[:, lane] if not np.isnan(v)]
        selected = identity if not candidates else min(candidates, key=_ordered_word) if choose_min else max(candidates, key=_ordered_word)
        words.append(_ordered_word(selected))
    return struct.pack("<3I", *words)


class RecordingCPURenderer:
    """Concrete renderer seam: executes only scene Reduce numerics on CPU."""
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.events = []
        self.buffers = []
        self.pipeline_sources = {}
        self.fail_upload_for = None
        self.fail_dispatch = None
        self.fail_download_for = None
        self.fail_close = False
        self.closed = 0

    def create_storage_buffer(self, nbytes, initial_data=None, graphics_readable=False):
        buffer = Buffer(f"b{len(self.buffers)}", nbytes, graphics_readable)
        self.buffers.append(buffer)
        self.events.append(("create_buffer", buffer, nbytes, graphics_readable))
        if initial_data is not None:
            self.upload_buffer_data(buffer, initial_data)
        return buffer

    def create_compute_pipeline(self, msl_path, **kwargs):
        path = Path(msl_path)
        name = path.stem
        source = path.read_text(encoding="utf-8")
        self.pipeline_sources[name] = source
        self.events.append(("create_pipeline", name, kwargs))
        return name

    def load_shader_pair(self, vert_msl_path, frag_msl_path, **kwargs):
        self.events.append(("shader_pair", Path(vert_msl_path), Path(frag_msl_path).read_text(encoding="utf-8"), kwargs))

    def upload_buffer_data(self, buffer, data):
        self.events.append(("upload", buffer, np.ascontiguousarray(data).tobytes()))
        if buffer is self.fail_upload_for:
            raise RuntimeError("injected upload failure")
        raw = data if type(data) is bytes else np.ascontiguousarray(data).tobytes()
        buffer.data = bytes(raw)

    def dispatch_compute(self, pipeline, readonly_textures, readwrite_textures, group_counts,
                         uniform_bytes=None, storage_buffers=None):
        storage_buffers = tuple(storage_buffers or ())
        self.events.append(("dispatch", pipeline, storage_buffers, uniform_bytes, tuple(group_counts)))
        if pipeline == self.fail_dispatch:
            raise RuntimeError("injected dispatch failure")
        if pipeline == "scene_bounds":
            n = struct.unpack("<i", uniform_bytes)[0]
            positions = np.frombuffer(storage_buffers[0].data, dtype=np.float32).reshape(-1, 4)[:n]
            with np.errstate(invalid="ignore", over="ignore"):
                mins = positions[:, :3] - positions[:, 3, None]
                maxs = positions[:, :3] + positions[:, 3, None]
            storage_buffers[1].data = _encoded_reduce(mins, True)
            storage_buffers[2].data = _encoded_reduce(maxs, False)

    def download_buffer(self, buffer, nbytes, dtype=np.float32):
        self.events.append(("download", buffer, nbytes, np.dtype(dtype)))
        if buffer is self.fail_download_for:
            raise RuntimeError("injected download failure")
        return np.frombuffer(buffer.data[:nbytes], dtype=dtype).copy()

    def preload_primitive_order(self, pipeline, order):
        pipeline.buffers["prim_index"].data = np.asarray(order, dtype=np.int32).tobytes()

    def render_frame(self, **kwargs):
        self.events.append(("render", kwargs))
        return np.zeros((self.height, self.width, 4), dtype=np.uint8)

    def close(self):
        self.closed += 1
        self.events.append(("close",))
        if self.fail_close:
            raise RuntimeError("injected close failure")


@pytest.fixture(scope="module")
def real_program(tmp_path_factory):
    return compile_bvh_reduce_v1(tmp_path_factory.mktemp("c23-real-program") / "compiled")


@pytest.fixture
def make_pipeline(real_program, tmp_path):
    made = []

    def factory(n=4, width=80, height=60):
        renderer = RecordingCPURenderer(width, height)
        compiler_calls = []

        def compiler(path):
            compiler_calls.append(Path(path))
            assert not Path(path).exists()
            return real_program

        pipeline = GPUBVHPipelineReduceV1(
            n, render_width=width, render_height=height,
            renderer_factory=lambda w, h: renderer,
            compiler=compiler, workdir=tmp_path / f"private-{len(made)}",
        )
        made.append(pipeline)
        return pipeline, renderer, compiler_calls

    yield factory
    for pipeline in made:
        pipeline.close()


def _set(pipeline, rows):
    rows = np.asarray(rows, dtype=np.float32)
    pipeline.set_spheres(rows[:, :3], rows[:, 3])


def _downstream_dispatches(renderer):
    return [event for event in renderer.events if event[0] == "dispatch" and event[1] != "scene_bounds"]


@pytest.mark.parametrize("operation", ["compute_scene_bounds", "build"])
def test_scene_and_build_require_successful_sphere_upload(operation, make_pipeline):
    pipeline, renderer, _ = make_pipeline(n=2)
    start = len(renderer.events)
    with pytest.raises(RuntimeError, match="successful sphere upload"):
        getattr(pipeline, operation)()
    assert renderer.events[start:] == []


def test_failed_upload_explicitly_invalidates_prior_generation_and_scene(make_pipeline):
    pipeline, renderer, _ = make_pipeline(n=2)
    pipeline.set_spheres([[1, 2, 3], [4, 5, 6]], [0.5, 1.5])
    pipeline.compute_scene_bounds()
    generation = pipeline._sphere_generation
    renderer.fail_upload_for = pipeline.buffers["positions"]
    with pytest.raises(RuntimeError, match="injected upload failure"):
        pipeline.set_spheres([[7, 8, 9], [10, 11, 12]], [1.0, 2.0])
    assert pipeline._sphere_generation == generation
    assert pipeline._uploaded_generation is None
    assert pipeline._built_generation is None
    assert not hasattr(pipeline, "scene_min") and not hasattr(pipeline, "scene_max")
    start = len(renderer.events)
    with pytest.raises(RuntimeError, match="successful sphere upload"):
        pipeline.build()
    assert renderer.events[start:] == []


@pytest.mark.parametrize("centers,radii", [
    ("not numeric", [1.0, 2.0]),
    ([[True, False, True], [False, True, False]], [1.0, 2.0]),
    (np.array([[1, 2, 3], [4, 5, 6]], dtype=object), [1.0, 2.0]),
    (np.array([[1, 2, 3], [4, 5, 6]], dtype=np.complex64), [1.0, 2.0]),
    (range(6), [1.0, 2.0]),
    ([1, 2, 3, 4, 5, 6], [1.0, 2.0]),
    (np.zeros((2, 3, 1)), [1.0, 2.0]),
    (np.zeros((1, 3)), [1.0, 2.0]),
    ([[1, 2, 3], [4, 5, 6]], "1.0"),
    ([[1, 2, 3], [4, 5, 6]], [True, False]),
    ([[1, 2, 3], [4, 5, 6]], np.array([1, 2], dtype=object)),
    ([[1, 2, 3], [4, 5, 6]], np.array([1, 2], dtype=np.complex64)),
    ([[1, 2, 3], [4, 5, 6]], 1.0),
    ([[1, 2, 3], [4, 5, 6]], [[1.0], [2.0]]),
    ([[1, 2, 3], [4, 5, 6]], [1.0]),
    ([[1, 2, 3], [4, 5, 6]], [1.0, 2.0, 3.0]),
    ([[1, 2, 3], [4, np.nan, 6]], [1.0, 2.0]),
    ([[1, 2, 3], [4, np.inf, 6]], [1.0, 2.0]),
    ([[1, 2, 3], [4, 5, 6]], [1.0, np.nan]),
    ([[1, 2, 3], [4, 5, 6]], [1.0, np.inf]),
    ([[1, 2, 3], [4, 5, 6]], [1.0, -0.25]),
    (np.array([[1, 2, 3], [4, np.finfo(np.float64).max, 6]]), [1.0, 2.0]),
    ([[1, 2, 3], [4, 5, 6]], np.array([1.0, np.finfo(np.float64).max])),
])
def test_set_spheres_rejects_exact_domain_transactionally(centers, radii, make_pipeline):
    pipeline, renderer, _ = make_pipeline(n=2)
    pipeline.set_spheres([[1, 2, 3], [4, 5, 6]], [0.5, 1.5])
    generation = pipeline._uploaded_generation
    prior_data = pipeline.buffers["positions"].data
    start = len(renderer.events)
    with pytest.raises((TypeError, ValueError)):
        pipeline.set_spheres(centers, radii)
    assert renderer.events[start:] == []
    assert pipeline._uploaded_generation == generation
    assert pipeline.buffers["positions"].data == prior_data


def test_each_successful_full_upload_records_one_monotonic_generation(make_pipeline):
    pipeline, renderer, _ = make_pipeline(n=2)
    uploads = [
        ([[1, 2, 3], [4, 5, 6]], [0, 1]),
        (((7.0, 8.0, 9.0), (10.0, 11.0, 12.0)), (2.0, 3.0)),
        (np.array([[13, 14, 15], [16, 17, 18]], dtype=np.uint64),
         np.array([4, 5], dtype=np.uint32)),
    ]
    for expected_generation, (centers, radii) in enumerate(uploads, start=1):
        pipeline.set_spheres(centers, radii)
        assert pipeline._sphere_generation == expected_generation
        assert pipeline._uploaded_generation == expected_generation
        assert pipeline._built_generation is None
    assert len([
        event for event in renderer.events
        if event[0] == "upload" and event[1] is pipeline.buffers["positions"]
    ]) == 3


@pytest.mark.parametrize("operation", ["download_nodes", "download_primitive_order", "render"])
def test_render_and_download_require_current_successful_build(operation, make_pipeline):
    pipeline, renderer, _ = make_pipeline(n=2)
    pipeline.set_spheres([[1, 2, 3], [4, 5, 6]], [0.5, 1.5])
    start = len(renderer.events)
    with pytest.raises(RuntimeError, match="successful build"):
        if operation == "render":
            pipeline.render((0, 0, 5), (0, 0, -1), (1, 0, 0), (0, 1, 0))
        else:
            getattr(pipeline, operation)()
    assert renderer.events[start:] == []


def test_new_successful_upload_invalidates_prior_build_and_scene(make_pipeline):
    pipeline, renderer, _ = make_pipeline(n=2)
    pipeline.set_spheres([[1, 2, 3], [4, 5, 6]], [0.5, 1.5])
    pipeline.build()
    first_generation = pipeline._uploaded_generation
    assert pipeline._built_generation == first_generation
    pipeline.set_spheres([[7, 8, 9], [10, 11, 12]], [1.0, 2.0])
    assert pipeline._uploaded_generation == first_generation + 1
    assert pipeline._built_generation is None
    assert not hasattr(pipeline, "scene_min") and not hasattr(pipeline, "scene_max")
    start = len(renderer.events)
    with pytest.raises(RuntimeError, match="successful build"):
        pipeline.download_nodes()
    assert renderer.events[start:] == []


def test_download_primitive_order_requires_current_build_and_returns_exact_permutation(make_pipeline):
    pipeline, renderer, _ = make_pipeline(n=4)
    _set(pipeline, [[3, 0, 0, 0], [-2, 0, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]])
    with pytest.raises(RuntimeError, match="successful build"):
        pipeline.download_primitive_order()
    pipeline.build()
    renderer.preload_primitive_order(pipeline, [1, 3, 2, 0])
    order = pipeline.download_primitive_order()
    assert type(order) is np.ndarray
    assert order.dtype == np.dtype(np.int32)
    np.testing.assert_array_equal(order, np.array([1, 3, 2, 0], dtype=np.int32))
    assert not order.flags.writeable
    renderer.preload_primitive_order(pipeline, [0, 0, 2, 3])
    with pytest.raises(RuntimeError, match="permutation"):
        pipeline.download_primitive_order()


@pytest.mark.parametrize("operation", [
    "set_spheres", "compute_scene_bounds", "build", "download_nodes", "download_primitive_order", "render", "_dispatch",
])
def test_every_operation_rejects_after_close_before_renderer_or_filesystem_use(operation, make_pipeline):
    pipeline, renderer, compiler_calls = make_pipeline(n=2)
    pipeline.set_spheres([[1, 2, 3], [4, 5, 6]], [0.5, 1.5])
    pipeline.build()
    root = compiler_calls[0].parent
    pipeline.close()
    assert not root.exists()
    start = len(renderer.events)
    with pytest.raises(RuntimeError, match="closed"):
        if operation == "set_spheres":
            pipeline.set_spheres([[1, 2, 3], [4, 5, 6]], [0.5, 1.5])
        elif operation == "render":
            pipeline.render((0, 0, 5), (0, 0, -1), (1, 0, 0), (0, 1, 0))
        elif operation == "_dispatch":
            pipeline._dispatch("morton_encode", n=2, scene_min=(0, 0, 0), scene_scale=1.0)
        else:
            getattr(pipeline, operation)()
    assert renderer.events[start:] == []
    assert not root.exists()


def test_constructor_creates_exact_buffers_direct_scene_and_seven_snapshot_pipelines(make_pipeline, real_program):
    pipeline, renderer, compiler_calls = make_pipeline()
    assert len(compiler_calls) == 1
    assert [event[2] for event in renderer.events if event[0] == "create_buffer"] == [
        64, 16, 16, 16, 16, 1024, 1024, 112, 112, 28, 28, 28, 12, 12,
    ]
    assert [event[3] for event in renderer.events if event[0] == "create_buffer"] == [
        True, False, False, False, False, False, False, True, True, True, False, True, False, False,
    ]
    created = [event[1] for event in renderer.events if event[0] == "create_pipeline"]
    assert created == ["scene_bounds", "morton_encode", "radix_sort_pass", "karras_build", "init_leaves", "bounds_build_iter", "escape_index_iter"]
    assert renderer.pipeline_sources["scene_bounds"] == real_program.scene_bounds.msl_source
    assert all(renderer.pipeline_sources[s.name] == s.msl_source for s in real_program.downstream if s.stage == "compute")
    assert len([event for event in renderer.events if event[0] == "shader_pair"]) == 1
    assert renderer.events[-1][0] == "shader_pair"
    assert not any("legacy-downstream" in str(event) for event in renderer.events)


@pytest.mark.parametrize("rows", [
    [[2.0e30, -2.5e30, np.nextafter(np.float32(0), np.float32(1)), 3.0],
     [-3.0e30, 4.0e30, -np.nextafter(np.float32(0), np.float32(1)), 7.0],
     [11.0, -13.0, 17.0, 0.25], [0.0, -0.0, 0.0, 0.0]],
])
def test_scene_reduce_matches_independent_numpy_oracle(rows, make_pipeline):
    pipeline, renderer, _ = make_pipeline(n=len(rows))
    _set(pipeline, rows)
    pipeline.compute_scene_bounds()
    p = np.asarray(rows, dtype=np.float32)
    with np.errstate(invalid="ignore", over="ignore"):
        lows, highs = p[:, :3] - p[:, 3, None], p[:, :3] + p[:, 3, None]
    expected_min = np.array([np.nanmin(lows[:, i]) if not np.isnan(lows[:, i]).all() else np.inf for i in range(3)], dtype=np.float32)
    expected_max = np.array([np.nanmax(highs[:, i]) if not np.isnan(highs[:, i]).all() else -np.inf for i in range(3)], dtype=np.float32)
    np.testing.assert_array_equal(pipeline.scene_min, expected_min)
    np.testing.assert_array_equal(pipeline.scene_max, expected_max)
    assert not pipeline.scene_min.flags.writeable and not pipeline.scene_max.flags.writeable


@pytest.mark.parametrize("centers,radii", [
    (np.array([[np.finfo(np.float32).max, 0, 0]], dtype=np.float32),
     np.array([np.finfo(np.float32).max], dtype=np.float32)),
    (np.array([[-np.finfo(np.float32).max, 0, 0],
               [np.finfo(np.float32).max, 0, 0]], dtype=np.float32),
     np.zeros(2, dtype=np.float32)),
])
def test_unrepresentable_binary32_scene_or_extent_fails_before_morton(centers, radii, make_pipeline):
    pipeline, renderer, _ = make_pipeline(n=len(radii))
    pipeline.set_spheres(centers, radii)
    start = len(renderer.events)
    with pytest.raises(ValueError, match="representable binary32 extent"):
        pipeline.build()
    events = renderer.events[start:]
    assert any(event[0] == "dispatch" and event[1] == "scene_bounds" for event in events)
    assert not any(event[0] == "dispatch" and event[1] == "morton_encode" for event in events)
    assert pipeline._built_generation is None


@pytest.mark.parametrize("centers,radii,expected_scale", [
    (np.array([[np.finfo(np.float32).max, 0, 0]], dtype=np.float32),
     np.array([0], dtype=np.float32), np.float32(1.0)),
    (np.array([[1, 2, 3], [1, 2, 3]], dtype=np.float32),
     np.zeros(2, dtype=np.float32), np.float32(1.0)),
    (np.array([[0, 0, 0], [1e-10, 0, 0]], dtype=np.float32),
     np.zeros(2, dtype=np.float32), np.float32(1.0)),
    (np.array([[0, 0, 0], [7, 0, 0]], dtype=np.float32),
     np.zeros(2, dtype=np.float32), np.array([0x43122492], dtype=np.uint32).view(np.float32)[0]),
])
def test_zero_tiny_ordinary_and_flt_max_endpoint_use_exact_binary32_scale(
    centers, radii, expected_scale, make_pipeline, real_program,
):
    pipeline, renderer, _ = make_pipeline(n=len(radii))
    pipeline.set_spheres(centers, radii)
    pipeline.build()
    event = next(
        event for event in renderer.events
        if event[0] == "dispatch" and event[1] == "morton_encode"
    )
    shader = next(s for s in real_program.downstream if s.name == "morton_encode")
    expected = _pack_expected_ubo(shader.uniform_params, {
        "n": len(radii), "scene_min": tuple(pipeline.scene_min),
        "scene_scale": expected_scale,
    })
    assert event[3] == expected
    assert pipeline._built_generation == pipeline._uploaded_generation


@pytest.mark.parametrize("bad_scale", [np.float32(0.0), np.float32(np.inf)])
def test_zero_or_nonfinite_binary32_scale_stops_before_morton(
    bad_scale, make_pipeline, monkeypatch,
):
    pipeline, renderer, _ = make_pipeline(n=2)
    pipeline.set_spheres([[0, 0, 0], [7, 0, 0]], [0, 0])
    monkeypatch.setattr(
        host_module.np, "divide", lambda *_args, **_kwargs: bad_scale,
    )
    start = len(renderer.events)
    with pytest.raises(ValueError, match="representable binary32 extent"):
        pipeline.build()
    assert not any(
        event[0] == "dispatch" and event[1] == "morton_encode"
        for event in renderer.events[start:]
    )
    assert pipeline._built_generation is None


def test_scene_initializes_then_dispatches_then_downloads_twice_before_exact_downstream(make_pipeline, real_program):
    pipeline, renderer, _ = make_pipeline(n=3)
    _set(pipeline, [[-2, 1, 0, .5], [4, -3, 2, 1], [0, 5, -7, 2]])
    start = len(renderer.events)
    pipeline.build()
    events = renderer.events[start:]
    action_names = [event[0] for event in events]
    first_dispatch = action_names.index("dispatch")
    assert action_names[:first_dispatch] == ["upload", "upload"]
    assert events[first_dispatch][1] == "scene_bounds"
    assert events[first_dispatch][2] == (pipeline.buffers["positions"], pipeline.buffers["bounds_min"], pipeline.buffers["bounds_max"])
    assert events[first_dispatch][3] == struct.pack("<i", 3)
    assert events[first_dispatch][4] == (1, 1, 1)
    assert action_names[first_dispatch + 1:first_dispatch + 3] == ["download", "download"]

    dispatches = [event for event in events if event[0] == "dispatch"]
    assert [event[1] for event in dispatches] == [
        "scene_bounds", "morton_encode", *(["radix_sort_pass"] * 4),
        "karras_build", "init_leaves", *(["bounds_build_iter"] * pipeline.n2),
        *(["escape_index_iter"] * pipeline.n2),
    ]
    snapshots = {s.name: s for s in real_program.downstream}
    for event in dispatches[1:]:
        shader = snapshots[event[1]]
        assert event[2] == tuple(pipeline.buffers[b.name] for b in shader.bindings) or event[1] == "radix_sort_pass"
    radix = [event for event in dispatches if event[1] == "radix_sort_pass"]
    expected_radix_buffers = []
    for cur in (0, 1, 0, 1):
        override = {
            "morton": pipeline.buffers[("morton", "morton_tmp")[cur]],
            "morton_tmp": pipeline.buffers[("morton_tmp", "morton")[cur]],
            "prim_index": pipeline.buffers[("prim_index", "prim_index_tmp")[cur]],
            "prim_index_tmp": pipeline.buffers[("prim_index_tmp", "prim_index")[cur]],
        }
        expected_radix_buffers.append(tuple(override.get(b.name, pipeline.buffers[b.name]) for b in snapshots["radix_sort_pass"].bindings))
    assert [event[2] for event in radix] == expected_radix_buffers

    expected_values = {
        "morton_encode": {"n": 3, "scene_min": tuple(pipeline.scene_min), "scene_scale": 1023.0 / float(np.max(pipeline.scene_max - pipeline.scene_min))},
        "karras_build": {"n": 3, "n_internal": 2}, "init_leaves": {"n": 3},
        "bounds_build_iter": {"n2": 5}, "escape_index_iter": {"n2": 5},
    }
    for event in dispatches[1:]:
        shader = snapshots[event[1]]
        if event[1] == "radix_sort_pass":
            shift = [x[3] for x in radix].index(event[3]) * 8
            values = {"one": 1, "n": 3, "shift": shift}
        else:
            values = expected_values[event[1]]
        assert event[3] == _pack_expected_ubo(shader.uniform_params, values)
        dispatch_value = values[shader.dispatch_param]
        assert event[4] == (max(1, math.ceil(dispatch_value / shader.local_size)), 1, 1)

    escape_upload = [event for event in events if event[0] == "upload" and event[1] is pipeline.buffers["bvh_escape"]]
    assert len(escape_upload) == 1
    expected_escape = np.zeros(pipeline.n2, dtype=np.int32)
    expected_escape[pipeline.n] = -1
    assert escape_upload[0][2] == expected_escape.tobytes()


def test_repeated_build_reinitializes_before_each_scene_dispatch(make_pipeline):
    pipeline, renderer, _ = make_pipeline(n=2)
    _set(pipeline, [[1, 2, 3, .5], [-1, -2, -3, .25]])
    pipeline.build()
    marker = len(renderer.events)
    pipeline.build()
    events = renderer.events[marker:]
    first_scene = next(i for i, event in enumerate(events) if event[0] == "dispatch")
    assert [event[0] for event in events[:first_scene]] == ["upload", "upload"]
    assert events[first_scene][1] == "scene_bounds"
    assert [event[0] for event in events[first_scene + 1:first_scene + 3]] == ["download", "download"]


def test_runtime_scene_mutation_after_trusted_program_construction_fails_before_adapter(real_program, tmp_path):
    scene = replace(real_program.scene_bounds)
    program = BVHReduceV1Program(
        scene, real_program.scene_integrity, real_program.downstream, real_program.manifest_json,
    )
    renderer = RecordingCPURenderer(8, 8)
    pipeline = GPUBVHPipelineReduceV1(
        1, render_width=8, render_height=8, renderer_factory=lambda *_: renderer,
        compiler=lambda _path: program, workdir=tmp_path / "runtime-mutation",
    )
    try:
        _set(pipeline, [[1.0, 2.0, 3.0, 0.5]])
        object.__setattr__(scene, "source", scene.source + "\n// runtime forged")
        start = len(renderer.events)
        with pytest.raises(ReduceRuntimeError, match="integrity"):
            pipeline.compute_scene_bounds()
        assert renderer.events[start:] == []
    finally:
        pipeline.close()


def test_single_primitive_build_skips_out_of_bounds_karras_internal_node(make_pipeline):
    pipeline, renderer, _ = make_pipeline(n=1)
    _set(pipeline, [[1.0, -2.0, 3.0, 0.5]])
    pipeline.build()
    names = [event[1] for event in renderer.events if event[0] == "dispatch"]
    assert "karras_build" not in names
    assert names.count("init_leaves") == 1
    assert names.count("bounds_build_iter") == 1
    assert names.count("escape_index_iter") == 1
    escape_upload = [
        event for event in renderer.events
        if event[0] == "upload" and event[1] is pipeline.buffers["bvh_escape"]
    ]
    assert escape_upload[-1][2] == np.array([-1], dtype=np.int32).tobytes()


@pytest.mark.parametrize("failure", ["upload", "dispatch", "download"])
def test_scene_failure_stops_all_downstream_work(failure, make_pipeline):
    pipeline, renderer, _ = make_pipeline(n=2)
    _set(pipeline, [[1, 2, 3, .5], [-1, -2, -3, .25]])
    if failure == "upload":
        renderer.fail_upload_for = pipeline.buffers["bounds_min"]
    elif failure == "dispatch":
        renderer.fail_dispatch = "scene_bounds"
    else:
        renderer.fail_download_for = pipeline.buffers["bounds_min"]
    with pytest.raises(Exception, match="injected"):
        pipeline.build()
    assert _downstream_dispatches(renderer) == []
    assert not hasattr(pipeline, "scene_min") and not hasattr(pipeline, "scene_max")
    assert pipeline._built_generation is None


def test_downstream_build_failure_leaves_current_generation_unbuilt(make_pipeline):
    pipeline, renderer, _ = make_pipeline(n=2)
    _set(pipeline, [[1, 2, 3, .5], [-1, -2, -3, .25]])
    pipeline.build()
    assert pipeline._built_generation == pipeline._uploaded_generation
    renderer.fail_dispatch = "morton_encode"
    with pytest.raises(RuntimeError, match="injected dispatch failure"):
        pipeline.build()
    assert pipeline._built_generation is None
    start = len(renderer.events)
    with pytest.raises(RuntimeError, match="successful build"):
        pipeline.render((0, 0, 5), (0, 0, -1), (1, 0, 0), (0, 1, 0))
    assert renderer.events[start:] == []


def test_render_download_and_close_retain_legacy_behavior_and_cleanup(make_pipeline):
    pipeline, renderer, compiler_calls = make_pipeline(n=2)
    _set(pipeline, [[1, 2, 3, .5], [-1, -2, -3, .25]])
    pipeline.build()
    nodes = pipeline.download_nodes()
    assert [x.shape for x in nodes] == [(3, 3), (3, 3), (3,), (3,), (3,)]
    pixels = pipeline.render((0, 0, 5), (0, 0, -1), (1, 0, 0), (0, 1, 0))
    assert pixels.shape == (60, 80, 4)
    workroot = compiler_calls[0].parent
    assert workroot.exists()
    pipeline.close()
    pipeline.close()
    assert renderer.closed == 1
    assert not workroot.exists()


@pytest.mark.parametrize("n", [True, False, 0, -1, 257, 1.0, np.int64(2)])
def test_constructor_rejects_non_exact_or_out_of_scope_counts_before_adapter(n):
    called = []
    with pytest.raises((TypeError, ValueError)):
        GPUBVHPipelineReduceV1(n, renderer_factory=lambda *_: called.append(True))
    assert called == []


@pytest.mark.parametrize("width,height", [(0, 1), (1, 0), (-1, 2), (2, -1), (True, 2), (2, 1.0)])
def test_constructor_rejects_nonpositive_or_nonexact_dimensions_before_adapter(width, height):
    called = []
    with pytest.raises((TypeError, ValueError)):
        GPUBVHPipelineReduceV1(1, render_width=width, render_height=height, renderer_factory=lambda *_: called.append(True))
    assert called == []


def test_close_failure_still_cleans_private_workdir_and_is_idempotent(make_pipeline):
    pipeline, renderer, compiler_calls = make_pipeline(n=2)
    root = compiler_calls[0].parent
    renderer.fail_close = True
    with pytest.raises(RuntimeError, match="injected close failure"):
        pipeline.close()
    assert renderer.closed == 1
    assert not root.exists()
    pipeline.close()
    assert renderer.closed == 1


def test_existing_workdir_is_rejected_before_renderer_creation(real_program, tmp_path):
    root = tmp_path / "already-exists"
    root.mkdir()
    called = []
    with pytest.raises(FileExistsError):
        GPUBVHPipelineReduceV1(
            1, renderer_factory=lambda *_: called.append(True),
            compiler=lambda _path: real_program, workdir=root,
        )
    assert called == []


def test_constructor_failure_closes_renderer_and_removes_private_workdir(real_program, tmp_path):
    renderer = RecordingCPURenderer(8, 8)
    renderer.fail_dispatch = "unused"
    root = tmp_path / "failed"
    def bad_compiler(path):
        raise RuntimeError("compile failure")
    with pytest.raises(RuntimeError, match="compile failure"):
        GPUBVHPipelineReduceV1(1, render_width=8, render_height=8,
                               renderer_factory=lambda *_: renderer, compiler=bad_compiler, workdir=root)
    assert renderer.closed == 1
    assert not root.exists()


def test_new_host_has_no_legacy_scene_or_manual_reduce_implementation():
    import hashlib
    source = HOST.read_text(encoding="utf-8")
    forbidden = (
        "_float_flip", "_float_unflip", "1e30", "identity_lanes", "initial_bytes",
        "lane_count", "decoded_slots", "float_flip_u32_lanes", "raw_f32_u32_lanes",
        "combine_op", "operator ==", "operator !=", "bvh_pipeline.rfrk",
    )
    assert all(token not in source for token in forbidden)
    assert "execute_reduce_v1" in source
    assert hashlib.sha256(LEGACY_HOST.read_bytes()).hexdigest() == LEGACY_HOST_SHA256
