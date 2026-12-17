"""Private C2.3 BVH host whose scene bounds use the generic Reduce-v1 runtime."""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import struct
import tempfile
from typing import Callable

import numpy as np

from .bvh_reduce_v1 import BVHReduceV1Program, compile_bvh_reduce_v1
from .reduce_runtime import execute_reduce_v1

_FULLSCREEN_VERT_MSL = (
    Path(__file__).parent.parent
    / "relativity_visualization" / "shaders" / "fullscreen_triangle.msl"
)
_SIZE_ALIGNMENT = {
    "f32": (4, 4), "i32": (4, 4), "u32": (4, 4),
    "vec3": (12, 16), "vec4": (16, 16),
}


def _default_renderer(width: int, height: int):
    from relativity_visualization.sdl3_gpu_bridge import SDL3GPUOffscreenRenderer
    return SDL3GPUOffscreenRenderer(width, height)


def _pack_snapshot_ubo(params, values) -> bytes:
    cursor = 0
    chunks = []
    for param in params:
        size, alignment = _SIZE_ALIGNMENT[param.type]
        aligned = (cursor + alignment - 1) // alignment * alignment
        if aligned != cursor:
            chunks.append(bytes(aligned - cursor))
        cursor = aligned
        value = values[param.name]
        if param.type == "vec3":
            chunks.append(struct.pack("<3f", *value))
        elif param.type == "vec4":
            chunks.append(struct.pack("<4f", *value))
        elif param.type == "f32":
            chunks.append(struct.pack("<f", float(value)))
        elif param.type == "i32":
            chunks.append(struct.pack("<i", int(value)))
        elif param.type == "u32":
            chunks.append(struct.pack("<I", int(value)))
        else:
            raise ValueError(f"unsupported downstream uniform type: {param.type}")
        cursor += size
    total = (cursor + 15) // 16 * 16
    if total != cursor:
        chunks.append(bytes(total - cursor))
    return b"".join(chunks)


class _SDLReduceAdapter:
    def __init__(self, renderer, pipeline):
        self._renderer = renderer
        self._pipeline = pipeline

    def upload(self, buffer, data: bytes) -> None:
        self._renderer.upload_buffer_data(buffer, data)

    def dispatch(self, buffers, uniform_bytes: bytes, groups) -> None:
        self._renderer.dispatch_compute(
            self._pipeline, [], [], groups,
            uniform_bytes=uniform_bytes, storage_buffers=list(buffers),
        )

    def download(self, buffer, nbytes: int) -> bytes:
        value = self._renderer.download_buffer(buffer, nbytes, dtype=np.uint8)
        return np.ascontiguousarray(value).tobytes()


class GPUBVHPipelineReduceV1:
    """Add-only BVH host with direct Reduce-v1 scene-bound execution."""

    def __init__(
        self,
        n_primitives,
        render_width=640,
        render_height=480,
        *,
        renderer_factory: Callable[[int, int], object] = _default_renderer,
        compiler: Callable[[str | Path], BVHReduceV1Program] = compile_bvh_reduce_v1,
        workdir: str | Path | None = None,
    ):
        if type(n_primitives) is not int:
            raise TypeError("n_primitives must be an exact int")
        if not 1 <= n_primitives <= 256:
            raise ValueError("n_primitives must be in the closed range 1..256")
        if type(render_width) is not int or type(render_height) is not int:
            raise TypeError("render dimensions must be exact ints")
        if render_width <= 0 or render_height <= 0:
            raise ValueError("render dimensions must be positive")
        if not callable(renderer_factory) or not callable(compiler):
            raise TypeError("renderer_factory and compiler must be callable")
        if workdir is not None and type(workdir) is not str and not isinstance(workdir, Path):
            raise TypeError("workdir must be None, str, or Path")

        self.n = n_primitives
        self.n2 = 2 * n_primitives - 1
        self.width = render_width
        self.height = render_height
        self.renderer = None
        self._closed = False
        self._workroot = None
        self._sphere_generation = 0
        self._uploaded_generation = None
        self._built_generation = None

        try:
            if workdir is None:
                root = Path(tempfile.mkdtemp(prefix="relativity-bvh-reduce-v1-"))
            else:
                root = Path(workdir)
                root.mkdir(parents=True, exist_ok=False)
            self._workroot = root
            self.renderer = renderer_factory(render_width, render_height)
            self.compiled = compiler(root / "compiled")
            if type(self.compiled) is not BVHReduceV1Program:
                raise TypeError("compiler must return an exact BVHReduceV1Program")

            shader_dir = root / "msl"
            shader_dir.mkdir()
            scene_path = shader_dir / "scene_bounds.msl"
            scene_path.write_text(self.compiled.scene_bounds.msl_source, encoding="utf-8")
            downstream = {shader.name: shader for shader in self.compiled.downstream}
            for shader in self.compiled.downstream:
                (shader_dir / f"{shader.name}.msl").write_text(shader.msl_source, encoding="utf-8")

            r = self.renderer
            n, n2 = self.n, self.n2
            self.buffers = {
                "positions": r.create_storage_buffer(n * 16, graphics_readable=True),
                "morton": r.create_storage_buffer(n * 4),
                "morton_tmp": r.create_storage_buffer(n * 4),
                "prim_index": r.create_storage_buffer(n * 4),
                "prim_index_tmp": r.create_storage_buffer(n * 4),
                "hist": r.create_storage_buffer(256 * 4),
                "prefix": r.create_storage_buffer(256 * 4),
                "bvh_bmin": r.create_storage_buffer(n2 * 16, graphics_readable=True),
                "bvh_bmax": r.create_storage_buffer(n2 * 16, graphics_readable=True),
                "bvh_left": r.create_storage_buffer(n2 * 4, graphics_readable=True),
                "bvh_right": r.create_storage_buffer(n2 * 4),
                "bvh_escape": r.create_storage_buffer(n2 * 4, graphics_readable=True),
                "bounds_min": r.create_storage_buffer(12),
                "bounds_max": r.create_storage_buffer(12),
            }
            self.pipelines = {
                "scene_bounds": r.create_compute_pipeline(
                    str(scene_path), num_readwrite_storage_buffers=3,
                    num_uniform_buffers=1, threadcount=(64, 1, 1),
                )
            }
            for shader in self.compiled.downstream:
                if shader.stage == "compute":
                    self.pipelines[shader.name] = r.create_compute_pipeline(
                        str(shader_dir / f"{shader.name}.msl"),
                        num_readwrite_storage_buffers=len(shader.bindings),
                        num_uniform_buffers=1 if shader.uniform_params else 0,
                        threadcount=(64, 1, 1),
                    )
            raytrace = downstream["raytrace"]
            r.load_shader_pair(
                str(_FULLSCREEN_VERT_MSL), str(shader_dir / "raytrace.msl"),
                frag_uniform_buffers=1, frag_samplers=0,
                frag_storage_buffers=len(raytrace.bindings),
            )
            self._downstream = downstream
            self._scene_adapter = _SDLReduceAdapter(r, self.pipelines["scene_bounds"])
        except BaseException:
            self._close_resources()
            raise

    def _close_resources(self) -> None:
        if self._closed:
            return
        self._closed = True
        error = None
        renderer = self.renderer
        if renderer is not None:
            try:
                renderer.close()
            except BaseException as exc:
                error = exc
        root = self._workroot
        if root is not None:
            try:
                shutil.rmtree(root)
            except FileNotFoundError:
                pass
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None:
            raise error

    def _dispatch(self, name, buffer_overrides=None, **values) -> None:
        self._require_open()
        shader = self._downstream[name]
        overrides = buffer_overrides or {}
        ordered = [overrides.get(binding.name, self.buffers[binding.name]) for binding in shader.bindings]
        uniform_bytes = _pack_snapshot_ubo(shader.uniform_params, values) if shader.uniform_params else None
        dispatch_value = values[shader.dispatch_param]
        groups = (max(1, math.ceil(dispatch_value / shader.local_size)), 1, 1)
        self.renderer.dispatch_compute(
            self.pipelines[name], [], [], groups,
            uniform_bytes=uniform_bytes, storage_buffers=ordered,
        )

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("BVH pipeline is closed")

    def _require_uploaded(self) -> None:
        self._require_open()
        if self._uploaded_generation is None:
            raise RuntimeError("operation requires a current successful sphere upload")

    def _require_built(self) -> None:
        self._require_open()
        if (
            self._uploaded_generation is None
            or self._built_generation != self._uploaded_generation
        ):
            raise RuntimeError("operation requires a current successful build")

    @staticmethod
    def _validated_numeric_array(value, *, name: str, shape: tuple[int, ...]) -> np.ndarray:
        if not isinstance(value, (list, tuple, np.ndarray)):
            raise TypeError(f"{name} must be a Python list/tuple or NumPy array")
        inferred = np.asarray(value)
        if inferred.dtype.kind not in "iuf":
            raise TypeError(f"{name} must have an integer, unsigned, or float dtype")
        if inferred.shape != shape:
            raise ValueError(f"{name} must have exact shape {shape}")
        with np.errstate(over="ignore", invalid="ignore"):
            converted = np.asarray(inferred, dtype=np.float32)
        if not np.all(np.isfinite(converted)):
            raise ValueError(f"{name} must be finite after float32 conversion")
        return np.ascontiguousarray(converted)

    def set_spheres(self, centers_xyz, radii) -> None:
        self._require_open()
        centers = self._validated_numeric_array(
            centers_xyz, name="centers", shape=(self.n, 3),
        )
        radii_array = self._validated_numeric_array(
            radii, name="radii", shape=(self.n,),
        )
        if np.any(radii_array < np.float32(0.0)):
            raise ValueError("radii must be nonnegative")
        data = np.empty((self.n, 4), dtype=np.float32)
        data[:, :3] = centers
        data[:, 3] = radii_array
        try:
            self.renderer.upload_buffer_data(self.buffers["positions"], data)
        except BaseException:
            self._uploaded_generation = None
            self._built_generation = None
            for name in ("scene_min", "scene_max"):
                if hasattr(self, name):
                    delattr(self, name)
            raise
        self._sphere_generation += 1
        self._uploaded_generation = self._sphere_generation
        self._built_generation = None
        for name in ("scene_min", "scene_max"):
            if hasattr(self, name):
                delattr(self, name)

    def compute_scene_bounds(self):
        """Execute only the explicit Reduce stage and return immutable copies."""
        self._require_open()
        self._require_uploaded()
        for name in ("scene_min", "scene_max"):
            if hasattr(self, name):
                delattr(self, name)
        execution = execute_reduce_v1(
            self.compiled.scene_bounds,
            self.n,
            {
                "positions": self.buffers["positions"],
                "bounds_min": self.buffers["bounds_min"],
                "bounds_max": self.buffers["bounds_max"],
            },
            self._scene_adapter,
            integrity=self.compiled.scene_integrity,
        )
        named = dict(execution.named_values)
        scene_min = np.array(named["bounds_min"], dtype=np.float32, copy=True)
        scene_max = np.array(named["bounds_max"], dtype=np.float32, copy=True)
        scene_min.setflags(write=False)
        scene_max.setflags(write=False)
        self.scene_min = scene_min
        self.scene_max = scene_max
        return scene_min, scene_max

    def build(self) -> None:
        self._require_open()
        self._require_uploaded()
        self._built_generation = None
        scene_min, scene_max = self.compute_scene_bounds()
        if not np.all(np.isfinite(scene_min)) or not np.all(np.isfinite(scene_max)):
            raise ValueError("BVH hierarchy requires a representable binary32 extent and scale")

        with np.errstate(invalid="ignore", over="ignore"):
            axis_extents = np.subtract(scene_max, scene_min, dtype=np.float32)
        extent = np.float32(np.max(axis_extents))
        if not np.isfinite(extent) or extent < np.float32(0.0):
            raise ValueError("BVH hierarchy requires a representable binary32 extent and scale")
        if extent > np.float32(1e-9):
            with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
                scene_scale = np.divide(np.float32(1023.0), extent, dtype=np.float32)
        else:
            scene_scale = np.float32(1.0)
        if not np.isfinite(scene_scale) or scene_scale <= np.float32(0.0):
            raise ValueError("BVH hierarchy requires a representable binary32 extent and scale")
        self._dispatch(
            "morton_encode", n=self.n, scene_min=tuple(scene_min),
            scene_scale=scene_scale,
        )

        code_buffers = [self.buffers["morton"], self.buffers["morton_tmp"]]
        index_buffers = [self.buffers["prim_index"], self.buffers["prim_index_tmp"]]
        current = 0
        for pass_index in range(4):
            self._dispatch(
                "radix_sort_pass",
                buffer_overrides={
                    "morton": code_buffers[current],
                    "prim_index": index_buffers[current],
                    "morton_tmp": code_buffers[1 - current],
                    "prim_index_tmp": index_buffers[1 - current],
                },
                one=1, n=self.n, shift=pass_index * 8,
            )
            current = 1 - current
        if current != 0:
            raise RuntimeError("stable radix passes did not restore original buffer roles")

        if self.n > 1:
            self._dispatch("karras_build", n=self.n, n_internal=self.n - 1)
        self._dispatch("init_leaves", n=self.n)
        for _ in range(self.n2):
            self._dispatch("bounds_build_iter", n2=self.n2)

        escape = np.zeros(self.n2, dtype=np.int32)
        escape[self.n if self.n > 1 else 0] = -1
        self.renderer.upload_buffer_data(self.buffers["bvh_escape"], escape)
        for _ in range(self.n2):
            self._dispatch("escape_index_iter", n2=self.n2)
        self._built_generation = self._uploaded_generation

    def download_nodes(self):
        self._require_open()
        self._require_built()
        n2 = self.n2
        bmin = self.renderer.download_buffer(
            self.buffers["bvh_bmin"], n2 * 16, dtype=np.float32,
        ).reshape(n2, 4)[:, :3]
        bmax = self.renderer.download_buffer(
            self.buffers["bvh_bmax"], n2 * 16, dtype=np.float32,
        ).reshape(n2, 4)[:, :3]
        left = self.renderer.download_buffer(self.buffers["bvh_left"], n2 * 4, dtype=np.int32)
        right = self.renderer.download_buffer(self.buffers["bvh_right"], n2 * 4, dtype=np.int32)
        escape = self.renderer.download_buffer(self.buffers["bvh_escape"], n2 * 4, dtype=np.int32)
        return bmin.copy(), bmax.copy(), left.copy(), right.copy(), escape.copy()

    def download_primitive_order(self):
        """Return the current build's validated sorted-slot to primitive permutation."""
        self._require_open()
        self._require_built()
        order = self.renderer.download_buffer(
            self.buffers["prim_index"], self.n * 4, dtype=np.int32,
        )
        if (
            type(order) is not np.ndarray
            or order.dtype != np.dtype(np.int32)
            or order.shape != (self.n,)
            or not np.array_equal(np.sort(order), np.arange(self.n, dtype=np.int32))
        ):
            raise RuntimeError("GPU primitive order is not an exact int32 permutation")
        result = order.copy()
        result.setflags(write=False)
        return result

    def render(self, cam_pos, cam_forward, cam_right, cam_up, fov_y_degrees=60.0):
        self._require_open()
        self._require_built()
        shader = self._downstream["raytrace"]
        values = {
            "n2": self.n2, "root": self.n if self.n > 1 else 0,
            "cam_pos": tuple(cam_pos), "cam_forward": tuple(cam_forward),
            "cam_right": tuple(cam_right), "cam_up": tuple(cam_up),
            "aspect": self.width / self.height,
            "tan_half_fov": math.tan(math.radians(fov_y_degrees) / 2.0),
            "width": float(self.width), "height": float(self.height),
        }
        uniform_bytes = _pack_snapshot_ubo(shader.uniform_params, values)
        ordered = [self.buffers[binding.name] for binding in shader.bindings]
        return self.renderer.render_frame(
            fragment_uniform_bytes=uniform_bytes,
            fragment_storage_buffers=ordered,
        )

    def close(self) -> None:
        self._close_resources()


__all__ = ("GPUBVHPipelineReduceV1",)
