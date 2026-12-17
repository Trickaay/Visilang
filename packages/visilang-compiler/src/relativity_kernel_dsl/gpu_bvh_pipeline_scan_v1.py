"""Private Slice-7 BVH host using Reduce-v1 and Scan-v1 completion runtimes."""
from __future__ import annotations

import math
from pathlib import Path
import shutil
import tempfile
from typing import Callable

import numpy as np

from .bvh_scan_v1 import BVHScanV1Program, compile_bvh_scan_v1
from .gpu_bvh_pipeline_reduce_v1 import (
    GPUBVHPipelineReduceV1,
    _FULLSCREEN_VERT_MSL,
    _SDLReduceAdapter,
    _default_renderer,
)
from .reduce_runtime import execute_reduce_v1
from .scan_runtime import ScanBuffer, execute_scan_v1


class _SDLScanAdapter:
    """The SDL dispatch call is the completion boundary used by Scan-v1."""

    def __init__(self, renderer, pipeline):
        self._renderer = renderer
        self._pipeline = pipeline

    def dispatch(self, buffers, uniform_bytes: bytes, groups) -> None:
        self._renderer.dispatch_compute(
            self._pipeline, [], [], groups,
            uniform_bytes=uniform_bytes, storage_buffers=list(buffers),
        )


class GPUBVHPipelineScanV1(GPUBVHPipelineReduceV1):
    """Add-only sibling host with histogram → exclusive Scan → stable-scatter stages."""

    def __init__(
        self,
        n_primitives,
        render_width=640,
        render_height=480,
        *,
        renderer_factory: Callable[[int, int], object] = _default_renderer,
        compiler: Callable[[str | Path], BVHScanV1Program] = compile_bvh_scan_v1,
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
                root = Path(tempfile.mkdtemp(prefix="relativity-bvh-scan-v1-"))
            else:
                root = Path(workdir)
                root.mkdir(parents=True, exist_ok=False)
            self._workroot = root
            self.renderer = renderer_factory(render_width, render_height)
            self.compiled = compiler(root / "compiled")
            if type(self.compiled) is not BVHScanV1Program:
                raise TypeError("compiler must return an exact BVHScanV1Program")

            shader_dir = root / "msl"
            shader_dir.mkdir()
            ordered_artifacts = [self.compiled.scene_bounds, self.compiled.scan]
            ordered_names = ["scene_bounds", "radix_bucket_offsets_scan_v1"]
            for name, artifact in zip(ordered_names, ordered_artifacts):
                (shader_dir / f"{name}.msl").write_text(artifact.msl_source, encoding="utf-8")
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
                    str(shader_dir / "scene_bounds.msl"),
                    num_readwrite_storage_buffers=3, num_uniform_buffers=1,
                    threadcount=(64, 1, 1),
                ),
                "radix_bucket_offsets_scan_v1": r.create_compute_pipeline(
                    str(shader_dir / "radix_bucket_offsets_scan_v1.msl"),
                    num_readwrite_storage_buffers=2, num_uniform_buffers=1,
                    threadcount=(64, 1, 1),
                ),
            }
            for shader in self.compiled.downstream:
                if shader.stage == "compute":
                    self.pipelines[shader.name] = r.create_compute_pipeline(
                        str(shader_dir / f"{shader.name}.msl"),
                        num_readwrite_storage_buffers=len(shader.bindings),
                        num_uniform_buffers=1 if shader.uniform_params else 0,
                        threadcount=(64, 1, 1),
                    )
            downstream = {shader.name: shader for shader in self.compiled.downstream}
            raytrace = downstream["raytrace"]
            r.load_shader_pair(
                str(_FULLSCREEN_VERT_MSL), str(shader_dir / "raytrace.msl"),
                frag_uniform_buffers=1, frag_samplers=0,
                frag_storage_buffers=len(raytrace.bindings),
            )
            self._downstream = downstream
            self._scene_adapter = _SDLReduceAdapter(r, self.pipelines["scene_bounds"])
            self._scan_adapter = _SDLScanAdapter(
                r, self.pipelines["radix_bucket_offsets_scan_v1"],
            )
            self._scan_hist = ScanBuffer(
                self.buffers["hist"], 256 * 4, "bvh-scan-v1:hist",
            )
            self._scan_prefix = ScanBuffer(
                self.buffers["prefix"], 256 * 4, "bvh-scan-v1:prefix",
            )
        except BaseException:
            self._close_resources()
            raise

    def compute_scene_bounds(self):
        """Execute only direct Reduce-v1 scene bounds and return immutable copies."""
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
        self.scene_min, self.scene_max = scene_min, scene_max
        return scene_min, scene_max

    def _validate_radix_prefix(self) -> None:
        """Fail closed before scatter if the completed Scan result is malformed."""
        hist = self.renderer.download_buffer(
            self.buffers["hist"], 256 * 4, dtype=np.uint32,
        )
        prefix = self.renderer.download_buffer(
            self.buffers["prefix"], 256 * 4, dtype=np.uint32,
        )
        malformed = (
            type(hist) is not np.ndarray
            or type(prefix) is not np.ndarray
            or hist.dtype != np.dtype(np.uint32)
            or prefix.dtype != np.dtype(np.uint32)
            or hist.shape != (256,)
            or prefix.shape != (256,)
        )
        if not malformed:
            hist64 = hist.astype(np.uint64)
            prefix64 = prefix.astype(np.uint64)
            malformed = (
                int(hist64.sum()) != self.n
                or int(prefix64[0]) != 0
                or not np.array_equal(prefix64[1:], prefix64[:-1] + hist64[:-1])
                or int(prefix64[-1] + hist64[-1]) != self.n
                or np.any(prefix64 > self.n)
            )
        if malformed:
            raise RuntimeError("radix Scan produced a malformed exclusive prefix")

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
        for shift in (0, 8, 16, 24):
            common = {
                "morton": code_buffers[current],
                "prim_index": index_buffers[current],
                "morton_tmp": code_buffers[1 - current],
                "prim_index_tmp": index_buffers[1 - current],
            }
            self._dispatch(
                "radix_histogram_pass", buffer_overrides=common,
                one=1, n=self.n, shift=shift,
            )
            execute_scan_v1(
                self.compiled.scan, 256, self._scan_hist, self._scan_prefix,
                self._scan_adapter, integrity=self.compiled.scan_integrity,
            )
            self._validate_radix_prefix()
            self._dispatch(
                "radix_scatter_pass", buffer_overrides=common,
                one=1, n=self.n, shift=shift,
            )
            current = 1 - current
        if current != 0:
            raise RuntimeError("four radix passes did not restore original buffer roles")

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

    def download_sorted_morton_and_primitive_order(self):
        """Return guarded hard-immutable final Morton keys and sorted leaf mapping."""
        self._require_open()
        self._require_built()
        morton = self.renderer.download_buffer(
            self.buffers["morton"], self.n * 4, dtype=np.uint32,
        )
        order = self.renderer.download_buffer(
            self.buffers["prim_index"], self.n * 4, dtype=np.int32,
        )
        malformed = (
            type(morton) is not np.ndarray
            or type(order) is not np.ndarray
            or morton.dtype != np.dtype(np.uint32)
            or order.dtype != np.dtype(np.int32)
            or morton.shape != (self.n,)
            or order.shape != (self.n,)
            or not np.array_equal(np.sort(order), np.arange(self.n, dtype=np.int32))
            or (self.n > 1 and np.any(morton[1:] < morton[:-1]))
        )
        if malformed:
            raise RuntimeError("GPU sorted Morton/index records are malformed")
        immutable_morton = np.frombuffer(morton.tobytes(), dtype=np.uint32)
        immutable_order = np.frombuffer(order.tobytes(), dtype=np.int32)
        return immutable_morton, immutable_order


__all__ = ("GPUBVHPipelineScanV1",)
