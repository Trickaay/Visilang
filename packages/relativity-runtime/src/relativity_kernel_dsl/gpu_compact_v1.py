"""Private synchronous SDL acceptance runner for canonical Compact-v1.

This module makes no residency, asynchronous-execution, native-validity, or
performance claim.  The renderer dispatch call is only a completion boundary.
"""
from __future__ import annotations

from numbers import Integral
from pathlib import Path
import shutil
import tempfile
from typing import Callable

import numpy as np

from .compact_runtime import CompactBuffer, CompactRuntimeError, execute_compact_v1
from .compact_v1 import (
    CompactV1Artifact,
    compile_compact_v1,
    seal_compact_v1_artifact,
)

_CANONICAL_SOURCE = """\
field candidate_cell_ids: u32[]
field occupancy: u32[]
field active_cell_ids: u32[]
field active_count: u32[]

kernel fmm_leaf_active_cells_compact_v1(count: u32):
    compact input=candidate_cell_ids selector=occupancy output=active_cell_ids result_count=active_count count=count type=u32 predicate=nonzero_u32 scope=dispatch order=source
"""


def _default_renderer(width: int, height: int):
    from relativity_visualization.sdl3_gpu_bridge import SDL3GPUOffscreenRenderer
    return SDL3GPUOffscreenRenderer(width, height)


def _compile_canonical(workdir: Path) -> CompactV1Artifact:
    return compile_compact_v1(
        _CANONICAL_SOURCE,
        source_id="native/fmm-leaf-active-cells-v1.rfrk",
        workdir=workdir,
    )


class _SDLCompactAdapter:
    """Completion adapter over the existing synchronous SDL renderer bridge."""

    def __init__(self, renderer: object, pipeline: object) -> None:
        self._renderer = renderer
        self._pipeline = pipeline

    def dispatch(self, buffers, uniform_bytes: bytes, groups) -> None:
        self._renderer.dispatch_compute(
            self._pipeline, [], [], groups,
            uniform_bytes=uniform_bytes, storage_buffers=list(buffers),
        )

    def read_u32(self, buffer: object) -> int:
        observed = self._renderer.download_buffer(buffer, 4, dtype=np.uint32)
        if (type(observed) is not np.ndarray
                or observed.dtype != np.dtype(np.uint32)
                or observed.shape != (1,)):
            raise CompactRuntimeError("SDL count readback must be one exact u32 word")
        return int(observed[0])


class GPUCompactV1Runner:
    """Single-owner private runner for independently readable Compact results."""

    def __init__(
        self,
        capacity: int,
        *,
        renderer_factory: Callable[[int, int], object] = _default_renderer,
        compiler: Callable[[Path], CompactV1Artifact] = _compile_canonical,
        temp_parent: str | Path | None = None,
    ) -> None:
        if type(capacity) is not int:
            raise TypeError("capacity must be an exact int")
        if not 1 <= capacity <= 0xFFFFFFFF:
            raise ValueError("capacity must be in the closed u32 range 1..0xffffffff")
        if not callable(renderer_factory) or not callable(compiler):
            raise TypeError("renderer_factory and compiler must be callable")
        if temp_parent is not None and type(temp_parent) is not str and not isinstance(temp_parent, Path):
            raise TypeError("temp_parent must be None, str, or Path")

        self.capacity = capacity
        self.renderer = None
        self._closed = False
        self._workroot: Path | None = None
        self.buffers: dict[str, object] = {}
        self.pipeline = None
        try:
            parent = None if temp_parent is None else str(Path(temp_parent))
            self._workroot = Path(tempfile.mkdtemp(prefix="relativity-compact-v1-", dir=parent))
            artifact = compiler(self._workroot / "compiled")
            if type(artifact) is not CompactV1Artifact:
                raise TypeError("compiler must return an exact CompactV1Artifact")
            self.artifact = artifact
            self.integrity = seal_compact_v1_artifact(artifact)

            self.renderer = renderer_factory(1, 1)
            required = capacity * 4
            self.buffers = {
                "candidate_cell_ids": self.renderer.create_storage_buffer(required),
                "occupancy": self.renderer.create_storage_buffer(required),
                "active_cell_ids": self.renderer.create_storage_buffer(required),
                "active_count": self.renderer.create_storage_buffer(4),
            }
            shader_dir = self._workroot / "msl"
            shader_dir.mkdir()
            msl_path = shader_dir / "fmm_leaf_active_cells_compact_v1.msl"
            msl_path.write_text(artifact.msl_source, encoding="utf-8")
            self.pipeline = self.renderer.create_compute_pipeline(
                str(msl_path), num_readwrite_storage_buffers=4,
                num_uniform_buffers=1, threadcount=(64, 1, 1),
            )
            self._adapter = _SDLCompactAdapter(self.renderer, self.pipeline)
        except BaseException:
            self._cleanup(suppress_close_error=True)
            raise

    @staticmethod
    def _u32_words(value: object, *, name: str) -> tuple[int, ...]:
        if not isinstance(value, (list, tuple, np.ndarray)):
            raise TypeError(f"{name} values must be a list, tuple, or NumPy array")
        if isinstance(value, np.ndarray) and value.ndim != 1:
            raise ValueError(f"{name} values must be rank one")
        words = []
        for item in value:
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, Integral):
                raise TypeError(f"{name} words must be exact integers, not bool")
            word = int(item)
            if not 0 <= word <= 0xFFFFFFFF:
                raise ValueError(f"{name} words must fit u32")
            words.append(word)
        return tuple(words)

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("GPUCompactV1Runner is closed")

    def compact(self, candidates: object, selectors: object) -> tuple[int, ...]:
        self._require_open()
        candidate_words = self._u32_words(candidates, name="candidate")
        selector_words = self._u32_words(selectors, name="selector")
        if len(candidate_words) != len(selector_words):
            raise ValueError("candidate and selector inputs must have the same length")
        count = len(candidate_words)
        if count > self.capacity:
            raise ValueError("Compact input count exceeds runner capacity")

        if count:
            self.renderer.upload_buffer_data(
                self.buffers["candidate_cell_ids"], np.asarray(candidate_words, dtype=np.uint32),
            )
            self.renderer.upload_buffer_data(
                self.buffers["occupancy"], np.asarray(selector_words, dtype=np.uint32),
            )
        required = self.capacity * 4
        execution = execute_compact_v1(
            self.artifact,
            count,
            CompactBuffer(self.buffers["candidate_cell_ids"], required, "gpu-compact-v1:candidates"),
            CompactBuffer(self.buffers["occupancy"], required, "gpu-compact-v1:selectors"),
            CompactBuffer(self.buffers["active_cell_ids"], required, "gpu-compact-v1:output"),
            CompactBuffer(self.buffers["active_count"], 4, "gpu-compact-v1:count"),
            self._adapter,
            integrity=self.integrity,
        )
        if execution.result_count == 0:
            return ()
        observed = self.renderer.download_buffer(
            self.buffers["active_cell_ids"], execution.result_count * 4, dtype=np.uint32,
        )
        if (type(observed) is not np.ndarray
                or observed.dtype != np.dtype(np.uint32)
                or observed.shape != (execution.result_count,)):
            raise CompactRuntimeError("SDL output readback must be the exact u32 result prefix")
        return tuple(int(value) for value in observed)

    def _cleanup(self, *, suppress_close_error: bool) -> None:
        if self._closed:
            return
        self._closed = True
        error = None
        if self.renderer is not None:
            try:
                self.renderer.close()
            except BaseException as exc:
                error = exc
        if self._workroot is not None:
            try:
                shutil.rmtree(self._workroot)
            except FileNotFoundError:
                pass
            except BaseException as exc:
                if error is None:
                    error = exc
        if error is not None and not suppress_close_error:
            raise error

    def close(self) -> None:
        self._cleanup(suppress_close_error=False)

    def __enter__(self) -> "GPUCompactV1Runner":
        self._require_open()
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


__all__ = ("GPUCompactV1Runner",)
