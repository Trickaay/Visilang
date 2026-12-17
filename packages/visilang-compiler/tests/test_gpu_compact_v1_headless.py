"""Slice 8 wished contract for the private Compact-v1 SDL runner."""
from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import pytest

from relativity_kernel_dsl.gpu_compact_v1 import GPUCompactV1Runner


class Storage:
    def __init__(self, nbytes: int) -> None:
        self.data = bytearray(nbytes)


class RecordingRenderer:
    """Concrete CPU renderer double: dispatch executes Compact semantics itself."""

    def __init__(self, _width: int, _height: int, *, fail: str | None = None) -> None:
        self.fail = fail
        self.closed = False
        self.events: list[tuple] = []
        self.buffers: list[Storage] = []

    def create_storage_buffer(self, nbytes: int):
        self.events.append(("create-buffer", nbytes))
        if self.fail == f"buffer-{len(self.buffers)}":
            raise RuntimeError("buffer creation failed")
        value = Storage(nbytes)
        self.buffers.append(value)
        return value

    def create_compute_pipeline(self, msl_path: str, **kwargs):
        path = Path(msl_path)
        self.events.append(("create-pipeline", path, kwargs, path.read_text(encoding="utf-8")))
        if self.fail == "pipeline":
            raise RuntimeError("pipeline creation failed")
        return object()

    def upload_buffer_data(self, buffer: Storage, data) -> None:
        raw = np.ascontiguousarray(data).tobytes()
        self.events.append(("upload", self.buffers.index(buffer), raw))
        if self.fail == "upload":
            raise RuntimeError("upload failed")
        buffer.data[:len(raw)] = raw

    def dispatch_compute(self, pipeline, readonly, readwrite, groups, *, uniform_bytes, storage_buffers):
        del pipeline
        self.events.append(("dispatch-start", tuple(readonly), tuple(readwrite), tuple(groups), bytes(uniform_bytes), tuple(self.buffers.index(value) for value in storage_buffers)))
        if self.fail == "dispatch":
            raise RuntimeError("dispatch failed")
        selector, output, candidates, result_count = storage_buffers
        count = struct.unpack("<I", uniform_bytes)[0]
        emitted = 0
        for index in range(count):
            if struct.unpack_from("<I", selector.data, index * 4)[0] != 0:
                struct.pack_into("<I", output.data, emitted * 4, struct.unpack_from("<I", candidates.data, index * 4)[0])
                emitted += 1
        struct.pack_into("<I", result_count.data, 0, emitted)
        self.events.append(("dispatch-complete", emitted))

    def download_buffer(self, buffer: Storage, nbytes: int, *, dtype):
        self.events.append(("download", self.buffers.index(buffer), nbytes, np.dtype(dtype).str))
        if self.fail == "download-count" and nbytes == 4 and self.buffers.index(buffer) == 3:
            raise RuntimeError("count download failed")
        if self.fail == "download-output" and self.buffers.index(buffer) == 2:
            raise RuntimeError("output download failed")
        return np.frombuffer(bytes(buffer.data[:nbytes]), dtype=dtype).copy()

    def close(self) -> None:
        self.events.append(("close",))
        self.closed = True
        if self.fail == "close":
            raise RuntimeError("close failed")


def _make(capacity: int, tmp_path, *, fail: str | None = None):
    renderer = RecordingRenderer(1, 1, fail=fail)
    runner = GPUCompactV1Runner(
        capacity, renderer_factory=lambda width, height: renderer,
        temp_parent=tmp_path,
    )
    return runner, renderer


@pytest.mark.parametrize(
    "capacity,candidates,selectors,expected",
    (
        (1, [], [], ()),
        (4, [7, 8, 9, 10], [0, 0, 0, 0], ()),
        (4, [7, 8, 9, 10], [1, 2, 0xFFFFFFFF, 3], (7, 8, 9, 10)),
        (7, [9, 3, 9, 0xFFFFFFFF, 4, 3, 0], [0, 5, 1, 0, 8, 0xFFFFFFFF, 1], (3, 9, 4, 3, 0)),
        (65, list(range(65)), [1 if i in (0, 63, 64) else 0 for i in range(65)], (0, 63, 64)),
    ),
)
def test_cpu_recording_renderer_independently_executes_stable_compact(capacity, candidates, selectors, expected, tmp_path) -> None:
    runner, renderer = _make(capacity, tmp_path)
    root = runner._workroot
    try:
        assert runner.compact(candidates, selectors) == expected
        assert [event[1] for event in renderer.events if event[0] == "create-buffer"] == [capacity * 4, capacity * 4, capacity * 4, 4]
        pipeline = next(event for event in renderer.events if event[0] == "create-pipeline")
        assert pipeline[2] == {"num_readwrite_storage_buffers": 4, "num_uniform_buffers": 1, "threadcount": (64, 1, 1)}
        dispatch = next(event for event in renderer.events if event[0] == "dispatch-start")
        assert dispatch[3:] == ((1, 1, 1), struct.pack("<I", len(candidates)), (1, 2, 0, 3))
        downloads = [event for event in renderer.events if event[0] == "download"]
        assert downloads[0][1:3] == (3, 4)
        if expected:
            assert downloads[1][1:3] == (2, len(expected) * 4)
        else:
            assert len(downloads) == 1
    finally:
        runner.close()
    assert renderer.closed and not root.exists()


def test_repeated_calls_replace_inputs_and_preserve_source_order(tmp_path) -> None:
    runner, renderer = _make(5, tmp_path)
    try:
        assert runner.compact([4, 4, 1, 9, 2], [1, 0, 1, 1, 0]) == (4, 1, 9)
        assert runner.compact([8, 7], [0, 6]) == (7,)
        assert runner.compact([], []) == ()
        assert len([event for event in renderer.events if event[0] == "dispatch-start"]) == 3
        assert not [event for event in renderer.events if event[0] == "upload" and event[1] in (2, 3)]
    finally:
        runner.close()


@pytest.mark.parametrize(
    "capacity,candidates,selectors,error,match",
    (
        (True, [], [], TypeError, "capacity"),
        (0, [], [], ValueError, "capacity"),
        (2, [1], [], ValueError, "same length"),
        (1, [1, 2], [1, 1], ValueError, "capacity"),
        (2, [True], [1], TypeError, "candidate"),
        (2, [-1], [1], ValueError, "candidate"),
        (2, [0x100000000], [1], ValueError, "candidate"),
        (2, [1], [True], TypeError, "selector"),
        (2, [1], [-1], ValueError, "selector"),
        (2, [1], [0x100000000], ValueError, "selector"),
        (2, "1", [1], TypeError, "candidate"),
    ),
)
def test_domain_and_capacity_fail_before_renderer_work(capacity, candidates, selectors, error, match, tmp_path) -> None:
    if type(capacity) is not int or capacity <= 0:
        called = []
        with pytest.raises(error, match=match):
            GPUCompactV1Runner(capacity, renderer_factory=lambda *_: called.append(True), temp_parent=tmp_path)
        assert called == []
        return
    runner, renderer = _make(capacity, tmp_path)
    baseline = len(renderer.events)
    try:
        with pytest.raises(error, match=match):
            runner.compact(candidates, selectors)
        assert len(renderer.events) == baseline
    finally:
        runner.close()


@pytest.mark.parametrize("failure", ("upload", "dispatch", "download-count", "download-output"))
def test_execution_failures_produce_no_result_and_close_still_cleans(failure, tmp_path) -> None:
    runner, renderer = _make(3, tmp_path, fail=failure)
    root = runner._workroot
    with pytest.raises(RuntimeError):
        runner.compact([1, 2, 3], [1, 0, 1])
    runner.close()
    assert renderer.closed and not root.exists()


@pytest.mark.parametrize("failure", ("buffer-0", "buffer-3", "pipeline"))
def test_partial_constructor_failure_closes_renderer_and_removes_private_tempdir(failure, tmp_path) -> None:
    renderer = RecordingRenderer(1, 1, fail=failure)
    before = set(tmp_path.iterdir())
    with pytest.raises(RuntimeError):
        GPUCompactV1Runner(3, renderer_factory=lambda *_: renderer, temp_parent=tmp_path)
    assert renderer.closed
    assert set(tmp_path.iterdir()) == before


def test_context_lifecycle_is_single_owner_idempotent_and_closed_guarded(tmp_path) -> None:
    runner, renderer = _make(2, tmp_path)
    root = runner._workroot
    with runner as entered:
        assert entered is runner
        assert runner.compact([6, 5], [0, 1]) == (5,)
    assert renderer.closed and not root.exists()
    runner.close()
    assert [event for event in renderer.events if event[0] == "close"] == [("close",)]
    with pytest.raises(RuntimeError, match="closed"):
        runner.compact([], [])
