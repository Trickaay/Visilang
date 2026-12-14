"""Locate the optional legacy frame-graph oracle used by the ExecutionGraph-v1 legacy tests.

The legacy adapter, diagnostics, differential and reviewed-goldens tests compare the
production adapter against a *trusted legacy oracle*: an older ``frame_graph.py`` from a
separate, non-public application. That file is not redistributed with this package.

Public subset identity (0.1.0a18-public2):

* Evidence documents name the oracle by the neutral label ``LEGACY_FRAME_GRAPH_LABEL``
  together with its pinned SHA-256. The label is an identity, not a filesystem location.
* A maintainer who holds the oracle points ``RELATIVITY_LEGACY_FRAME_GRAPH`` at it to run
  the live-oracle tests. Without it those tests are skipped; tests that need only the
  frozen evidence still run.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

LEGACY_FRAME_GRAPH_LABEL = "private-legacy-source/desktop_app/frame_graph.py"
LEGACY_FRAME_GRAPH_SHA256 = "652110d2d2aa91297e97c0194bad8002276c1539bff5b3acba7d51b60031fb4d"
LEGACY_FRAME_GRAPH_ENV = "RELATIVITY_LEGACY_FRAME_GRAPH"


def find_legacy_frame_graph() -> Path | None:
    """Return the verified live oracle path, or None when it is not available on this host.

    Unset, empty or whitespace-only means "not available": live-oracle tests skip. A value that is set but
    points at a missing file or at different bytes is a misconfiguration and fails loudly,
    so a wrong path can never silently turn the oracle comparison into a skip.
    """
    configured = os.environ.get(LEGACY_FRAME_GRAPH_ENV, "").strip()
    if not configured:
        return None
    path = Path(configured)
    if not path.is_file():
        raise FileNotFoundError(f"{LEGACY_FRAME_GRAPH_ENV} does not name a file: {configured}")
    if legacy_sha256(path) != LEGACY_FRAME_GRAPH_SHA256:
        raise ValueError(f"{LEGACY_FRAME_GRAPH_ENV} file does not match the pinned legacy oracle SHA-256")
    return path


def require_legacy_frame_graph() -> Path:
    """Return the live oracle path, or skip the calling test when it is unavailable."""
    path = find_legacy_frame_graph()
    if path is None:
        pytest.skip(
            f"legacy frame-graph oracle not available; set {LEGACY_FRAME_GRAPH_ENV} to "
            f"a file with SHA-256 {LEGACY_FRAME_GRAPH_SHA256[:16]}…"
        )
    return path


def legacy_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
