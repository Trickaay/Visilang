"""Cross-platform checked file reading for the VisiLang 'program' profile (L1.3).

The inherited workbench reader (`_workbench_io.py`) performs POSIX-only
`O_NOFOLLOW` / `dir_fd` fd-relative reads and fails closed on Windows
(finding P-1). That module is inherited and left byte-exact. The general-purpose
profile instead uses this *portable* reader:

  * `os.path.realpath` resolution (collapses symlinks and `..`),
  * optional containment under a caller-supplied read-root (defeats symlink
    escape by comparing resolved paths),
  * a size cap, and
  * strict UTF-8 decoding,

each failure raised as a structured `PRG013` diagnostic. This is a deliberate
tradeoff vs the inherited design: realpath-containment is check-then-open (not
race-free the way fd-relative no-follow is) but works identically on Windows and
POSIX. Confinement is opt-in: with `read_root=None` any readable path is allowed
(the program is running on the user's own machine); a host/CLI that wants a
sandbox passes a root.
"""
from __future__ import annotations

import os

from .program_errors import fail

DEFAULT_MAX_READ_BYTES = 16 * 1024 * 1024  # 16 MiB


def _contained(resolved: str, root: str) -> bool:
    try:
        return os.path.commonpath([root, resolved]) == root
    except ValueError:
        # Different drives on Windows, or a mix of absolute/relative — treat as
        # outside the root rather than raising.
        return False


def read_text(path, line, *, read_root=None, max_bytes=DEFAULT_MAX_READ_BYTES) -> str:
    if type(path) is not str:
        fail("PRG003", "read path must be a string", line)
    resolved = os.path.realpath(path)
    if read_root is not None:
        root = os.path.realpath(read_root)
        if not _contained(resolved, root):
            fail("PRG013", f"path is outside the permitted read root: {path!r}", line)
    if not os.path.exists(resolved):
        fail("PRG013", f"file not found: {path!r}", line)
    if not os.path.isfile(resolved):
        fail("PRG013", f"not a regular file: {path!r}", line)
    size = os.path.getsize(resolved)
    if size > max_bytes:
        fail("PRG013", f"file too large: {size} bytes exceeds limit {max_bytes}", line)
    try:
        with open(resolved, "rb") as handle:
            data = handle.read()
    except OSError as exc:
        fail("PRG013", f"cannot read file {path!r}: {exc.strerror or exc}", line)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        fail("PRG013", f"file is not valid UTF-8: {path!r}", line)
    # Universal newlines: a text program sees '\n' regardless of the file's
    # origin OS (CRLF on Windows, lone CR on classic Mac).
    return text.replace("\r\n", "\n").replace("\r", "\n")


def read_lines(path, line, *, read_root=None, max_bytes=DEFAULT_MAX_READ_BYTES) -> list:
    """Read `path` and split into lines without their terminators (handles LF,
    CRLF and CR uniformly; no trailing empty element for a final newline)."""
    return read_text(path, line, read_root=read_root, max_bytes=max_bytes).splitlines()


__all__ = ("read_text", "read_lines", "DEFAULT_MAX_READ_BYTES")
