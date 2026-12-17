"""Bounded local I/O and strict JSON for the experimental offline workbench."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
import unicodedata

MAX_DOCUMENT = 1024 * 1024
MAX_BUNDLE = 32 * 1024 * 1024


class WorkbenchError(ValueError):
    def __init__(self, code, message, **details):
        self.code, self.message, self.details = code, message, details
        super().__init__(f'{code}: {message}')


def require(condition, code, message, **details):
    if not condition:
        raise WorkbenchError(code, message, **details)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_digest(value):
    require(type(value) is str and re.fullmatch('[0-9a-f]{64}', value) is not None,
            'INVALID_DIGEST', 'expected lowercase SHA-256 digest')


def text(data, limit=MAX_DOCUMENT):
    require(type(data) in (str, bytes), 'INVALID_INPUT', 'expected UTF-8 text or bytes')
    require(len(data) <= limit, 'INPUT_LIMIT', 'input exceeds byte limit')
    try:
        value = data.decode('utf-8') if type(data) is bytes else data
        require(len(value.encode('utf-8')) <= limit, 'INPUT_LIMIT', 'input exceeds byte limit')
        return value
    except UnicodeError as exc:
        raise WorkbenchError('INVALID_UTF8', 'expected strict UTF-8 input') from exc


def loads(data, limit=MAX_DOCUMENT):
    value = text(data, limit)
    def unique(pairs):
        result = {}
        for key, item in pairs:
            require(key not in result, 'DUPLICATE_KEY', 'duplicate JSON key')
            result[key] = item
        return result
    def integer(raw):
        require(len(raw) <= 128, 'INTEGER_LIMIT', 'integer literal exceeds workbench bound')
        return int(raw)
    def no_float(raw):
        raise WorkbenchError('INVALID_INTEGER', 'floating-point JSON is not supported')
    try:
        return json.loads(value, object_pairs_hook=unique, parse_int=integer,
                          parse_float=no_float, parse_constant=no_float)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise WorkbenchError('INVALID_JSON', 'malformed JSON document') from exc


def dumps(value):
    try:
        result = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
        require(len(result.encode('utf-8')) <= MAX_BUNDLE, 'OUTPUT_LIMIT', 'JSON output exceeds bundle limit')
        return result
    except (UnicodeError, TypeError, ValueError, RecursionError) as exc:
        if isinstance(exc, WorkbenchError):
            raise
        raise WorkbenchError('INVALID_JSON', 'cannot encode strict bounded UTF-8 JSON') from exc


def fields(value, expected):
    require(type(value) is dict and set(value) == set(expected), 'INVALID_SCHEMA', 'missing or extra JSON fields')


def identifier(value):
    require(type(value) is int and 0 <= value <= 2**31 - 1, 'INVALID_IDENTIFIER', 'expected integer in 0..2^31-1')


def name(value):
    require(type(value) is str and 0 < len(value) <= 512, 'INVALID_NAME', 'expected nonempty bounded text')
    text(value, 512)
    require(not any(unicodedata.category(ch) in ('Cc', 'Cf', 'Cs', 'Zl', 'Zp') for ch in value), 'INVALID_NAME', 'control characters in name')


def relative_path(value):
    require(type(value) is str and 0 < len(value) <= 1024, 'INVALID_PATH', 'expected bounded relative path')
    parts = value.split('/')
    require(all(re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', part) is not None for part in parts),
            'INVALID_PATH', 'source path needs portable relative components without dot traversal')
    return parts


def _support():
    require(hasattr(os, 'O_NOFOLLOW') and hasattr(os, 'O_DIRECTORY') and hasattr(os, 'O_NONBLOCK')
            and os.open in os.supports_dir_fd, 'UNSUPPORTED_HOST', 'directory-relative no-follow reads unavailable')


def _read_fd(fd, limit):
    before = os.fstat(fd)
    require(stat.S_ISREG(before.st_mode), 'NOT_REGULAR_FILE', 'only regular files may be read')
    require(before.st_size <= limit, 'INPUT_LIMIT', 'file exceeds byte limit')
    chunks, length = [], 0
    while length <= limit:
        chunk = os.read(fd, min(65536, limit + 1 - length))
        if not chunk:
            break
        chunks.append(chunk)
        length += len(chunk)
    require(length <= limit, 'INPUT_LIMIT', 'file exceeds byte limit')
    after = os.fstat(fd)
    def stamp(value):
        return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
    require(stamp(before) == stamp(after) and length == after.st_size,
            'SOURCE_CHANGED', 'file changed during bounded snapshot read')
    return b''.join(chunks)


def read_file(path, limit=MAX_DOCUMENT):
    _support()
    fd = None
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        return _read_fd(fd, limit)
    except (OSError, ValueError, TypeError) as exc:
        if isinstance(exc, WorkbenchError):
            raise
        raise WorkbenchError('FILE_READ', 'cannot read requested regular file') from exc
    finally:
        if fd is not None:
            os.close(fd)


def read_under(root, relative, limit):
    """Read beneath an explicit root, never following registry path symlinks."""
    _support()
    parts = relative_path(relative)
    fds = []
    try:
        # The explicit host root is resolved once, then anchored by its descriptor.
        anchor = Path(root).resolve(strict=True)
        fds.append(os.open(anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW))
        for part in parts[:-1]:
            fds.append(os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fds[-1]))
        fds.append(os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fds[-1]))
        return _read_fd(fds[-1], limit)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        if isinstance(exc, WorkbenchError):
            raise
        raise WorkbenchError('SOURCE_READ', 'cannot read registered source beneath the selected root', path=relative) from exc
    finally:
        for fd in reversed(fds):
            os.close(fd)


def write_new(path, data):
    """Atomically publish a complete new file; no overwrite or parent creation."""
    require(type(data) is bytes and len(data) <= MAX_BUNDLE, 'OUTPUT_LIMIT', 'expected bounded byte artifact')
    temporary = None
    try:
        target = Path(path)
        fd, temporary = tempfile.mkstemp(prefix='.visilang-', dir=target.parent)
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, target)  # Exclusive publication; fails even for dangling symlinks.
    except (OSError, ValueError, TypeError) as exc:
        raise WorkbenchError('OUTPUT_WRITE', 'cannot publish artifact to a new path; existing paths are never replaced') from exc
    finally:
        if temporary is not None:
            os.unlink(temporary)
