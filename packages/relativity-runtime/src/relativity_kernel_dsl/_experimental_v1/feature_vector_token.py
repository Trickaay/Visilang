"""Local synthetic feature_vector AEAD experiment; no network or key provisioning.

One fresh directional key belongs to exactly one intact sender state. Local
state rollback/cloning and endpoint compromise are outside this experiment.
Keys remain in memory. Canonical feature_vectors and derived features are encrypted.
"""
from contextlib import contextmanager
import base64
import binascii
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
from urllib.parse import quote

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import ChaCha20Poly1305
from .feature_vector_features import make_payload, validate_payload

SCHEMA = 'feature_vector-token.v1'
SUITE = 'CHACHA20-POLY1305'
DOMAIN = b'feature_vector-token.v1\0'
MAX_PAYLOAD_BYTES = 128 * 1024
MAX_TOKEN_BYTES = 192 * 1024
MAX_MESSAGES = 4096
MAX_SEQUENCE = 2**63 - 2
HEADER_FIELDS = {'schema', 'suite', 'key_id', 'sender', 'recipient', 'context', 'sequence'}


class TokenError(ValueError): pass
class FormatError(TokenError): pass
class AuthenticationError(TokenError): pass
class ReplayError(TokenError): pass
class StateError(TokenError): pass


def canonical(value):
    """Local deterministic JSON profile, not a general canonicalization scheme."""
    try:
        return json.dumps(value, sort_keys=True, separators=(',', ':'),
                          ensure_ascii=False, allow_nan=False).encode('utf-8')
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise FormatError('Cannot encode profile JSON') from exc


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out: raise FormatError('Duplicate JSON key')
        out[key] = value
    return out


def _integer(text):
    if len(text) > 20: raise FormatError('Oversized integer')
    return int(text)


def _float(text):
    if len(text) > 64: raise FormatError('Oversized float')
    value = float(text)
    if not math.isfinite(value): raise FormatError('Nonfinite number')
    return value


def _constant(text):
    raise FormatError('Nonfinite JSON constant')


def parse_json(data, limit):
    if type(data) is not bytes or len(data) > limit:
        raise FormatError('Expected bounded UTF-8 JSON bytes')
    try:
        return json.loads(data.decode('utf-8'), object_pairs_hook=_pairs,
                          parse_int=_integer, parse_float=_float, parse_constant=_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        raise FormatError('Malformed profile JSON') from exc


def _identifier(value):
    if type(value) is not str or re.fullmatch(r'[A-Za-z0-9_.-]{1,64}', value) is None:
        raise FormatError('Invalid ASCII identifier')
    return value


class _State:
    role = None

    def __init__(self, state_path, key, key_id, sender, recipient, context, *, create=False):
        if type(key) is not bytes or len(key) != 32:
            raise FormatError('A fresh 32-byte key is required')
        if type(create) is not bool: raise FormatError('create must be Boolean')
        self.path = Path(state_path).absolute()
        self._aead = ChaCha20Poly1305(key)
        self.config = {name: _identifier(value) for name, value in (
            ('key_id', key_id), ('sender', sender), ('recipient', recipient), ('context', context))}
        self._binding = hashlib.sha256(b'feature_vector-state.v1\0' + key + canonical(self.config)).hexdigest()
        if create:
            try:
                descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                os.close(descriptor)
                con = self._connect()
                try:
                    con.execute('BEGIN IMMEDIATE')
                    con.execute('CREATE TABLE meta (singleton INTEGER PRIMARY KEY CHECK(singleton=1), '
                                'role TEXT NOT NULL, binding TEXT NOT NULL, next_sequence INTEGER NOT NULL)')
                    con.execute('CREATE TABLE seen (sequence INTEGER PRIMARY KEY)')
                    con.execute('INSERT INTO meta VALUES (1, ?, ?, 0)', (self.role, self._binding))
                    con.commit()
                finally:
                    con.close()
            except (OSError, sqlite3.Error) as exc:
                # Never replace or silently initialize an existing/corrupt state.
                raise StateError('Cannot create new private state') from exc
        with self._transaction():
            pass

    def _connect(self):
        try:
            status = self.path.lstat()
            if not stat.S_ISREG(status.st_mode) or stat.S_IMODE(status.st_mode) & 0o077:
                raise StateError('State must be a private regular file')
            con = sqlite3.connect('file:' + quote(str(self.path), safe='/') + '?mode=rw',
                                  uri=True, timeout=10, isolation_level=None)
            con.execute('PRAGMA synchronous=FULL')
            return con
        except (OSError, sqlite3.Error) as exc:
            raise StateError('Cannot reopen intact local state') from exc

    def _check(self, con):
        if con.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
            raise StateError('State integrity check failed')
        objects = con.execute("SELECT type, name FROM sqlite_master WHERE name NOT LIKE 'sqlite_%'").fetchall()
        if set(objects) != {('table', 'meta'), ('table', 'seen')}:
            raise StateError('Unexpected state schema')
        rows = con.execute('SELECT singleton, role, binding, next_sequence FROM meta').fetchall()
        if len(rows) != 1 or rows[0][:3] != (1, self.role, self._binding):
            raise StateError('State configuration or key mismatch')
        counter = rows[0][3]
        if type(counter) is not int or not 0 <= counter <= MAX_SEQUENCE + 1:
            raise StateError('Invalid sequence state')
        sequences = con.execute('SELECT sequence FROM seen').fetchall()
        if len(sequences) > MAX_MESSAGES or any(type(s[0]) is not int or not 0 <= s[0] <= MAX_SEQUENCE for s in sequences):
            raise StateError('Invalid replay state')
        if self.role == 'sender' and sequences or self.role == 'receiver' and counter != 0:
            raise StateError('State role invariant failed')
        return counter, len(sequences)

    @contextmanager
    def _transaction(self):
        con = self._connect()
        try:
            con.execute('BEGIN IMMEDIATE')
            self._check(con)
            yield con
            con.commit()
        except sqlite3.Error as exc:
            con.rollback()
            raise StateError('Local state transaction failed') from exc
        except BaseException:
            con.rollback()
            raise
        finally:
            con.close()


class Sender(_State):
    role = 'sender'

    def seal(self, feature_vector):
        try:
            payload = make_payload(feature_vector)
        except (TypeError, ValueError, OverflowError) as exc:
            raise FormatError('Invalid feature_vector') from exc
        if payload['feature_vector']['context'] != self.config['context']:
            raise AuthenticationError('FeatureVector context does not match sender')
        plaintext = canonical(payload)
        if len(plaintext) > MAX_PAYLOAD_BYTES: raise FormatError('Payload exceeds bound')
        with self._transaction() as con:
            sequence = con.execute('SELECT next_sequence FROM meta WHERE singleton=1').fetchone()[0]
            if sequence > MAX_SEQUENCE: raise StateError('Sequence space exhausted; provision fresh key/state')
            con.execute('UPDATE meta SET next_sequence=? WHERE singleton=1', (sequence + 1,))
        # The committed reservation precedes encryption and any token release.
        header = {'schema': SCHEMA, 'suite': SUITE, **self.config, 'sequence': sequence}
        ciphertext = self._aead.encrypt(sequence.to_bytes(12, 'big'), plaintext, DOMAIN + canonical(header))
        return canonical({'header': header, 'ciphertext': base64.b64encode(ciphertext).decode('ascii')})


class Receiver(_State):
    role = 'receiver'

    def open(self, token):
        envelope = parse_json(token, MAX_TOKEN_BYTES)
        if type(envelope) is not dict or set(envelope) != {'header', 'ciphertext'}:
            raise FormatError('Invalid envelope shape')
        header = envelope['header']
        if type(header) is not dict or set(header) != HEADER_FIELDS:
            raise FormatError('Invalid header shape')
        if header['schema'] != SCHEMA or header['suite'] != SUITE:
            raise FormatError('Unsupported envelope profile')
        for name, expected in self.config.items():
            _identifier(header[name])
            if header[name] != expected: raise AuthenticationError('Envelope does not match pinned context/peers/key ID')
        seq = header['sequence']
        if type(seq) is not int or not 0 <= seq <= MAX_SEQUENCE:
            raise FormatError('Invalid sequence')
        encoded = envelope['ciphertext']
        if type(encoded) is not str: raise FormatError('Expected base64 ciphertext')
        try:
            ciphertext = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise FormatError('Malformed base64') from exc
        if base64.b64encode(ciphertext).decode('ascii') != encoded:
            raise FormatError('Noncanonical base64')
        if not 16 <= len(ciphertext) <= MAX_PAYLOAD_BYTES + 16:
            raise FormatError('Invalid ciphertext size')
        try:
            plaintext = self._aead.decrypt(seq.to_bytes(12, 'big'), ciphertext, DOMAIN + canonical(header))
        except InvalidTag as exc:
            raise AuthenticationError('Authentication failed') from exc
        try:
            payload = validate_payload(parse_json(plaintext, MAX_PAYLOAD_BYTES))
        except (TypeError, ValueError, OverflowError) as exc:
            raise FormatError('Authenticated payload violates profile') from exc
        if payload['feature_vector']['context'] != self.config['context']:
            raise AuthenticationError('Authenticated payload context mismatch')
        # No state mutation is made until authentication, schema and features pass.
        with self._transaction() as con:
            if con.execute('SELECT 1 FROM seen WHERE sequence=?', (seq,)).fetchone():
                raise ReplayError('Sequence already admitted')
            if con.execute('SELECT COUNT(*) FROM seen').fetchone()[0] >= MAX_MESSAGES:
                raise StateError('Replay capacity exhausted; no entries evicted')
            con.execute('INSERT INTO seen VALUES (?)', (seq,))
        # Crash after commit but before return loses delivery; it cannot cause
        # a second admission with an intact replay store.
        return payload['feature_vector']
