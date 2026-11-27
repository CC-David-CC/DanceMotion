"""Small standard-library file boundary for immutable observation references.

Paths are project-relative, hashes bind bytes, and JSON pointers bind values.
This is integrity checking, not protection against a concurrent privileged writer.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import struct
import zlib
from typing import Any


class ContractError(ValueError):
    """An explicit observation/file contract was violated."""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ContractError(message)


def finite_tree(value: Any) -> None:
    if isinstance(value, float):
        require(math.isfinite(value), 'Nonfinite JSON number')
    elif isinstance(value, dict):
        for v in value.values(): finite_tree(v)
    elif isinstance(value, list):
        for v in value: finite_tree(v)


def strict(raw: bytes | str) -> Any:
    def pairs(items):
        d = {}
        for k, v in items:
            require(k not in d, 'Duplicate JSON key: ' + k)
            d[k] = v
        return d
    value = json.loads(raw, object_pairs_hook=pairs,
                       parse_constant=lambda x: (_ for _ in ()).throw(ContractError('Nonfinite JSON: ' + x)))
    finite_tree(value)
    return value


def encoded(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def object_id(kind: str, value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return kind + '_' + digest(raw)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def safe(root: Path, rel: str, *, exists: bool = True) -> Path:
    require(isinstance(rel, str) and bool(rel), 'Empty/non-string relative path')
    require('\\' not in rel and '\x00' not in rel, 'Invalid path characters')
    p = PurePosixPath(rel)
    require(not p.is_absolute() and p.as_posix() == rel and all(x not in ('.', '..', '') for x in rel.split('/')),
            'Path must be normalized and relative: ' + rel)
    root = root.resolve()
    out = root
    for part in p.parts:
        out = out / part
        require(not out.is_symlink(), 'Symlink refused: ' + rel)
    require(out.resolve().is_relative_to(root), 'Path escapes project')
    if exists: require(out.is_file(), 'Missing file: ' + rel)
    return out


def publish(path: Path, value: Any) -> None:
    with path.open('xb') as f: f.write(encoded(value))


def write_bytes(path: Path, data: bytes) -> None:
    with path.open('xb') as f: f.write(data)


def recheck(root: Path, hashes: dict[str, str]) -> None:
    for rel, wanted in sorted(hashes.items()):
        require(isinstance(wanted, str) and re.fullmatch(r'[0-9a-f]{64}', wanted) is not None, 'Bad file digest')
        require(file_hash(safe(root, rel)) == wanted, 'Input bytes changed: ' + rel)


def token(value: str) -> str:
    return value.replace('~', '~0').replace('/', '~1')


def pointer(value: Any, path: str) -> Any:
    require(isinstance(path, str) and (path == '' or path.startswith('/')), 'Invalid JSON pointer')
    if path == '': return value
    for raw in path[1:].split('/'):
        require(re.search(r'~(?![01])', raw) is None, 'Invalid pointer escape')
        part = raw.replace('~1', '/').replace('~0', '~')
        if isinstance(value, list):
            require(re.fullmatch(r'0|[1-9][0-9]*', part) is not None, 'Invalid array pointer')
            require(int(part) < len(value), 'Array pointer out of range')
            value = value[int(part)]
        elif isinstance(value, dict):
            require(part in value, 'Missing pointer key: ' + part)
            value = value[part]
        else: raise ContractError('Pointer descends into scalar')
    return value


class Store:
    """An artifact resolver. File paths never have to enter a model input."""
    def __init__(self, root: Path, assets: dict[str, dict]):
        self.root = root.resolve()
        self.assets = assets
        self._json: dict[str, Any] = {}
        self._checked: set[str] = set()

    def read(self, asset_id: str) -> bytes:
        require(asset_id in self.assets, 'Unknown artifact: ' + str(asset_id))
        a = self.assets[asset_id]
        raw = safe(self.root, a['path']).read_bytes()
        require(digest(raw) == a['sha256'], 'Artifact changed: ' + a['path'])
        self._checked.add(asset_id)
        return raw

    def resolve(self, ref: dict) -> Any:
        require(isinstance(ref, dict) and set(ref) == {'asset_id', 'pointer'}, 'Malformed source reference')
        aid = ref['asset_id']
        if aid not in self._json: self._json[aid] = strict(self.read(aid))
        return pointer(self._json[aid], ref['pointer'])

    def recheck_all(self) -> None:
        recheck(self.root, {a['path']: a['sha256'] for a in self.assets.values()})


def check_png_header(raw: bytes, width: int, height: int) -> None:
    """Validate the RGB8 header; full pixel validity is inherited by the bound hash."""
    require(isinstance(raw, bytes) and len(raw) >= 33 and raw[:8] == b'\x89PNG\r\n\x1a\n', 'Not a PNG image payload')
    require(raw[8:16] == b'\x00\x00\x00\x0dIHDR', 'Invalid PNG header chunk')
    w,h,depth,color,compression,filtering,interlace=struct.unpack('>IIBBBBB',raw[16:29])
    require((w,h)==(width,height), 'PNG dimensions differ from observation')
    require((depth,color,compression,filtering,interlace)==(8,2,0,0,0), 'Only the accepted RGB8 PNG profile is supported')
    require((zlib.crc32(raw[12:29]) & 0xffffffff)==struct.unpack('>I',raw[29:33])[0], 'Invalid PNG header CRC')
