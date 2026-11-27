#!/usr/bin/env python3
"""Archive a completed run in full, then verify its copy on another machine.

Standard library only. No checkpoint or other source file is omitted.

  python3 -B archive_run.py create --run RUN --archive OUTSIDE_RUN.zip
  python3 -B archive_run.py verify OUTSIDE_RUN.zip

Use a finished, quiescent run directory. The source inventory, metadata and file
bytes are checked before and after writing; this tool does not lock other writers.
The manifest records all regular files and directories, including empty folders.
Creation is atomic and create-only in the archive's existing parent directory.
Both commands print the outer archive SHA-256 for comparison after SCP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


SCHEMA = 'dancemotion.full_run_archive.v1'
MANIFEST = 'archive_manifest.json'
BLOCK = 1024 * 1024


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ordinary_relative(name):
    require(isinstance(name, str) and name and '\\' not in name and '\0' not in name,
            'Expected an ordinary relative path')
    path = PurePosixPath(name)
    require(not path.is_absolute() and str(path) == name
            and all(part not in ('', '.', '..') for part in name.split('/')),
            'Unsafe relative path: ' + name)
    return name


def ordinary_absolute(value):
    """Resolve lexical components without silently following a symlink."""
    path = Path(os.path.abspath(Path(value).expanduser()))
    for ancestor in reversed((path, *path.parents)):
        require(not ancestor.is_symlink(), 'Symlink path refused: ' + str(ancestor))
    return path


def fingerprint(info):
    # Reading changes access time on some filesystems; it is not source mutation.
    return (info.st_dev, info.st_ino, info.st_mode, info.st_nlink,
            info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def inventory(root):
    files, directories = {}, {}

    def walk(folder):
        info = folder.lstat()
        require(stat.S_ISDIR(info.st_mode), 'Nonordinary directory refused: ' + str(folder))
        relative = folder.relative_to(root).as_posix()
        directories[relative] = fingerprint(info)
        with os.scandir(folder) as scan:
            children = sorted(scan, key=lambda item: item.name)
        for entry in children:
            path = folder / entry.name
            rel = path.relative_to(root).as_posix()
            ordinary_relative(rel)
            state = path.lstat()
            if stat.S_ISDIR(state.st_mode):
                walk(path)
            else:
                require(stat.S_ISREG(state.st_mode), 'Symlink or special file refused: ' + str(path))
                files[rel] = fingerprint(state)

    walk(root)
    return {'files': dict(sorted(files.items())), 'directories': dict(sorted(directories.items()))}


def read_regular(path, expected, destination=None):
    """Hash, and optionally copy, one stable ordinary file without loading it all."""
    descriptor = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    with os.fdopen(descriptor, 'rb') as stream:
        before = os.fstat(stream.fileno())
        require(stat.S_ISREG(before.st_mode) and fingerprint(before) == expected,
                'Source file changed before reading: ' + str(path))
        h, size = hashlib.sha256(), 0
        for block in iter(lambda: stream.read(BLOCK), b''):
            h.update(block); size += len(block)
            if destination is not None:
                destination.write(block)
        require(fingerprint(os.fstat(stream.fileno())) == expected
                and fingerprint(path.lstat()) == expected and size == before.st_size,
                'Source file changed while reading: ' + str(path))
    return {'sha256': h.hexdigest(), 'bytes': size, 'mode': stat.S_IMODE(before.st_mode)}


def snapshot(root):
    observed = inventory(root)
    hashes = {name: read_regular(root / name, state) for name, state in observed['files'].items()}
    require(inventory(root) == observed, 'Source inventory changed while hashing')
    return {'inventory': observed, 'hashes': hashes}


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, 'Duplicate manifest key: ' + key)
            result[key] = value
        return result

    def bad(value):
        raise ValueError('Nonfinite JSON constant: ' + value)

    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=bad)

    def finite(value):
        if isinstance(value, float):
            require(math.isfinite(value), 'Nonfinite manifest value')
        elif isinstance(value, list):
            for item in value:
                finite(item)
        elif isinstance(value, dict):
            for item in value.values():
                finite(item)
    finite(result)
    return result


def zip_info(name, mode, directory=False):
    entry = ZipInfo(name + '/' if directory else name, date_time=(1980, 1, 1, 0, 0, 0))
    entry.create_system = 3
    entry.compress_type = ZIP_DEFLATED
    entry.external_attr = ((stat.S_IFDIR if directory else stat.S_IFREG) | mode) << 16
    if directory:
        entry.external_attr |= 0x10
    return entry


def validate_manifest(manifest):
    require(isinstance(manifest, dict) and set(manifest) == {'schema', 'run_basename', 'files', 'directories'},
            'Unexpected archive manifest fields')
    require(manifest['schema'] == SCHEMA, 'Unsupported full-run archive schema')
    prefix = ordinary_relative(manifest['run_basename'])
    require('/' not in prefix and prefix != MANIFEST, 'Invalid run basename')
    files, dirs = manifest['files'], manifest['directories']
    require(isinstance(files, dict) and isinstance(dirs, dict) and prefix in dirs
            and not (set(files) & set(dirs)), 'Invalid file/directory inventory')
    for name in (*files, *dirs):
        ordinary_relative(name)
        require(name == prefix or name.startswith(prefix + '/'), 'Payload is outside its run prefix')
        if name != prefix:
            require(str(PurePosixPath(name).parent) in dirs, 'Missing parent directory: ' + name)
    for name, row in files.items():
        require(isinstance(row, dict) and set(row) == {'bytes', 'sha256', 'mode'}, 'Invalid file record: ' + name)
        require(type(row['bytes']) is int and row['bytes'] >= 0, 'Invalid byte count')
        require(isinstance(row['sha256'], str) and len(row['sha256']) == 64
                and all(c in '0123456789abcdef' for c in row['sha256']), 'Invalid SHA-256')
    for name, row in dirs.items():
        require(isinstance(row, dict) and set(row) == {'mode'}, 'Invalid directory record: ' + name)
    for row in (*files.values(), *dirs.values()):
        require(type(row['mode']) is int and 0 <= row['mode'] <= 0o7777, 'Invalid recorded permission mode')


def verify_archive(archive_path):
    archive_path = ordinary_absolute(archive_path)
    require(archive_path.is_file(), 'Archive is not an ordinary file: ' + str(archive_path))
    archive_before = fingerprint(archive_path.lstat())
    with ZipFile(archive_path) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        require(len(names) == len(set(names)), 'Duplicate ZIP member')
        require(MANIFEST in names, 'Missing archive_manifest.json')
        by_name = {}
        for entry in entries:
            name = entry.filename[:-1] if entry.is_dir() else entry.filename
            ordinary_relative(name)
            require(name not in by_name, 'File/directory name collision: ' + name)
            kind = stat.S_IFMT(entry.external_attr >> 16)
            require(kind == (stat.S_IFDIR if entry.is_dir() else stat.S_IFREG),
                    'Nonordinary ZIP member: ' + entry.filename)
            by_name[name] = entry
        manifest = strict_json(archive.read(MANIFEST))
        validate_manifest(manifest)
        expected = set(manifest['files']) | {name + '/' for name in manifest['directories']} | {MANIFEST}
        require(set(names) == expected, 'ZIP inventory differs from complete manifest')
        for name, row in manifest['directories'].items():
            entry = by_name[name]
            require(entry.is_dir() and entry.file_size == 0
                    and stat.S_IMODE(entry.external_attr >> 16) == row['mode'], 'Directory metadata differs: ' + name)
            require(archive.read(entry) == b'', 'Nonempty directory ZIP entry')
        for name, row in manifest['files'].items():
            entry = by_name[name]
            require(not entry.is_dir() and entry.file_size == row['bytes']
                    and stat.S_IMODE(entry.external_attr >> 16) == row['mode'], 'File metadata differs: ' + name)
            h, size = hashlib.sha256(), 0
            with archive.open(entry, 'r') as stream:
                # Reading every member to EOF also checks its native ZIP CRC.
                for block in iter(lambda: stream.read(BLOCK), b''):
                    h.update(block); size += len(block)
            require(size == row['bytes'] and h.hexdigest() == row['sha256'], 'File content hash differs: ' + name)
    outer = read_regular(archive_path, archive_before)
    return {'status': 'FULL_RUN_ARCHIVE_VERIFIED', 'archive': str(archive_path),
            'sha256': outer['sha256'], 'archive_bytes': outer['bytes'],
            'run_basename': manifest['run_basename'], 'file_count': len(manifest['files']),
            'directory_count': len(manifest['directories']),
            'payload_bytes': sum(row['bytes'] for row in manifest['files'].values()),
            'all_payload_crc_and_sha256_checked': True}


def create_archive(run, archive_path):
    run, archive_path = ordinary_absolute(run), ordinary_absolute(archive_path)
    require(run.is_dir(), 'Run must be an existing ordinary directory')
    ordinary_relative(run.name)
    require(run.name != MANIFEST, 'Run basename conflicts with the manifest filename')
    require(not archive_path.is_relative_to(run), 'Archive must be outside the run directory')
    require(archive_path.parent.is_dir(), 'Archive parent directory must already exist')
    require(not archive_path.exists() and not archive_path.is_symlink(), 'Archive already exists; preserve it: ' + str(archive_path))
    before = snapshot(run)
    prefix = run.name
    manifest = {'schema': SCHEMA, 'run_basename': prefix,
                'files': {prefix + '/' + name: row for name, row in before['hashes'].items()},
                'directories': {(prefix if name == '.' else prefix + '/' + name): {'mode': stat.S_IMODE(state[2])}
                                for name, state in before['inventory']['directories'].items()}}
    validate_manifest(manifest)
    descriptor, temporary_name = tempfile.mkstemp(prefix='.full-run-', suffix='.zip', dir=archive_path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, 'w+b') as output:
            with ZipFile(output, 'w', compression=ZIP_DEFLATED, compresslevel=6, allowZip64=True) as archive:
                for name, row in manifest['directories'].items():
                    archive.writestr(zip_info(name, row['mode'], directory=True), b'')
                for relative, row in before['hashes'].items():
                    entry = zip_info(prefix + '/' + relative, row['mode'])
                    with archive.open(entry, 'w', force_zip64=True) as destination:
                        copied = read_regular(run / relative, before['inventory']['files'][relative], destination)
                    require(copied == row, 'Source bytes changed while archiving: ' + relative)
                raw = (json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + '\n').encode()
                archive.writestr(zip_info(MANIFEST, 0o644), raw)
            output.flush()
            os.fsync(output.fileno())
        checked = verify_archive(temporary)
        require(snapshot(run) == before, 'Source changed during archiving; complete archive was not published')
        # The temporary file shares the target filesystem. link() refuses an
        # occupied destination atomically; there is no replace or overwrite path.
        os.link(temporary, archive_path, follow_symlinks=False)
        parent_fd = os.open(archive_path.parent, os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0))
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
        checked.update({'status': 'FULL_RUN_ARCHIVE_CREATED', 'archive': str(archive_path),
                        'source_run': str(run), 'source_unchanged_through_prepublication_recheck': True,
                        'all_regular_files_and_directories_included': True})
        return checked
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    actions = parser.add_subparsers(dest='action', required=True)
    create = actions.add_parser('create', help='Archive every ordinary file in a finished run')
    create.add_argument('--run', required=True, type=Path)
    create.add_argument('--archive', required=True, type=Path)
    verify = actions.add_parser('verify', help='Verify the complete copied archive and print its SHA-256')
    verify.add_argument('archive', type=Path)
    args = parser.parse_args(argv)
    try:
        result = create_archive(args.run, args.archive) if args.action == 'create' else verify_archive(args.archive)
    except (Exception, KeyboardInterrupt) as error:
        print('FULL_RUN_ARCHIVE_STOP ' + type(error).__name__ + ': ' + str(error), file=sys.stderr, flush=True)
        return 130 if isinstance(error, KeyboardInterrupt) else 1
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
