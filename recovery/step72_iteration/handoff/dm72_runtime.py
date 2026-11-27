"""Owned subprocesses and the isolated, pinned Blender 5.0.1 runtime.

The experiment never installs system packages or removes an invalid cache.
All runtime evidence is written before the caller creates its return archive.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import selectors
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request

sys.dont_write_bytecode = True


class _RuntimeInterrupted(RuntimeError):
    pass


BLENDER_VERSION = "5.0.1"
DIST_NAME = "blender-5.0.1-linux-x64"
ARCHIVE_NAME = DIST_NAME + ".tar.xz"
ARCHIVE_BYTES = 374154072
ARCHIVE_SHA256 = "8019580ee1b7262e505f4196a00237ccf743c88d205b38d34201510676e60b09"
ARCHIVE_URL = "https://download.blender.org/release/Blender5.0/" + ARCHIVE_NAME
CHECKSUM_URL = "https://download.blender.org/release/Blender5.0/blender-5.0.1.sha256"
HEARTBEAT_SECONDS = 45.0


def _now():
    return datetime.now(timezone.utc).isoformat()


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_bytes(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()


def _write_json(path, value):
    path = Path(path)
    with path.open("xb") as f:
        f.write(_json_bytes(value))
        f.flush()
        os.fsync(f.fileno())


@contextmanager
def _interrupt_guard():
    """Turn an ordinary interrupt into a failure that can be archived."""
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("Runtime execution must be called from the main thread")
    previous = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    interrupted = False

    def handler(signum, _frame):
        nonlocal interrupted
        if not interrupted:
            interrupted = True
            raise _RuntimeInterrupted("Execution interrupted by signal " + str(signum))

    try:
        for s in previous:
            signal.signal(s, handler)
        yield
    finally:
        for s, old in previous.items():
            signal.signal(s, old)


@contextmanager
def _heartbeat(stage):
    """Keep a blocking network/decompression operation visibly alive."""
    stopped = threading.Event()
    started = time.monotonic()

    def beat():
        while not stopped.wait(HEARTBEAT_SECONDS):
            print("STEP72_RUNTIME_RUNNING stage=" + stage + " elapsed="
                  + str(round(time.monotonic() - started)) + "s", flush=True)

    thread = threading.Thread(target=beat, name="step72-runtime-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()


def _group_exists(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def _stop_group(process):
    actions = []
    if _group_exists(process.pid):
        try:
            os.killpg(process.pid, signal.SIGTERM)
            actions.append("SIGTERM")
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass
    # The leader can exit before its children. Signal the owned group as well.
    if _group_exists(process.pid):
        try:
            os.killpg(process.pid, signal.SIGKILL)
            actions.append("SIGKILL")
        except ProcessLookupError:
            pass
    process.wait()
    return actions


def _emit(chunk):
    stream = getattr(sys.stdout, "buffer", None)
    if stream is None:
        sys.stdout.write(chunk.decode("utf-8", errors="replace"))
        sys.stdout.flush()
    else:
        stream.write(chunk)
        stream.flush()


def _run_process(root, command, log_path, timeout_seconds=None):
    root = Path(root).resolve(strict=True)
    if not root.is_dir() or os.name != "posix":
        raise RuntimeError("Owned process execution requires a POSIX directory")
    raw_log = Path(log_path)
    raw_log = Path(os.path.abspath(raw_log if raw_log.is_absolute() else root / raw_log))
    log_path = raw_log.resolve()
    if raw_log != log_path:
        raise RuntimeError("Process logs must not traverse a symlink")
    if not log_path.is_relative_to(root):
        raise RuntimeError("Process log must stay inside its evidence root")
    receipt_path = log_path.with_suffix(".receipt.json")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists() or receipt_path.exists() or receipt_path.is_symlink():
        raise RuntimeError("Existing process log or receipt is not overwritten: " + str(log_path))
    command = [os.fspath(x) for x in command]
    if not command or any(not isinstance(x, str) or "\x00" in x for x in command):
        raise ValueError("Command must be a nonempty sequence of argument strings")
    print("STEP72_EXECUTE " + shlex.join(command), flush=True)
    process = None
    failure = None
    cleanup = []
    started_at = _now()
    started = last_message = time.monotonic()
    with log_path.open("xb") as log:
        try:
            process = subprocess.Popen(command, cwd=root,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                start_new_session=True, bufsize=0)
            os.set_blocking(process.stdout.fileno(), False)
            eof = False
            leader_exited_at = None
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                while True:
                    now = time.monotonic()
                    code = process.poll()
                    if code is not None and leader_exited_at is None:
                        leader_exited_at = now
                    if code is not None and eof:
                        break
                    if leader_exited_at is not None and now - leader_exited_at > 2:
                        raise RuntimeError("Child exited but its process group retained the output pipe")
                    if timeout_seconds is not None and now - started >= timeout_seconds:
                        raise TimeoutError("Command exceeded " + str(timeout_seconds) + " seconds")
                    wait = min(1.0, max(0.0, HEARTBEAT_SECONDS - (now - last_message)))
                    for key, _ in selector.select(timeout=wait):
                        try:
                            chunk = os.read(key.fd, 65536)
                        except BlockingIOError:
                            continue
                        if not chunk:
                            selector.unregister(key.fileobj)
                            eof = True
                            continue
                        log.write(chunk)
                        log.flush()
                        _emit(chunk)
                        last_message = time.monotonic()
                    if time.monotonic() - last_message >= HEARTBEAT_SECONDS:
                        print("STEP72_NATIVE_RUNNING elapsed="
                              + str(round(time.monotonic() - started)) + "s", flush=True)
                        last_message = time.monotonic()
            process.wait()
            if process.returncode != 0:
                raise subprocess.CalledProcessError(process.returncode, command)
            if _group_exists(process.pid):
                raise RuntimeError("Command left an owned descendant process running")
        except BaseException as exc:
            failure = exc
        finally:
            if process is not None:
                try:
                    cleanup = _stop_group(process)
                except BaseException as exc:
                    if failure is None:
                        failure = exc
                    else:
                        failure.add_note("Process cleanup failed: " + repr(exc))
                if process.stdout is not None:
                    process.stdout.close()
            log.flush()
            os.fsync(log.fileno())
            receipt = {
                "schema": "dancemotion.step72.process.v1",
                "command": command, "cwd": str(root),
                "environment_overrides": {"PYTHONDONTWRITEBYTECODE": "1"},
                "started_at": started_at, "finished_at": _now(),
                "elapsed_seconds": time.monotonic() - started,
                "process_started": process is not None,
                "pid": process.pid if process is not None else None,
                "returncode": process.returncode if process is not None else None,
                "child_exit_observed": process is not None and process.poll() is not None,
                "cleanup_signals": cleanup,
                "log": log_path.relative_to(root).as_posix(),
                "log_bytes": log_path.stat().st_size, "log_sha256": _sha(log_path),
                "succeeded": failure is None,
                "error": None if failure is None else {
                    "type": type(failure).__name__, "message": str(failure)},
            }
            try:
                _write_json(receipt_path, receipt)
            except BaseException as exc:
                if failure is None:
                    failure = exc
                else:
                    failure.add_note("Process receipt publication failed: " + repr(exc))
    if failure is not None:
        if isinstance(failure, _RuntimeInterrupted):
            raise failure
        raise RuntimeError("Command failed; inspect " + str(receipt_path) + ": " + str(failure)) from failure
    return receipt


def execute(root, command, log_path):
    """Run one owned command with live output; retain a receipt on failure.

    A nonzero exit, interruption, or surviving descendant raises RuntimeError
    only after terminating the owned process group and waiting for its leader.
    """
    with _interrupt_guard():
        return _run_process(root, command, log_path)


def _version_info(binary, evidence_dir, label):
    binary = Path(binary).expanduser().resolve(strict=True)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError("Blender executable is not an executable file: " + str(binary))
    log = evidence_dir / ("blender_" + label + "_version.log")
    command = _run_process(evidence_dir, [str(binary), "--version"], log, timeout_seconds=30)
    raw = log.read_bytes()
    lines = raw.decode("utf-8", errors="replace").splitlines()
    version_line = lines[0].strip() if lines else ""
    build_hash = next((s.split(":", 1)[1].strip() for s in lines
                       if s.strip().startswith("build hash:")), None)
    return {"executable": str(binary), "executable_bytes": binary.stat().st_size,
            "executable_sha256": _sha(binary), "version_line": version_line,
            "build_hash": build_hash, "exact_version": version_line == "Blender " + BLENDER_VERSION,
            "version_output": raw.decode("utf-8", errors="replace"),
            "version_process": command}


def _check_archive(path):
    if path.is_symlink() or not path.is_file():
        raise RuntimeError("Runtime archive is not a regular owned cache file: " + str(path))
    size = path.stat().st_size
    with _heartbeat("archive_hash"):
        digest = _sha(path)
    if size != ARCHIVE_BYTES or digest != ARCHIVE_SHA256:
        raise RuntimeError("Existing Blender archive fails the pinned size/SHA256; retained without replacement")
    return {"path": str(path), "bytes": size, "sha256": digest,
            "download_url": ARCHIVE_URL, "published_checksum_url": CHECKSUM_URL}


def _download_archive(cache_dir):
    archive = cache_dir / ARCHIVE_NAME
    partial = cache_dir / (ARCHIVE_NAME + ".partial")
    if archive.exists() or archive.is_symlink() or partial.exists() or partial.is_symlink():
        raise RuntimeError("Runtime download destination or prior partial already exists; no retry or replacement")
    print("STEP72_DOWNLOAD_BLENDER " + ARCHIVE_URL, flush=True)
    digest = hashlib.sha256()
    total = 0
    with partial.open("xb") as out, _heartbeat("download"):
        with urllib.request.urlopen(ARCHIVE_URL, timeout=30) as response:
            if response.status != 200:
                raise RuntimeError("Blender archive request did not return HTTP 200")
            length = response.headers.get("Content-Length")
            if length is not None and int(length) != ARCHIVE_BYTES:
                raise RuntimeError("Blender archive Content-Length differs from the frozen value")
            while True:
                chunk = response.read1(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > ARCHIVE_BYTES:
                    raise RuntimeError("Blender archive exceeds the frozen size")
                out.write(chunk)
                digest.update(chunk)
        out.flush()
        os.fsync(out.fileno())
    if total != ARCHIVE_BYTES or digest.hexdigest() != ARCHIVE_SHA256:
        raise RuntimeError("Downloaded Blender archive failed its pinned size/SHA256; partial retained")
    # Hard-link publication is atomic and cannot replace a concurrent file.
    os.link(partial, archive)
    partial.unlink()
    return archive


def _member_path(name):
    p = PurePosixPath(name)
    if (not name or "\x00" in name or "\\" in name or p.is_absolute()
            or any(x in ("", ".", "..") for x in name.rstrip("/").split("/"))
            or p.parts[0] != DIST_NAME or p.as_posix() != name.rstrip("/")):
        raise RuntimeError("Unsafe or foreign runtime archive path: " + repr(name))
    return p


def _symlink_target(member, target):
    p = PurePosixPath(target)
    if not target or "\x00" in target or "\\" in target or p.is_absolute():
        raise RuntimeError("Unsafe runtime symlink target: " + repr(target))
    parts = list(member.parent.parts)
    for part in target.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if len(parts) <= 1:
                raise RuntimeError("Runtime symlink escapes its distribution")
            parts.pop()
        else:
            parts.append(part)
    if not parts or parts[0] != DIST_NAME:
        raise RuntimeError("Runtime symlink escapes its distribution")
    return PurePosixPath(*parts).as_posix()


def _scan_tar(archive):
    """Read metadata/content once, without extracting or following a link."""
    entries = {}
    with _heartbeat("validate_archive_members"), tarfile.open(archive, "r|xz") as source:
        for member in source:
            p = _member_path(member.name)
            name = p.as_posix()
            if name in entries:
                raise RuntimeError("Duplicate runtime archive member: " + name)
            row = {"mode": member.mode & 0o777}
            if member.isdir():
                row["kind"] = "directory"
            elif member.isfile():
                row.update(kind="file", bytes=member.size)
                h = hashlib.sha256()
                total = 0
                with source.extractfile(member) as stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        h.update(chunk)
                        total += len(chunk)
                if total != member.size:
                    raise RuntimeError("Truncated runtime archive member: " + name)
                row["sha256"] = h.hexdigest()
            elif member.issym():
                row.update(kind="symlink", target=member.linkname,
                           resolved_target=_symlink_target(p, member.linkname))
            elif member.islnk():
                row.update(kind="hardlink", target=_member_path(member.linkname).as_posix())
            else:
                raise RuntimeError("Special runtime archive member refused: " + name)
            entries[name] = row
    if entries.get(DIST_NAME, {}).get("kind") != "directory":
        raise RuntimeError("Runtime distribution root is missing")
    for name, row in entries.items():
        for parent in PurePosixPath(name).parents:
            if parent.as_posix() == ".":
                break
            if entries.get(parent.as_posix(), {}).get("kind") != "directory":
                raise RuntimeError("Runtime member has a missing or linked parent: " + name)
        if row["kind"] == "hardlink" and entries.get(row["target"], {}).get("kind") != "file":
            raise RuntimeError("Runtime hardlink does not name a regular archived file")
        if row["kind"] == "symlink" and row["resolved_target"] not in entries:
            raise RuntimeError("Runtime symlink target is absent from the archive")
    return entries


def _verify_tree(directory, entries):
    root = directory.parent
    actual = {directory.name}
    actual.update(p.relative_to(root).as_posix() for p in directory.rglob("*"))
    if set(entries) - actual:
        raise RuntimeError("Cached Blender tree is missing archive-listed payload; retained without replacement")
    with _heartbeat("verify_runtime_tree"):
        for name, row in entries.items():
            path = root / name
            kind = row["kind"]
            if kind == "directory":
                if path.is_symlink() or not path.is_dir():
                    raise RuntimeError("Cached runtime directory differs: " + name)
            elif kind == "symlink":
                if not path.is_symlink() or os.readlink(path) != row["target"]:
                    raise RuntimeError("Cached runtime symlink differs: " + name)
                if not path.resolve(strict=True).is_relative_to(directory):
                    raise RuntimeError("Cached runtime symlink escapes its distribution")
            else:
                expected = entries[row["target"]] if kind == "hardlink" else row
                if (path.is_symlink() or not path.is_file()
                        or not stat.S_ISREG(path.stat().st_mode)
                        or path.stat().st_size != expected["bytes"]
                        or _sha(path) != expected["sha256"]):
                    raise RuntimeError("Cached runtime file differs from its pinned archive: " + name)
                if expected["mode"] & stat.S_IXUSR and not os.access(path, os.X_OK):
                    raise RuntimeError("Cached runtime executable permission is missing: " + name)
        # A used runtime may contain derived files in addition to its unchanged
        # distribution. Record all such entries, without a filename whitelist
        # and without asserting that the whole used tree equals the archive.
        additional = {}
        for name in sorted(actual - set(entries)):
            path = root / name
            before = path.lstat()
            if stat.S_ISLNK(before.st_mode):
                target = path.resolve(strict=True)
                if not target.is_relative_to(directory):
                    raise RuntimeError("Additional runtime symlink escapes its distribution")
                additional[name] = {"kind": "symlink", "target": os.readlink(path),
                                    "resolved_target": target.relative_to(root).as_posix()}
            elif stat.S_ISDIR(before.st_mode):
                additional[name] = {"kind": "directory"}
            elif stat.S_ISREG(before.st_mode):
                digest = _sha(path)
                after = path.lstat()
                if (before.st_size, before.st_mtime_ns, before.st_ino, before.st_mode) != (
                        after.st_size, after.st_mtime_ns, after.st_ino, after.st_mode):
                    raise RuntimeError("Additional runtime file changed during hashing: " + name)
                additional[name] = {"kind": "file", "bytes": after.st_size, "sha256": digest}
            else:
                raise RuntimeError("Additional runtime entry is not a file, directory, or contained link")
    return {"schema": "dancemotion.step72.used_blender_runtime.v1",
            "observed_at": _now(), "root": str(directory),
            "archive_payload_verified": True,
            "verification_scope": "Every archive-listed payload byte and link is verified. Additional used-runtime entries are recorded separately; complete archive identity is not asserted.",
            "archive_entry_count": len(entries), "used_entry_count": len(actual),
            "additional_entries": additional}


def _publish_directory(source, destination):
    """Linux atomic rename that cannot replace an existing directory."""
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise RuntimeError("Atomic no-replace directory publication requires Linux renameat2")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(source), -100, os.fsencode(destination), 1) != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(destination))


def _cached_blender(cache_dir, evidence_dir, receipt):
    if platform.system() != "Linux" or platform.machine().lower() not in ("x86_64", "amd64"):
        raise RuntimeError("Automatic pinned runtime is Linux x64; supply an exact Blender 5.0.1 executable")
    cache_dir = Path(cache_dir).expanduser()
    if cache_dir.is_symlink():
        raise RuntimeError("Runtime cache root must not be a symlink")
    cache_dir = cache_dir.resolve()
    if cache_dir == evidence_dir or cache_dir.is_relative_to(evidence_dir) or evidence_dir.is_relative_to(cache_dir):
        raise RuntimeError("Runtime cache and experiment evidence must be separate directory trees")
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / ARCHIVE_NAME
    directory = cache_dir / DIST_NAME
    partial = cache_dir / (ARCHIVE_NAME + ".partial")
    staging = cache_dir / (DIST_NAME + ".extracting")
    if partial.exists() or partial.is_symlink() or staging.exists() or staging.is_symlink():
        raise RuntimeError("Incomplete prior Blender cache entry retained; no automatic retry")
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise RuntimeError("Existing Blender runtime cache entry is invalid")
    if directory.exists() and not archive.exists():
        raise RuntimeError("Existing Blender directory has no pinned archive to verify")
    if not archive.exists() and not archive.is_symlink():
        archive = _download_archive(cache_dir)
    receipt["archive"] = _check_archive(archive)
    entries = _scan_tar(archive)
    manifest = {"schema": "dancemotion.step72.blender_distribution.v1",
                "archive_sha256": ARCHIVE_SHA256, "entries": entries}
    manifest_path = evidence_dir / "blender_distribution.json"
    _write_json(manifest_path, manifest)
    receipt["distribution_manifest"] = {"path": manifest_path.name, "sha256": _sha(manifest_path),
                                         "entry_count": len(entries)}
    if not directory.exists():
        tar = shutil.which("tar")
        if tar is None:
            raise RuntimeError("GNU tar is required for the isolated Blender archive")
        _run_process(evidence_dir, [tar, "--version"], evidence_dir / "gnu_tar_version.log", timeout_seconds=30)
        if "GNU tar" not in (evidence_dir / "gnu_tar_version.log").read_text(errors="replace"):
            raise RuntimeError("Archive extraction requires GNU tar")
        staging.mkdir()
        _run_process(evidence_dir, [tar, "--extract", "--xz", "--file", str(archive),
                     "--directory", str(staging), "--no-same-owner"], evidence_dir / "blender_extract.log")
        used_runtime = _verify_tree(staging / DIST_NAME, entries)
        _publish_directory(staging / DIST_NAME, directory)
        staging.rmdir()
        receipt["cache_action"] = "downloaded_or_reused_archive_then_extracted"
    else:
        used_runtime = _verify_tree(directory, entries)
        receipt["cache_action"] = "verified_existing_distribution"
    used_runtime["root"] = str(directory)
    used_runtime["archive_payload_manifest_sha256"] = _sha(manifest_path)
    used_path = evidence_dir / "blender_used_runtime.json"
    _write_json(used_path, used_runtime)
    receipt["used_runtime_manifest"] = {"path": used_path.name, "sha256": _sha(used_path),
                                        "additional_entry_count": len(used_runtime["additional_entries"])}
    receipt["archive_payload_verified"] = True
    return directory / "blender"


def resolve_blender(explicit: str | None, cache_dir: Path, evidence_dir: Path) -> Path:
    """Resolve exact Blender 5.0.1 and leave actual runtime provenance.

    Explicit and PATH installations are identified by their actual executable
    hash/build output. Managed-cache source payload is checked against the
    pinned distribution; additional runtime files are recorded separately.
    Existing invalid entries are never repaired.
    The caller must put cache_dir outside the experiment archive root.
    """
    evidence_dir = Path(evidence_dir).resolve()
    evidence_dir.mkdir(parents=True, exist_ok=True)
    report_path = evidence_dir / "blender_runtime.json"
    if report_path.exists() or report_path.is_symlink():
        raise RuntimeError("Existing Blender runtime receipt is not overwritten")
    receipt = {"schema": "dancemotion.step72.blender_runtime.v1", "started_at": _now(),
               "required_version": BLENDER_VERSION, "succeeded": False,
               "archive_payload_verified": False, "attempts": []}
    failure = None
    binary = None
    with _interrupt_guard():
        try:
            if explicit is not None:
                info = _version_info(explicit, evidence_dir, "explicit")
                receipt["attempts"].append(info)
                if not info["exact_version"]:
                    raise RuntimeError("Explicit Blender must report exactly Blender 5.0.1")
                receipt["source"] = "explicit_executable"
                binary = Path(info["executable"])
            else:
                found = shutil.which("blender")
                if found is not None:
                    try:
                        info = _version_info(found, evidence_dir, "path")
                        receipt["attempts"].append(info)
                        if info["exact_version"]:
                            receipt["source"] = "path_executable"
                            binary = Path(info["executable"])
                    except _RuntimeInterrupted:
                        raise
                    except Exception as exc:
                        receipt["attempts"].append({"candidate": found, "error": str(exc)})
                if binary is None:
                    candidate = _cached_blender(cache_dir, evidence_dir, receipt)
                    info = _version_info(candidate, evidence_dir, "cache")
                    receipt["attempts"].append(info)
                    if not info["exact_version"]:
                        raise RuntimeError("Pinned Blender runtime does not report Blender 5.0.1")
                    receipt["source"] = "pinned_download_cache"
                    binary = Path(info["executable"])
            receipt["selected"] = info
            receipt["succeeded"] = True
        except BaseException as exc:
            failure = exc
            receipt["error"] = {"type": type(exc).__name__, "message": str(exc)}
        finally:
            receipt["finished_at"] = _now()
            _write_json(report_path, receipt)
    if failure is not None:
        raise RuntimeError("Blender resolution failed; inspect " + str(report_path) + ": " + str(failure)) from failure
    return binary
