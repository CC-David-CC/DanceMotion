"""Bounded local fixtures for the recovery launcher; no remote/GPU execution."""
from __future__ import annotations

from datetime import datetime, timezone
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock
import warnings
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


INSTALLER = load_module("step72_recovery_installer", ROOT / "__main__.py")
RECOVERY = load_module("step72_recovery_helper", ROOT / "recover.py")
EXPECTED_EXPERIMENT_SHA256 = "7336ea5aaabd89ed76cf103687454cfab3cb6cea987558555176321574ae5d68"


class BoundReleaseCheck(unittest.TestCase):
    """Read-only binding to the independently reviewed revision-2 release."""

    def test_bundled_experiment_is_exact_reviewed_revision_2(self):
        path = ROOT / "DanceMotion-Step72-Coverage-Comparison-r2.zip"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         EXPECTED_EXPERIMENT_SHA256)
        self.assertEqual(RECOVERY.PACKAGE_SHA256, EXPECTED_EXPERIMENT_SHA256)
        with ZipFile(path) as archive:
            self.assertEqual(hashlib.sha256(archive.read("run.py")).hexdigest(),
                             "dd516bd708acd367f4eaa46cfaebdd731b1ad3f9d8ace2d4c052822dc57ae9de")


def write_fixture_archive(path: Path, payloads: dict[str, bytes], *,
                          corrupt: str | None = None, duplicate: str | None = None):
    manifest = {name: hashlib.sha256(data).hexdigest()
                for name, data in payloads.items()}
    with ZipFile(path, "w") as archive:
        for name, data in payloads.items():
            archive.writestr(name, data + b"corruption" if name == corrupt else data)
        if duplicate is not None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                archive.writestr(duplicate, payloads[duplicate])
        archive.writestr("SHA256SUMS.json", json.dumps(manifest, sort_keys=True))


class InstallerFixtures(unittest.TestCase):
    """Tiny owned ZIPs exercise the install boundary before any launcher exec."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="step72_installer_fixture_")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.archive = self.base / "fixture.zip"
        self.destination = self.base / "installed"
        self.payloads = {"recover.py": b"# Fixture only; not executed.\n",
                         "nested/evidence.json": b'{"fixture": true}\n'}

    def test_valid_install_preserves_exact_bytes(self):
        write_fixture_archive(self.archive, self.payloads)
        installed = INSTALLER.install(self.archive, self.destination)
        self.assertEqual(installed, self.destination)
        self.assertEqual({p.relative_to(installed).as_posix()
                          for p in installed.rglob("*") if p.is_file()},
                         set(self.payloads) | {"SHA256SUMS.json"})
        for name, data in self.payloads.items():
            self.assertEqual((installed / name).read_bytes(), data)

    def test_corrupt_payload_rejected_before_output_creation(self):
        write_fixture_archive(self.archive, self.payloads, corrupt="recover.py")
        with self.assertRaises(RuntimeError):
            INSTALLER.install(self.archive, self.destination)
        self.assertFalse(self.destination.exists())

    def test_traversal_member_rejected_before_output_creation(self):
        write_fixture_archive(self.archive, {"../outside.txt": b"Fixture only."})
        with self.assertRaises(RuntimeError):
            INSTALLER.install(self.archive, self.destination)
        self.assertFalse(self.destination.exists())
        self.assertFalse((self.base / "outside.txt").exists())

    def test_duplicate_member_rejected_before_output_creation(self):
        write_fixture_archive(self.archive, self.payloads, duplicate="recover.py")
        with self.assertRaises(RuntimeError):
            INSTALLER.install(self.archive, self.destination)
        self.assertFalse(self.destination.exists())

    def test_existing_output_preserved(self):
        write_fixture_archive(self.archive, self.payloads)
        self.destination.mkdir()
        marker = self.destination / "keep.txt"
        marker.write_bytes(b"Existing user output.\n")
        with self.assertRaises(RuntimeError):
            INSTALLER.install(self.archive, self.destination)
        self.assertEqual(marker.read_bytes(), b"Existing user output.\n")
        self.assertEqual(list(self.destination.iterdir()), [marker])


class RuntimeFixtures(unittest.TestCase):
    """Owned tiny trees exercise copy invariants without running their files."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="step72_runtime_fixture_")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.runtime = self.base / "portable Blender"
        (self.runtime / "5.0/scripts").mkdir(parents=True)
        (self.runtime / "5.0/scripts/modules/bpy").mkdir(parents=True)
        (self.runtime / "5.0/python").mkdir()
        (self.runtime / "lib").mkdir()
        (self.runtime / "blender").write_bytes(b"Fixture executable; never run.\n")
        (self.runtime / "blender").chmod(0o755)
        (self.runtime / "5.0/scripts/fixture.py").write_bytes(b"# Fixture; never imported.\n")
        (self.runtime / "5.0/scripts/modules/bpy/__init__.py").write_bytes(b"# bpy path fixture; never imported.\n")
        (self.runtime / "lib/libfixture.so.1").write_bytes(b"Fixture library; never loaded.\n")
        (self.runtime / "lib/libfixture.so").symlink_to("libfixture.so.1")
        self.timestamp_ns = 1700000000123456789
        for path in self.runtime.rglob("*"):
            if path.is_file() and not path.is_symlink():
                os.utime(path, ns=(self.timestamp_ns, self.timestamp_ns))
        self.info = {"binary_path": str(self.runtime / "blender"),
                     "system_resource_path": "",
                     "local_resource_path": str(self.runtime / "5.0"),
                     "bpy_module_path": str(self.runtime / "5.0/scripts/modules/bpy/__init__.py"),
                     "python_prefix": str(self.runtime / "5.0/python"),
                     "build_hash": "fixture-build"}

    def create_archive(self):
        manifest = RECOVERY.tree_manifest(self.runtime)
        archive = self.base / "runtime.tar.gz"
        RECOVERY.make_runtime_archive(self.runtime, archive, manifest)
        return archive, manifest

    def test_discovery_uses_real_runtime_behind_launcher_link(self):
        launchers = self.base / "launchers"
        launchers.mkdir()
        launcher = launchers / "blender"
        launcher.symlink_to(self.runtime / "blender")
        info = dict(self.info, binary_path=str(launcher))
        self.assertEqual(RECOVERY.portable_root(info), self.runtime)

    def test_incomplete_or_external_resource_tree_rejected(self):
        other = self.base / "unrelated resources"
        other.mkdir()
        with self.assertRaises(RuntimeError):
            RECOVERY.portable_root(dict(self.info, local_resource_path=str(other)))
        lib = self.runtime / "lib"
        for path in lib.iterdir():
            path.unlink()
        lib.rmdir()
        with self.assertRaises(RuntimeError):
            RECOVERY.portable_root(self.info)

    def test_absent_system_directory_does_not_override_actual_contained_resources(self):
        for system in ("", str(self.base / "nonexistent system resource")):
            with self.subTest(system=system):
                self.assertEqual(RECOVERY.portable_root(dict(self.info, system_resource_path=system)),
                                 self.runtime)

    def test_external_loaded_bpy_or_python_resource_rejected(self):
        outside = self.base / "external Python"
        outside.mkdir()
        module = outside / "bpy.py"
        module.write_text("# Outside fixture; never imported.\n")
        for field, value in (("bpy_module_path", str(module)), ("python_prefix", str(outside))):
            with self.subTest(field=field), self.assertRaises(RuntimeError):
                RECOVERY.portable_root(dict(self.info, **{field: value}))

    def test_complete_transfer_preserves_content_modes_links_and_file_timestamps(self):
        archive, manifest = self.create_archive()
        stage = self.base / "stage"
        stage.mkdir()
        RECOVERY.extract_runtime(archive, stage, manifest)
        copied = stage / "blender"
        self.assertEqual(RECOVERY.tree_manifest(copied), manifest)
        self.assertTrue((copied / "lib/libfixture.so").is_symlink())
        self.assertEqual(os.readlink(copied / "lib/libfixture.so"), "libfixture.so.1")
        self.assertEqual((copied / "blender").stat().st_mode & 0o777, 0o755)
        for path in self.runtime.rglob("*"):
            if path.is_file() and not path.is_symlink():
                self.assertEqual((copied / path.relative_to(self.runtime)).stat().st_mtime_ns,
                                 path.stat().st_mtime_ns)

    def test_external_runtime_link_rejected(self):
        outside = self.base / "outside.txt"
        outside.write_bytes(b"Outside fixture tree.\n")
        (self.runtime / "lib/escape").symlink_to("../../outside.txt")
        with self.assertRaises(RuntimeError):
            RECOVERY.tree_manifest(self.runtime)

    def test_source_change_during_copy_prevents_approval(self):
        manifest = RECOVERY.tree_manifest(self.runtime)
        path = self.runtime / "lib/libfixture.so.1"
        path.write_bytes(b"Changed fixture library.\n")
        with self.assertRaises((RuntimeError, OSError)):
            RECOVERY.make_runtime_archive(self.runtime, self.base / "unapproved.tar.gz", manifest)

    def test_existing_runtime_preserved(self):
        archive, manifest = self.create_archive()
        stage = self.base / "stage"
        (stage / "blender").mkdir(parents=True)
        marker = stage / "blender/keep.txt"
        marker.write_bytes(b"Keep this earlier fixture runtime.\n")
        with self.assertRaises(RuntimeError):
            RECOVERY.extract_runtime(archive, stage, manifest)
        self.assertEqual(marker.read_bytes(), b"Keep this earlier fixture runtime.\n")
        self.assertEqual(list(marker.parent.iterdir()), [marker])

    def test_archive_content_change_rejected(self):
        archive, manifest = self.create_archive()
        changed = self.base / "changed.tar.gz"
        with tarfile.open(archive, "r:gz") as source, tarfile.open(changed, "w:gz") as target:
            for member in source.getmembers():
                if member.isfile():
                    data = source.extractfile(member).read()
                    if member.name == "blender/lib/libfixture.so.1":
                        data = b"X" + data[1:]
                    target.addfile(member, io.BytesIO(data))
                else:
                    target.addfile(member)
        stage = self.base / "stage"
        stage.mkdir()
        with self.assertRaises(RuntimeError):
            RECOVERY.extract_runtime(changed, stage, manifest)

    def test_transfer_binding_rejected_before_native_or_extraction(self):
        stage = self.base / "stage"
        stage.mkdir()
        (stage / "transfer.json").write_text("{}\n")
        with mock.patch.object(RECOVERY, "native_info") as native:
            with self.assertRaises(RuntimeError):
                RECOVERY.remote_prepare(stage, "0" * 64)
            native.assert_not_called()
        self.assertFalse((stage / "blender").exists())

    def test_complete_remote_prepare_with_native_query_fixture(self):
        manifest = RECOVERY.tree_manifest(self.runtime)
        stage = self.base / "stage"
        stage.mkdir()
        RECOVERY.make_runtime_archive(self.runtime, stage / "blender_runtime.tar.gz", manifest)
        RECOVERY.write_json(stage / "runtime_manifest.json", manifest)
        (stage / "recover.py").write_bytes(b"# Fixture transfer; never executed.\n")
        package = stage / RECOVERY.PACKAGE_NAME
        package.write_bytes(b"Fixture package; never executed.\n")
        package_sha = RECOVERY.sha(package)
        names = ("recover.py", RECOVERY.PACKAGE_NAME, "runtime_manifest.json", "blender_runtime.tar.gz")
        RECOVERY.write_json(stage / "transfer.json", {
            "files_sha256": {name: RECOVERY.sha(stage / name) for name in names},
            "source_native": self.info})
        native_info = dict(self.info, binary_path=str(stage / "blender/blender"),
                           local_resource_path=str(stage / "blender/5.0"),
                           bpy_module_path=str(stage / "blender/5.0/scripts/modules/bpy/__init__.py"),
                           python_prefix=str(stage / "blender/5.0/python"))
        with mock.patch.object(RECOVERY, "PACKAGE_SHA256", package_sha), \
                mock.patch.object(RECOVERY, "native_info", return_value=native_info) as native:
            RECOVERY.remote_prepare(stage, RECOVERY.sha(stage / "transfer.json"))
            native.assert_called_once()
        receipt = RECOVERY.read_json(stage / "remote_preparation.json")
        self.assertEqual(receipt["status"], "COPIED_RUNTIME_AND_NATIVE_STARTUP_VERIFIED")
        self.assertFalse(receipt["graphics_probe_executed"])
        self.assertFalse(receipt["scientific_capture_or_training_executed"])
        self.assertEqual(RECOVERY.tree_manifest(stage / "blender"), manifest)

    def run_orchestration_fixture(self, *, preparation_error=None, preparation_copy_error=None,
                                  launch_error=None, return_error=None, run_exit=7):
        """Mock every process/host boundary; retain real local state/receipt writes."""
        bundle = self.base / "bundle"
        bundle.mkdir()
        (bundle / "recover.py").write_bytes(b"# Fixture transfer; never executed.\n")
        package = bundle / RECOVERY.PACKAGE_NAME
        package.write_bytes(b"Fixture package; never executed.\n")
        package_sha = RECOVERY.sha(package)
        profile = {"user_root": str(self.base / "remote home"),
                   "system": "Linux", "machine": "x86_64"}

        def native(binary, log):
            Path(log).write_text("Native process fixture; no Blender execution.\n")
            return self.info

        def remote_python(code, *args, **kwargs):
            return subprocess.CompletedProcess([], 0, stdout=RECOVERY.MARKER + json.dumps(profile))

        def command(args, **kwargs):
            if args[:2] == ["ssh", "-T"] and preparation_error:
                raise RuntimeError(preparation_error)
            if args[:2] == ["ssh", "-t"]:
                if launch_error:
                    raise RuntimeError(launch_error)
                return subprocess.CompletedProcess(args, run_exit)
            return subprocess.CompletedProcess(args, 0)

        def collect_preparation(remote_stage, state):
            if preparation_copy_error:
                raise RuntimeError(preparation_copy_error)
            name = "remote_preparation_failure.json" if preparation_error else "remote_preparation.json"
            RECOVERY.write_json(state / name, {"fixture_only": True, "error": preparation_error})
            (state / "remote_native.log").write_text("Remote process fixture; not executed.\n")

        def collect_return(remote_stage, remote_run, destination, source_package):
            if return_error:
                raise RuntimeError(return_error)
            destination.mkdir(parents=True, exist_ok=False)
            receipts = [{"fixture_only": True, "no_actual_archive_or_verifier_process": True}]
            RECOVERY.write_json(destination / "return_verification.json", {"archives": receipts})
            return receipts

        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(RECOVERY, "__file__", str(bundle / "recover.py")))
            stack.enter_context(mock.patch.object(RECOVERY, "PACKAGE_SHA256", package_sha))
            stack.enter_context(mock.patch.object(RECOVERY.Path, "home", return_value=self.base / "local home"))
            stack.enter_context(mock.patch.object(RECOVERY.shutil, "which", return_value=str(self.runtime / "blender")))
            stack.enter_context(mock.patch.object(RECOVERY, "native_info", side_effect=native))
            commands = stack.enter_context(mock.patch.object(RECOVERY, "command", side_effect=command))
            remote = stack.enter_context(mock.patch.object(RECOVERY, "remote_python", side_effect=remote_python))
            preparation = stack.enter_context(mock.patch.object(RECOVERY, "collect_preparation", side_effect=collect_preparation))
            returns = stack.enter_context(mock.patch.object(RECOVERY, "collect_return", side_effect=collect_return))
            manual = stack.enter_context(mock.patch.object(RECOVERY, "manual_commands"))
            stack.enter_context(mock.patch.object(RECOVERY.subprocess, "run",
                                                  side_effect=AssertionError("Unexpected real subprocess")))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
            code = RECOVERY.local_main()
        state = bundle / "state"
        return {"code": code, "state": state,
                "report": RECOVERY.read_json(state / "recovery_result.json"),
                "preparation": preparation, "returns": returns, "commands": commands,
                "remote": remote, "manual": manual}

    def test_nonzero_experiment_still_collects_and_records_return(self):
        outcome = self.run_orchestration_fixture(run_exit=7)
        self.assertEqual(outcome["code"], 1)
        self.assertEqual(outcome["report"]["experiment_exit_code"], 7)
        self.assertTrue(outcome["report"]["experiment_launch_attempted"])
        self.assertIsNone(outcome["report"]["error"])
        self.assertTrue(outcome["report"]["verified_return_archives"][0]["fixture_only"])
        outcome["preparation"].assert_called_once()
        outcome["returns"].assert_called_once()

    def test_preparation_failure_still_collects_its_diagnostics(self):
        outcome = self.run_orchestration_fixture(preparation_error="fixture primary preparation failure")
        self.assertEqual(outcome["code"], 1)
        self.assertFalse(outcome["report"]["experiment_launch_attempted"])
        self.assertEqual(outcome["report"]["error"]["message"], "fixture primary preparation failure")
        outcome["preparation"].assert_called_once()
        outcome["returns"].assert_not_called()
        with ZipFile(outcome["state"] / "step72_recovery_evidence.zip") as archive:
            self.assertIn("local/remote_preparation_failure.json", archive.namelist())
            self.assertIn("local/remote_native.log", archive.namelist())

    def test_preparation_copy_error_does_not_replace_primary_error(self):
        outcome = self.run_orchestration_fixture(
            preparation_error="fixture primary preparation failure",
            preparation_copy_error="fixture secondary preparation copy failure")
        self.assertEqual(outcome["report"]["error"]["message"], "fixture primary preparation failure")
        secondary = RECOVERY.read_json(outcome["state"] / "preparation_copy_failure.json")
        self.assertEqual(secondary["message"], "fixture secondary preparation copy failure")
        outcome["returns"].assert_not_called()

    def test_return_copy_error_does_not_replace_primary_error(self):
        outcome = self.run_orchestration_fixture(
            launch_error="fixture primary launch disconnect",
            return_error="fixture secondary archive copy failure")
        self.assertEqual(outcome["report"]["error"]["message"], "fixture primary launch disconnect")
        secondary = RECOVERY.read_json(outcome["state"] / "return_copy_failure.json")
        self.assertEqual(secondary["message"], "fixture secondary archive copy failure")
        outcome["returns"].assert_called_once()
        outcome["manual"].assert_called_once()

    def test_remote_preflight_preserves_existing_run_runtime_archives_and_sidecars(self):
        outcome = self.run_orchestration_fixture()
        create_code = outcome["remote"].call_args_list[1].args[0]
        blockers = ("runtime", "run", "_full.zip", "_failure_full.zip",
                    "_full.zip.sha256", "_failure_full.zip.sha256")
        for index, blocker in enumerate(blockers):
            with self.subTest(blocker=blocker):
                base = self.base / ("preflight" + str(index))
                base.mkdir()
                stage = base / "stage"
                run = base / "runs/fixture_run"
                run.parent.mkdir()
                path = stage if blocker == "runtime" else run if blocker == "run" else run.with_name(run.name + blocker)
                if blocker in ("runtime", "run"):
                    path.mkdir()
                    marker = path / "keep.txt"
                else:
                    marker = path
                marker.write_bytes(b"Preserve earlier fixture output.\n")
                with mock.patch.object(sys, "argv", ["fixture", str(stage), str(run)]):
                    with self.assertRaises(RuntimeError):
                        exec(compile(create_code, "<owned remote-preflight fixture>", "exec"), {})
                self.assertEqual(marker.read_bytes(), b"Preserve earlier fixture output.\n")
                if blocker != "runtime":
                    self.assertFalse(stage.exists())


class ReturnFixtures(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="step72_return_fixture_")
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)

    @staticmethod
    def copy_fixture(source, destination):
        with Path(destination).open("xb") as stream:
            stream.write(Path(source).read_bytes())

    def test_real_collector_includes_preparation_failure_receipt_and_log(self):
        remote_stage = self.base / "remote stage"
        state = self.base / "local state"
        remote_stage.mkdir()
        state.mkdir()
        names = ["remote_preparation_failure.json", "remote_native.log"]
        for name in names:
            (remote_stage / name).write_text("Fixture remote preparation evidence.\n")
        query = subprocess.CompletedProcess([], 0, stdout=RECOVERY.MARKER + json.dumps(names))
        with mock.patch.object(RECOVERY, "remote_python", return_value=query), \
                mock.patch.object(RECOVERY, "copy_from_remote", side_effect=self.copy_fixture):
            RECOVERY.collect_preparation(remote_stage, state)
        for name in names:
            self.assertEqual((state / name).read_bytes(), (remote_stage / name).read_bytes())

    def test_return_hash_mismatch_retains_bytes_without_approval(self):
        remote_run = self.base / "remote/fixture_run"
        remote_run.parent.mkdir()
        archive_name = RECOVERY.RUN_NAME + "_failure_full.zip"
        source = remote_run.parent / archive_name
        source.write_bytes(b"Fixture bytes; not a scientific ZIP.\n")
        (remote_run.parent / (archive_name + ".sha256")).write_text("0" * 64 + "  " + archive_name + "\n")
        names = [archive_name, archive_name + ".sha256"]
        query = subprocess.CompletedProcess([], 0, stdout=RECOVERY.MARKER + json.dumps(names))
        destination = self.base / "return"
        with mock.patch.object(RECOVERY, "remote_python", return_value=query), \
                mock.patch.object(RECOVERY, "copy_from_remote", side_effect=self.copy_fixture), \
                mock.patch.object(RECOVERY, "command") as verifier:
            with self.assertRaises(RuntimeError):
                RECOVERY.collect_return(self.base / "stage", remote_run, destination,
                                        self.base / RECOVERY.PACKAGE_NAME)
            verifier.assert_not_called()
        self.assertEqual((destination / archive_name).read_bytes(), source.read_bytes())
        self.assertFalse((destination / "return_verification.json").exists())


class CommandBoundaryFixtures(unittest.TestCase):
    def test_manual_copy_is_gated_by_fresh_directory_and_verifies_all_archive_names(self):
        with tempfile.TemporaryDirectory(prefix="step72_manual_fixture_") as directory:
            base = Path(directory)
            stage = base / "remote stage"
            run = base / "remote runs" / RECOVERY.RUN_NAME
            local = base / "local returns"
            output = io.StringIO()
            with contextlib.redirect_stdout(output), mock.patch.object(RECOVERY, "command") as command:
                RECOVERY.manual_commands(stage, run, local)
                command.assert_not_called()
            block = output.getvalue().split("STEP72_RECOVERY_MANUAL_COPY_AND_VERIFY ", 1)[1].strip()
            argv = shlex.split(block)
            fresh = local / "manual_return"
            self.assertEqual(argv[:3], ["bash", "-e", "-c"])
            self.assertEqual(argv[5:7], [str(local), str(fresh)])

            # Run the actual shell block with fixture functions replacing every
            # transfer/checksum/Python boundary. No SSH, SCP, or ZIP verifier runs.
            calls = base / "fixture_calls.txt"
            functions = base / "fixture_functions.sh"
            functions.write_text('''scp() {
  printf 'scp\\n' >> "$STEP72_FIXTURE_CALLS"
  for suffix in _full.zip _failure_full.zip _manual_full.zip; do
    printf 'Synthetic archive fixture.\\n' > "$3/$STEP72_FIXTURE_RUN$suffix"
  done
  printf 'Synthetic sidecar fixture.\\n' > "$3/${STEP72_FIXTURE_RUN}_full.zip.sha256"
}
sha256sum() { printf 'sha256sum\\n' >> "$STEP72_FIXTURE_CALLS"; }
python3() { printf 'verify %s\\n' "$4" >> "$STEP72_FIXTURE_CALLS"; }
''')
            environment = {"PATH": "/usr/bin:/bin", "BASH_ENV": str(functions),
                           "STEP72_FIXTURE_CALLS": str(calls), "STEP72_FIXTURE_RUN": RECOVERY.RUN_NAME}
            first = subprocess.run(argv, env=environment, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            recorded = calls.read_text().splitlines()
            self.assertEqual(recorded.count("scp"), 1)
            self.assertEqual(recorded.count("sha256sum"), 1)
            expected = {"verify " + str(fresh / (RECOVERY.RUN_NAME + suffix))
                        for suffix in ("_full.zip", "_failure_full.zip", "_manual_full.zip")}
            self.assertEqual({line for line in recorded if line.startswith("verify ")}, expected)
            old_bytes = {path.name: path.read_bytes() for path in fresh.iterdir()}
            second = subprocess.run(argv, env=environment, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(calls.read_text().splitlines(), recorded)
            self.assertEqual({path.name: path.read_bytes() for path in fresh.iterdir()}, old_bytes)

    def test_remote_command_keeps_each_argument_boundary(self):
        code = "print('fixture only')\n"
        args = ["/home/fixture user/quoted 'path'", "literal $value and `characters`"]
        completed = subprocess.CompletedProcess([], 0, stdout="fixture")
        with mock.patch.object(RECOVERY.subprocess, "run", return_value=completed) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            RECOVERY.remote_python(code, *args)
        argv = run.call_args.args[0]
        self.assertEqual(argv[:3], ["ssh", "-T", RECOVERY.HOST])
        self.assertEqual(shlex.split(argv[3]), ["python3", "-c", code, *args])
        self.assertFalse(run.call_args.kwargs.get("shell", False))

    def test_wrong_experiment_rejected_before_state_or_remote_activity(self):
        with tempfile.TemporaryDirectory(prefix="step72_binding_fixture_") as directory:
            bundle = Path(directory)
            (bundle / RECOVERY.PACKAGE_NAME).write_bytes(b"Wrong package fixture.\n")
            with mock.patch.object(RECOVERY, "__file__", str(bundle / "recover.py")), \
                    mock.patch.object(RECOVERY, "native_info") as native, \
                    mock.patch.object(RECOVERY, "command") as command:
                with self.assertRaises(RuntimeError):
                    RECOVERY.local_main()
                native.assert_not_called()
                command.assert_not_called()
            self.assertFalse((bundle / "state").exists())


class EvidenceResult(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.checks = []

    def addSuccess(self, test):
        super().addSuccess(test)
        self.checks.append({"test": test.id().split(".", 1)[-1], "passed": True})

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.checks.append({"test": test.id().split(".", 1)[-1], "passed": False})

    def addError(self, test, err):
        super().addError(test, err)
        self.checks.append({"test": test.id().split(".", 1)[-1], "passed": False})

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            self.checks.append({"test": subtest.id().split(".", 1)[-1], "passed": False})


def main() -> int:
    source_names = ("__main__.py", "recover.py", "tests/test_recovery.py")
    source_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                     for name in source_names}
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    output = io.StringIO()
    result = unittest.TextTestRunner(stream=output, verbosity=2,
                                    resultclass=EvidenceResult).run(suite)
    print(output.getvalue(), end="")
    source_unchanged = all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected
                           for name, expected in source_hashes.items())
    successful = result.wasSuccessful() and source_unchanged
    report = {
        "schema": "dancemotion.step72.offline_recovery_checks.v1",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "LOCAL_RECOVERY_FIXTURES_PASSED" if successful else "FIXTURE_CHECKS_FAILED",
        "all_checks_passed": successful,
        "tests_run": result.testsRun,
        "fixture_checks": result.checks,
        "source_sha256": source_hashes,
        "source_unchanged_during_checks": source_unchanged,
        "bound_experiment_zip_sha256": EXPECTED_EXPERIMENT_SHA256,
        "limitations": [
            "The real bundled revision-2 ZIP and corrected run.py hashes were checked read-only.",
            "Runtime trees, native-query records, process outcomes, and return receipts in the fixture tests are explicitly synthetic.",
            "The orchestration tests replace every process/host boundary and use a guard against an unexpected real subprocess.",
            "The manual shell block runs only in an owned temporary directory with synthetic scp, sha256sum, and python3 shell functions; no real transfer or verifier executes.",
            "These checks do not establish the portability of codiserver's current installation, successful network transfer, accelerated graphics, learning benefit, or an actual Step72 result.",
            "Real verification of the user's returned failure ZIP is recorded separately in evidence/failure_audit.json.",
        ],
        "scope": {
            "runtime_and_orchestration_checks_use_controlled_local_fixtures": True,
            "real_release_integrity_checked_read_only": True,
            "actual_ssh_or_scp_executed": False,
            "codiserver_accessed": False,
            "llm_60_accessed": False,
            "blender_or_bpy_executed": False,
            "native_or_gpu_experiment_executed": False,
            "actual_scientific_return_verifier_process_executed": False,
            "manual_fallback_shell_executed_with_fixture_functions": True,
            "external_network_used": False,
            "recovery_helper_review_complete": successful,
        },
    }
    path = ROOT / "evidence/recovery_checks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0 if successful else 1


if __name__ == "__main__":
    raise SystemExit(main())
