"""File-boundary and failure tests; no Blender execution or physical evidence.

The default suite uses only the standard library and temporary fixtures.
Set DANCEMOTION_REFERENCE_PROJECT to an existing project to additionally check
the hash-matched schedule interface and native scripts' argparse help paths.
Those optional checks still do not launch Blender or render an image.
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import dm63_io
import run as workflow


HERE = Path(__file__).resolve().parent


def raw_hash(data):
    return hashlib.sha256(data).hexdigest()


class TemporaryProject(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "project"
        self.root.mkdir()
        for directory in ("data", "renders", "scenes"):
            (self.root / directory).mkdir()

    def put(self, relative, data):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def link(self, target, link, *, directory=False):
        try:
            link.symlink_to(target, target_is_directory=directory)
        except (OSError, NotImplementedError) as error:
            self.skipTest("This filesystem cannot create the test symlink: " + str(error))


class FileBoundaryTests(TemporaryProject):
    def test_publish_never_overwrites_existing_bytes(self):
        path = self.put("data/accepted.bin", b"accepted bytes\x00")
        with self.assertRaises(FileExistsError):
            dm63_io.publish(path, b"replacement")
        self.assertEqual(path.read_bytes(), b"accepted bytes\x00")

    def test_project_relative_paths_reject_escape_and_ambiguity(self):
        for relative in ("", ".", "..", "/tmp/escape", "../escape", "data/../escape",
                         "data/./file", "data//file", "data/file/", "data\\file", "data/\x00file"):
            with self.subTest(relative=repr(relative)), self.assertRaises(ValueError):
                dm63_io.safe(self.root, relative, exists=False)
        expected = self.root / "data" / "ordinary.json"
        self.assertEqual(dm63_io.safe(self.root, "data/ordinary.json", exists=False), expected)

    def test_existing_and_dangling_symlink_components_are_rejected(self):
        outside = self.base / "outside"
        outside.mkdir()
        (outside / "secret.bin").write_bytes(b"private fixture")
        self.link(outside, self.root / "alias", directory=True)
        self.link(outside / "missing", self.root / "dangling")
        for relative in ("alias/secret.bin", "alias/new.bin", "dangling"):
            with self.subTest(relative=relative), self.assertRaises(ValueError):
                dm63_io.safe(self.root, relative, exists=False)
        self.assertEqual((outside / "secret.bin").read_bytes(), b"private fixture")

    def test_output_guard_preserves_existing_step_and_refuses_symlink_parent(self):
        output = self.root / workflow.WORK
        output.mkdir()
        marker = output / "partial.log"
        marker.write_bytes(b"keep partial evidence")
        with self.assertRaisesRegex(ValueError, "already exists"):
            workflow.guard_outputs(self.root)
        self.assertEqual(marker.read_bytes(), b"keep partial evidence")
        marker.unlink()
        output.rmdir()
        (self.root / "scenes").rmdir()
        outside = self.base / "outside-scenes"
        outside.mkdir()
        self.link(outside, self.root / "scenes", directory=True)
        with self.assertRaisesRegex(ValueError, "Symlink refused"):
            workflow.guard_outputs(self.root)
        self.assertEqual(list(outside.iterdir()), [])

    def test_changed_input_is_refused_without_modification(self):
        original = b'{"accepted":true}\n'
        path = self.put("data/source.json", original)
        binding = {"data/source.json": raw_hash(original)}
        dm63_io.recheck(self.root, binding)
        changed = b'{"accepted":false}\n'
        path.write_bytes(changed)
        with self.assertRaisesRegex(ValueError, "Input changed"):
            dm63_io.recheck(self.root, binding)
        self.assertEqual(path.read_bytes(), changed)

    def test_json_does_not_accept_ambiguous_or_nonfinite_values(self):
        for raw in (b'{"frame":1,"frame":2}', b'{"value":NaN}', b'{"value":Infinity}',
                    b'{"value":1e999}'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                dm63_io.strict_json(raw)

    def test_recipe_edit_and_added_package_file_are_detected(self):
        directory = self.root / "package"
        directory.mkdir()
        recipe = directory / "checkpoint.json"
        recipe.write_bytes(b'{"selected_count_per_case":6}\n')
        manifest = {"checkpoint.json": raw_hash(recipe.read_bytes())}
        (directory / "SHA256SUMS.json").write_bytes(dm63_io.encoded(manifest))
        self.assertEqual(dm63_io.package_check(directory), manifest)
        recipe.write_bytes(b'{"selected_count_per_case":60}\n')
        with self.assertRaisesRegex(ValueError, "Input changed"):
            dm63_io.package_check(directory)
        recipe.write_bytes(b'{"selected_count_per_case":6}\n')
        (directory / "unexpected.py").write_bytes(b"pass\n")
        with self.assertRaisesRegex(ValueError, "inventory changed"):
            dm63_io.package_check(directory)


class ReturnArchiveTests(TemporaryProject):
    def test_payload_inventory_and_hashes_bind_exact_returned_bytes(self):
        payload = {"data/observations.json": b'{"available":true}\n',
                   "renders/raw.bin": bytes(range(256))}
        for name, raw in payload.items():
            self.put(name, raw)
        previous = {"data/old_recording.gz": "a" * 64}
        archive = dm63_io.create_return(
            self.root, "data/return.zip", list(payload) + ["renders/raw.bin"],
            prior_files=previous, scope="Constructed archive test only.")
        with ZipFile(archive) as opened:
            self.assertEqual(len(opened.namelist()), len(payload) + 1)
            self.assertEqual(set(opened.namelist()), set(payload) | {"return_manifest.json"})
            manifest = json.loads(opened.read("return_manifest.json"))
            self.assertEqual(manifest["files"], {key: raw_hash(raw) for key, raw in payload.items()})
            self.assertEqual(manifest["prior_files_referenced_not_duplicated"], previous)
            for name, raw in payload.items():
                self.assertEqual(opened.read(name), raw)
            self.assertIsNone(opened.testzip())

    def test_existing_return_and_payload_are_preserved(self):
        output = self.put("data/return.zip", b"keep existing return")
        payload = self.put("data/result.json", b"{}\n")
        with self.assertRaises(FileExistsError):
            dm63_io.create_return(self.root, "data/return.zip", ["data/result.json"],
                                 prior_files={}, scope="Test")
        self.assertEqual(output.read_bytes(), b"keep existing return")
        self.assertEqual(payload.read_bytes(), b"{}\n")

    def test_missing_reserved_or_symlink_payload_is_refused(self):
        for paths in (["data/missing.json"], ["return_manifest.json"]):
            with self.subTest(paths=paths), self.assertRaises(ValueError):
                dm63_io.create_return(self.root, "data/return.zip", paths, prior_files={}, scope="Test")
            self.assertFalse((self.root / "data/return.zip").exists())
        external = self.base / "outside.bin"
        external.write_bytes(b"must not be copied")
        self.link(external, self.root / "data/alias.bin")
        with self.assertRaisesRegex(ValueError, "Symlink refused"):
            dm63_io.create_return(self.root, "data/return.zip", ["data/alias.bin"],
                                 prior_files={}, scope="Test")
        self.assertFalse((self.root / "data/return.zip").exists())

    def test_return_target_cannot_escape_through_symlink(self):
        self.put("data/result.json", b"{}\n")
        external = self.base / "outside"
        external.mkdir()
        self.link(external, self.root / "alias", directory=True)
        with self.assertRaisesRegex(ValueError, "Symlink refused"):
            dm63_io.create_return(self.root, "alias/return.zip", ["data/result.json"],
                                 prior_files={}, scope="Test")
        self.assertFalse((external / "return.zip").exists())

    def test_payload_change_during_packaging_prevents_success(self):
        source = self.put("data/result.bin", b"initial bytes")
        original_write = ZipFile.write

        def concurrent_change(archive, filename, *args, **kwargs):
            if Path(filename) == source:
                source.write_bytes(b"changed before archive read")
            return original_write(archive, filename, *args, **kwargs)

        with patch.object(ZipFile, "write", concurrent_change):
            with self.assertRaisesRegex(ValueError, "Return file differs"):
                dm63_io.create_return(self.root, "data/return.zip", ["data/result.bin"],
                                     prior_files={}, scope="Test concurrent mutation")
        self.assertEqual(source.read_bytes(), b"changed before archive read")


class RealCommandAndFailureTests(TemporaryProject):
    def run_fixture(self, *, change_input):
        directory = self.root / "tools/pose_step63"
        directory.mkdir(parents=True)
        for name in ("run.py", "dm63_io.py", "dm63_selection.py", "dm63_review.py"):
            shutil.copyfile(HERE / name, directory / name)
        inputs = {
            "data/accepted.json": b'{"accepted":true}\n',
            "data/framing_step62/report.json": dm63_io.encoded({"status": "PARTIAL_EMPTY_VIEW_SMOKE_VERIFIED"}),
            "data/occlusion_step61/report.json": dm63_io.encoded({"status": "CROSS_PERSON_OCCLUSION_SEQUENCE_VERIFIED"}),
        }
        for name, raw in inputs.items():
            self.put(name, raw)
        checkpoint = {"cases": [{"name": "left"}, {"name": "right"}],
                      "files": {name: raw_hash(raw) for name, raw in inputs.items()}}
        (directory / "checkpoint.json").write_bytes(dm63_io.encoded(checkpoint))
        manifest = {path.name: raw_hash(path.read_bytes()) for path in directory.iterdir()}
        (directory / "SHA256SUMS.json").write_bytes(dm63_io.encoded(manifest))
        if change_input:
            self.put("data/accepted.json", b'{"changed":true}\n')
        # An empty PATH makes the missing-dependency branch deterministic;
        # subprocess uses the absolute running Python path, not a fake Blender.
        empty_path = self.base / "empty-path"
        empty_path.mkdir()
        env = dict(os.environ, PATH=str(empty_path), PYTHONDONTWRITEBYTECODE="1")
        result = subprocess.run([sys.executable, "-B", str(directory / "run.py"),
                                 "--project", str(self.root)], cwd=self.root, env=env,
                                capture_output=True, text=True, timeout=30)
        return result, checkpoint, directory, env

    def inspect_failure(self, result, checkpoint):
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("STEP63_FAILED_RETURN_PACKAGE_CREATED", result.stdout)
        self.assertNotIn(workflow.STATUS, result.stdout)
        archive = self.root / workflow.FAILURE_RETURN
        with ZipFile(archive) as opened:
            manifest = json.loads(opened.read("return_manifest.json"))
            self.assertEqual(set(opened.namelist()), set(manifest["files"]) | {"return_manifest.json"})
            for name, expected in manifest["files"].items():
                self.assertEqual(raw_hash(opened.read(name)), expected)
            failure = json.loads(opened.read(workflow.WORK + "/failure.json"))
        self.assertEqual(failure["status"], "STEP63_FAILED")
        self.assertTrue(failure["partial_outputs_preserved"])
        self.assertFalse(failure["automatic_retry"])
        self.assertEqual(failure["commands_completed"], [])
        self.assertEqual(manifest["prior_files_referenced_not_duplicated"], checkpoint["files"])
        self.assertFalse((self.root / workflow.RETURN).exists())
        self.assertEqual(list((self.root / "scenes").iterdir()), [])
        return archive, failure

    def test_real_preflight_changed_input_produces_hash_bound_failure_return(self):
        result, checkpoint, directory, env = self.run_fixture(change_input=True)
        archive, failure = self.inspect_failure(result, checkpoint)
        self.assertIn("Input changed", failure["error"])
        self.assertEqual((self.root / "data/accepted.json").read_bytes(), b'{"changed":true}\n')
        before = raw_hash(archive.read_bytes())
        retry = subprocess.run([sys.executable, "-B", str(directory / "run.py"),
                                "--project", str(self.root)], cwd=self.root, env=env,
                               capture_output=True, text=True, timeout=30)
        self.assertNotEqual(retry.returncode, 0)
        self.assertIn("output already exists", retry.stderr)
        self.assertEqual(raw_hash(archive.read_bytes()), before)

    def test_missing_blender_is_reported_without_installing_or_rendering(self):
        result, checkpoint, _, _ = self.run_fixture(change_input=False)
        _, failure = self.inspect_failure(result, checkpoint)
        self.assertIn("Blender is not on PATH", failure["error"])
        self.assertEqual((self.root / "data/accepted.json").read_bytes(), b'{"accepted":true}\n')

    def test_real_successful_python_command_receipt_matches_preserved_log(self):
        path = self.root / "data/command.log"
        with redirect_stdout(io.StringIO()):
            receipt = workflow.execute(self.root, [sys.executable, "-B", "-c",
                                        "print('CONSTRUCTED_COMMAND_ONLY')"], path)
        self.assertEqual(receipt["returncode"], 0)
        self.assertEqual(path.read_bytes(), b"CONSTRUCTED_COMMAND_ONLY\n")
        self.assertEqual(receipt["log_sha256"], raw_hash(path.read_bytes()))
        self.assertGreaterEqual(receipt["elapsed_seconds"], 0)

    def test_real_failed_python_command_preserves_stdout_and_failure_code(self):
        path = self.root / "data/failed-command.log"
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(ValueError, "code 7"):
            workflow.execute(self.root, [sys.executable, "-B", "-c",
                             "import sys; print('partial diagnostic'); sys.exit(7)"], path)
        self.assertEqual(path.read_bytes(), b"partial diagnostic\n")

    @unittest.skipUnless(os.name == "posix" and hasattr(os, "killpg"), "Linux/POSIX process ownership test")
    def test_keyboard_interrupt_stops_own_child_before_returning(self):
        path = self.root / "data/cancelled-command.log"
        child_ids = []

        def interrupt_after_child_output(message, *args, **kwargs):
            if str(message).startswith("CHILD_PID="):
                child_ids.append(int(str(message).strip().split("=", 1)[1]))
                raise KeyboardInterrupt

        try:
            with patch.object(workflow, "print", interrupt_after_child_output, create=True):
                with self.assertRaises(KeyboardInterrupt):
                    workflow.execute(self.root, [sys.executable, "-B", "-c",
                                     "import os,time; print('CHILD_PID='+str(os.getpid()), flush=True); time.sleep(30)"],
                                     path)
            self.assertEqual(len(child_ids), 1)
            self.assertEqual(path.read_bytes(), ("CHILD_PID=" + str(child_ids[0]) + "\n").encode())
            with self.assertRaises(ProcessLookupError):
                os.kill(child_ids[0], 0)
        finally:
            # Only reap or stop a child this test still owns if the assertion
            # fails; a reused/unrelated PID must never become a cleanup target.
            for child_id in child_ids:
                try:
                    waited, _ = os.waitpid(child_id, os.WNOHANG)
                except ChildProcessError:
                    continue
                if waited == 0:
                    os.kill(child_id, signal.SIGKILL)
                    os.waitpid(child_id, 0)


class InstalledInterfaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = os.environ.get("DANCEMOTION_REFERENCE_PROJECT")
        if not root:
            raise unittest.SkipTest("Optional actual-source checks need DANCEMOTION_REFERENCE_PROJECT")
        cls.root = Path(root).expanduser().resolve()
        cls.expected = json.loads((HERE / "checkpoint.json").read_text())["files"]
        relative = "tools/capture_step40/capture_schedule.py"
        path = cls.root / relative
        if raw_hash(path.read_bytes()) != cls.expected[relative]:
            raise AssertionError("Reference capture_schedule does not match the accepted checkpoint")
        spec = importlib.util.spec_from_file_location("_dm63_reference_schedule_test", path)
        cls.schedule = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.schedule)

    def test_actual_sparse_work_request_keeps_original_time_without_video_claim(self):
        frames = [1, 11, 42, 301, 777, 1401]
        request = {"schema": self.schedule.WORK_REQUEST_SCHEMA,
                   "source_manifest": "data/physics_step63_left.json", "source_sha256": "a" * 64,
                   "source_fps": 100, "source_frames": frames, "presentation_fps": None,
                   "camera_order": ["room_NE", "room_NW", "room_SW", "room_SE"]}
        self.assertEqual(self.schedule.validate_request(request), request)
        selected = [{"frame": frame, "time_seconds": (frame - 1) / 100} for frame in frames]
        built = self.schedule.build_schedule(selected, 100, camera_order=request["camera_order"])
        self.assertEqual(built["image_count"], 24)
        self.assertEqual([row["source_frame"] for row in built["samples"]], frames)
        self.assertIsNone(built["presentation_fps"])
        self.assertIsNone(built["presentation_duration_seconds"])
        self.assertTrue(all(row["presentation_time_seconds"] is None for row in built["samples"]))
        historical = {**request, "schema": self.schedule.REQUEST_SCHEMA}
        with self.assertRaises(ValueError):
            self.schedule.validate_request(historical)

    def test_actual_recording_and_inspection_cli_help_paths_need_no_blender(self):
        checks = [("src/recorded_motion.py", ["--help"], ("--instances", "--output-name")),
                  ("src/inspection_scene.py", ["--", "--help"],
                   ("--output-name", "--viewport-shading", "source"))]
        for relative, args, flags in checks:
            with self.subTest(relative=relative):
                script = self.root / relative
                self.assertEqual(raw_hash(script.read_bytes()), self.expected[relative])
                result = subprocess.run([sys.executable, "-B", str(script), *args],
                                        cwd=self.root, capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)
                for flag in flags:
                    self.assertIn(flag, result.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
