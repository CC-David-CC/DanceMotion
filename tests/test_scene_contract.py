"""Reject ambiguous frame clocks and malformed states before any render."""

import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from scene_contract import select_frames, validate_scene


def fixture():
    return {"schema": "dancemotion.scene.v1", "fps": 24, "frames": [
        {"frame": n, "people": [{"id": "dancer_001", "root_position": [0, 0, 1],
                                  "local_rotations": {}}]}
        for n in (1, 25, 49)
    ]}


class SceneContractTests(unittest.TestCase):
    def test_sparse_selection_preserves_clock_and_source(self):
        clip = fixture()
        before = copy.deepcopy(clip)
        frames = select_frames(clip, "1,49")
        self.assertEqual([f["frame"] for f in frames], [1, 49])
        self.assertEqual([(f["frame"] - 1) / clip["fps"] for f in frames], [0, 2])
        self.assertEqual(clip, before)

    def test_bad_selections(self):
        for selection in ("", "1,1", "25,1", "2", "0", "1,", "1.0", "-1"):
            with self.subTest(selection=selection), self.assertRaises(ValueError):
                select_frames(fixture(), selection)

    def test_invalid_state_or_clock(self):
        variants = []
        for fps in (True, 0, -1, 24.5, float("nan")):
            clip = fixture(); clip["fps"] = fps; variants.append(clip)
        for number in (0, True, 1.5, 1):
            clip = fixture(); clip["frames"][1]["frame"] = number; variants.append(clip)
        clip = fixture(); clip["frames"][0]["people"] *= 2; variants.append(clip)
        for value in ([0, 0], [0, float("nan"), 1], [True, 0, 1]):
            clip = fixture(); clip["frames"][0]["people"][0]["root_position"] = value
            variants.append(clip)
        for rotations in ({"alien": [1, 0, 0, 0]}, {"pelvis": [0, 0, 0, 0]},
                          {"pelvis": [1, float("inf"), 0, 0]}):
            clip = fixture(); clip["frames"][0]["people"][0]["local_rotations"] = rotations
            variants.append(clip)
        clip = fixture(); clip["frames"][0]["people"][0]["id"] = "../escape"
        variants.append(clip)
        for clip in variants:
            with self.subTest(clip=clip), self.assertRaises(ValueError):
                validate_scene(clip)


if __name__ == "__main__":
    unittest.main()
