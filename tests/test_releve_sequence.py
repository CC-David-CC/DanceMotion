"""Meaningful state/geometry checks and rejection checks for Step 27."""
import copy
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from make_releve_sequence import (ACTORS, FRAME_COUNT, FPS, analyze_clip,
                                  build_clip, material_anchor_indices,
                                  motion_weight, smoothstep5)
from kinematics import make_dancer
from surface_geometry import body_capsules, evaluate_surface


def rejected(clip, change, expected_text):
    damaged = copy.deepcopy(clip)
    change(damaged)
    try:
        analyze_clip(damaged)
    except ValueError as error:
        assert expected_text in str(error), (expected_text, str(error))
    else:
        raise AssertionError("Corrupted sequence passed validation")


def main():
    if not __debug__:
        raise RuntimeError("Run tests without -O / PYTHONOPTIMIZE")
    clip = build_clip()
    report = analyze_clip(clip)
    assert clip == build_clip(), "Sequence generation must be deterministic"
    assert len(clip["frames"]) == FRAME_COUNT == 96 and FPS == 24
    assert report["timestamp_range_seconds"] == [0.0, 95 / 24]
    assert report["encoded_video_duration_seconds"] == 4.0
    assert report["person_state_count"] == 288
    assert report["maximum_material_anchor_drift_m"] < 1e-12
    assert report["minimum_active_surface_clearance_m"] >= -1e-12
    assert material_anchor_indices() == {"mtp": 57, "toe": 69}
    # Exact independent schedule landmarks, including distinct simultaneous poses.
    assert [motion_weight(24, start) for _, _, start in ACTORS] == [smoothstep5(2 / 3), smoothstep5(1 / 3), 0.0]
    for pid, x, start in ACTORS:
        weights = [motion_weight(i, start) for i in range(96)]
        assert weights[0] == weights[-1] == 0.0
        assert weights[start + 12] == weights[start + 44] == 0.5
        assert all(weights[i] == 1.0 for i in range(start + 24, start + 33))
        # Closed-form root at the peak, derived from the ankle-to-MTP offset.
        peak = next(p for p in clip["frames"][start + 24]["people"] if p["id"] == pid)
        a = math.radians(35)
        expected_root = (x, .155 - .155 * math.cos(a) + .06 * math.sin(a),
                         .91 + .155 * math.sin(a) + .06 * math.cos(a))
        assert math.dist(peak["root_position"], expected_root) < 1e-12
        values = report["actors"][pid]
        assert values["maximum_material_anchor_speed_m_s"] < 1e-11
        # Bounds derived from a circular root trajectory and quintic ramp extrema.
        radius = math.hypot(.155, .06)
        max_omega = math.radians(35) * 1.875
        max_alpha = math.radians(35) * 10 * math.sqrt(3) / 3
        assert values["maximum_root_speed_m_s"] <= radius * max_omega + 1e-12
        assert values["maximum_root_acceleration_m_s2"] <= radius * (max_alpha + max_omega ** 2) + 1e-12
        for side in ("left", "right"):
            assert values["tied_minimum_set_changes"][side + "_forefoot"] == 2
            assert values["observed_tied_minimum_sets"][side + "_forefoot"] == [[45, 57], [57]]
            assert values["tied_minimum_set_changes"][side + "_toe"] == 0
    # Demonstrate why unchanged root Y is not an anchored sequence.
    moving = copy.deepcopy(clip["frames"][32]["people"][0])
    moving["root_position"][1] = 0.0
    rig = make_dancer()
    positions, orientations = rig.forward(moving["local_rotations"], moving["root_position"])
    surface = evaluate_surface(positions, orientations, body_capsules(rig))
    assert abs(surface["minimum_clearance"]) < 1e-12
    assert abs(surface["shoes"]["left"]["vertices"][57][1] - .155) > .06
    print("PASS: 288 canonical states; floor contact and four persistent material anchors")
    print("PASS: complete timing, phase diversity, analytical peak root and derivative bounds")
    print("PASS: contact-minimum changes distinguished from material sliding")
    rejected(clip, lambda c: c["frames"].pop(), "96 frames")
    rejected(clip, lambda c: c["frames"][1].update(frame=1), "Frame numbers")
    rejected(clip, lambda c: c.update(fps=30), "fps")
    rejected(clip, lambda c: c["frames"][4]["people"][1].update(id="dancer_001"), "identity")
    rejected(clip, lambda c: c["frames"][32]["people"][0]["root_position"].__setitem__(1, 0.0), "anchor drift")
    rejected(clip, lambda c: c["frames"][32]["people"][0]["root_position"].__setitem__(2, .90), "anchor drift")
    rejected(clip, lambda c: c["frames"][32]["people"][0]["root_position"].__setitem__(0, math.nan), "finite numbers")
    rejected(clip, lambda c: c["frames"][32]["people"][0]["local_rotations"].update(left_ankle=[1, 0, 0, 0]), "prescribed timing")
    rejected(clip, lambda c: c["frames"][32]["people"][0]["local_rotations"].update(left_mtp=[2, 0, 0, 0]), "non-unit")
    rejected(clip, lambda c: c["frames"][32]["people"][0].update(intent_label="flat"), "intent label")
    # Quaternion sign and list ordering do not change represented state/identity.
    equivalent = copy.deepcopy(clip)
    equivalent["frames"][32]["people"].reverse()
    person = equivalent["frames"][32]["people"][0]
    person["local_rotations"]["left_ankle"] = [-v for v in person["local_rotations"]["left_ankle"]]
    analyze_clip(equivalent)
    print("PASS: ten corrupted input cases rejected; equivalent quaternion/order accepted")
    print("RELEVE_SEQUENCE_MATH_SUCCESS")


if __name__ == "__main__":
    main()
