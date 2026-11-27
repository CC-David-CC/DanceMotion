"""Run the five development clips with the same controller and score source and replay."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
CONTROLLER = ROOT / "track_arms.py"
SKILLS = ("stand", "raise-left", "raise-right", "open-arms", "right-wave")


def wave_crossings(outward, raised, min_excursion=0.08):
    intervals = []
    indices = np.flatnonzero(raised)
    for interval in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
        if not len(interval):
            continue
        low = high = outward[interval[0]]
        direction = 0
        crossings = []
        for frame in interval:
            position = outward[frame]
            if direction != 1 and position - low >= min_excursion:
                direction = 1
                high = position
                crossings.append(int(frame))
            elif direction != -1 and high - position >= min_excursion:
                direction = -1
                low = position
                crossings.append(int(frame))
            low = min(low, position)
            high = max(high, position)
        intervals.append((int(interval[0]), crossings))
    return intervals


def wave_counts(outward, raised):
    return [len(frames) for _, frames in wave_crossings(outward, raised)]


def measure(skill, pose):
    horizontal = pose[:, 0][:, [0, 2]]
    travel = np.linalg.norm(horizontal - horizontal[0], axis=1)
    span = np.ptp(horizontal, axis=0)
    lateral = pose[0, 2] - pose[0, 1]
    lateral[1] = 0
    lateral /= np.linalg.norm(lateral)
    arms = pose[:, [20, 21]] - pose[:, [16, 17]]
    outward = (arms @ lateral) * [-1, 1]
    result = dict(displacement_m=float(travel.max()), range_m=span.tolist())
    if skill == "stand":
        hips,knees,ankles = pose[:,1:3],pose[:,4:6],pose[:,7:9]
        lengths = np.linalg.norm(hips-knees,axis=-1) + np.linalg.norm(knees-ankles,axis=-1)
        extension = (hips[:,:,1]-ankles[:,:,1])/lengths
        result["minimum_vertical_leg_fraction"] = float(extension.min())
        action = travel.max() <= 0.15 and extension.min() >= .85
    elif skill=="knee-bend":
        from leg_geometry import knee_angles
        angles=np.degrees(knee_angles(pose))
        excursion=(angles-angles[0]).min(1)
        # Returning close to the start distinguishes a second bend from a
        # small reversal near the middle of the first ascent.
        bent=False
        cycles=0
        for angle in excursion:
            if angle>=15 and not bent:
                bent=True
                cycles+=1
            elif angle<=5:
                bent=False
        action=(cycles==1 and not bent and angles[0].max()<25 and
                abs(angles[-1]-angles[0]).max()<12)
        result.update(bend_cycles=cycles,peak_bilateral_excursion_deg=float(excursion.max()))
    elif skill.startswith("raise-"):
        side = int(skill == "raise-right")
        height = arms[:, :, 1]
        raised = height[:, side] > 0
        runs = np.sum(np.diff(raised.astype(int), prepend=0) == 1)
        action = runs == 1 and not raised[0] and not raised[-1] and height[:, 1-side].max() < 0
        result.update(peak_height_m=height.max(0).tolist(), raises=int(runs))
    elif skill == "open-arms":
        gain = outward.max(0) - outward[0]
        end = outward[-1] - outward[0]
        result.update(outward_gain_m=gain.tolist(), end_offset_m=end.tolist())
        action = np.all(gain >= 0.08) and np.all(abs(end) <= 0.08)
    else:
        counts = wave_counts(outward[:, 1], pose[:, 21, 1] > pose[:, 19, 1])
        result["half_excursions"] = counts
        action = [n for n in counts if n] == [4]
    result.update(action_pass=bool(action), in_place=bool(span.max() <= 0.15 if skill == "right-wave" else travel.max() <= 0.15))
    return result


def shoe_load_shares(output):
    """Fraction of sampled sole normal load carried by each collision section."""
    frames = json.loads((output / "surface-loads.json").read_text())
    totals = {f"sole_{side}_section_{i:02d}": 0.0
              for side in ("left", "right") for i in range(6)}
    for frame in frames:
        for section in totals:
            totals[section] += frame.get(section, 0.0)
    total = sum(totals.values())
    return {section: value / total if total else None for section, value in totals.items()}


def main():
    rows = {}
    for skill in SKILLS:
        folder = ROOT / ("right-wave" if skill == "right-wave" else f"standing-set/{skill}")
        args = [] if skill == "right-wave" else ["--standing-skill", skill]
        subprocess.run([sys.executable, str(CONTROLLER), "--standing-controller", *args], check=True)
        output = folder / "standing-controller"
        with np.load(folder / "motion.npz") as source, np.load(output / "motion.npz") as replay:
            reference = measure(skill, source["positions_y_up"])
            realized = measure(skill, replay["positions_y_up"])
            loads = replay["ground_normal_N_left_right_other"]
            supported = bool(np.all(loads[:, :2].sum(1) > 0) and np.all(loads[:, 2] == 0))
        rows[skill] = dict(source=reference, simulated=realized, sampled_sole_support=supported,
                           shoe_section_load_shares=shoe_load_shares(output),
                           pass_all=bool(supported and all(r["action_pass"] and r["in_place"] for r in (reference, realized))),
                           target_sha256=json.loads((output / "report.json").read_text())["target_sha256"])
    report = dict(controller_sha256=hashlib.sha256(CONTROLLER.read_bytes()).hexdigest(), skills=rows)
    (ROOT / "standing-set/standing-suite.json").write_text(json.dumps(report, indent=2) + "\n")
    for skill, row in rows.items():
        print(skill, row["pass_all"], row["sampled_sole_support"], row["simulated"])


if __name__ == "__main__":
    main()
