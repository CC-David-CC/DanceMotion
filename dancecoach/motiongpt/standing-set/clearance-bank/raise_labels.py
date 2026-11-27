"""Audit the requested side against native and actuated sustained shoulder clearance."""
from pathlib import Path
import json
import numpy as np

BANK = Path(__file__).resolve().parent
SIDES = ("left", "right")
MIN_ARM_LENGTHS = 0.1
MIN_SECONDS = 0.2


LOW_ARM_LENGTHS = -0.5
MAX_HOLD_SPEED = 0.25


def sustained(mask, fps):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [[int(start), int(stop)] for start, stop in edges.reshape(-1, 2)
            if stop - start >= np.ceil(MIN_SECONDS * fps)]


def low_hold_low(arm, lengths, clearance, fps):
    # Speed spans adjacent samples. A qualifying span needs both endpoints high.
    relative = arm[:, 2] - arm[:, 0]
    segment_length = (lengths[1:] + lengths[:-1]) / 2
    speed = np.linalg.norm(np.diff(relative, axis=0), axis=1) * fps / segment_length
    high = clearance >= MIN_ARM_LENGTHS
    holds = sustained(high[:-1] & high[1:] & (speed <= MAX_HOLD_SPEED), fps)
    lows = sustained(clearance <= LOW_ARM_LENGTHS, fps)
    for start, stop in holds:
        before = [interval for interval in lows if interval[1] <= start]
        after = [interval for interval in lows if interval[0] > stop]
        if before and after:
            return dict(low_before_s=[x / fps for x in before[-1]],
                        hold_span_s=[start / fps, stop / fps],
                        low_after_s=[x / fps for x in after[0]])
    return None


def measure(positions, fps):
    arms = positions[:, [16, 18, 20, 17, 19, 21]].reshape(-1, 2, 3, 3)
    lengths = np.linalg.norm(np.diff(arms, axis=2), axis=3).sum(axis=2)
    if not np.isfinite(arms).all() or np.any(lengths <= 0):
        raise ValueError("Invalid arm coordinates")
    clearance = (arms[:, :, 2, 1] - arms[:, :, 0, 1]) / lengths
    intervals = {}
    phrases = {}
    for i, side in enumerate(SIDES):
        above = clearance[:, i] >= MIN_ARM_LENGTHS
        intervals[side] = [[start / fps, stop / fps] for start, stop in sustained(above, fps)]
        phrases[side] = low_hold_low(arms[:, i], lengths[:, i], clearance[:, i], fps)
    return {"sides": [side for side in SIDES if intervals[side]], "intervals_s": intervals,
            "low_hold_low": phrases}


def lower_body_motion(positions, fps):
    # Hip-knee-ankle length is a size reference even when the knee is bent.
    hip, knee, ankle = (positions[:, j:j+2] for j in (1, 4, 7))
    segment = lambda x: np.linalg.norm(x, axis=-1)
    length = float(np.median(segment(knee-hip)+segment(ankle-knee)))
    if not np.isfinite(length) or length<=0:
        raise ValueError('Invalid leg scale')
    pelvis = positions[:, 0, 1]
    lowest = int(np.argmin(pelvis))
    ankle_vertical = np.abs(ankle[:,:,1]-ankle[:1,:,1])
    return dict(leg_length_m=length, lowest_pelvis_s=lowest/fps,
                pelvis_drop_from_initial_m=float(pelvis[0]-pelvis[lowest]),
                pelvis_range_leg_lengths=float(np.ptp(pelvis)/length),
                max_ankle_vertical_change_m=float(ankle_vertical.max()))


def contact_events(data):
    loads = data['ground_normal_N_left_right_other']
    def first(mask):
        indices = np.flatnonzero(mask)
        if not len(indices):
            return None
        i = indices[0]
        return dict(time_s=float(data['time_s'][i]), root_height_m=float(data['positions_y_up'][i,0,1]),
                    left_right_other_load_N=loads[i].tolist())
    return dict(first_zero_foot_load=first(loads[:,:2].sum(axis=1)<=0),
                first_nonsole_load_above_1_N=first(loads[:,2]>1))


def audit():
    rows = []
    for run in json.loads((BANK / "inventory.json").read_text()):
        folder = BANK / f"clearance-{run['seed']}"
        native = json.loads((folder / "generation.json").read_text())
        with np.load(folder / "motion.npz") as data:
            target = measure(data["positions_y_up"], native["fps"])
            target["lower_body"] = lower_body_motion(data["positions_y_up"], native["fps"])
        sim_path = folder / "standing-controller-50hz-d450-world-arms2x/motion.npz"
        with np.load(sim_path) as data:
            assert np.allclose(np.diff(data["time_s"]), 0.02)
            realized = measure(data["positions_y_up"], 50)
            realized["sampled_contacts"] = contact_events(data)
            supported = bool(np.all(data["ground_normal_N_left_right_other"][:, :2].sum(axis=1) > 0))
        matches = target["sides"] == realized["sides"] == [run["side"]]
        qualified = matches and supported and not run["duplicate_of"]
        side = run["side"]
        phrase = qualified and all(item["low_hold_low"][side] for item in (target, realized))
        rows.append(dict(seed=run["seed"], split=run["split"], requested=run["side"],
                         duplicate_of=run["duplicate_of"], target=target, realized=realized,
                         supported=supported, qualified_side_example=qualified, qualified_low_hold_low=bool(phrase)))
    result = dict(min_clearance_arm_lengths=MIN_ARM_LENGTHS, min_duration_s=MIN_SECONDS,
                  max_low_height_arm_lengths=LOW_ARM_LENGTHS, max_hold_speed_arm_lengths_per_s=MAX_HOLD_SPEED,
                  interval_convention="clip-relative seconds; sample intervals end exclusively, hold spans end at final measured endpoint", runs=rows)
    (BANK / "raise-labels.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    audit()
