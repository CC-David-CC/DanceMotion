"""Find planted-foot balance candidates in the saved MotionGPT source clips."""
import json
from pathlib import Path

import numpy as np

from score import digest, longest

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1]
# Source discovery thresholds. Physical qualification still uses the curriculum in meters.
LIFT = 0.04
SLIP = 0.025
RETURN = 0.025
SECONDS = 2.0


def measure(xyz, fps, stance):
    if xyz.shape[1:] != (22, 3) or not np.isfinite(xyz).all() or fps <= 0:
        raise ValueError("Expected finite Y-up 22-joint coordinates and positive fps")
    free = 1 - stance
    lengths = np.median(sum(np.linalg.norm(xyz[:, i:i+2] - xyz[:, j:j+2], axis=2)
                            for i, j in [(1, 4), (4, 7)]), axis=0)
    if min(lengths) <= 0:
        raise ValueError("Missing leg length")
    heel_toe = xyz[:, [7 + free, 10 + free], 1]
    rise = (heel_toe - heel_toe[0]).min(axis=1)
    stance_points = xyz[:, [7 + stance, 10 + stance]]
    slip = np.linalg.norm((stance_points - stance_points[0])[:, :, [0, 2]], axis=2).max(axis=1)
    hold = longest(np.arange(len(xyz)) / fps,
                   (rise >= LIFT * lengths[free]) & (slip <= SLIP * lengths[stance]))
    end_offset = float(abs(heel_toe[-1] - heel_toe[0]).max())
    return dict(stance=['left', 'right'][stance], stance_leg_m=float(lengths[stance]),
                free_leg_m=float(lengths[free]), peak_rise_m=float(rise.max()),
                peak_rise_free_leg_lengths=float(rise.max() / lengths[free]),
                max_slip_m=float(slip.max()), end_height_offset_m=end_offset, hold=hold,
                candidate=bool(hold['duration_s'] >= SECONDS and end_offset <= RETURN * lengths[free]))


def main():
    rows = []
    for record in sorted(ARCHIVE.rglob('generation.json')):
        info = json.loads(record.read_text())
        motion = record.with_name('motion.npz')
        with np.load(motion) as data:
            sides = [measure(data['positions_y_up'], info['fps'], side) for side in (0, 1)]
        rows.append(dict(source=str(record.parent.relative_to(ARCHIVE)), sha256=digest(motion),
                         prompt=info['prompt'], seed=info['seed'], sides=sides))
    result = dict(method="Median hip-knee plus knee-ankle length per side. "
                  "Rise and return use the free leg. Horizontal displacement uses the stance leg. "
                  "All displacements reference the first frame. Kinematic candidate screen only.",
                  lift_fraction=LIFT, slip_fraction=SLIP, return_fraction=RETURN,
                  minimum_hold_seconds=SECONDS, records=rows)
    (HERE / 'archive-screens.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
