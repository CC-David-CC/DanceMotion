"""Isolate cadence effects using exact target joints on every native-frame phase."""
import json
import numpy as np

from hold_timing import BANK, hold_mask, spans


def audit(folder):
    with np.load(folder / 'motion.npz') as data:
        arm = data['positions_y_up'][:, [17, 19, 21]]
    fps = json.loads((folder / 'generation.json').read_text())['fps']
    times = np.arange(len(arm)) / fps
    rows = []
    for hz in (5, 10, 20):
        assert fps % hz == 0
        stride = fps // hz
        for phase in range(stride):
            ticks = slice(phase, None, stride)
            detected = hold_mask(arm[ticks], hz)
            rows.append(dict(sample_hz=hz, first_sample_s=times[phase],
                             hold_spans_s=spans(detected, times[ticks]),
                             total_hold_s=np.count_nonzero(detected)/hz))
    return rows


if __name__ == '__main__':
    rows = audit(BANK / 'clearance-2611252102')
    (BANK / 'hold-sampling.json').write_text(json.dumps(rows, indent=2)+'\n')
