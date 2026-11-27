"""Compare all sustained pause spans on a shared source-frame clock."""
import json

import numpy as np

from raise_labels import BANK, MAX_HOLD_SPEED, MIN_ARM_LENGTHS, SIDES, sustained


def hold_mask(arm, fps):
    lengths = np.linalg.norm(np.diff(arm, axis=1), axis=2).sum(axis=1)
    relative = arm[:, 2] - arm[:, 0]
    high = relative[:, 1] >= MIN_ARM_LENGTHS * lengths
    speed = np.linalg.norm(np.diff(relative, axis=0), axis=1) * fps
    slow = speed <= MAX_HOLD_SPEED * (lengths[:-1] + lengths[1:]) / 2
    keep = np.zeros(len(slow), dtype=bool)
    for start, stop in sustained(high[:-1] & high[1:] & slow, fps):
        keep[start:stop] = True
    return keep


def spans(mask, times):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return times[edges.reshape(-1, 2)].tolist()


def compare(folder, side, controller="standing-controller-50hz-d450-world-arms2x"):
    fps = json.loads((folder / 'generation.json').read_text())['fps']
    joints = np.array([16, 18, 20]) + SIDES.index(side)
    with np.load(folder / 'motion.npz') as src:
        target = src['positions_y_up'][:, joints]
    with np.load(folder / controller / 'motion.npz') as sim:
        clock = sim['time_s']
        actual = sim['positions_y_up'][:, joints]
    assert np.all(np.diff(clock) > 0)
    source_times = np.arange(len(target)) / fps
    common = (source_times >= clock[0]) & (source_times <= clock[-1])
    times = source_times[common]
    assert len(times) >= 2
    xyz = np.stack([np.interp(times, clock, channel) for channel in actual.reshape(len(clock), 9).T], axis=1)
    native = hold_mask(target[common], fps)
    replay = hold_mask(xyz.reshape(-1, 3, 3), fps)
    return dict(target_spans_s=spans(native, times), replay_spans_s=spans(replay, times),
                target_hold_s=native.sum().item()/fps, replay_hold_s=replay.sum().item()/fps,
                overlap_s=np.count_nonzero(native & replay)/fps,
                target_only_s=np.count_nonzero(native & ~replay)/fps,
                replay_only_s=np.count_nonzero(replay & ~native)/fps)


def audit():
    rows = []
    for run in json.loads((BANK / 'inventory.json').read_text()):
        folder = BANK / f"clearance-{run['seed']}"
        rows.append(dict(seed=run['seed'], requested=run['side'], duplicate_of=run['duplicate_of'],
                         sides={side: compare(folder, side) for side in SIDES}))
    (BANK / 'hold-timing.json').write_text(json.dumps(rows, indent=2) + '\n')


if __name__ == '__main__':
    audit()
