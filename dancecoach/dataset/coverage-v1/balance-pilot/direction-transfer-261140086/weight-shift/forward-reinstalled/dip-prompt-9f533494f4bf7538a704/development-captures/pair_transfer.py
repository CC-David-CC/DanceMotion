"""Select two views on baseline-rig labels and measure direct stereo coverage on other rigs."""
from pathlib import Path
from itertools import combinations
import json
import numpy as np


def evaluate(root):
    counts = {}
    for path in sorted(root.glob('*/*/*/shoe-surfaces.npz')):
        with np.load(path) as z:
            visible = z['local_weight'][:, :, z['joints'].tolist().index('left_ankle')] >= .5
            names = z['cameras'].tolist()
            assert visible.shape == (501, 8)
            counts[path.parents[1].name, path.parent.name] = {
                tuple(sorted((names[a], names[b]))): int((visible[:, a] & visible[:, b]).sum())
                for a, b in combinations(range(8), 2)}
    rows = []
    for room in ('studio', 'rehearsal'):
        training = counts['mri-baseline', room]
        selected = min(training, key=lambda k: (-training[k], k))
        for (build, test_room), coverage in sorted(counts.items()):
            if build != 'mri-baseline':
                rows.append(dict(selection_room=room, selected_pair=selected, baseline_frames=training[selected],
                                 test_room=test_room, build=build, selected_frames=coverage[selected],
                                 best_pair_frames=max(coverage.values()), total_frames=501))
    assert len(rows) == 8
    return rows


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    (root/'pair-transfer.json').write_text(json.dumps(evaluate(root), indent=2)+'\n')
