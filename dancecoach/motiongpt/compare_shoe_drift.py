"""Compare archived controllers on common development motions and available transfer clips."""
import json
import hashlib

import numpy as np

from score_shoe_drift import measure, root, site

reports = []
for path in sorted(site.glob('proportioned-basics*.json')):
    rows = json.loads(path.read_text())['trials']
    for damping in sorted({r['damping'] for r in rows}):
        selected = [r for r in rows if r['damping'] == damping]
        waves = []
        for row in selected:
            if row['skill'] == 'right-wave':
                result = measure(row)
                result['peak_mm'] = max(p['peak_mm'] for p in result['landmarks'].values())
                result['source_sha256'] = row['source_sha256']
                source = (root / row['trial']).parent / 'motion.npz'
                assert hashlib.sha256(source.read_bytes()).hexdigest() == row['source_sha256']
                with np.load(source) as archive:
                    toes = archive['positions_y_up'][:, 10:12, :][:, :, [0, 2]]
                result['source_toe_peak_mm'] = (np.linalg.norm(toes - toes[:1], axis=2).max(axis=0) * 1000).tolist()
                waves.append(result)
        reports.append(dict(source_report=path.name, damping=damping,
                            passed=sum(r['passed'] for r in selected), trials=len(selected),
                            waves=waves))
(site / 'wave-controller-comparison.json').write_text(json.dumps(reports, indent=2) + '\n')
