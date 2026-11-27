"""Link simultaneous camera tracks and propagate aliases forward in time."""
from pathlib import Path
import json

root = Path(__file__).resolve().parent
pairs = json.loads((root / 'rehearsal-blind-pairs.json').read_text())
aliases = {}
next_id = 1
result = []
for pair in sorted(pairs, key=lambda p: (p['tick'], p['distance_px'])):
    keys = [(view, pair[view]) for view in ('orbit', 'handheld')]
    known = {aliases[key] for key in keys if key in aliases}
    if len(known) > 1:
        identity = None
    elif known:
        identity = known.pop()
    else:
        identity = next_id
        next_id += 1
    if identity is not None:
        for key in keys:
            aliases[key] = identity
    result.append(dict(**pair, identity=identity))
(root / 'rehearsal-forward-identities.json').write_text(json.dumps(result, indent=2)+'\n')
