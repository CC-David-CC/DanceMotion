"""Count synthetic release coverage by motion family, skill and split."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
rows = json.loads((here.parents[1] / 'dancecoach/dataset/coverage-v1/release.json').read_text())['shards']
groups = defaultdict(set)
family_splits = {}
images = defaultdict(int)
for row in rows:
    family = row.get('split_group', row['group'])
    split = row['split']
    if family_splits.setdefault(family, split) != split:
        raise ValueError(f'{family} is present in multiple splits')
    with np.load(here / 'samples' / (row['shard'] + '.npz')) as pack:
        if str(pack['group'].item()) != row['group']:
            raise ValueError(f"Capture group mismatch for {row['shard']}")
        rooms, frames, views = pack['rgb'].shape[:3]
    key = (row['skill'], split)
    groups[key].add(family)
    images[key] += rooms * frames * views

print('skill            train    development    test   (declared families)')
for skill in sorted({r['skill'] for r in rows}):
    print(f'{skill:15}', *(f'{len(groups[skill, split]):9}' for split in ('train', 'development', 'test')))
print(f'{len(rows)} captures, {len(family_splits)} declared families, {sum(images.values())} sampled images')
