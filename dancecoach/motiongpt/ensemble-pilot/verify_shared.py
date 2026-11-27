"""Verify that the shared-material rerender preserved every camera and reference label."""
import hashlib
import json
import shutil
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

root = Path(__file__).resolve().parent
site = root.parents[1] / 'site/6/ensemble-views'
checks = []
with ZipFile(site / 'shared-captures.zip', 'w', compression=ZIP_DEFLATED) as archive:
    for scene in sorted((root / 'scenes').glob('*-10')):
        original = scene / 'blender-640'
        shared = scene / 'blender-shared'
        a, b = [json.loads((p / 'report.json').read_text()) for p in (original, shared)]
        for key in ('scene', 'source_sha256', 'tracks', 'joints', 'world', 'classes', 'owner_ids', 'objects', 'width', 'height'):
            assert a[key] == b[key], key
        assert len(b['materials']) == 10
        assert len({tuple(m['color']) for m in b['materials']}) == 1
        assert len(b['shots']) == 40
        for first, second in zip(a['shots'], b['shots'], strict=True):
            for key in ('view', 'tick', 'time_s', 'K', 'world_to_camera_cv', 'path'):
                assert first[key] == second[key], key
            frame = shared / second['path']
            assert hashlib.sha256(frame.read_bytes()).hexdigest() == second['sha256'] != first['sha256']
            with Image.open(frame) as image:
                assert image.size == (640, 480)
                image.verify()
            dest = site / scene.name / 'shared' / second['path']
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(frame, dest)
        for view in {shot['view'] for shot in b['shots']}:
            with np.load(original / f'{view}.npz') as old, np.load(shared / f'{view}.npz') as new:
                assert set(old.files) == set(new.files)
                for key in old.files:
                    np.testing.assert_array_equal(old[key], new[key], err_msg=f'{scene.name}/{view}/{key}')
        for path in sorted(shared.rglob('*')):
            if path.is_file():
                archive.write(path, path.relative_to(root / 'scenes'))
        checks.append(dict(scene=scene.name, source_sha256=b['source_sha256'], paired_frames=40,
                           actors=10, rgba=b['materials'][0]['color'], identical_labels=True))
assert len(checks) == 2
(site / 'shared-check.json').write_text(json.dumps(checks, indent=2) + '\n')
print(checks)
