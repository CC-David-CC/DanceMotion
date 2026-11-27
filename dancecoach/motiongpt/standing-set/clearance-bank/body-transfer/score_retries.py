"""Score two separate left-raise clips at matched body proportions and camera placements."""
from pathlib import Path
import json
import numpy as np

base = Path(__file__).resolve().parent
folders = [base, base.with_name('body-transfer-retry')]


def read(path):
    return json.loads(path.read_text())


def rise(arm, minimum_segment_px=2):
    lengths = np.linalg.norm(np.diff(arm, axis=0), axis=1)
    if lengths.min() < minimum_segment_px:
        return None
    return float((arm[0,1]-arm[2,1])/lengths.sum())


def measure(folder):
    manifest = read(folder/'images.json')
    predictions = read(folder/'vitpose-predictions.json')['rows']
    assert predictions.keys() == manifest.keys()
    output = {}
    for clip in sorted({m['clip'] for m in manifest.values()}):
        capture = folder/clip/'capture'
        scene = read(capture/'scene.json')
        trajectory, = (folder/clip).glob('standing-controller-*/motion.npz')
        with np.load(trajectory) as saved:
            xyz = saved['positions_y_up'][:,[16,18,20]][...,[0,2,1]]*[1,-1,1]
            loads = saved['ground_normal_N_left_right_other']
            supported = bool((loads[:,:2].sum(1)>0).all())
        for view in ('front','orbit'):
            targets = np.load(capture/(view+'-targets.npy'))
            indices = {m['tick']: k for k,m in manifest.items() if m['clip']==clip and m['view']==view}
            assert len(indices)==len(targets)==12
            valid = {}
            actual = []
            for tick in range(len(targets)):
                actual.append(rise(targets[tick,0,[16,18,20]], 1e-8))
                people = predictions[indices[tick]]
                keys = ['left_shoulder','left_elbow','left_wrist']
                if len(people)==1 and all(k in people[0] for k in keys):
                    value = rise(np.array([people[0][k] for k in keys]))
                    if value is not None:
                        valid[tick]=value
            assert None not in actual
            shots = [s for s in scene['shots'] if s['view']==view]
            camera = [[s['K'],s['world_to_camera_cv']] for s in shots]
            assert all(p==camera[0] for p in camera)
            matrix = np.array(camera[0][0]) @ np.array(camera[0][1])[:3]
            uvw = xyz @ matrix[:,:3].T + matrix[:,3]
            pixels = uvw[:,:,:2]/uvw[:,:,2:]
            np.testing.assert_allclose(pixels[[s['source_tick'] for s in shots]],targets[:,0,[16,18,20]],atol=.001)
            dense = [rise(arm, 1e-8) for arm in pixels]
            assert None not in dense
            output[clip,view] = (dict(measured=len(valid), total=len(actual), estimated_peak=max(valid.values(),default=None), estimated_peak_tick=max(valid,key=valid.get) if valid else None, projected_peak_tick=int(np.argmax(actual)),
                                      projected_peak=max(actual), dense_projected_peak=max(dense), supported=supported,source_sha256=scene['source']['source_sha256']),camera)
    return output


first, second = map(measure, folders)
assert first.keys()==second.keys() and len(first)==8
assert read(folders[0]/'vitpose-native.json')['model_hashes']==read(folders[1]/'vitpose-native.json')['model_hashes']
rows=[]
for (clip, view),(original, camera) in first.items():
    retry, other_camera = second[clip,view]
    assert camera==other_camera and original['source_sha256']!=retry['source_sha256']
    truth = retry['projected_peak']-original['projected_peak']
    delta = error = None
    if all(t['estimated_peak'] is not None for t in (original,retry)):
        delta = retry['estimated_peak']-original['estimated_peak']
        error = delta-truth
    rows.append(dict(build=clip,view=view,original=original,retry=retry,source_change=truth,
                     dense_source_change=retry["dense_projected_peak"]-original["dense_projected_peak"], estimated_change=delta,signed_error=error))
report=dict(method='Two independently prompted MotionGPT left raises on each build. Twelve sampled poses per clip and view. Frozen ViTPose with a studio color proposal. All heights expressed in projected arm lengths.', rows=rows)
(base/'retry-differences.json').write_text(json.dumps(report,indent=2)+'\n')
for row in rows:
    print(row['build'],row['view'],row['original']['measured'],row['retry']['measured'],row['source_change'],row['estimated_change'])
