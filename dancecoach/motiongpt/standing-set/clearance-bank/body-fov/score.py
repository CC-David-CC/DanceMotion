"""Summarize body framing and the live browser's RGB estimates for matched raised wrists."""
import json
from pathlib import Path
import numpy as np

here=Path(__file__).resolve().parent
browser=here.parents[3]/'evidence/page9/stereo-wrist/rgb-reach-size-check-body-fov.json'
rows=json.loads(browser.read_text())['rows']
native=json.loads((here/'vitpose-native.json').read_text())
baseline=json.loads((here.parent/'body-transfer/vitpose-native.json').read_text())
assert native['model_hashes']==baseline['model_hashes']
results=[]
for size in (.9,1.1):
    sample_ids=None
    for factor in (.8,1.,1.2):
        name=f'body-{size}-arm-1.0'
        folder=here.parent/'body-transfer'/name if factor==1 else here/f'{name}-focal-{factor}'
        group=[r for r in rows if r['clip']==folder.name]
        ids={(r['tick'],r['side']) for r in group}
        assert len(ids)==len(group)==6
        if sample_ids is not None:
            assert sample_ids==ids
        sample_ids=ids
        scene=json.loads((folder/'capture/scene.json').read_text())
        with np.load(folder/'capture/mesh.npz') as mesh:
            vertices=mesh['vertices'][:,0]
        heights=[]
        clipped=0
        for shot in scene['shots']:
            if shot['tick'] not in {tick for tick,_ in ids}:continue
            matrix=np.array(shot['K'])@np.array(shot['world_to_camera_cv'])[:3]
            projected=vertices[shot['tick']]@matrix[:,:3].T+matrix[:,3]
            uv=projected[:,:2]/projected[:,2:]
            heights.append(float(np.ptp(uv[:,1])))
            clipped+=int((uv<0).any() or (uv>[640,480]).any())
        result=dict(stature=size,focal_multiplier=factor,
                    vertical_fov_deg=float(np.rad2deg(2*np.arctan(240/scene['shots'][0]['K'][1][1]))),
                    samples=len(ids),median_figure_height_px=float(np.median(heights)),
                    clipped_views=clipped)
        for metric in ('depth_cm','reach_percent'):
            errors=[abs(r['rgb'][metric]-r['reference'][metric]) for r in group if r['rgb'][metric] is not None]
            result[metric]=dict(available=len(errors),errors=errors)
        results.append(result)
(here/'results.json').write_text(json.dumps(results,indent=2)+'\n')
for r in results:
    print(r['stature'],round(r['vertical_fov_deg'],1),round(r['median_figure_height_px']),r['clipped_views'],r['depth_cm']['available'],r['reach_percent']['available'],r['reach_percent']['errors'])
