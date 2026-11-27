"""Compare all calibrated camera subsets at matched instants on the held-out wave."""
from itertools import combinations
import json
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'motiongpt/ensemble-pilot'))
from triangulation import triangulate

folder=root/'dataset/wrist-patch-refiner/held-out-wave-482'
protocol=json.loads((folder/'protocol.json').read_text())
rows=json.loads((folder/'observations.json').read_text())
observations={(r['tick'],r['layout']+'/'+r['view']):r for r in rows}
resize=np.array([[.75,0,-.125],[0,.75,-.125],[0,0,1]])
cameras={}
times={}
for layout in ('studio','low-high'):
    shots=json.loads((folder/layout/'capture/scene.json').read_text())['shots']
    for shot in shots:
        name=layout+'/'+shot['view']
        tick=shot['tick']
        cameras[tick,name]=resize@np.array(shot['K'])@np.array(shot['world_to_camera_cv'])[:3]
        stamp=(shot['source_tick'],shot['time_s'])
        assert times.setdefault(tick,stamp)==stamp

names=sorted(name for tick,name in cameras if tick==0)
subsets=[group for count in (2,3,4) for group in combinations(names,count)]
rows=[]
for tick,stamp in sorted(times.items()):
    for method in ('raw','refined'):
        candidates=[]
        for group in subsets:
            pairs=[(cameras[tick,name],observations[tick,name][method]) for name in group]
            point=triangulate(pairs) if all(p is not None for _,p in pairs) else None
            residuals=[]
            if point is not None:
                for matrix,pixel in pairs:
                    q=matrix@np.append(point,1)
                    residuals.append(float(np.linalg.norm(q[:2]/q[2]-pixel)))
            accepted=bool(residuals and max(residuals)<=protocol['maximum_reprojection_px'])
            record=dict(tick=tick,source_tick=stamp[0],time_s=stamp[1],method=method,views=group,
                        xyz_m=point.tolist() if point is not None else None,
                        residuals_px=residuals,accepted=accepted)
            rows.append(dict(record,policy='all-listed'))
            if len(group)==2:
                # Worst local displacement for a joint two-view pixel error of norm 3.
                # This is a sensitivity screen, without an assumed detector noise distribution.
                displacement=None
                if accepted:
                    columns=[]
                    for camera in range(2):
                        for axis in np.eye(2):
                            shifted=list(pairs)
                            matrix,pixel=pairs[camera]
                            shifted[camera]=(matrix,pixel+.01*axis)
                            positive=triangulate(shifted)
                            shifted[camera]=(matrix,pixel-.01*axis)
                            negative=triangulate(shifted)
                            columns.append((positive-negative)/.02)
                    jacobian=np.stack(columns,axis=1)
                    displacement=float(100*protocol['maximum_reprojection_px']*np.linalg.svd(jacobian,compute_uv=False)[0])
                rows.append(dict(record,policy='pair-sensitivity',sensitivity_cm=displacement,
                                 accepted=accepted and displacement<=protocol['maximum_wrist_error_cm']))
            if accepted and len(group)>=3:
                candidates.append(record)
        # Prefer the largest agreeing set, then the smallest RMS pixel residual.
        if candidates:
            best=min(candidates,key=lambda r:(-len(r['views']),np.linalg.norm(r['residuals_px']),r['views']))
        else:
            best=dict(tick=tick,source_tick=stamp[0],time_s=stamp[1],method=method,views=[],xyz_m=None,residuals_px=[],accepted=False)
        rows.append(dict(best,policy='at-least-three'))

(folder/'multiview-observations.json').write_text(json.dumps(rows,indent=2)+'\n')
truth=np.load(folder/'studio/capture/mesh.npz')['xyz'][:,0,21]
np.testing.assert_array_equal(truth,np.load(folder/'low-high/capture/mesh.npz')['xyz'][:,0,21])
summary={}
for r in rows:
    key=(r['method']+' '+(' + '.join(r['views']) if r['policy']=='all-listed' else r['policy']+' '+' + '.join(r['views']) if r['policy']=='pair-sensitivity' else r['policy']))
    counts=summary.setdefault(key,dict(accurate=0,inaccurate=0,withheld=0))
    r['error_cm']=None if r['xyz_m'] is None else float(100*np.linalg.norm(truth[r['tick']]-r['xyz_m']))
    outcome='withheld' if not r['accepted'] else ('accurate' if r['error_cm']<=protocol['maximum_wrist_error_cm'] else 'inaccurate')
    counts[outcome]+=1
assert all(sum(c.values())==len(times) for c in summary.values())
# Confirm agreement with the published two-camera baseline frame by frame.
original=json.loads((folder/'scores.json').read_text())
for r in original:
    group={r['layout']+'/'+v for v in ('front','orbit')}
    candidate,=[s for s in rows if s['policy']=='all-listed' and set(s['views'])==group and (s['tick'],s['method'])==(r['tick'],r['method'])]
    assert candidate['accepted']==r['accepted']
    np.testing.assert_allclose(candidate['error_cm'],r['error_cm'])
(folder/'multiview-scores.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+'\n')
print(json.dumps(summary,indent=2))
