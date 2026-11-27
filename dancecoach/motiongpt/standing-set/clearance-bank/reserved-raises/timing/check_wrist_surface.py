"""Decompose accepted synchronous wrist errors using the rendered wrist cross section."""
import json
from pathlib import Path

import numpy as np

here=Path(__file__).resolve().parent
out=here/'stereo-delivery'
def read(path):
    return json.loads(path.read_text())

with np.load(here.parents[4]/'fixtures/cesium-man/skin.npz') as asset:
    rest,faces,weights,heads=[asset[k] for k in ('vertices','faces','weights','heads')]
    names=list(asset['names'])

def wrist_section(joint):
    axis=heads[joint]-heads[joint-1]
    signed=(rest-heads[joint])@axis
    arm_weight=weights[:,joint-1:joint+1].sum(axis=1)
    selected=faces[(arm_weight[faces].min(axis=1)>.8) & (signed[faces].min(axis=1)<0) &
                   (signed[faces].max(axis=1)>0)]
    edges=[]
    for tri in selected:
        crossings=[(a,b,signed[a]/(signed[a]-signed[b])) for a,b in zip(tri,np.roll(tri,-1))
                   if (signed[a]>0)!=(signed[b]>0)]
        assert len(crossings)==2
        edges.append(crossings)
    assert edges
    return edges

def center(vertices,edges):
    segments=np.array([[vertices[a]+frac*(vertices[b]-vertices[a]) for a,b,frac in e] for e in edges])
    return np.average(segments.mean(axis=1),axis=0,weights=np.linalg.norm(segments[:,1]-segments[:,0],axis=1))

accepted=[r for r in read(out/'reprojection-decisions.json') if r['lag']==0 and r['policy']=='latest' and r['accepted']]
rows=[]
for window,clip in sorted({(r['window'],r['clip']) for r in accepted}):
    cap=here.parent/window/clip/'capture'
    shots={s['source_tick']:s for s in read(cap/'scene.json')['shots'] if s['view']=='front'}
    with np.load(cap/'mesh.npz') as mesh:
        assert np.array_equal(mesh['faces'],faces)
        vertices=mesh['vertices'][:,0]
        pivots=mesh['xyz'][:,0]
    with np.load(here.parent/clip/'standing-controller-50hz-d450-world-arms2x/motion.npz') as motion:
        world=motion['positions_y_up'][:,:,[0,2,1]]*[1,-1,1]
    for r in [r for r in accepted if (r['window'],r['clip'])==(window,clip)]:
        s=shots[r['now']]
        t=s['tick']
        right=r['side']=='right'
        joint=names.index('Skeleton_arm_joint_R__3_' if right else 'Skeleton_arm_joint_L__2_')
        target=pivots[t,20+right]
        np.testing.assert_allclose(target,world[r['now'],20+right],atol=1e-5)
        wrist=center(vertices[t],wrist_section(joint))
        estimate=np.array(r['xyz'])
        error=estimate-target
        camera=np.linalg.inv(s['world_to_camera_cv'])[:3,3]
        ray=target-camera
        ray/=np.linalg.norm(ray)
        depth=error@ray
        direction=target-pivots[t,18+right]
        direction/=np.linalg.norm(direction)
        rows.append(dict(window=window,clip=clip,tick=r['now'],side=r['side'],
            pivot_error_cm=100*np.linalg.norm(error),surface_center_error_cm=100*np.linalg.norm(estimate-wrist),
            center_to_pivot_cm=100*np.linalg.norm(wrist-target),front_ray_component_cm=100*depth,
            front_transverse_cm=100*np.linalg.norm(error-depth*ray),along_forearm_cm=100*(error@direction),
            opposite_wrist_cm=100*np.linalg.norm(estimate-pivots[t,21-right])))
summary={}
for label,subset in [('all',rows),('over_10cm',[r for r in rows if r['pivot_error_cm']>10])]:
    summary[label]=dict(count=len(subset),nearer_opposite=sum(1 for r in subset if r['opposite_wrist_cm']<r['pivot_error_cm']),
                        ray_dominant=sum(1 for r in subset if abs(r['front_ray_component_cm'])>r['front_transverse_cm']),
                        max_center_to_pivot_cm=max(r['center_to_pivot_cm'] for r in subset),
                        median_cm={k:float(np.median([r[k] for r in subset])) for k in
                                   ('pivot_error_cm','surface_center_error_cm','center_to_pivot_cm','front_ray_component_cm','front_transverse_cm','along_forearm_cm')})
(out/'wrist-surface-errors.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+'\n')
print(summary)
