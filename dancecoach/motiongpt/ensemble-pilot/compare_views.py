"""Count camera complementarity for the same dancer, joint and tick in each ensemble."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
site=root.parents[1]/'site/6/ensemble-views'
views=['front','side','diagonal','low','orbit']
paired=np.zeros((5,5),dtype=int)
blocked=np.zeros(5,dtype=int)
any_alternative=0
unique=0
cases={}
for scene in sorted((root/'scenes').iterdir()):
    folder=scene/'blender'
    report=json.loads((folder/'report.json').read_text())
    classes=[];owners=[];pixels=[];ticks=None
    for view in views:
        with np.load(folder/(view+'.npz')) as data:
            if ticks is None:ticks=data['ticks']
            np.testing.assert_array_equal(ticks,data['ticks'])
            classes.append(data['first_surface_class'])
            owners.append(data['first_surface_owner'])
            pixels.append(data['uv_px'])
    classes=np.stack(classes);owners=np.stack(owners);pixels=np.stack(pixels)
    hit_other=classes==3
    own=classes==2
    blocked+=hit_other.sum(axis=(1,2,3))
    any_alternative+=int(np.sum(hit_other & own.any(axis=0)))
    for i in range(5):
        paired[i]+=(hit_other[i] & own).sum(axis=(1,2,3))
    groups={}
    for t in range(len(ticks)):
        group=[]
        for person,joint in np.argwhere(hit_other[:,t].any(axis=0)):
            samples={}
            for i,v in enumerate(views):
                owner=int(owners[i,t,person,joint])
                label=report['tracks'][owner-1]['id'] if owner>0 else report['classes'][str(classes[i,t,person,joint])]
                xy=pixels[i,t,person,joint]
                samples[v]=[round(float(xy[0]),2),round(float(xy[1]),2),label]
            group.append(dict(dancer=report['tracks'][person]['id'],joint=report['joints'][joint],views=samples))
        unique+=len(group)
        groups[int(ticks[t])]=group
    cases[scene.name]=groups
counts=dict(views=views,blocked_by_view=blocked.tolist(),target_first_in_second_view=paired.tolist(),
            blocked_rays=int(blocked.sum()),with_any_target_first=any_alternative,distinct_joint_times=unique)
assert counts['blocked_rays']==1224 and np.all(paired.diagonal()==0) and np.all(paired<=blocked[:,None])
(site/'occlusion-counts.json').write_text(json.dumps(counts,indent=2)+'\n')
for scene,groups in cases.items():
    (site/scene/'blocked-joints.json').write_text(json.dumps(groups,separators=(',',':'))+'\n')
print(counts)
