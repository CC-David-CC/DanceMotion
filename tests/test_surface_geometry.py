"""Checks of the active mixed surface model; no claim of dynamics."""
import math
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from kinematics import make_dancer
from body_geometry import make_body_geometry
from surface_geometry import body_capsules, evaluate_surface
from foot_states import generate_foot_state, qx
from shoe_geometry import shoe_mesh
rig=make_dancer(); capsules=body_capsules(rig)
p,q=rig.forward(root_position=(0,0,1))
try: evaluate_surface(p,q,make_body_geometry(rig))
except ValueError: pass
else: raise AssertionError('Old foot capsules were silently included')
print('PASS: Obsolete foot capsules are rejected by the active surface model')

# Existing handstand still rests on its palms, not its shoes or head.
def qy(degrees):
    h=math.radians(degrees)/2; return (math.cos(h),0.,math.sin(h),0.)
rot={'pelvis':qx(180),'left_shoulder':qy(135),'right_shoulder':qy(-135)}
p,q=rig.forward(rotations=rot,root_position=(0,0,1))
s=evaluate_surface(p,q,capsules)
p,q=rig.forward(rotations=rot,root_position=(0,0,1-s['minimum_clearance']))
s=evaluate_surface(p,q,capsules)
assert all(c>=-1e-9 for c in s['clearances'].values())
for side in ('left','right'): assert abs(s['clearances'][f'{side}_palm_pad'])<1e-9
assert s['clearances']['head_volume']>.2
print('PASS: Handstand keeps both palm contacts and head clearance')

# Finite vertex positions, closed oriented topology, positive signed volume,
# translation covariance and no floor penetration on a bounded angle sweep.
# None of these assertions proves absence of self-intersections.
def signed_volume(vertices,faces):
    o=vertices[0]; total=0.
    for i,j,k in faces:
        a,b,c=[tuple(v[d]-o[d] for d in range(3)) for v in (vertices[i],vertices[j],vertices[k])]
        cross=(b[1]*c[2]-b[2]*c[1],b[2]*c[0]-b[0]*c[2],b[0]*c[1]-b[1]*c[0])
        total+=sum(a[d]*cross[d] for d in range(3))/6
    return total
cases=[(-35*t/60,35*t/60,0.) for t in range(61)]
cases += [(-60*t/60,-10*t/60,.15) for t in range(61)]
for a,m,gap in cases:
    pose=generate_foot_state(rig,a,m,gap); surf=pose['surface']
    for side in ('left','right'):
        mesh=surf['shoes'][side]; vertices=mesh['vertices']; faces=mesh['faces']
        assert len(vertices)==86 and len(faces)==168
        assert all(math.isfinite(x) for v in vertices for x in v)
        edges=Counter((u,v) for x,y,z in faces for u,v in ((x,y),(y,z),(z,x)))
        assert all(n==1 and edges[(v,u)]==1 for (u,v),n in edges.items())
        assert signed_volume(vertices,faces)>0
        for sample in (v for n,v in surf['shoe_region_samples'].items() if n.startswith(side+'_')):
            assert tuple(vertices[sample['vertex_index']])==tuple(sample['position'])
    shift=(1.3,-2.1,.7)
    moved={n:tuple(v[i]+shift[i] for i in range(3)) for n,v in pose['positions'].items()}
    translated=evaluate_surface(moved,pose['orientations'],capsules,floor_z=.7)
    assert max(abs(surf['clearances'][k]-translated['clearances'][k]) for k in surf['clearances'])<1e-9
print(f'PASS: {len(cases)} bounded foot states; closed, outward-oriented meshes and floor clearance')
print('PASS: Clearance is invariant when body and floor translate together')
print('SURFACE_GEOMETRY_SUCCESS')
