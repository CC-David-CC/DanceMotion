"""Active body surface: non-foot capsules plus two exact shoe meshes.
Signed distances concern the horizontal floor only. No dynamics, self-
collision, force estimate or mesh self-intersection certification.
"""
import math
from body_geometry import make_body_geometry, floor_clearances
from shoe_geometry import shoe_mesh, shoe_region_indices

FOOT_JOINTS = frozenset(('ankle','hindfoot','midfoot','forefoot','mtp','toe'))

def replaced_by_shoe(volume):
    return all(name.rsplit('_',1)[-1] in FOOT_JOINTS for name in (volume.start,volume.end))

def body_capsules(rig):
    return tuple(c for c in make_body_geometry(rig) if not replaced_by_shoe(c))

def evaluate_surface(positions, orientations, capsules, floor_z=0.0):
    """Evaluate the same shoe vertices rendered by Blender.

    A triangle's signed distance to a plane is affine, so its minimum
    lies at a vertex. This is exact for this piecewise-linear mesh,
    not a smooth shoe or a future subdivision modifier.
    """
    if not math.isfinite(floor_z): raise ValueError('Non-finite floor height')
    if any(replaced_by_shoe(c) for c in capsules):
        raise ValueError('Obsolete foot capsules cannot coexist with active shoe meshes')
    clearances=floor_clearances(positions,capsules,floor_z)
    shoes={}; samples={}
    regions=shoe_region_indices()
    for side in ('left','right'):
        vertices, faces=shoe_mesh(positions,orientations,side)
        if not all(math.isfinite(x) for v in vertices for x in v):
            raise ValueError('Non-finite shoe vertex')
        shoes[side]={'vertices':vertices,'faces':faces}
        clearances[f'{side}_shoe']=min(v[2] for v in vertices)-floor_z
        for region,indices in regions.items():
            index=min(indices,key=lambda i: vertices[i][2])
            point=vertices[index]
            samples[f'{side}_{region}']={
                'vertex_index':index, 'position':point,
                'clearance':point[2]-floor_z,
            }
    if not clearances or not all(math.isfinite(v) for v in clearances.values()):
        raise ValueError('Invalid surface clearances')
    return {'clearances':clearances,'minimum_clearance':min(clearances.values()),
            'shoes':shoes,'shoe_region_samples':samples}
