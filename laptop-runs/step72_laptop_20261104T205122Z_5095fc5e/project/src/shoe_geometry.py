"""One closed shoe per foot, bound to existing FK joints.
Upper and lower section depths are rest-shape parameters, in meters.
These parameters do not depend on floor height or the posed world state.
"""
import math
from kinematics import add, rotate
# joint, forward offset, half-width, upper depth, lower depth
STATIONS = (
    ('hindfoot', -.028, .028, .025, .055),
    ('hindfoot',  .000, .039, .036, .065),
    ('midfoot',   .000, .042, .036, .040),
    ('forefoot',  .000, .049, .040, .040),
    ('mtp',       .000, .047, .040, .040),
    ('toe',       .000, .035, .032, .040),
    ('toe',       .028, .014, .014, .020),
)

def shoe_mesh(positions, orientations, side, radial=12):
    if side not in ('left','right'): raise ValueError('Invalid foot')
    if not isinstance(radial,int) or isinstance(radial,bool) or radial<4 or radial%4:
        raise ValueError('radial must be a positive multiple of four (>=4)')
    vertices=[]; faces=[]; centers=[]
    for joint,forward,width,upper,lower in STATIONS:
        name=f'{side}_{joint}'; origin=positions[name]; orientation=orientations[name]
        centers.append(add(origin,rotate(orientation,(0,forward,0))))
        for k in range(radial):
            angle=2*math.pi*k/radial; s=math.sin(angle)
            z=(upper if s>=0 else lower)*s
            vertices.append(add(origin,rotate(orientation,(width*math.cos(angle),forward,z))))
    for ring in range(len(STATIONS)-1):
        for k in range(radial):
            a=ring*radial+k; b=ring*radial+(k+1)%radial
            c=(ring+1)*radial+k; d=(ring+1)*radial+(k+1)%radial
            faces.extend(((a,c,b),(b,c,d)))
    rear=len(vertices); vertices.append(centers[0]); front=len(vertices); vertices.append(centers[-1])
    last=(len(STATIONS)-1)*radial
    for k in range(radial):
        next_k=(k+1)%radial
        faces.extend(((rear,k,next_k),(front,last+next_k,last+k)))
    return vertices,faces

def shoe_region_indices(radial=12):
    """Vertex regions, not prescribed ground contacts or force estimates."""
    return {
        'heel':tuple(i*radial+k for i in (0,1) for k in range(radial)),
        'forefoot':tuple(i*radial+k for i in (3,4) for k in range(radial)),
        'toe':tuple(i*radial+k for i in (5,6) for k in range(radial)),
    }
