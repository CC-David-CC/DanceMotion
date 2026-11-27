"""One geometry-pair policy derived from the accepted mechanical tree.

Same rigid link: no contact. Across a mechanical joint: only shapes that both
occupy its attachment region are excluded. All other shape pairs are enabled.
The attachment region has the largest incident reference-capsule radius (zero
if there is no incident capsule). It is fixed from topology and the reference
geometry, never fitted to a failed trajectory. Whole excluded geom pairs remain
an explicitly recorded modeling limitation; no mesh or mass is changed.
"""
from __future__ import annotations
import itertools
import math
import xml.etree.ElementTree as ET

POLICY_ID = 'dancemotion.rigid_links_and_joint_attachments.v1'
EPS = 1e-10
PAIR_SETTINGS = {'condim':'3', 'friction':'0.8 0.8 0.005 0.0001 0.0001',
    'solref':'0.01 1', 'solimp':'0.9 0.95 0.001 0.5 2', 'margin':'0', 'gap':'0'}


def require(ok, message):
    if not ok: raise ValueError(message)


def sub(a,b): return tuple(x-y for x,y in zip(a,b))
def add(a,b): return tuple(x+y for x,y in zip(a,b))
def mul(a,s): return tuple(x*s for x in a)
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
def norm(a): return math.hypot(*a)


def point_segment(p,a,b):
    ab=sub(b,a); q=dot(ab,ab)
    t=max(0.,min(1.,dot(sub(p,a),ab)/q)) if q else 0.
    return norm(sub(p,add(a,mul(ab,t))))


def point_triangle(p,a,b,c):
    """Euclidean distance to a closed, nondegenerate triangle."""
    ab,ac,ap=sub(b,a),sub(c,a),sub(p,a)
    d1,d2=dot(ab,ap),dot(ac,ap)
    if d1<=0 and d2<=0:return norm(ap)
    bp=sub(p,b);d3,d4=dot(ab,bp),dot(ac,bp)
    if d3>=0 and d4<=d3:return norm(bp)
    vc=d1*d4-d3*d2
    if vc<=0 and d1>=0 and d3<=0:
        return norm(sub(p,add(a,mul(ab,d1/(d1-d3)))))
    cp=sub(p,c);d5,d6=dot(ab,cp),dot(ac,cp)
    if d6>=0 and d5<=d6:return norm(cp)
    vb=d5*d2-d1*d6
    if vb<=0 and d2>=0 and d6<=0:
        return norm(sub(p,add(a,mul(ac,d2/(d2-d6)))))
    va=d3*d6-d5*d4
    if va<=0 and d4-d3>=0 and d5-d6>=0:
        return norm(sub(p,add(b,mul(sub(c,b),(d4-d3)/((d4-d3)+(d5-d6))))))
    denom=va+vb+vc
    require(abs(denom)>1e-30,'Degenerate hull triangle')
    return norm(sub(p,add(a,add(mul(ab,vb/denom),mul(ac,vc/denom)))))


def convex_hull_triangles(vertices):
    """Enumerate supporting triangles of these small, full-dimensional hulls.

    Coplanar duplicates are harmless: this is used only for attachment distance,
    not volume or mass. Runtime collision hulls remain MuJoCo's original hulls.
    """
    require(len(vertices)>=4 and all(len(p)==3 and all(math.isfinite(v) for v in p)
                                   for p in vertices),'Invalid convex-section vertices')
    faces=[];inside=[]
    for a,b,c in itertools.combinations(vertices,3):
        n=cross(sub(b,a),sub(c,a));length=norm(n)
        if length<1e-13:continue
        n=mul(n,1/length)
        ds=[dot(n,sub(p,a)) for p in vertices]
        if max(ds)<=EPS:
            faces.append((a,b,c));inside.append((a,n))
        elif min(ds)>=-EPS:
            faces.append((a,c,b));inside.append((a,mul(n,-1.)))
    require(bool(faces),'No convex hull boundary')
    return faces,inside


def convex_distance(p, hull):
    faces,planes=hull
    if all(dot(n,sub(p,a))<=EPS for a,n in planes):return 0.
    return min(point_triangle(p,*tri) for tri in faces)


def rigid_links(rig, profile):
    require(set(profile)==set(rig.order),'Joint profile differs from rig')
    link={};parents={}
    for name in rig.order:
        parent=rig.joints[name].parent
        if profile[name]['type']=='fixed':
            require(parent is not None,'Root cannot be fixed')
            link[name]=link[parent]
        else:
            require(profile[name]['type'] in ('free','ball','hinge'),'Unknown physical joint')
            link[name]=name;parents[name]=link[parent] if parent else None
    return link,parents


def build_policy(rig, profile, geoms, capsules, world_points):
    """world_points is the existing physical_profile.proxy_world_points function."""
    require(len({g['name'] for g in geoms})==len(geoms),'Duplicate geometry name')
    links,parents=rigid_links(rig,profile)
    pos,ori=rig.forward(); caps={c.name:c for c in capsules}
    radii={n:max((c.radius for c in capsules if n in (c.start,c.end)),default=0.) for n in parents}
    shapes={};hulls={};by_name={g['name']:g for g in geoms}
    for g in geoms:
        require(g['owner'] in links,'Unknown geometry owner')
        require(g['type'] in ('capsule','sphere','mesh'),'Unsupported contact geometry')
        points=world_points(g,pos,ori);shapes[g['name']]=points
        if g['type']=='mesh':hulls[g['name']]=convex_hull_triangles(points)
        else: require(g['reference_capsule'] in caps and g['radius']>0,'Invalid capsule binding')
    distances={}
    def at_attachment(g, joint):
        key=(g['name'],joint)
        if key not in distances:
            if g['type']=='mesh':d=convex_distance(pos[joint],hulls[g['name']])
            else:
                a,b=shapes[g['name']];d=max(0.,point_segment(pos[joint],a,b)-g['radius'])
            distances[key]=d
        return distances[key]<=radii[joint]+EPS
    enabled=[];excluded=[]
    for a,b in itertools.combinations(sorted(geoms,key=lambda g:g['name']),2):
        pair=[a['name'],b['name']];la,lb=links[a['owner']],links[b['owner']]
        if la==lb:
            excluded.append({'pair':pair,'reason':'same_rigid_link','link':la});continue
        joint=la if parents[la]==lb else lb if parents[lb]==la else None
        if joint is not None and at_attachment(a,joint) and at_attachment(b,joint):
            excluded.append({'pair':pair,'reason':'shared_joint_attachment','joint':joint,
                'attachment_radius_m':radii[joint],
                'geometry_distance_to_anchor_m':[distances[(a['name'],joint)],distances[(b['name'],joint)]]})
        else:enabled.append(pair)
    return {'schema':POLICY_ID,'geometry_count':len(geoms),'rigid_link_count':len(parents),
        'links':links,'link_parents':parents,'enabled_pairs':enabled,'excluded_pairs':excluded,
        'pair_settings':dict(PAIR_SETTINGS),
        'scope':'One actor, all 37 proxy geoms; floor contacts unchanged; explicit self-pair table.',
        'limitations':['Excluded attachment pairs are excluded as whole geoms, not only in a local joint region.',
            'Same-link overlap is part of the existing composite solids. Not full mesh/anatomy certification.',
            'No multi-actor policy, continuous-time collision or calibrated human contact model.']}


def add_contacts(xml,policy):
    root=ET.fromstring(xml)
    require(root.find('contact') is None,'Baseline already has an explicit contact policy')
    require(policy['schema']==POLICY_ID and policy['pair_settings']==PAIR_SETTINGS,'Unexpected contact policy')
    names={g.attrib['name'] for g in root.findall('.//worldbody//geom')}
    root.set('model','DanceMotion_self_contact_probe_v1')
    custom=root.find('custom')
    require(custom is not None and custom.find("text[@name='self_contact_profile']") is None,'Unexpected profile metadata')
    ET.SubElement(custom,'text',name='self_contact_profile',data=POLICY_ID)
    used=set(); contact=ET.SubElement(root,'contact')
    for i,pair in enumerate(policy['enabled_pairs']):
        require(len(pair)==2 and pair[0]!=pair[1] and set(pair)<=names and 'floor' not in pair,'Invalid self-contact pair')
        key=tuple(sorted(pair));require(key not in used,'Duplicate contact pair');used.add(key)
        ET.SubElement(contact,'pair',name=f'self_{i:04d}',geom1=pair[0],geom2=pair[1],**PAIR_SETTINGS)
    ET.indent(root,space='  ')
    new=ET.tostring(root,encoding='unicode')+'\n'
    verify_only_contacts_added(xml,new,policy)
    return new


def tree(node):return (node.tag,tuple(sorted(node.attrib.items())),tuple(tree(n) for n in node))


def verify_only_contacts_added(old,new,policy):
    a,b=ET.fromstring(old),ET.fromstring(new)
    contact=b.find('contact');require(contact is not None,'Missing contact graph')
    require(len(contact)==len(policy['enabled_pairs']),'Contact graph size changed')
    expected=[dict(name=f'self_{i:04d}',geom1=p[0],geom2=p[1],**PAIR_SETTINGS) for i,p in enumerate(policy['enabled_pairs'])]
    require(all(n.tag=='pair' and n.attrib==v for n,v in zip(contact,expected)),'Contact parameters differ')
    b.remove(contact)
    require(b.get('model')=='DanceMotion_self_contact_probe_v1','Wrong model identity')
    b.set('model',a.get('model'))
    custom=b.find('custom');record=custom.find("text[@name='self_contact_profile']")
    require(record is not None and record.get('data')==POLICY_ID,'Wrong collision profile metadata')
    custom.remove(record)
    require(tree(a)==tree(b),'Self-contact edited mechanics, gains, masks, constraints, or other model data')
