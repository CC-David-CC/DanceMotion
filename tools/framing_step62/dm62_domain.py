"""Whole-mesh camera-domain measurements, distinct from surface obstruction.

A triangle can cross the image even when all its vertices and joint centers are
outside. Clip actual evaluated triangles against all six frustum planes. This
is a geometric support test, not raster coverage, visibility or photometry.
"""
from __future__ import annotations
import math
from dm62_common import require


def finite_vec(p):
    require(isinstance(p,(list,tuple)) and len(p)==3 and all(type(x) in (int,float) and math.isfinite(x) for x in p),'Invalid point')
    return list(p)


def planes(camera):
    k=camera['K'];w,h=camera['native_signature']['resolution'];near,far=camera['native_signature']['clip']
    raw=[(0,0,1,-near),(0,0,-1,far),(k[0][0],0,k[0][2],0),
         (-k[0][0],0,w-k[0][2],0),(0,k[1][1],k[1][2],0),(0,-k[1][1],h-k[1][2],0)]
    return [tuple(x/math.hypot(*p[:3]) for x in p) for p in raw]


def distance(p,plane):return math.fsum(a*b for a,b in zip(p,plane))+plane[3]


def clip_triangle(triangle,halfspaces):
    """Closed convex clipping; never use vertex-only rejection for a crossing face."""
    poly=[finite_vec(v) for v in triangle];require(len(poly)==3,'Expected triangle')
    for plane in halfspaces:
        if not poly:break
        result=[];a=poly[-1];da=distance(a,plane)
        for b in poly:
            db=distance(b,plane)
            if (da>=0) != (db>=0):
                u=da/(da-db)
                result.append([x+(y-x)*u for x,y in zip(a,b)])
            if db>=0:result.append(b)
            a,da=b,db
        poly=result
    return poly


def polygon_area(poly):
    if len(poly)<3:return 0.
    a=poly[0];areas=[]
    for b,c in zip(poly[1:],poly[2:]):
        u=[x-y for x,y in zip(b,a)];v=[x-y for x,y in zip(c,a)]
        cross=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]]
        areas.append(math.hypot(*cross)/2)
    return math.fsum(areas)


def measure_domain(geometry,camera):
    e=camera['world_to_camera_cv_4x4'];halfspaces=planes(camera)
    vertices=[[math.fsum(e[i][j]*p[j] for j in range(3))+e[i][3] for i in range(3)] for p in geometry['vertices']]
    ds=[[distance(v,plane) for plane in halfspaces] for v in vertices]
    byowner={}
    for i,t in enumerate(geometry['triangles']):
        owner=geometry['owners'][i]
        if owner is None:continue
        q=byowner.setdefault(owner,{'vertex_indices':set(),'triangles':0,'intersecting_triangles':0,'positive_area_triangles':0})
        q['vertex_indices'].update(t);q['triangles']+=1
        vals=[ds[v] for v in t]
        if any(all(v[p]<0 for v in vals) for p in range(6)):continue
        poly=clip_triangle([vertices[v] for v in t],halfspaces)
        if poly:q['intersecting_triangles']+=1
        if polygon_area(poly)>0:q['positive_area_triangles']+=1
    results={}
    for owner,q in sorted(byowner.items()):
        indices=sorted(q.pop('vertex_indices'));inside=sum(all(x>=0 for x in ds[v]) for v in indices)
        depth=min(vertices[v][2] for v in indices)
        # The first migration deliberately broadens image framing only. It does
        # not invent coordinates for focal-plane or behind-camera targets.
        require(depth>1e-12,'This camera experiment requires actor geometry in the front half-space')
        if inside==len(indices):relation='full'
        elif q['intersecting_triangles']==0:relation='outside'
        elif q['positive_area_triangles']>0:relation='partial'
        else:relation='boundary_only'
        k=camera['K'];w,h=camera['native_signature']['resolution'];margins=[]
        for v in indices:
            x,y,z=vertices[v];u=k[0][0]*x/z+k[0][2];vv=k[1][1]*y/z+k[1][2]
            margins.append(min(u/w,1-u/w,vv/h,1-vv/h))
        results[owner]={**q,'vertices':len(indices),'vertices_inside_frustum':inside,'vertices_outside_frustum':len(indices)-inside,
                        'relation':relation,'minimum_camera_depth_m':depth,'minimum_normalized_image_margin':min(margins)}
    values=[r['relation'] for r in results.values()]
    require(values,'No registered actors')
    overall='full' if all(x=='full' for x in values) else ('outside' if all(x=='outside' for x in values) else 'partial')
    return {'schema':'dancemotion.actor_frustum_measurement.v1','actors':results,'relation':overall,
            'body_geometry_in_view':any(r['intersecting_triangles']>0 for r in results.values()),
            'method':'actual evaluated actor triangles clipped against six closed pinhole frustum planes',
            'scope':'direct geometric intersection only; shadows, reflections and image detectability are not tested'}


def check_design(rows,design):
    require([r['source_frame'] for r in rows]==design['frames'],'Framing sample selection changed')
    for row,expected in zip(rows,design['required_relations']):
        m=row['domain'];require(m['relation']==expected,'Required framing condition absent at '+str(row['source_frame']))
        require(sorted(m['actors'])==design['expected_actor_ids'],'Actor truth dropped or renamed')
        if expected=='full':
            require(all(a['minimum_normalized_image_margin']>=design['minimum_full_margin'] for a in m['actors'].values()),'Full sample lost margin')
        elif expected=='partial':
            require(any(a['relation']=='partial' and a['vertices_inside_frustum']>0 and a['vertices_outside_frustum']>0 for a in m['actors'].values()),'Partial sample must actually cut an actor')
        elif expected=='outside':
            require(not m['body_geometry_in_view'] and all(a['intersecting_triangles']==0 for a in m['actors'].values()),'An actor triangle still enters the empty view')
