"""Joint first hits and stable, camera-independent surface probes.

The complete pose is simulator truth. Exposure is a sparse geometric measurement,
not anatomy visibility, pixel detectability, learned confidence, or reconstruction.
"""
from __future__ import annotations
import math
from collections import Counter, defaultdict
from dm59_common import require, encoded, digest

SURFACE_TOLERANCE_M = 1e-7
AXES = ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1))
STATES = ('exposed_sample','occluded_same_part','occluded_same_dancer','occluded_other_dancer',
          'occluded_environment','outside_camera_domain','boundary_unresolved')
SEMANTICS = {
    'complete_truth':'Original complete world pose and copied evaluated geometry; supervisor-only, not a prediction.',
    'joint_query':'Original Step54 half-open camera-near-plane to joint-center segment; same_dancer is NOT joint visibility.',
    'surface_query':'Near-plane to a declared material triangle centroid, including its endpoint within a separate numerical tolerance.',
    'surface_sampling':'At first sample, choose local triangle-centroid extrema along six signed object axes; deduplicate; freeze triangle vertex addresses.',
    'sample_coverage':'Sparse finite material samples, not an area fraction, dense segmentation, or proof that an entire part is invisible.',
    'fusion':'Union of exposed material sample IDs at exactly the same world sample, with contributing observation IDs; not learned fusion.',
    'unsupported':'No selected view exposes this sample. Its simulator target remains available, but a future prediction is not an observation.',
    'self_occlusion':'An earlier triangle of the same body or even the same rendered part blocks the sample.',
    'optics':'Inherited opaque two-sided pinhole profile; no transparency, blur, reflections-as-observations, or pixel observability claim.',
    'uncertainty':'Geometric boundary_unresolved is not a learned uncertainty estimate.',
}


def topology(evidence):
    return {r['metadata']['name']:{'vertices':r['metadata']['vertex_count'],
            'polygons':r['metadata']['polygons'],'triangles':r['loop_triangles']}
            for r in evidence['objects'] if r['metadata']['type']=='MESH'}


def surface_plan(evidence, registry):
    """Persistent barycentric addresses, independent of all cameras and pixels."""
    points={}; topo=topology(evidence)
    for row in evidence['objects']:
        name=row['metadata']['name']
        if row['metadata']['type']!='MESH' or registry[name]['kind']!='dancer':continue
        triangles=row['loop_triangles']; verts=row['vertices_local']
        centroids=[[math.fsum(verts[i][a] for i in t['vertices'])/3 for a in range(3)] for t in triangles]
        require(bool(centroids),'Empty body surface')
        chosen=defaultdict(list)
        for axis in AXES:
            index=max(range(len(centroids)),key=lambda i:(math.fsum(x*y for x,y in zip(axis,centroids[i])),-i))
            chosen[index].append(list(axis))
        for index,directions in sorted(chosen.items()):
            address=triangles[index]['vertices']
            ident='surface_'+digest(encoded([name,address,[1,1,1],3]))
            require(ident not in points,'Duplicate material sample identity')
            points[ident]={'object_name':name,'owner_id':registry[name]['owner_id'],
               'primitive':registry[name]['primitive'],'object_part':registry[name]['part'],
               'local_triangle_index':index,'vertex_indices':address,'barycentric':[1/3,1/3,1/3],
               'selection_axes':directions}
    require(points,'Missing material surface samples')
    return {'schema':'dancemotion.material_surface_probe_plan.v1','semantics':SEMANTICS,
            'surface_endpoint_tolerance_m':SURFACE_TOLERANCE_M,'topology':topo,'samples':dict(sorted(points.items()))}


def material_points(evidence,geometry,plan):
    require(topology(evidence)==plan['topology'],'Topology changed; material identities cannot be silently remapped')
    result={}
    for sid,s in plan['samples'].items():
        start,end=geometry['object_triangles'][s['object_name']]
        tid=start+s['local_triangle_index']; require(tid<end,'Sample triangle out of range')
        vertices=[geometry['vertices'][i] for i in geometry['triangles'][tid]]
        p=[math.fsum(v[a] for v in vertices)/3 for a in range(3)]
        result[sid]={'point_world_m':p,'triangle_index':tid}
    return result



class SurfaceIndex:
    """One inherited nearest-ray index plus endpoint tie witnesses.

    A deterministic nearest-triangle tie-break is valid for first-owner records,
    but cannot establish that a particular material sample is uniquely exposed.
    Only candidate exposure endpoints need this additional same-predicate audit.
    """
    def __init__(self, geometry, ray_module):
        self.geometry=geometry
        self.rays=ray_module.MeshRayIndex(geometry['vertices'],geometry['triangles'],geometry['object_names'])
        self.predicate=ray_module.ray_triangle_distance
        self.groups=[]
        for name,(start,end) in geometry['object_triangles'].items():
            points=[geometry['vertices'][v] for t in geometry['triangles'][start:end] for v in t]
            low=tuple(min(v[a] for v in points) for a in range(3))
            high=tuple(max(v[a] for v in points) for a in range(3))
            self.groups.append((low,high,start,end))

    def ray_cast(self,origin,direction,maximum):
        return self.rays.ray_cast(origin,direction,maximum)

    def endpoint_competitor(self,origin,direction,distance,point,target_triangle):
        tolerance=SURFACE_TOLERANCE_M
        maximum=math.nextafter(distance+tolerance,math.inf)
        nearest=None
        for low,high,start,end in self.groups:
            if any(point[a]<math.nextafter(low[a]-tolerance,-math.inf) or
                   point[a]>math.nextafter(high[a]+tolerance,math.inf) for a in range(3)):
                continue
            for tid in range(start,end):
                if tid==target_triangle:continue
                triangle=[self.geometry['vertices'][v] for v in self.geometry['triangles'][tid]]
                hit=self.predicate(origin,direction,triangle,maximum)
                if hit is not None and abs(hit-distance)<=tolerance and (nearest is None or (hit,tid)<nearest):
                    nearest=(hit,tid)
        if nearest is None:return None
        hit,tid=nearest;name=self.geometry['object_names'][tid];info=self.geometry['registry'][name]
        return {'triangle_index':tid,'object_name':name,'owner_id':info['owner_id'],
                'primitive':info['primitive'],'distance_m':hit,'distance_before_target_m':distance-hit}


def surface_exposure(point, triangle_id, camera, target, geometry, index, ray_module):
    q=ray_module.perspective_segment(point,camera)
    result={'state':'outside_camera_domain','domain_status':q['domain_status'],
            'projection':q['projection'],'hit':None,'target_distance_m':None,'endpoint_competitor':None}
    if q['segment'] is None:return result
    seg=q['segment'];dist=seg['max_distance_m'];result['target_distance_m']=dist
    hit=index.ray_cast(seg['origin_world'],seg['direction_world'],dist+SURFACE_TOLERANCE_M)
    result['state']='boundary_unresolved'
    if hit is None:return result
    p,tid,d=hit;name=geometry['object_names'][tid];info=geometry['registry'][name]
    result['hit']={'triangle_index':tid,'object_name':name,'owner_id':info['owner_id'],
                   'primitive':info['primitive'],'distance_m':d,'distance_before_target_m':dist-d}
    # A coincident foreign face is unresolved, never granted exposure by tolerance.
    if tid==triangle_id and abs(dist-d)<=SURFACE_TOLERANCE_M:
        result['endpoint_competitor']=index.endpoint_competitor(seg['origin_world'],seg['direction_world'],dist,point,triangle_id)
        if result['endpoint_competitor'] is None:result['state']='exposed_sample'
    elif d<dist-SURFACE_TOLERANCE_M:
        if info['owner_id'] is None:result['state']='occluded_environment'
        elif info['owner_id']!=target['owner_id']:result['state']='occluded_other_dancer'
        elif info['primitive']==target['primitive']:result['state']='occluded_same_part'
        else:result['state']='occluded_same_dancer'
    return result


def part_counts(plan, records):
    groups=defaultdict(Counter)
    require(set(records)==set(plan['samples']),'Missing or extra sample exposure')
    for sid,record in records.items():
        require(record['state'] in STATES,'Unknown exposure state')
        p=plan['samples'][sid];groups[(p['owner_id'],p['primitive'])][record['state']]+=1
    return [{'person_id':pid,'primitive':part,'samples':sum(c.values()),
             'counts':{s:c[s] for s in STATES},
             'exposure_scope':'sampled_material_points_only'} for (pid,part),c in sorted(groups.items())]


def measure_frame(frame, view_rows, evidence, plan, modules, *, progress=False):
    g=modules['dm54_geometry'];geom=g.world_geometry(evidence,evidence['registry'])
    index=SurfaceIndex(geom,modules['mesh_rays'])
    points=material_points(evidence,geom,plan)
    result={'schema':'dancemotion.oracle_view_evidence.v1','world_sample_id':frame['world_id'],
            'source_frame':frame['truth']['source_frame'],'time_seconds':frame['truth']['time_seconds'],
            'semantics':SEMANTICS,'views':{}}
    for view in view_rows:
        if progress: print(f'STEP59_SURFACE_QUERIES frame={result["source_frame"]} camera={view["camera_id"]} points={len(points)}',flush=True)
        probes={sid:surface_exposure(points[sid]['point_world_m'],points[sid]['triangle_index'],
                    view['camera'],plan['samples'][sid],geom,index,g) for sid in plan['samples']}
        rows=g.query_rows(frame['truth'],view['image'],view['camera'],geom,index)
        result['views'][view['id']]={'observation_id':view['observation_id'],'camera_id':view['camera_id'],
                   'joint_queries':rows,'surface_samples':probes,'parts':part_counts(plan,probes)}
    return result


def union_coverage(plan, view_records, observation_ids, *, world_sample_id):
    """Supervisor-only oracle coverage. Never averages completed poses or fills inputs.

Caller supplies validated co-observation records. Duplicates and foreign world/time
are rejected by the public Supervisor.coverage method before entering this function.
"""
    require(isinstance(observation_ids,(list,tuple)) and len(observation_ids)==len(set(observation_ids)),
            'Duplicate contributing observation')
    require(set(observation_ids)==set(view_records),'Coverage view inventory mismatch')
    require(isinstance(world_sample_id,str) and bool(world_sample_id),'Missing world target')
    for record in view_records.values():
        require(set(record['surface_samples'])==set(plan['samples']),'Incomplete view sample mask')
        require(all(r['state'] in STATES for r in record['surface_samples'].values()),'Unknown sample exposure state')
    witnesses={};unknown=[];indeterminate=[]
    for sid in plan['samples']:
        exposed=sorted(oid for oid in observation_ids if view_records[oid]['surface_samples'][sid]['state']=='exposed_sample')
        witnesses[sid]=exposed
        if not exposed:unknown.append(sid)
        if not exposed and any(view_records[o]['surface_samples'][sid]['state']=='boundary_unresolved' for o in observation_ids):
            indeterminate.append(sid)
    parts=defaultdict(lambda:{'samples':0,'exposed_samples':0,'unsupported_samples':0,'witness_observation_ids':set()})
    for sid,p in plan['samples'].items():
        v=parts[(p['owner_id'],p['primitive'])];v['samples']+=1
        if witnesses[sid]:v['exposed_samples']+=1;v['witness_observation_ids'].update(witnesses[sid])
        else:v['unsupported_samples']+=1
    rows=[{'person_id':pid,'primitive':part,**{k:(sorted(v) if isinstance(v,set) else v) for k,v in values.items()}}
           for (pid,part),values in sorted(parts.items())]
    return {'world_sample_id':world_sample_id,'observation_ids':sorted(observation_ids),
            'sample_witnesses':witnesses,'unsupported_sample_ids':unknown,'boundary_unresolved_sample_ids':indeterminate,
            'parts':rows,'complete_target_retained':True,'learned_fusion':False,'joint_positions_become_observed':False,
            'meaning':'Set union of sampled geometric exposure only; not recovered 3D state or learned confidence.'}
