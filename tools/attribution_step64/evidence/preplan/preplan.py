"""Offline placement preplanning from accepted Step59 meshes; no native claim."""
from pathlib import Path
import copy
import gzip
import hashlib
import json
import sys
import time

BASE = Path(__file__).resolve().parents[2]
ROOT = BASE/'work/reference_project'
HERE = Path(__file__).resolve().parent
for directory in (ROOT/'src', ROOT/'tools/capture_step40', BASE/'work/step54_source', BASE/'work/step59_source'):
    sys.path.insert(0,str(directory))
import recorded_motion
import box_stage
import dm54_geometry as geometry
import dm59_measure as measure
import mesh_rays


def json_write(name,value):
    (HERE/name).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')


def main():
    begin=time.monotonic()
    x = float(sys.argv[1]) if len(sys.argv)>1 else -2.1142857142857143
    request=json.loads((BASE/'work/step52_source/examples/instances_03.json').read_text())
    request['instances'][2]['translation_xy_m']=[x,0.0]
    json_write('instances.json',request)
    clip,receipt=recorded_motion.compile_instances(ROOT,request)
    print('COMPILED',len(clip['frames']),flush=True)
    bounds=box_stage.measure_geometry(clip)
    json_write('bounds.json',bounds)
    print('ALL_FRAME_BOUNDS',bounds['minimum_actor_box_gap_m'],bounds['minimum_normalized_camera_margin'],flush=True)
    annotations=json.loads((BASE/'work/step62_audit/prior/data/capture_step52_sequence/annotations.json').read_text())
    cameras=annotations['cameras']
    plan=None
    results={}
    inputs={}
    for frame in (701,749,797):
        source=BASE/f'work/step62_audit/prior/data/occlusion_step59/meshes_{frame:06d}.json.gz'
        raw=source.read_bytes();inputs[str(source.relative_to(BASE))]=hashlib.sha256(raw).hexdigest()
        evidence=json.loads(gzip.decompress(raw))
        new=[]
        for row in evidence['objects']:
            name=row['metadata']['name']
            if not name.startswith('dancer_001.'):continue
            replacement=name.replace('dancer_001.','dancer_003.',1)
            copied=copy.deepcopy(row)
            copied['metadata']['name']=replacement
            copied['metadata']['matrix_world'][0][3] += x
            copied['metadata']['matrix_world'][1][3] += 1.2
            new.append(copied)
            evidence['registry'][replacement]={**evidence['registry'][name],'owner_id':'dancer_003'}
        evidence['objects'].extend(new)
        evidence['objects'].sort(key=lambda row:row['metadata']['name'])
        evidence['registry']=dict(sorted(evidence['registry'].items()))
        g=geometry.world_geometry(evidence,evidence['registry'])
        if plan is None:
            plan=measure.surface_plan(evidence,evidence['registry'])
            json_write('surface_plan.json',plan)
        points=measure.material_points(evidence,g,plan)
        index=measure.SurfaceIndex(g,mesh_rays)
        selected={sid:row for sid,row in plan['samples'].items() if row['owner_id']=='dancer_003'}
        record={}
        for cam,camera in cameras.items():
            print('QUERY',frame,cam,len(selected),flush=True)
            record[cam]={sid:measure.surface_exposure(points[sid]['point_world_m'],points[sid]['triangle_index'],
                            camera,descriptor,g,index,geometry) for sid,descriptor in selected.items()}
        results[str(frame)]=record
        json_write(f'evidence_{frame:06d}.json',record)
    common=[]
    perview={'room_NE':[],'room_SE':[]}
    ids=next(iter(results.values()))['room_NE']
    for sid in ids:
        valid=True
        for frame,rec in results.items():
            if not (rec['room_NE'][sid]['state']=='occluded_other_dancer' and rec['room_NE'][sid]['hit']['owner_id']=='dancer_002'
                    and rec['room_SE'][sid]['state']=='occluded_other_dancer' and rec['room_SE'][sid]['hit']['owner_id']=='dancer_001'
                    and any(rec[c][sid]['state']=='exposed_sample' for c in ('room_NW','room_SW'))):valid=False
        if valid:common.append(sid)
        for cam,blocker in (('room_NE','dancer_002'),('room_SE','dancer_001')):
            if all(rec[cam][sid]['state']=='occluded_other_dancer' and rec[cam][sid]['hit']['owner_id']==blocker
                   and any(rec[c][sid]['state']=='exposed_sample' for c in ('room_NW','room_SW')) for rec in results.values()):
                perview[cam].append(sid)
    summary={'translation_xy_m':[x,0.0],'offline_derived_geometry_only':True,
             'native_geometry_extraction_performed':False,'source_hashes':inputs,
             'frames':[701,749,797],'third_dancer_samples':len(ids),
             'common_two_blocker_witnesses':common,'per_view_witnesses':perview,
             'witness_details':{sid:plan['samples'][sid] for sid in set(common+sum(perview.values(),[]))},
             'elapsed_seconds':time.monotonic()-begin}
    json_write('preplan_report.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
