"""Independent-process recheck of complete stored mesh evidence and every query.

The same shared triangle predicate/index is used; this is not an independent
ray algorithm or a cryptographic proof of an untrusted Blender producer.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import math
import sys
from dm54_common import *
from dm54_binding import bind_inputs
from dm54_geometry import *


def verify_sample(sample, evidence, base, registry, core):
    number=sample['source_frame']
    require(evidence['source_frame']==number and evidence['subframe']==0.,'Wrong evaluated frame')
    reconstructed=snapshot_from_evidence(evidence)
    require(reconstructed==sample['snapshot_before']==sample['snapshot_after'], 'Mesh evidence snapshot differs')
    images=[im for im in base['images'] if im['source_frame']==number]
    require(len(images)==4, 'Incomplete camera/frame coverage')
    for im in images:
        require(reconstructed['sha256']==im['native_witness']['scene_snapshot_before'], 'Mesh evidence is not bound to accepted RGB geometry')
        require(reconstructed['cameras'][im['camera_id']]==im['native_witness']['camera_signature'], 'Camera moved')
    require(sample['geometry_audit']['source_frame']==number, 'Wrong native geometry audit frame')
    core.check_geometry_audit(sample['geometry_audit']['geometry'],len(base['frames'][0]['people']))
    material=sample['opaque_materials']
    require(len(material['materials'])==material['fingerprint']['materials'], 'Missing material profile')
    require(len({m['name'] for m in material['materials']})==len(material['materials']), 'Duplicate material profile')
    for m in material['materials']:
        require(set(m)=={'name','alpha','transmission','backface_culling','surface','volume','displacement'}
                and m['alpha']==1. and m['transmission']==0. and m['backface_culling'] is False
                and m['surface']=='one_active_principled' and m['volume'] is False and m['displacement'] is False,
                'Unqualified optical surface profile')
    used={name for row in evidence['objects'] if row['metadata']['type']=='MESH'
          for name in row['metadata']['material_names']}
    require(used=={m['name'] for m in material['materials']}, 'Material inventory does not cover every mesh')
    geo=world_geometry(evidence,registry)
    require(sample['mesh_objects']==len(registry) and sample['vertices']==len(geo['vertices'])
            and sample['triangles']==len(geo['triangles']), 'Incomplete mesh evidence counts')
    return geo


def verify_queries(actual, expected):
    require(len(actual)==len(expected), 'Missing query records')
    for row,ref in zip(actual,expected):
        require(set(row)==set(ref), 'Unexpected query record fields')
        for key in ('source_frame','time_seconds','source_sample_index','camera_id','person_id','joint',
                    'recording_sample','joint_world_m','original_projection'):
            require(row[key]==ref[key], 'Existing source label changed in sidecar: '+key)
        close_records(row['surface'],ref['surface'])


def reverify(root, output, plan, bundle, manifests, core):
    base=manifests['single_small']
    require(output.get('schema')=='dancemotion.first_surface_observations.v1'
            and output.get('status')=='FIRST_SURFACE_OBSERVATIONS_WRITTEN', 'Incomplete observation result')
    require(output['semantics']==SEMANTICS, 'Observation semantics changed')
    require(output['input_sha256']==plan['input_sha256'] and output['inputs_unchanged'] is True, 'Input preservation mismatch')
    require(output['capture_annotations']==plan['capture_annotations'], 'Wrong lighting-image binding')
    require(output['source_frames']==list(FRAMES) and output['person_ids']==bundle['plan']['ids'], 'Wrong source scope')
    require(output['rendered_images']==output['simulation_steps']==0 and output['animation_rebuilt'] is False
            and output['native_scene_saved'] is False and output['visibility_evaluated'] is False,
            'Unpermitted rendering/simulation or visibility claim')
    require(output['native']['blender_version']=='5.0.1', 'Unqualified Blender version')
    room=output['native']['room']
    require(room['status']=='BOX_STAGE_NATIVE_VERIFIED' and room['room_surfaces_checked']==6
            and room['perspective_projection_checks']==3840
            and room['projection_tolerance_px']==core.PROJECTION_TOLERANCE_PX
            and 0 <= room['maximum_projection_error_px'] <= core.PROJECTION_TOLERANCE_PX,
            'Native room/camera audit failed')
    controls=strict(safe(root,output['native']['controls_file']).read_bytes())
    expected_labels=['other_dancer_nearest','same_owner_different_primitive','excluded_joint_endpoint',
                     'out_of_image','evaluated_shape_key_reveals_back','no_surface','near_plane_excludes_front']
    require(controls.get('status')=='NATIVE_SURFACE_CONTROLS_VERIFIED'
            and [r['label'] for r in controls['cases']]==expected_labels
            and controls['rendered_images']==controls['simulation_steps']==0
            and controls['temporary_scene_removed'] is True, 'Incomplete native controls')
    expected_classes=['other_dancer','same_dancer','no_intersection','outside_camera_domain',
                      'same_dancer','no_intersection','no_intersection']
    for r,expected in zip(controls['cases'],expected_classes):
        require(r['expected']==expected and r['observation']['classification']==expected,'Native control failed')
    from kinematics import make_dancer
    from surface_geometry import body_capsules
    from mesh_rays import MeshRayIndex
    registry=registry_for(bundle['plan']['ids'],body_capsules(make_dancer()),bundle['clip']['stage'])
    require(output['registry']==registry,'Changed surface ownership registry')
    require([s['source_frame'] for s in output['samples']]==list(FRAMES),'Missing sample geometry evidence')
    all_expected=[];worst_projection=0.;coverage=[]
    for sample,truth in zip(output['samples'],base['frames']):
        number=truth['source_frame']
        require(sample['source_frame']==number and sample['time_seconds']==truth['time_seconds'],'Sample timestamp changed')
        require(sample['mesh_file']==f'{WORK}/meshes_{number:06d}.json.gz','Unexpected mesh evidence path')
        path=safe(root,sample['mesh_file']);require(sha(path)==sample['mesh_sha256'],'Mesh evidence hash differs')
        ev=load_gzip(path);geo=verify_sample(sample,ev,base,registry,core)
        accepted=next(im for im in manifests['single_soft']['images'] if im['source_frame']==number)['native_witness']['materials_before']
        require(sample['opaque_materials']['fingerprint']==accepted,'Optical material profile not bound to accepted material snapshot')
        index=MeshRayIndex(geo['vertices'],geo['triangles'],geo['object_names'])
        for im in (i for i in base['images'] if i['source_frame']==number):
            cam=im['camera_id']
            pixels=sample['native_projected_joint_pixels'][cam]
            require(set(pixels)==set(p['id'] for p in im['people']),'Missing native person projection')
            for p in im['people']:
                require(set(pixels[p['id']])==set(p['joints']),'Missing native joint projection')
                for joint,j in p['joints'].items():
                    xy=vector(pixels[p['id']][joint],2)
                    d=math.dist(xy,j['pixel_xy']);require(d<=core.PROJECTION_TOLERANCE_PX,'Native projected joint differs')
                    worst_projection=max(worst_projection,d)
            rows=query_rows(truth,im,base['cameras'][cam],geo,index)
            all_expected.extend(rows)
            print(f'STEP54_NEAREST_HIT_RECHECK frame={number} camera={cam} queries={len(rows)}',flush=True)
        coverage.append({'source_frame':number,'objects':len(registry),'vertices':len(geo['vertices']),
                         'triangles':len(geo['triangles']), 'snapshot_sha256':sample['snapshot_before']['sha256']})
    require(len(all_expected)==3840,'Incomplete intended query grid')
    verify_queries(output['queries'],all_expected)
    by_camera={cam:counts([r for r in all_expected if r['camera_id']==cam]) for cam in core.CAMERAS}
    by_person={pid:counts([r for r in all_expected if r['person_id']==pid]) for pid in bundle['plan']['ids']}
    pairs=Counter((r['person_id'],r['surface']['hit']['owner_id']) for r in all_expected
                  if r['surface']['classification']=='other_dancer')
    return {'schema':'dancemotion.first_surface_verification.v1', 'status':'GEOMETRIC_FIRST_SURFACE_VERIFIED',
            'queries':len(all_expected),'existing_rgb_images':36,'new_rgb_images':0,
            'geometric_camera_time_groups':12,'lighting_conditions':list(PROFILES),
            'classification_counts':counts(all_expected),'counts_by_camera':by_camera,'counts_by_person':by_person,
            'other_dancer_pairs':[{'target':a,'first_surface_owner':b,'queries':n} for (a,b),n in sorted(pairs.items())],
            'complete_mesh_coverage':coverage,'maximum_native_projection_discrepancy_px':worst_projection,
            'projection_tolerance_px':core.PROJECTION_TOLERANCE_PX,'geometry_tolerance_m':core.GEOMETRY_TOLERANCE_M,
            'native_controls':len(controls['cases']),'all_original_labels_preserved':True,
            'nearest_queries_recomputed_from_complete_evidence':True,
            'verification_algorithm':'separate_process_reconstruction_using_shared_MeshRayIndex_and_triangle_predicate',
            'visibility_evaluated':False,'learned_perception_evaluated':False,
            'limitations':[
                'First surface on a near-plane-to-joint half-open segment, not anatomical or image visibility.',
                'Same-dancer hits can be any part of that dancer; object attribution is retained.',
                'Shared floating-point triangle predicate, not an exact-arithmetic or independent-algorithm certificate.',
                'Native tessellation is Blender evidence; offline checks audit its polygon coverage and retained bytes.',
                'Mesh/material provenance is local native evidence bound to prior snapshots, not proof against an untrusted producer.',
                'No segmentation masks, learned tracking, new physics, RGB rendering, or training qualification.',
                'Only the three selected samples are measured; unobserved obstruction categories are not invented.'
            ]}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',default='.')
    args=p.parse_args();root=Path(args.project).expanduser().resolve()
    verify_package();modules,bundle,manifests,hashes=bind_inputs(root)
    plan=strict(safe(root,WORK+'/plan.json').read_bytes())
    require(plan['input_sha256']==hashes,'Plan/source hashes changed')
    raw=safe(root,WORK+'/observations.json').read_bytes();observations=strict(raw)
    result=reverify(root,observations,plan,bundle,manifests,modules['capture_core'])
    recheck(root,hashes)
    result['observations_sha256']=sha_bytes(raw);result['inputs_unchanged']=True
    from dm54_review import make_preview
    page=make_preview(manifests,observations,result)
    publish(safe(root,VIEW+'/index.html',False),page)
    publish(safe(root,VIEW+'/review.js',False),(HERE/'review.js').read_bytes())
    result['preview']={'path':VIEW+'/index.html','sha256':sha_bytes(page)}
    result['viewer_js_sha256']=sha(safe(root,VIEW+'/review.js'))
    recheck(root,hashes)
    publish(safe(root,WORK+'/report.json',False),result)
    print('GEOMETRIC_FIRST_SURFACE_VERIFIED',flush=True)
    print('Queries: 3840 | Existing RGB images: 36 | New RGB images: 0',flush=True)
    print('First-surface counts: '+str(result['classification_counts']),flush=True)
    print('Geometric obstruction evidence only. Anatomical visibility and learned perception remain unmeasured.',flush=True)
if __name__=='__main__':main()
