#!/usr/bin/env python3
"""Constructed geometry/IO controls plus actual accepted source-file checks.

No native Blender, image rendering or observed occlusion result is established
by this suite. Native controls are run separately by dm54_native.py.
"""
from __future__ import annotations
import argparse
import ast
import copy
import gzip
import hashlib
import importlib.util
import json
import math
import random
import sys
import tempfile
from pathlib import Path
import unittest
from unittest import mock

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from dm54_common import *
from dm54_binding import compare_captures, load_accepted_metadata, bind_inputs
from dm54_geometry import *
from dm54_verify import verify_queries, verify_sample, reverify

ROOT=None
CORE=None


def calibration():
    return CORE.calibration({'resolution':[1280,720],
         'matrix_world':[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]],
         'type':'PERSP','ortho_scale':6.,'lens':20.,'sensor_fit':'HORIZONTAL',
         'sensor_width':36.,'sensor_height':20.25,'shift':[0.,0.],'clip':[.05,100.]})


def evidence(objects=None):
    objects=objects or [('front',-2.,'B'),('back',-4.,'A')]
    rows=[];registry={}
    for name,z,owner in sorted(objects):
        registry[name]={'owner_id':owner,'kind':'environment' if owner is None else 'dancer',
                        'primitive':'test_surface','part':'mesh'}
        rows.append({'metadata':{'name':name,'type':'MESH','hide_render':False,
            'matrix_world':[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]],
            'material_names':['Body'],'vertex_count':3,'polygons':[[0,1,2]]},
            'vertices_local':[[-1.,-1.,z],[1.,-1.,z],[0.,1.,z]],
            'loop_triangles':[{'vertices':[0,1,2],'polygon_index':0}]})
    return {'schema':MESH_SCHEMA,'source_frame':401,'subframe':0.,'objects':rows,'registry':registry}


def geom_index(ev):
    from mesh_rays import MeshRayIndex
    geo=world_geometry(ev,ev['registry'])
    return geo,MeshRayIndex(geo['vertices'],geo['triangles'],geo['object_names'])


def observation(ev=None,point=None,owner='A',cam=None):
    ev=ev or evidence();geo,index=geom_index(ev)
    return surface_observation(point or [0.,0.,-5.],cam or calibration(),owner,geo,index)


class PerspectiveTests(unittest.TestCase):
    def test_axis_and_near_plane(self):
        q=perspective_segment([0.,0.,-5.],calibration())
        self.assertEqual(q['projection']['pixel_xy'],[640.,360.])
        self.assertAlmostEqual(q['segment']['origin_world'][2],-.05)
        self.assertAlmostEqual(q['segment']['max_distance_m'],4.95)
    def test_off_axis_near_is_depth_not_euclidean_length(self):
        q=perspective_segment([2.,0.,-5.],calibration());s=q['segment']
        self.assertAlmostEqual(s['origin_world'][2],-.05)
        self.assertGreater(s['near_start_distance_m'],.05)
        self.assertAlmostEqual(s['origin_world'][0],.02)
    def test_translated_rotated_camera(self):
        c=calibration();sig=c['native_signature'];sig['matrix_world']=[[0.,0.,1.,2.],[0.,1.,0.,3.],[-1.,0.,0.,4.],[0.,0.,0.,1.]]
        c=CORE.calibration(sig);s=perspective_segment([-3.,3.,4.],c)['segment']
        self.assertAlmostEqual(s['origin_world'][0],1.95);self.assertEqual(s['direction_world'],[-1.,0.,0.])
    def test_native_float32_calibrations_share_projector(self):
        base=strict(safe(ROOT,'data/capture_step52_ten_smoke/annotations.json').read_bytes())
        frames={f['source_frame']:f for f in base['frames']}
        checked=0
        for im in base['images']:
            truths={p['id']:p for p in frames[im['source_frame']]['people']}
            for p in im['people']:
                for j,proj in p['joints'].items():
                    q=perspective_segment(truths[p['id']]['joints_world_m'][j],base['cameras'][im['camera_id']])
                    self.assertEqual(q['domain_status'],'query');close_records(q['projection'],proj)
                    e=base['cameras'][im['camera_id']]['world_to_camera_cv_4x4'];o=q['segment']['origin_world']
                    z=math.fsum(e[2][i]*o[i] for i in range(3))+e[2][3]
                    self.assertLess(abs(z-base['cameras'][im['camera_id']]['native_signature']['clip'][0]),1e-12)
                    checked+=1
        self.assertEqual(checked,3840)
    def test_behind_focal_plane_not_a_visible_claim(self):
        for p in ([0.,0.,5.],[0.,0.,0.]):
            self.assertEqual(observation(point=p)['classification'],'outside_camera_domain')
    def test_near_and_far_domain(self):
        for p,reason in [([0.,0.,-.01],'before_near_clip'),([0.,0.,-101.],'beyond_far_clip'),([0.,0.,-.05],'empty_near_clip_segment')]:
            self.assertEqual(perspective_segment(p,calibration())['domain_status'],reason)
    def test_outside_image(self):
        self.assertEqual(perspective_segment([100.,0.,-5.],calibration())['domain_status'],'outside_image')
    def test_invalid_camera_calibration_rejected(self):
        c=calibration();c['K'][0][0]+=1
        with self.assertRaises(ValueError):perspective_segment([0.,0.,-5.],c)
    def test_nonfinite_and_boolean_points(self):
        for x in [float('nan'),float('inf'),True]:
            with self.assertRaises(ValueError):perspective_segment([x,0.,-5.],calibration())
    def test_original_camera_and_points_not_mutated(self):
        c=calibration();p=[1.,0.,-5.];before=copy.deepcopy((c,p));perspective_segment(p,c)
        self.assertEqual((c,p),before)


class NearestTests(unittest.TestCase):
    def test_nearest_not_first_registered(self):
        o=observation();self.assertEqual(o['classification'],'other_dancer');self.assertEqual(o['hit']['object_name'],'front')
    def test_same_dancer_is_not_visibility(self):
        o=observation(owner='B');self.assertEqual(o['classification'],'same_dancer')
        self.assertNotIn('visible',o);self.assertIn('NOT anatomical',SEMANTICS['purpose'])
    def test_environment_surface(self):
        self.assertEqual(observation(evidence([('wall',-2.,None)]))['classification'],'environment')
    def test_no_hit_and_endpoint_excluded(self):
        ev=evidence([('end',-5.,'A'),('beyond',-6.,'B')]);self.assertEqual(observation(ev)['classification'],'no_intersection')
    def test_near_clipped_surface_does_not_obstruct(self):
        ev=evidence([('early',-.02,'B'),('back',-4.,'A')]);self.assertEqual(observation(ev)['hit']['object_name'],'back')
    def test_exact_tie_rule(self):
        ev=evidence([('aaa',-2.,'A'),('zzz',-2.,'B')]);self.assertEqual(observation(ev)['hit']['object_name'],'aaa')
    def test_hit_triangle_and_depth_correspond(self):
        o=observation();h=o['hit'];self.assertAlmostEqual(h['distance_m'],1.95)
        self.assertAlmostEqual(h['camera_distance_m'],2.);self.assertAlmostEqual(h['distance_before_joint_m'],3.)
    def test_wrong_owner_or_depth_rejected(self):
        good=observation()
        for key,value in [('owner_id','A'),('distance_m',3.),('triangle_index',0)]:
            bad=copy.deepcopy(good);bad['hit'][key]=value
            with self.assertRaises(ValueError):close_records(bad,good)
    def test_false_no_hit_rejected(self):
        good=observation();bad=copy.deepcopy(good);bad['classification']='no_intersection';bad['hit']=None
        with self.assertRaises(ValueError):close_records(bad,good)
    def test_farther_intersecting_triangle_does_not_pass(self):
        ev=evidence();good=observation(ev);bad=observation(evidence([('back',-4.,'A')]))
        with self.assertRaises(ValueError):close_records(bad,good)
    def test_index_matches_exhaustive_same_predicate(self):
        from first_surface import ray_triangle_distance
        rng=random.Random(54)
        ev=evidence([(f't{i:03d}',-rng.uniform(.2,9.),'A') for i in range(60)])
        # Unequal depths and independent offsets exercise nearest selection and pruning.
        for row in ev['objects']:
            dx=rng.uniform(-3.,3.);dy=rng.uniform(-2.,2.)
            for v in row['vertices_local']:v[0]+=dx;v[1]+=dy
        geo,idx=geom_index(ev)
        for _ in range(60):
            d=[rng.uniform(-.5,.5),rng.uniform(-.4,.4),-1.];o=[0.,0.,-.05]
            hits=[]
            for i,t in enumerate(geo['triangles']):
                dist=ray_triangle_distance(o,d,[geo['vertices'][j] for j in t],10.)
                if dist is not None:hits.append((dist,i))
            result=idx.ray_cast(o,d,10.)
            self.assertEqual(None if result is None else (result[2],result[1]),min(hits) if hits else None)
    def test_viewpoint_can_change_owner_without_changing_identity(self):
        ev=evidence();o=observation(ev);self.assertEqual(o['hit']['owner_id'],'B')
        c=calibration();c['native_signature']['matrix_world'][0][3]=2.;c=CORE.calibration(c['native_signature'])
        # At z=-2 the ray is x=1.2 (outside); at z=-4 it is x=.4 (inside).
        q=observation(ev,cam=c);self.assertEqual(q['classification'],'same_dancer');self.assertEqual(q['hit']['object_name'],'back')


class MeshEvidenceTests(unittest.TestCase):
    def test_complete_copied_geometry(self):
        ev=evidence();g,idx=geom_index(ev);self.assertEqual(len(g['triangles']),2);self.assertEqual(idx.object_count,2)
    def test_snapshot_matches_existing_serialization(self):
        ev=evidence();h=hashlib.sha256()
        import struct
        for row in ev['objects']:
            h.update(json.dumps(row['metadata'],sort_keys=True,allow_nan=False).encode())
            for v in row['vertices_local']:h.update(struct.pack('>ddd',*v))
        self.assertEqual(h.hexdigest(),snapshot_from_evidence(ev)['sha256'])
    def test_snapshot_binds_local_geometry_and_transforms(self):
        ev=evidence();before=snapshot_from_evidence(ev)
        for target in ('vertex','matrix','topology'):
            bad=copy.deepcopy(ev)
            if target=='vertex':bad['objects'][0]['vertices_local'][0][0]+=.001
            elif target=='matrix':bad['objects'][0]['metadata']['matrix_world'][0][3]+=.001
            else:bad['objects'][0]['metadata']['polygons'][0].reverse()
            self.assertNotEqual(before,snapshot_from_evidence(bad))
    def test_missing_and_foreign_mesh_rejected(self):
        ev=evidence();bad=copy.deepcopy(ev);bad['objects'].pop()
        with self.assertRaises(ValueError):world_geometry(bad,ev['registry'])
        bad=copy.deepcopy(ev);bad['registry']['front']['owner_id']='C'
        with self.assertRaises(ValueError):world_geometry(bad,ev['registry'])
    def test_missing_triangle_rejected(self):
        ev=evidence();ev['objects'][0]['loop_triangles']=[]
        with self.assertRaises(ValueError):world_geometry(ev,ev['registry'])
    def test_triangle_wrong_polygon_and_winding_rejected(self):
        for kind in ('polygon','winding'):
            ev=evidence();tri=ev['objects'][0]['loop_triangles'][0]
            if kind=='polygon':tri['polygon_index']=1
            else:tri['vertices'].reverse()
            with self.assertRaises(ValueError):world_geometry(ev,ev['registry'])
    def test_duplicate_triangle_rejected(self):
        ev=evidence();ev['objects'][0]['loop_triangles']*=2
        with self.assertRaises(ValueError):world_geometry(ev,ev['registry'])
    def test_complete_quad_and_ngon_tessellation(self):
        validate_tessellation([[0,1,2,3]],[{'vertices':[0,1,2],'polygon_index':0},{'vertices':[0,2,3],'polygon_index':0}],4)
        validate_tessellation([list(range(12))],[{'vertices':[0,i,i+1],'polygon_index':0} for i in range(1,11)],12)
    def test_world_transform_double_precision(self):
        ev=evidence();ev['objects'][0]['metadata']['matrix_world'][0][3]=2.5
        g,_=geom_index(ev);self.assertEqual(g['vertices'][0][0],1.5)
    def test_hidden_mesh_rejected(self):
        ev=evidence();ev['objects'][0]['metadata']['hide_render']=True
        with self.assertRaises(ValueError):world_geometry(ev,ev['registry'])
    def test_nonfinite_mesh_rejected(self):
        ev=evidence();ev['objects'][0]['vertices_local'][0][0]=float('nan')
        with self.assertRaises(ValueError):world_geometry(ev,ev['registry'])
    def test_registry_matches_one_through_ten(self):
        from kinematics import make_dancer
        from surface_geometry import body_capsules
        base=strict(safe(ROOT,'data/physics_step52_ten_import_report.json').read_bytes())
        stage=strict(safe(ROOT,'data/phrase_step33.json').read_bytes())['stage']
        caps=body_capsules(make_dancer());previous={}
        for n in range(1,11):
            ids=[f'dancer_{i:03d}' for i in range(1,n+1)]
            reg=registry_for(ids,caps,stage)
            self.assertEqual(len(reg),69*n+6)
            for key,value in previous.items():self.assertEqual(reg[key],value)
            self.assertEqual(reg,registry_for(list(reversed(ids)),caps,stage));previous=reg


class SidecarTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=strict(safe(ROOT,'data/capture_step52_ten_smoke/annotations.json').read_bytes())
    def rows(self):
        ev=evidence();geo,idx=geom_index(ev)
        return query_rows(self.base['frames'][0],self.base['images'][0],self.base['cameras']['room_NE'],geo,idx)
    def test_original_fields_and_provenance_preserved(self):
        before=copy.deepcopy(self.base);rows=self.rows();self.assertEqual(len(rows),320)
        self.assertEqual(self.base,before)
        for row in rows:self.assertEqual(row['source_frame'],401);self.assertEqual(row['source_sample_index'],400)
        verify_queries(rows,copy.deepcopy(rows))
    def test_missing_duplicate_and_reordered_queries_rejected(self):
        good=self.rows()
        for bad in (good[:-1],good+[good[0]],good[::-1]):
            with self.assertRaises(ValueError):verify_queries(bad,good)
    def test_identity_time_joint_and_source_attribution_rejected(self):
        good=self.rows()
        for key,value in [('person_id','dancer_XXX'),('joint','unknown'),('time_seconds',4.),('source_sample_index',0),('camera_id','room_SW')]:
            bad=copy.deepcopy(good);bad[0][key]=value
            with self.assertRaises(ValueError):verify_queries(bad,good)
        bad=copy.deepcopy(good);bad[0]['recording_sample']['source_person_id']='invented'
        with self.assertRaises(ValueError):verify_queries(bad,good)
    def test_changed_original_projection_rejected(self):
        good=self.rows();bad=copy.deepcopy(good);bad[0]['original_projection']['pixel_xy'][0]+=.5
        with self.assertRaises(ValueError):verify_queries(bad,good)
    def test_invented_visibility_field_rejected(self):
        good=self.rows();bad=copy.deepcopy(good);bad[0]['surface']['visible']=True
        with self.assertRaises(ValueError):verify_queries(bad,good)
    def test_preview_uses_original_images_and_recorded_pixels(self):
        from dm54_review import make_preview
        manifests,_,_=load_accepted_metadata(ROOT)
        rows=self.rows();out={'queries':rows,'person_ids':[p['id'] for p in self.base['frames'][0]['people']]}
        page=make_preview(manifests,out,{'classification_counts':counts(rows)}).decode()
        self.assertIn('Same dancer does not mean the joint is visible',page)
        raw=page.split('<script id="evidence" type="application/json">')[1].split('</script>')[0]
        data=json.loads(raw);self.assertEqual(data['queries'],rows)
        self.assertEqual(sum(len(v) for v in data['images'].values()),36)
        self.assertEqual(data['skeleton_edges'],self.base['skeleton_edges'])


class FileAndArchitectureTests(unittest.TestCase):
    def test_actual_accepted_lighting_inputs(self):
        manifests,report,hashes=load_accepted_metadata(ROOT)
        self.assertEqual(report['geometric_invariance']['joint_projections_per_condition'],3840)
        self.assertEqual(len(manifests),3);recheck(ROOT,hashes)
    def test_cross_lighting_changed_pose_camera_or_identity_rejected(self):
        manifests,_,_=load_accepted_metadata(ROOT)
        for change in ('time','camera','person'):
            bad=copy.deepcopy(manifests)
            if change=='time':bad['neutral']['frames'][0]['time_seconds']=4.
            elif change=='camera':bad['neutral']['cameras']['room_NE']['K'][0][0]+=1
            else:bad['neutral']['images'][0]['people'][0]['id']='wrong'
            with self.assertRaises(ValueError):compare_captures(bad)
    def test_strict_json(self):
        for s in ('{"x":1,"x":2}','{"x":NaN}','{"x":1e999}'):
            with self.assertRaises(ValueError):strict(s)
    def test_create_only_preserves_existing_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x';publish(p,b'first')
            with self.assertRaises(FileExistsError):publish(p,b'second')
            self.assertEqual(p.read_bytes(),b'first')
    def test_paths_escape_and_symlinks(self):
        with tempfile.TemporaryDirectory() as d:
            for r in ('../x','/etc/passwd','x\\y'):
                with self.assertRaises(ValueError):safe(d,r,False)
            (Path(d)/'x').symlink_to('/tmp')
            with self.assertRaises(ValueError):safe(d,'x/y',False)
    def test_gzip_is_bounded_and_numeric_json(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'mesh.gz';save_gzip(p,evidence());self.assertEqual(load_gzip(p),evidence())
            with self.assertRaises(ValueError):load_gzip(p,10)
    def test_changed_input_rejected_without_rewrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x';p.write_bytes(b'changed')
            with self.assertRaises(ValueError):recheck(d,{'x':sha_bytes(b'original')})
            self.assertEqual(p.read_bytes(),b'changed')
    def test_existing_outputs_stop_before_writing(self):
        from workflow import unoccupied
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/WORK;p.mkdir(parents=True);(p/'evidence').write_bytes(b'keep')
            with self.assertRaises(ValueError):unoccupied(d)
            self.assertEqual((p/'evidence').read_bytes(),b'keep')
    def test_shared_intersector_imports_no_second_renderer(self):
        s=(HERE/'dm54_geometry.py').read_text();native=(HERE/'dm54_native.py').read_text()
        self.assertIn('index.ray_cast',s);self.assertIn('from mesh_rays import MeshRayIndex',native)
        for name in ('dm54_native.py','workflow.py'):
            tree=ast.parse((HERE/name).read_text())
            forbidden=['bpy.ops.render.render','bpy.ops.wm.save_as_mainfile','bpy.ops.wm.save_mainfile','mj_step','set_actor','bake_samples']
            calls=[ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
            for f in forbidden:self.assertFalse(any(c==f or c.endswith('.'+f) for c in calls), f)
    def test_temporary_meshes_freed_even_on_error(self):
        from dm54_native import collect_native
        # A fake evaluated native boundary that raises during tessellation must still release the mesh.
        obj=mock.Mock();obj.name='x';obj.type='MESH';obj.hide_render=False;obj.instance_type='NONE';obj.modifiers=[];obj.hide_viewport=False;obj.hide_get.return_value=False
        ev=mock.Mock();ev.matrix_world=[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]]
        mesh=mock.Mock();mesh.calc_loop_triangles.side_effect=RuntimeError('intentional')
        ev.to_mesh.return_value=mesh;obj.evaluated_get.return_value=ev
        graph=mock.Mock();graph.object_instances=[]
        bpy=mock.Mock();bpy.context.evaluated_depsgraph_get.return_value=graph
        scene=mock.Mock();scene.objects=[obj]
        with self.assertRaisesRegex(RuntimeError,'intentional'):collect_native(bpy,scene,(1280,720),{'x':{}})
        ev.to_mesh_clear.assert_called_once()
    def test_package_compiles_and_existing_modules_bind(self):
        for f in HERE.glob('*.py'):compile(f.read_bytes(),str(f),'exec')
        modules=bind_shared(ROOT);self.assertEqual(Path(modules['mesh_rays'].__file__).resolve(),ROOT/'src/mesh_rays.py')



class CompleteContractTests(unittest.TestCase):
    """Constructed native witnesses with real camera/joint labels; NOT native evidence."""
    @classmethod
    def setUpClass(cls):
        from mesh_rays import MeshRayIndex
        from kinematics import make_dancer
        from surface_geometry import body_capsules
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name)
        (cls.root/WORK).mkdir(parents=True)
        cls.manifests=load_accepted_metadata(ROOT)[0]
        cls.base=cls.manifests['single_small']
        ids=[p['id'] for p in cls.base['frames'][0]['people']]
        stage=strict(safe(ROOT,'data/phrase_step33.json').read_bytes())['stage']
        cls.bundle={'plan':{'ids':ids},'clip':{'stage':stage}}
        cls.plan={'input_sha256':{},'capture_annotations':{}}
        reg=registry_for(ids,body_capsules(make_dancer()),stage)
        labels=['other_dancer_nearest','same_owner_different_primitive','excluded_joint_endpoint',
                'out_of_image','evaluated_shape_key_reveals_back','no_surface','near_plane_excludes_front']
        cats=['other_dancer','same_dancer','no_intersection','outside_camera_domain','same_dancer','no_intersection','no_intersection']
        control={'status':'NATIVE_SURFACE_CONTROLS_VERIFIED','cases':[{'label':l,'expected':c,'observation':{'classification':c}} for l,c in zip(labels,cats)],
                 'rendered_images':0,'simulation_steps':0,'temporary_scene_removed':True}
        publish(cls.root/WORK/'native_controls.json',control)
        room={'status':'BOX_STAGE_NATIVE_VERIFIED','room_surfaces_checked':6,'perspective_projection_checks':3840,
              'projection_tolerance_px':.002,'maximum_projection_error_px':0.}
        cls.output={'schema':'dancemotion.first_surface_observations.v1','status':'FIRST_SURFACE_OBSERVATIONS_WRITTEN',
            'semantics':SEMANTICS,'input_sha256':{},'inputs_unchanged':True,'capture_annotations':{},
            'source_frames':list(FRAMES),'person_ids':ids,'registry':reg,
            'native':{'blender_version':'5.0.1','room':room,'controls_file':WORK+'/native_controls.json'},
            'samples':[],'queries':[],'rendered_images':0,'animation_rebuilt':False,'native_scene_saved':False,
            'simulation_steps':0,'visibility_evaluated':False}
        # Deliberately artificial meshes: one broad plane, other shapes far away.
        # They test verifier coverage/provenance, NOT the real dancers' occlusion.
        template=evidence([('Ground',2.5,None)])['objects'][0]
        template['vertices_local']=[[-100.,-100.,2.5],[100.,-100.,2.5],[0.,100.,2.5]]
        objects=[]
        for n,name in enumerate(reg):
            row=copy.deepcopy(template);row['metadata']['name']=name
            if name!='Ground':row['metadata']['matrix_world'][0][3]=1000.+n
            objects.append(row)
        for cam,c in cls.base['cameras'].items():
            sig=c['native_signature']
            objects.append({'metadata':{'name':cam,'type':'CAMERA','hide_render':False,
                             'matrix_world':sig['matrix_world'],'camera':sig,'dof':False}})
        # Inspect-camera is outside sensor annotations but included in geometry snapshots.
        sig=copy.deepcopy(calibration()['native_signature'])
        objects.append({'metadata':{'name':'inspection_camera','type':'CAMERA','hide_render':False,
                         'matrix_world':sig['matrix_world'],'camera':sig,'dof':False}})
        objects.sort(key=lambda r:r['metadata']['name'])
        material={'fingerprint':{'sha256':'a'*64,'materials':1},'materials':[{'name':'Body','alpha':1.,
                 'transmission':0.,'backface_culling':False,'surface':'one_active_principled','volume':False,'displacement':False}]}
        geo_audit={k:v*10 for k,v in CORE.geometry_counts().items()}
        geo_audit.update(max_shoe_vertex_error_m=0.,max_body_transform_error_m=0.,max_shoe_clearance_error_m=0.)
        for truth in cls.base['frames']:
            f=truth['source_frame']
            ev={'schema':MESH_SCHEMA,'source_frame':f,'subframe':0.,'objects':objects,'registry':reg}
            snapshot=snapshot_from_evidence(ev);geo=world_geometry(ev,reg)
            idx=MeshRayIndex(geo['vertices'],geo['triangles'],geo['object_names'])
            rel=f'{WORK}/meshes_{f:06d}.json.gz';save_gzip(cls.root/rel,ev)
            pix={}
            for profile,m in cls.manifests.items():
                for im in m['images']:
                    if im['source_frame']!=f:continue
                    im['native_witness']['scene_snapshot_before']=snapshot['sha256']
                    im['native_witness']['scene_snapshot_after']=snapshot['sha256']
                    im['native_witness']['materials_before']=material['fingerprint']
                    if profile=='single_small':
                        cam=im['camera_id'];pix[cam]={p['id']:{j:r['pixel_xy'] for j,r in p['joints'].items()} for p in im['people']}
                        cls.output['queries'].extend(query_rows(truth,im,cls.base['cameras'][cam],geo,idx))
            cls.output['samples'].append({'source_frame':f,'time_seconds':truth['time_seconds'],
                'mesh_file':rel,'mesh_sha256':sha(cls.root/rel),'snapshot_before':snapshot,'snapshot_after':snapshot,
                'geometry_audit':{'source_frame':f,'geometry':geo_audit},'opaque_materials':material,
                'mesh_objects':len(reg),'vertices':len(geo['vertices']),'triangles':len(geo['triangles']),
                'native_projected_joint_pixels':pix})
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def verify(self,out):
        return reverify(self.root,out,self.plan,self.bundle,self.manifests,CORE)
    def test_complete_3840_query_constructed_contract(self):
        result=self.verify(self.output)
        self.assertEqual(result['queries'],3840);self.assertFalse(result['visibility_evaluated'])
        self.assertEqual(result['classification_counts']['environment'],3840)
    def test_missing_sample_or_wrong_clock_rejected(self):
        for mode in ('missing','clock'):
            bad=copy.deepcopy(self.output)
            if mode=='missing':bad['samples'].pop()
            else:bad['samples'][0]['time_seconds']=4.
            with self.assertRaises(ValueError):self.verify(bad)
    def test_mesh_mutation_without_old_snapshot_cannot_pass(self):
        sample=copy.deepcopy(self.output['samples'][0]);ev=load_gzip(self.root/sample['mesh_file'])
        ev['objects'][0]['vertices_local'][0][0]+=.1
        with self.assertRaises(ValueError):verify_sample(sample,ev,self.base,self.output['registry'],CORE)
    def test_unexpected_optical_material_rejected(self):
        sample=copy.deepcopy(self.output['samples'][0]);ev=load_gzip(self.root/sample['mesh_file'])
        for key,value in [('alpha',.5),('transmission',1.),('backface_culling',True)]:
            bad=copy.deepcopy(sample);bad['opaque_materials']['materials'][0][key]=value
            with self.assertRaises(ValueError):verify_sample(bad,ev,self.base,self.output['registry'],CORE)
    def test_changed_camera_or_geometry_audit_rejected(self):
        sample=copy.deepcopy(self.output['samples'][0]);ev=load_gzip(self.root/sample['mesh_file'])
        sample['geometry_audit']['geometry']['max_shoe_vertex_error_m']=.00001
        with self.assertRaises(ValueError):verify_sample(sample,ev,self.base,self.output['registry'],CORE)
    def test_complete_result_with_false_no_hit_is_rejected(self):
        bad=copy.deepcopy(self.output);bad['queries'][0]['surface']['classification']='no_intersection';bad['queries'][0]['surface']['hit']=None
        with self.assertRaises(ValueError):self.verify(bad)
    def test_changed_visibility_and_render_claim_rejected(self):
        for key,value in [('visibility_evaluated',True),('rendered_images',1),('animation_rebuilt',True)]:
            bad=copy.deepcopy(self.output);bad[key]=value
            with self.assertRaises(ValueError):self.verify(bad)


def main():
    global ROOT,CORE
    p=argparse.ArgumentParser();p.add_argument('--project',required=True);args,rest=p.parse_known_args()
    ROOT=Path(args.project).resolve();CORE=bind_shared(ROOT)['capture_core']
    print('Constructed ray/mesh/native-boundary tests plus actual accepted capture files; NOT native Step54 evidence.',flush=True)
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():sys.exit(1)
    print('STEP54_CONTRACT_TESTS_PASS tests='+str(result.testsRun),flush=True)
if __name__=='__main__':main()
