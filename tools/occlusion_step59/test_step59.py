#!/usr/bin/env python3
"""Actual accepted file bindings plus constructed exposure/union edge cases.
No native Step59 mesh extraction, rendering or learned evidence is established.
"""
from __future__ import annotations
import argparse,ast,copy,importlib.util,json,math,shutil,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest import mock
from dm59_common import *
from dm59_binding import inputs
from dm59_measure import *
from dm59_supervision import make_catalog,Supervisor

P=argparse.ArgumentParser();P.add_argument('--project',default='.');A=P.parse_args()
ROOT=Path(A.project).expanduser().resolve();M=bind(ROOT);DATA=inputs(ROOT,M)
G=M['dm54_geometry'];CORE=M['capture_core']


def camera():
    return CORE.calibration({'resolution':[1280,720],'matrix_world':[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]],
        'type':'PERSP','ortho_scale':6.,'lens':20.,'sensor_fit':'HORIZONTAL','sensor_width':36.,'sensor_height':20.25,'shift':[0.,0.],'clip':[.05,100.]})


def mesh(rows=None):
    rows=rows or [('a_front',-2.,'B','torso'),('b_back',-4.,'A','forearm')]
    objects=[];registry={}
    for name,z,pid,part in sorted(rows):
        registry[name]={'owner_id':pid,'kind':'environment' if pid is None else 'dancer','primitive':part,'part':'mesh'}
        objects.append({'metadata':{'name':name,'type':'MESH','hide_render':False,
            'matrix_world':[[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,0.],[0.,0.,0.,1.]],
            'material_names':['Body'],'vertex_count':3,'polygons':[[0,1,2]]},
            'vertices_local':[[-1.,-1.,z],[1.,-1.,z],[0.,1.,z]],
            'loop_triangles':[{'vertices':[0,1,2],'polygon_index':0}]})
    return {'schema':G.MESH_SCHEMA,'source_frame':701,'subframe':0.,'objects':objects,'registry':registry}


def query(ev=None,target='b_back',cam=None):
    ev=ev or mesh();geo=G.world_geometry(ev,ev['registry']);plan=surface_plan(ev,ev['registry']);points=material_points(ev,geo,plan)
    sid=next(k for k,v in plan['samples'].items() if v['object_name']==target)
    index=SurfaceIndex(geo,M['mesh_rays']);p=points[sid]
    return surface_exposure(p['point_world_m'],p['triangle_index'],cam or camera(),plan['samples'][sid],geo,index,G)


def small_plan():
    return {'samples':{'s0':{'owner_id':'A','primitive':'hand'},'s1':{'owner_id':'A','primitive':'hand'},
                       's2':{'owner_id':'B','primitive':'foot'}}}


def rec(states):return {'surface_samples':{f's{i}':{'state':s} for i,s in enumerate(states)}}


class SurfaceGeometry(unittest.TestCase):
    def test_target_face_is_exposed(self):self.assertEqual(query(target='a_front')['state'],'exposed_sample')
    def test_other_actor_blocks(self):self.assertEqual(query()['state'],'occluded_other_dancer')
    def test_same_actor_other_part_blocks(self):self.assertEqual(query(mesh([('a_front',-2.,'A','torso'),('b_back',-4.,'A','forearm')]))['state'],'occluded_same_dancer')
    def test_same_part_can_occlude_itself(self):self.assertEqual(query(mesh([('a_front',-2.,'A','arm'),('b_back',-4.,'A','arm')]))['state'],'occluded_same_part')
    def test_environment_blocks(self):self.assertEqual(query(mesh([('a_front',-2.,None,'wall'),('b_back',-4.,'A','arm')]))['state'],'occluded_environment')
    def test_boundary_foreign_surface_not_promoted(self):self.assertEqual(query(mesh([('a_front',-4.+.5e-7,'B','arm'),('b_back',-4.,'A','arm')]))['state'],'boundary_unresolved')
    def test_coincident_foreign_triangle_unresolved(self):self.assertEqual(query(mesh([('a_front',-4.,'B','arm'),('b_back',-4.,'A','arm')]))['state'],'boundary_unresolved')
    def test_coincident_foreign_triangle_unresolved_when_target_sorts_first(self):
        self.assertEqual(query(mesh([('b_back',-4.,'A','arm'),('z_foreign',-4.,'B','arm')]))['state'],'boundary_unresolved')
    def test_same_owner_tied_parts_unresolved(self):
        self.assertEqual(query(mesh([('b_back',-4.,'A','arm'),('z_foreign',-4.,'A','torso')]))['state'],'boundary_unresolved')
    def test_near_endpoint_foreign_face_behind_is_unresolved(self):
        q=query(mesh([('b_back',-4.,'A','arm'),('z_foreign',-4.-.5e-7,'B','arm')]))
        self.assertEqual(q['state'],'boundary_unresolved');self.assertEqual(q['endpoint_competitor']['owner_id'],'B')
    def test_foreign_face_outside_endpoint_tolerance_does_not_mask(self):
        self.assertEqual(query(mesh([('b_back',-4.,'A','arm'),('z_foreign',-4.-2e-7,'B','arm')]))['state'],'exposed_sample')
    def test_near_plane_surface_excluded(self):self.assertEqual(query(mesh([('a_front',-.02,'B','arm'),('b_back',-4.,'A','arm')]))['state'],'exposed_sample')
    def test_outside_domain(self):
        c=camera();c['native_signature']['matrix_world'][0][3]=100;c=CORE.calibration(c['native_signature'])
        self.assertEqual(query(cam=c)['state'],'outside_camera_domain')
    def test_behind_camera(self):self.assertEqual(query(mesh([('b_back',4.,'A','arm')]))['domain_status'],'behind_or_on_focal_plane')
    def test_beyond_far_plane(self):self.assertEqual(query(mesh([('b_back',-101.,'A','arm')]))['state'],'outside_camera_domain')
    def test_no_numerical_hit_is_not_exposure(self):
        ev=mesh();geo=G.world_geometry(ev,ev['registry']);i=mock.Mock();i.ray_cast.return_value=None
        r=surface_exposure([0.,0.,-4.],1,camera(),ev['registry']['b_back'],geo,i,G)
        self.assertEqual(r['state'],'boundary_unresolved')
    def test_no_geometry_or_camera_mutation(self):
        ev=mesh();c=camera();before=copy.deepcopy((ev,c));query(ev,cam=c);self.assertEqual((ev,c),before)
    def test_joint_same_owner_not_visibility(self):
        ev=mesh([('a_front',-2.,'A','torso'),('b_back',-4.,'A','hand')]);geo=G.world_geometry(ev,ev['registry']);idx=M['mesh_rays'].MeshRayIndex(geo['vertices'],geo['triangles'],geo['object_names'])
        q=G.surface_observation([0.,0.,-5.],camera(),'A',geo,idx)
        self.assertEqual(q['classification'],'same_dancer');self.assertEqual(q['hit']['primitive'],'torso');self.assertNotIn('visible',q)
    def test_joint_endpoint_rule_unchanged(self):
        ev=mesh([('one',-4.,'A','hand')]);geo=G.world_geometry(ev,ev['registry']);idx=M['mesh_rays'].MeshRayIndex(geo['vertices'],geo['triangles'],geo['object_names'])
        self.assertEqual(G.surface_observation([0.,0.,-4.],camera(),'A',geo,idx)['classification'],'no_intersection')
    def test_joint_and_surface_semantics_differ_deliberately(self):
        self.assertEqual(query(mesh([('b_back',-4.,'A','arm')]))['state'],'exposed_sample')
        self.assertIn('NOT joint visibility',SEMANTICS['joint_query'])
    def test_nonfinite_point_rejected(self):
        ev=mesh();geo=G.world_geometry(ev,ev['registry']);idx=M['mesh_rays'].MeshRayIndex(geo['vertices'],geo['triangles'],geo['object_names'])
        with self.assertRaises(ValueError):surface_exposure([float('nan'),0,-4],1,camera(),ev['registry']['b_back'],geo,idx,G)
    def test_changed_calibration_rejected(self):
        c=camera();c['K'][0][0]+=1
        with self.assertRaises(ValueError):query(cam=c)


class SamplePlan(unittest.TestCase):
    def test_deterministic_without_mutation(self):
        ev=mesh();old=copy.deepcopy(ev);self.assertEqual(surface_plan(ev,ev['registry']),surface_plan(ev,ev['registry']));self.assertEqual(ev,old)
    def test_six_axes_deduplicated(self):self.assertEqual(len(surface_plan(mesh(),mesh()['registry'])['samples']),2)
    def test_environment_is_occluder_not_body_target(self):
        ev=mesh([('a',-2.,None,'wall'),('b',-4.,'A','hand')]);self.assertEqual(len(surface_plan(ev,ev['registry'])['samples']),1)
    def test_ids_independent_of_cameras(self):
        p=surface_plan(mesh(),mesh()['registry']);self.assertTrue(all('camera' not in str(x) for x in p['samples'].values()))
    def test_material_points_follow_deformation(self):
        ev=mesh();p=surface_plan(ev,ev['registry']);geo=G.world_geometry(ev,ev['registry']);before=material_points(ev,geo,p)
        for r in ev['objects']:
            for v in r['vertices_local']:v[0]+=.4
        after=material_points(ev,G.world_geometry(ev,ev['registry']),p)
        for sid in before:self.assertAlmostEqual(after[sid]['point_world_m'][0]-before[sid]['point_world_m'][0],.4)
    def test_changed_topology_rejected(self):
        ev=mesh();p=surface_plan(ev,ev['registry']);ev['objects'][0]['metadata']['polygons']=[[0,2,1]]
        with self.assertRaises(ValueError):material_points(ev,{},p)
    def test_missing_mesh_rejected(self):
        ev=mesh();ev['objects'].pop()
        with self.assertRaises(ValueError):G.world_geometry(ev,ev['registry'])
    def test_unregistered_mesh_rejected(self):
        ev=mesh();ev['registry'].pop('a_front')
        with self.assertRaises(ValueError):G.world_geometry(ev,ev['registry'])
    def test_part_counts_not_visible_fraction(self):
        ev=mesh();p=surface_plan(ev,ev['registry']);r={sid:{'state':'exposed_sample'} for sid in p['samples']}
        self.assertTrue(all(x['exposure_scope']=='sampled_material_points_only' for x in part_counts(p,r)))
    def test_missing_part_measurement_rejected(self):
        with self.assertRaises(ValueError):part_counts(small_plan(),{})
    def test_unknown_measurement_rejected(self):
        with self.assertRaises(ValueError):part_counts(small_plan(),{k:{'state':'visible'} for k in small_plan()['samples']})
    def test_all_points_on_declared_triangle(self):
        ev=mesh();p=surface_plan(ev,ev['registry']);pts=material_points(ev,G.world_geometry(ev,ev['registry']),p)
        for sid,x in pts.items():self.assertEqual(x['point_world_m'][0],0.);self.assertAlmostEqual(x['point_world_m'][1],-1/3)


class FusionCoverage(unittest.TestCase):
    def setUp(self):self.p=small_plan();self.v={'a':rec(['exposed_sample','occluded_same_part','occluded_other_dancer']),
                                              'b':rec(['occluded_same_dancer','exposed_sample','boundary_unresolved'])}
    def union(self,ids):return union_coverage(self.p,{i:self.v[i] for i in ids},ids,world_sample_id='world_test')
    def test_complementary_views_reduce_unsupported(self):self.assertEqual(self.union(['a','b'])['unsupported_sample_ids'],['s2'])
    def test_singleton_is_valid(self):self.assertEqual(self.union(['a'])['unsupported_sample_ids'],['s1','s2'])
    def test_empty_selection_no_evidence(self):self.assertEqual(self.union([])['unsupported_sample_ids'],['s0','s1','s2'])
    def test_order_independent(self):self.assertEqual(self.union(['a','b']),self.union(['b','a']))
    def test_contributor_provenance(self):self.assertEqual(self.union(['a','b'])['sample_witnesses'],{'s0':['a'],'s1':['b'],'s2':[]})
    def test_unresolved_not_seen(self):self.assertEqual(self.union(['a','b'])['boundary_unresolved_sample_ids'],['s2'])
    def test_duplicate_view_rejected(self):
        with self.assertRaises(ValueError):union_coverage(self.p,self.v,['a','a'],world_sample_id='w')
    def test_missing_view_mask_rejected(self):
        with self.assertRaises(ValueError):union_coverage(self.p,{'a':rec(['exposed_sample'])},['a'],world_sample_id='w')
    def test_unknown_state_rejected(self):
        with self.assertRaises(ValueError):union_coverage(self.p,{'a':rec(['fake','fake','fake'])},['a'],world_sample_id='w')
    def test_no_completed_pose_becomes_observed(self):self.assertIs(self.union(['a','b'])['joint_positions_become_observed'],False)
    def test_no_learned_fusion_claim(self):self.assertIs(self.union(['a','b'])['learned_fusion'],False)
    def test_inputs_remain_unmodified(self):
        before=copy.deepcopy((self.p,self.v));self.union(['a','b']);self.assertEqual((self.p,self.v),before)
    def test_monotone_coverage(self):
        a=self.union(['a']);ab=self.union(['a','b']);self.assertTrue(set(ab['unsupported_sample_ids'])<=set(a['unsupported_sample_ids']))
    def test_generic_seven_views(self):
        v={str(i):copy.deepcopy(self.v['a']) for i in range(7)};u=union_coverage(self.p,v,list(v),world_sample_id='world')
        self.assertEqual(len(u['sample_witnesses']['s0']),7)


class AcceptedInputs(unittest.TestCase):
    def test_all_125_original_observations(self):self.assertEqual(len(DATA['catalog'].by_id),125)
    def test_all_25_exact_times(self):self.assertEqual(sorted(DATA['frames']),list(FRAMES))
    def test_five_camera_samples_each_time(self):self.assertTrue(all(len(v)==5 for v in DATA['byframe'].values()))
    def test_mobile_camera_not_start_pose_reused(self):
        x=[v['camera']['native_signature']['matrix_world'] for v in DATA['views'].values() if v['camera_id']=='camera_mobile_001'];self.assertGreater(len({str(v) for v in x}),10)
    def test_complete_hidden_targets_original(self):
        self.assertEqual(sum(len(p['joints_world_m']) for v in DATA['frames'].values() for p in v['truth']['people']),1600)
    def test_original_no_obstruction_not_relabelled(self):self.assertTrue(all(v['surface_measurement_status']=='not_measured' for v in DATA['catalog'].supervision['views'].values()))
    def test_input_type_stays_image_only(self):
        c=DATA['catalog'];v=c.inputs(DATA['store'],[next(iter(c.by_id))])[0]
        self.assertEqual(set(v.__dataclass_fields__),{'observation_token','stream_token','timestamp_s','width','height','png_bytes'})
    def test_cross_time_group_rejected(self):
        c=DATA['catalog'];h=c.history(c.stream_ids[0])
        with self.assertRaises(ValueError):c.group([h[0],h[1]])
    def test_no_ten_person_obstruction_references(self):self.assertTrue(all(len(v['truth']['people'])==2 for v in DATA['frames'].values()))
    def test_geometry_thresholds_preserved(self):self.assertEqual(CORE.GEOMETRY_TOLERANCE_M,1e-6);self.assertEqual(CORE.PROJECTION_TOLERANCE_PX,.002)
    def test_no_model_or_native_import(self):self.assertFalse({'bpy','mujoco','torch','tensorflow'}&set(sys.modules))
    def test_all_source_hashes(self):self.assertEqual(checkpoint(ROOT),read(HERE,'checkpoint.json')['files'])


class SidecarsAndFiles(unittest.TestCase):
    def test_numeric_corruption_rejected(self):
        with self.assertRaises(ValueError):G.close_records({'x':1.},{'x':2.})
    def test_owner_corruption_rejected(self):
        with self.assertRaises(ValueError):G.close_records({'owner_id':'a'},{'owner_id':'b'})
    def test_invented_visible_field_rejected(self):
        with self.assertRaises(ValueError):G.close_records({'state':'exposed_sample','visible':True},{'state':'exposed_sample'})
    def test_missing_query_rejected(self):
        with self.assertRaises(ValueError):G.close_records([],['q'])
    def test_changed_complete_target_preserved_fail(self):
        c=DATA['catalog'];b=copy.deepcopy(c.supervision);wid=next(iter(b['world_samples']));b['world_samples'][wid]['timestamp_s']+=.1
        with self.assertRaises(ValueError):M['dm55_catalog'].Catalog(c.observations,b,c.assets)
    def test_strict_json(self):
        for raw in ['{"x":1,"x":2}','{"x":NaN}','{"x":1e999}']:
            with self.assertRaises(ValueError):strict(raw)
    def test_paths(self):
        for p in ['../x','/x','a/../x','a\\b','a//b']:
            with self.assertRaises(ValueError):safe(ROOT,p,False)
    def test_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            r=Path(td);(r/'x').symlink_to('/tmp')
            with self.assertRaises(ValueError):safe(r,'x/a',False)
    def test_create_only(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x';publish(p,{'x':1})
            with self.assertRaises(FileExistsError):publish(p,{'x':2})
            self.assertEqual(strict(p.read_bytes()),{'x':1})
    def test_guard(self):
        with tempfile.TemporaryDirectory() as td:
            r=Path(td);(r/WORK).mkdir(parents=True)
            with self.assertRaises(ValueError):guard(r)
    def test_gzip_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.gz';save_mesh(p,mesh());self.assertEqual(load_mesh(p),mesh())
    def test_compile(self):
        for f in HERE.glob('*.py'):compile(f.read_text(),str(f),'exec')
    def test_no_second_ray_intersector(self):
        code=(HERE/'dm59_measure.py').read_text();self.assertNotIn('def ray_triangle',code);self.assertIn('MeshRayIndex',code)
    def test_no_render_bake_save_or_physics(self):
        source=(HERE/'dm59_native.py').read_text()
        for s in ['bpy.ops.render','save_as_mainfile','bpy.ops.nla','mj_step','frame_set(']:self.assertNotIn(s,source)
    def test_package_inventory(self):package_check()
    def test_foreign_module_rejected(self):
        code=f"import sys,types;sys.path.insert(0,{str(HERE)!r});m=types.ModuleType('mesh_rays');m.__file__='/tmp/foreign.py';sys.modules['mesh_rays']=m;from dm59_common import bind;from pathlib import Path;bind(Path({str(ROOT)!r}))"
        p=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True);self.assertNotEqual(p.returncode,0);self.assertIn('Foreign',p.stderr)


def stage_fixture_assets(source_root, fixture_root, assets):
    """Own fixture bytes; never share inodes with accepted inputs.

    A temporary directory may be on another filesystem.  Copies also isolate
    corruption tests from the originals when both paths share a filesystem.
    """
    for asset in assets:
        source=safe(source_root,asset['path'])
        target=safe(fixture_root,asset['path'],False)
        if not target.exists():
            target.parent.mkdir(parents=True,exist_ok=True)
            with source.open('rb') as src, target.open('xb') as dst:
                shutil.copyfileobj(src,dst,length=1024*1024)
        require(sha(target)==asset['sha256'],'Fixture bytes differ: '+asset['path'])


class FixtureIsolation(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.source=Path(self.temp.name)/'source';self.target=Path(self.temp.name)/'target'
        self.source.mkdir();self.target.mkdir()
        (self.source/'asset.bin').write_bytes(b'accepted fixture bytes')
        self.asset={'path':'asset.bin','sha256':sha(self.source/'asset.bin')}
    def stage(self):stage_fixture_assets(self.source,self.target,[self.asset])
    def test_no_hardlink_is_attempted(self):
        import errno
        with mock.patch('os.link',side_effect=OSError(errno.EXDEV,'cross-device fixture')) as link:
            self.stage()
        link.assert_not_called()
        self.assertEqual((self.target/'asset.bin').read_bytes(),b'accepted fixture bytes')
    def test_copy_is_independent_on_same_filesystem(self):
        import os
        self.stage();self.assertFalse(os.path.samefile(self.source/'asset.bin',self.target/'asset.bin'))
        (self.target/'asset.bin').write_bytes(b'deliberate fixture corruption')
        self.assertEqual((self.source/'asset.bin').read_bytes(),b'accepted fixture bytes')
    def test_changed_existing_fixture_not_overwritten(self):
        self.stage();(self.target/'asset.bin').write_bytes(b'preserve changed fixture')
        with self.assertRaises(ValueError):self.stage()
        self.assertEqual((self.target/'asset.bin').read_bytes(),b'preserve changed fixture')
    def test_bad_hash_rejected(self):
        with self.assertRaises(ValueError):
            stage_fixture_assets(self.source,self.target,[{**self.asset,'sha256':'0'*64}])
    def test_duplicate_asset_keeps_one_independent_copy(self):
        import os
        stage_fixture_assets(self.source,self.target,[self.asset,self.asset])
        self.assertEqual((self.target/'asset.bin').read_bytes(),b'accepted fixture bytes')
        self.assertFalse(os.path.samefile(self.source/'asset.bin',self.target/'asset.bin'))


class SupervisorBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name)
        old=DATA['catalog']
        stage_fixture_assets(ROOT,cls.root,old.assets.values())
        safe(cls.root,WORK,False).mkdir(parents=True,exist_ok=True)
        cls.plan=small_plan();publish(safe(cls.root,WORK+'/surface_plan.json',False),cls.plan)
        cls.native={'samples':[]}
        for f in FRAMES:
            views={}
            for i,vid in enumerate(DATA['byframe'][f]):
                v=DATA['views'][vid]
                states=['occluded_same_part']*3;states[i%3]='exposed_sample'
                views[vid]={'observation_id':v['observation_id'],'camera_id':v['camera_id'],
                            'joint_queries':[],**rec(states)}
            rel=f'{WORK}/evidence_{f:06d}.json';publish(safe(cls.root,rel,False),{'views':views})
            cls.native['samples'].append({'source_frame':f,'evidence_file':rel})
        publish(safe(cls.root,WORK+'/measurements.json',False),cls.native)
        cls.c=make_catalog(cls.root,DATA,M,cls.native);cls.store=M['dm55_io'].Store(cls.root,cls.c.assets)
        cls.sup=Supervisor(cls.c,cls.store,cls.plan)
        cls.ids=[DATA['views'][vid]['observation_id'] for vid in DATA['byframe'][FRAMES[0]]]
    def test_all_original_sensor_rows_exact(self):self.assertEqual(self.c.observations,DATA['catalog'].observations)
    def test_all_image_bytes_unchanged(self):
        self.assertEqual(self.c.inputs(self.store,self.c.by_id),DATA['catalog'].inputs(DATA['store'],DATA['catalog'].by_id))
    def test_world_targets_exact(self):self.assertEqual(self.c.supervision['world_samples'],DATA['catalog'].supervision['world_samples'])
    def test_existing_catalog_not_modified(self):self.assertTrue(all(v['surface_measurement_status']=='not_measured' for v in DATA['catalog'].supervision['views'].values()))
    def test_complete_pose_resolves_even_where_unsupported(self):
        target=self.sup.target(self.ids[0]);self.assertEqual(len(target['complete_pose']),2)
        self.assertEqual(sum(len(p['joints_world_m']) for p in target['complete_pose']),64)
        self.assertEqual(target['origin'],'simulator_truth_not_prediction')
    def test_full_target_ref_is_same_for_all_views(self):
        refs=[self.c.supervised(o)['view']['complete_pose_target_ref'] for o in self.ids]
        self.assertTrue(all(r==refs[0] for r in refs))
    def test_local_masks_are_separate(self):self.assertNotEqual(self.sup.target(self.ids[0])['view_evidence'],self.sup.target(self.ids[1])['view_evidence'])
    def test_five_views_union(self):self.assertEqual(self.sup.coverage(self.ids)['unsupported_sample_ids'],[])
    def test_singleton_retains_unknowns(self):self.assertEqual(len(self.sup.coverage([self.ids[0]])['unsupported_sample_ids']),2)
    def test_zero_views_retains_no_evidence(self):
        wid=self.c.supervised(self.ids[0])['view']['world_sample_id'];self.assertEqual(len(self.sup.coverage([],world_sample_id=wid)['unsupported_sample_ids']),3)
    def test_empty_requires_supervisor_world(self):
        with self.assertRaises(ValueError):self.sup.coverage([])
    def test_wrong_world_rejected(self):
        with self.assertRaises(ValueError):self.sup.coverage(self.ids,world_sample_id='wrong')
    def test_cross_time_rejected(self):
        other=DATA['views'][DATA['byframe'][FRAMES[1]][1]]['observation_id']
        with self.assertRaises(ValueError):self.sup.coverage([self.ids[0],other])
    def test_duplicate_observation_rejected(self):
        with self.assertRaises(ValueError):self.sup.coverage([self.ids[0],self.ids[0]])
    def test_no_unknown_camera_padding(self):
        with self.assertRaises(ValueError):self.sup.coverage([self.ids[0],'unknown'])
    def test_permuted_order_identical(self):self.assertEqual(self.sup.coverage(self.ids),self.sup.coverage(list(reversed(self.ids))))
    def test_target_mutation_does_not_change_original(self):
        t=self.sup.target(self.ids[0]);t['complete_pose'].clear();self.assertEqual(len(self.sup.target(self.ids[0])['complete_pose']),2)


class MeasurementComposition(unittest.TestCase):
    def test_one_scene_serves_all_camera_queries(self):
        ev=mesh();plan=surface_plan(ev,ev['registry']);frame=DATA['frames'][701]
        views=[DATA['views'][v] for v in DATA['byframe'][701]]
        result=measure_frame(frame,views,ev,plan,M)
        self.assertEqual(len(result['views']),5)
        self.assertEqual(sum(len(v['joint_queries']) for v in result['views'].values()),320)
        self.assertEqual(sum(len(v['surface_samples']) for v in result['views'].values()),10)
        for vid,view in result['views'].items():
            actual={p['id']:p for p in DATA['views'][vid]['image']['people']}
            for q in view['joint_queries']:
                self.assertEqual(q['original_projection'],actual[q['person_id']]['joints'][q['joint']])
    def test_native_bootstrap_from_project_working_directory(self):
        # Emulate Blender's exec-style script loading with only the project CWD.
        # Native execution is deliberately not entered; we only exercise imports.
        code="import sys;sys.path=[p for p in sys.path if 'occlusion_step59' not in p and 'step59_work/package' not in p];p="+repr(str(HERE/'dm59_native.py'))+";g={'__file__':p,'__name__':'native_import_fixture'};exec(compile(open(p).read(),p,'exec'),g);assert 'bpy' not in sys.modules"
        subprocess.run([sys.executable,'-B','-c',code],cwd=ROOT,check=True,capture_output=True)
    def test_native_measurement_script_only_extracts_original_geometry(self):
        code=(HERE/'dm59_native.py').read_text();self.assertIn('collect_native',code)
        self.assertIn('original_snapshot',code);self.assertNotIn('apply_pose',code)
    def test_verifier_recalculates_nearest_not_just_witness(self):
        code=(HERE/'dm59_verify.py').read_text();self.assertIn('measure_frame(',code);self.assertIn('load_mesh(',code)
    def test_foot_and_body_surfaces_not_collision_proxies(self):
        code=(HERE/'dm59_native.py').read_text();self.assertNotIn('physics_model.xml',code);self.assertNotIn('mujoco',code)
    def test_source_role_is_not_model_input(self):self.assertIn('supervisor-only',SEMANTICS['complete_truth'])


if __name__=='__main__':
    print('Actual accepted source references plus CONSTRUCTED surface/exposure controls. NOT native Step59 evidence.',flush=True)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if not result.wasSuccessful():sys.exit(1)
    print(f'STEP59_CONTRACT_TESTS_PASS tests={result.testsRun}',flush=True)
