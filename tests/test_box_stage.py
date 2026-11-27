"""Pure stage contracts. Passing these does NOT establish native Blender behavior."""
import ast
import copy
import math
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import box_stage as s
from inspection_scene import plan_scene
from stage_scene import room_objects

class StageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clip=s.build_clip(10)

    def test_all_counts_and_both_phase_arrangements(self):
        # Full 96-sample source geometry for all 20 combinations, not a fixture
        # with missing actors/frames or a sparse substitute for the real count.
        camera_hashes=set()
        for mode in ('unison','staggered'):
            for count in range(1,11):
                with self.subTest(mode=mode,count=count):
                    clip=s.build_clip(count,mode);r=s.analyze_clip(clip)
                    self.assertEqual(r['person_states_checked'],96*count)
                    self.assertEqual(r['projected_box_corner_checks'],96*count*8*4)
                    self.assertLess(r['maximum_material_anchor_drift_m'],1e-12)
                    self.assertGreater(min(r['minimum_normalized_camera_margin'].values()),0.08)
                    camera_hashes.add(r['capture_rig_sha256'])
        self.assertEqual(len(camera_hashes),1)

    def test_counts_outside_domain_rejected(self):
        for n in (0,-1,11,True,1.0,'3',None):
            with self.subTest(n=n),self.assertRaises(ValueError):s.build_clip(n)

    def test_unknown_choreography_rejected(self):
        with self.assertRaises(ValueError):s.build_clip(3,'random')

    def test_no_shared_mutable_spec(self):
        a=s.stage_spec();a['room']['interior_m'][0]=100
        self.assertEqual(s.stage_spec()['room']['interior_m'],[16.,12.,4.])

    def test_generation_deterministic(self):
        self.assertEqual(s.build_clip(10),s.build_clip(10))

    def test_fewer_people_do_not_move_remaining_actors(self):
        a=s.build_clip(1);b=self.clip
        for f,g in zip(a['frames'],b['frames']):
            self.assertEqual(f['people'][0],g['people'][0])

    def test_unison_is_same_local_motion_not_same_world_position(self):
        c=s.build_clip(10,'unison')
        for f in c['frames']:
            p=f['people'][0]
            self.assertTrue(all(x['local_rotations']==p['local_rotations'] for x in f['people']))
            self.assertEqual(len({tuple(x['root_position']) for x in f['people']}),10)

    def test_staggered_contains_three_phase_groups(self):
        f=self.clip['frames'][25]
        self.assertEqual(len({s.digest(p['local_rotations']) for p in f['people']}),3)

    def test_inspection_plan_uses_exactly_four_room_cameras(self):
        for n in (1,3,10):
            p=plan_scene(s.build_clip(n))
            self.assertEqual(p['camera_names'],['room_NE','room_NW','room_SW','room_SE'])
            self.assertNotIn('inspection_camera',p['camera_names'])
            self.assertFalse(any(x.startswith('shoe_') for x in p['camera_names']))

    def test_source_analysis_does_not_mutate(self):
        c=s.build_clip(1);before=copy.deepcopy(c);s.analyze_clip(c);self.assertEqual(c,before)

    def test_corrupted_root_rejected(self):
        c=s.build_clip(1);c['frames'][1]['people'][0]['root_position'][2]-=0.01
        with self.assertRaises(ValueError):s.analyze_clip(c)

    def test_corrupted_rotation_rejected(self):
        c=s.build_clip(1);c['frames'][1]['people'][0]['local_rotations']['left_ankle']=[0,1,0,0]
        with self.assertRaises(ValueError):s.analyze_clip(c)

    def test_quaternion_sign_equivalence_and_person_order(self):
        c=s.build_clip(2)
        for frame in c['frames']:
            frame['people'].reverse()
            for p in frame['people']:
                p['local_rotations']={k:[-v for v in q] for k,q in p['local_rotations'].items()}
        self.assertEqual(s.analyze_clip(c)['person_count'],2)

    def test_missing_frame_rejected(self):
        c=s.build_clip(1);c['frames'].pop()
        with self.assertRaises(ValueError):s.analyze_clip(c)

    def test_missing_actor_rejected(self):
        c=s.build_clip(2);c['frames'][5]['people'].pop()
        with self.assertRaises(ValueError):s.analyze_clip(c)

    def test_actor_swap_metadata_rejected(self):
        c=s.build_clip(1);c['motion']['instances'][0]['slot_xy_m']=[5,0]
        with self.assertRaises(ValueError):s.analyze_clip(c)

    def test_nonfinite_input_rejected(self):
        c=s.build_clip(1);c['frames'][3]['people'][0]['root_position'][0]=math.nan
        with self.assertRaises(ValueError):s.analyze_clip(c)

    def test_changed_clock_rejected(self):
        c=s.build_clip(1);c['fps']=25
        with self.assertRaises(ValueError):s.analyze_clip(c)

    def test_room_changes_require_new_profile(self):
        a=s.stage_spec();a['room']['interior_m'][0]=20.
        with self.assertRaises(ValueError):s.validate_stage(a)

    def test_camera_refit_rejected(self):
        a=s.stage_spec();a['capture_rig']['cameras'][0]['location_m'][0]+=0.01
        with self.assertRaises(ValueError):s.validate_stage(a)

    def test_changed_intrinsics_rejected(self):
        for key,value in (('lens_mm',30),('resolution',[800,600]),('shift',[.1,0]),('pixel_aspect',[1,2])):
            a=s.stage_spec();a['capture_rig'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):s.validate_stage(a)

    def test_unknown_field_not_ignored(self):
        a=s.stage_spec();a['lighting']['randomize']=True
        with self.assertRaises(ValueError):s.validate_stage(a)

    def test_nonfinite_profile_rejected(self):
        a=s.stage_spec();a['capture_rig']['lens_mm']=float('nan')
        with self.assertRaises(ValueError):s.validate_stage(a)

    def test_camera_matrix_orthonormal_and_points_at_target(self):
        spec=s.stage_spec();rig=spec['capture_rig']
        for c in rig['cameras']:
            m=s.camera_matrix(c)
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(sum(m[d][i]*m[d][j] for d in range(3)),float(i==j))
            u,v,depth=s.project(c['target_m'],c,rig)
            self.assertAlmostEqual(u,640);self.assertAlmostEqual(v,360)
            self.assertGreater(depth,0)

    def test_pinhole_scale_and_top_left_convention(self):
        rig=s.stage_spec()['capture_rig'];c={'location_m':[0,0,1], 'target_m':[0,1,1]}
        u,v,d=s.project((1,10,2),c,rig)
        f=1280*20/36
        self.assertAlmostEqual(u,640+f/10);self.assertAlmostEqual(v,360-f/10);self.assertEqual(d,10)
        with self.assertRaises(ValueError):s.project((0,-1,1),c,rig)

    def test_room_has_four_opaque_walls_floor_and_ceiling(self):
        objects=room_objects(s.stage_spec())
        self.assertEqual(len(objects),6)
        floor,size,_=objects['Ground']
        self.assertAlmostEqual(floor[2]+size[2]/2,0)
        ceiling,size,_=objects['Room.Ceiling']
        self.assertAlmostEqual(ceiling[2]-size[2]/2,4)
        wall,size,_=objects['Room.WallEast']
        self.assertAlmostEqual(wall[0]-size[0]/2,8)
        wall,size,_=objects['Room.WallNorth']
        self.assertAlmostEqual(wall[1]-size[1]/2,6)

    def test_inspector_start_is_inside_room(self):
        spec=s.stage_spec();x,y,z=spec['inspection_start']['location_m']
        self.assertTrue(-8<x<8 and -6<y<6 and 0<z<4)

    def test_publication_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'source.json';s.publish_json(p,{'original':1});before=p.read_bytes()
            with self.assertRaises(FileExistsError):s.publish_json(p,{'changed':2})
            self.assertEqual(p.read_bytes(),before)

    def test_output_paths_reject_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            old=s.ROOT;s.ROOT=Path(td)
            try:
                (s.ROOT/'data').symlink_to('/tmp',target_is_directory=True)
                with self.assertRaises(ValueError):s.output_path(Path('data')/'example.json')
            finally:s.ROOT=old

    def test_perspective_capture_cannot_enter_orthographic_exporter(self):
        tree=ast.parse((ROOT/'src/render_scene.py').read_text())
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        body=main.body
        guard=next(i for i,n in enumerate(body) if isinstance(n,ast.If)
                   and '"stage"' in ast.get_source_segment((ROOT/'src/render_scene.py').read_text(),n.test))
        self.assertTrue(any(isinstance(n,ast.Raise) for n in ast.walk(body[guard])))
        # The refusal occurs before any output directories are created.
        writes=[i for i,n in enumerate(body) if any(isinstance(x,ast.Attribute) and x.attr in ('mkdir','unlink') for x in ast.walk(n))]
        self.assertTrue(all(guard<i for i in writes))

    def test_stage_adapter_has_no_duplicate_motion_or_runtime_scripts(self):
        text=(ROOT/'src/stage_scene.py').read_text()
        for forbidden in ('def set_actor','def make_actor','def bake_samples','shape_key_add(',
                          'keyframe_insert(', 'frame_change_post', 'driver_add(', 'import torch'):
            self.assertNotIn(forbidden,text)

if __name__=='__main__':unittest.main()
