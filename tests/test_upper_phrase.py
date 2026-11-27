"""Pure Step 33 contracts, NOT native Blender/GUI acceptance."""
import ast
import copy
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace as NS
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import box_stage as stage
import upper_phrase as p
from inspection_scene import plan_scene, configure_viewports, verify_viewports
from kinematics import make_dancer
from make_releve_sequence import build_clip as releve
from surface_geometry import body_capsules, evaluate_surface

class PhraseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.clips={m:p.build_clip(10,m) for m in p.ARRANGEMENTS}

    def test_full_ten_person_geometry_all_arrangements(self):
        for mode,clip in self.clips.items():
            with self.subTest(arrangement=mode):
                r=stage.analyze_clip(clip)
                self.assertEqual(r['person_states_checked'],1920)
                self.assertEqual(r['projected_box_corner_checks'],61440)
                self.assertEqual(r['phrase_analysis']['states_checked'],1920)
                self.assertGreater(r['minimum_actor_box_gap_m'],.3)
                self.assertGreater(min(r['minimum_normalized_camera_margin'].values()),.06)
                self.assertLess(r['maximum_material_anchor_drift_m'],1e-12)
                self.assertGreater(r['phrase_analysis']['minimum_arm_core_or_opposite_arm_capsule_gap_m'],.13)
                self.assertEqual(r['capture_rig_sha256'],'26fe11edda4d9ffdf1d4ff0a7579eb55296ffef91ffdbedc56a3e84a62544ca3')

    def test_all_counts_are_exact_prefixes(self):
        # Full 10-person geometry + exact prefixes proves the smaller populations
        # do not introduce changed poses, framing or pair collisions.
        for mode in p.ARRANGEMENTS:
            full=self.clips[mode]
            for n in range(1,11):
                c=p.build_clip(n,mode)
                self.assertEqual(c['stage'],full['stage'])
                for a,b in zip(c['frames'],full['frames']):
                    self.assertEqual(a,{'frame':b['frame'],'people':b['people'][:n]})
                self.assertEqual(c['motion']['instances'],full['motion']['instances'][:n])

    def test_generation_deterministic_no_mutable_aliases(self):
        c=p.build_clip(1);self.assertEqual(c,p.build_clip(1))
        c['frames'][40]['people'][0]['local_rotations']['lumbar'][0]=10
        self.assertNotEqual(c,p.build_clip(1))

    def test_invalid_controls_counts_and_arrangements(self):
        for args in ((math.nan,),(True,),(1,True),(1,17),(1,-1),(1,0,.79),(1,0,1.01),
                     (1,0,True),(1,0,1.,True),(1,0,1.,0)):
            with self.subTest(args=args),self.assertRaises(ValueError):p.controls(*args)
        for n in (0,11,-1,True,1.,'3',None):
            with self.subTest(count=n),self.assertRaises(ValueError):p.build_clip(n)
        with self.assertRaises(ValueError):p.build_clip(1,'random')

    def test_clock_and_endpoint_holds(self):
        c=self.clips['varied'];self.assertEqual(c['fps'],24)
        self.assertEqual([f['frame'] for f in c['frames']],list(range(1,193)))
        self.assertEqual(len(c['frames'])/c['fps'],8.)
        for delay in (0,8,16):
            for t in (-1,0,8+delay,168+delay,191,200):
                self.assertEqual(p.controls(t,delay),(0.,0.,0.,0.,0.))

    def test_scalar_join_first_and_second_derivatives(self):
        h=.001
        for key in p.KEY_POSES:
            t=p.ACTIVE_START+p.ACTIVE_INTERVALS*key[0]
            a,b,c=(p.controls(s) for s in (t-h,t,t+h))
            for x,y,z in zip(a,b,c):
                self.assertLess(abs((z-x)/(2*h)),1e-4)
                self.assertLess(abs((x-2*y+z)/(h*h)),.01)

    def test_unit_quaternions_and_disjoint_ownership(self):
        for f in self.clips['varied']['frames']:
            for person in f['people']:
                self.assertEqual(set(person['local_rotations'])-set(p.UPPER_JOINTS),
                                 {'left_ankle','right_ankle','left_mtp','right_mtp'})
                for q in person['local_rotations'].values():self.assertAlmostEqual(math.hypot(*q),1.,places=12)
        with self.assertRaises(ValueError):p.axis_quaternion((0,0,0),20)

    def test_root_lower_joints_and_all_shoe_vertices_unchanged(self):
        old=releve();rig=make_dancer();caps=body_capsules(rig);clip=self.clips['varied']
        lower=['pelvis']+[s+'_'+j for s in ('left','right')
                         for j in ('hip','knee','ankle','hindfoot','midfoot','forefoot','mtp','toe')]
        for i,frame in enumerate(clip['frames']):
            for actual,inst in zip(frame['people'],clip['motion']['instances']):
                j=inst['template_index'];ref=copy.deepcopy(old['frames'][i%96]['people'][j])
                ref['root_position'][0]+=inst['slot_xy_m'][0]-old['frames'][0]['people'][j]['root_position'][0]
                ref['root_position'][1]+=inst['slot_xy_m'][1]
                self.assertEqual(actual['root_position'],ref['root_position'])
                self.assertEqual({k:v for k,v in actual['local_rotations'].items() if k not in p.UPPER_JOINTS},ref['local_rotations'])
                ap,aq=rig.forward(actual['local_rotations'],actual['root_position'])
                bp,bq=rig.forward(ref['local_rotations'],ref['root_position'])
                for name in lower:self.assertEqual(ap[name],bp[name]);self.assertEqual(aq[name],bq[name])
                self.assertEqual(evaluate_surface(ap,aq,caps)['shoes'],evaluate_surface(bp,bq,caps)['shoes'])

    def test_unison_and_varied_are_distinct_arrangements(self):
        for f in self.clips['unison']['frames']:
            people=f['people'];self.assertTrue(all(x['local_rotations']==people[0]['local_rotations'] for x in people))
            self.assertEqual(len({tuple(x['root_position']) for x in people}),10)
        c=self.clips['varied']
        self.assertEqual(len({(i['upper_amplitude'],i['upper_delay_samples'],i['turn_sign']) for i in c['motion']['instances']}),10)
        self.assertGreater(len({stage.digest(x['local_rotations']) for x in c['frames'][70]['people']}),3)

    def test_lighting_only_changes_lighting(self):
        c=p.build_clip(2,lighting='neutral')
        for light in ('single_soft','single_small'):
            d=p.build_clip(2,lighting=light)
            self.assertEqual(c['frames'],d['frames']);self.assertEqual(c['motion'],d['motion'])
            self.assertEqual({k:v for k,v in c['stage'].items() if k!='lighting'},
                             {k:v for k,v in d['stage'].items() if k!='lighting'})

    def test_analysis_does_not_mutate(self):
        c=p.build_clip(1);before=copy.deepcopy(c);stage.analyze_clip(c);self.assertEqual(c,before)

    def test_changed_recipe_rejected(self):
        for mode in ('delay','amplitude','model','id','pose','extra'):
            c=p.build_clip(1)
            if mode=='delay':c['motion']['instances'][0]['upper_delay_samples']=3
            elif mode=='amplitude':c['motion']['instances'][0]['upper_amplitude']=.91
            elif mode=='model':c['motion']['model']='unknown'
            elif mode=='id':c['motion']['instances'][0]['id']='other'
            elif mode=='pose':c['motion']['upper_curve']['poses'][2][1]=120
            else:c['motion']['extra']=True
            with self.subTest(mode=mode),self.assertRaises(ValueError):stage.analyze_clip(c)

    def test_changed_state_rejected(self):
        for mode in ('root','upper','lower','intent'):
            c=p.build_clip(1);person=c['frames'][40]['people'][0]
            if mode=='root':person['root_position'][0]+=.01
            elif mode=='upper':person['local_rotations']['lumbar']=list(p.axis_quaternion((0,0,1),70))
            elif mode=='lower':person['local_rotations']['left_ankle']=[1,0,0,0]
            else:person['intent_label']='invented'
            with self.subTest(mode=mode),self.assertRaises(ValueError):stage.analyze_clip(c)

    def test_missing_samples_actors_and_changed_clock_rejected(self):
        for mode in ('frame','person','clock','number','duplicate'):
            c=p.build_clip(2)
            if mode=='frame':c['frames'].pop()
            elif mode=='person':c['frames'][10]['people'].pop()
            elif mode=='clock':c['fps']=48
            elif mode=='number':c['frames'][10]['frame']=999
            else:c['frames'][10]['people'][1]['id']='dancer_001'
            with self.subTest(mode=mode),self.assertRaises(ValueError):stage.analyze_clip(c)

    def test_nonfinite_samples_rejected(self):
        for v in (math.nan,math.inf,True):
            c=p.build_clip(1);c['frames'][10]['people'][0]['local_rotations']['lumbar'][0]=v
            with self.assertRaises(ValueError):stage.analyze_clip(c)

    def test_quaternion_signs_and_person_order_are_equivalent(self):
        c=p.build_clip(2)
        for f in c['frames']:
            f['people'].reverse()
            for person in f['people']:
                person['local_rotations']={k:[-x for x in q] for k,q in person['local_rotations'].items()}
        self.assertEqual(stage.analyze_clip(c)['person_states_checked'],384)

    def test_general_checks_reject_sliding_without_recipe_match(self):
        c=p.build_clip(1);c['frames'][20]['people'][0]['root_position'][0]+=.01
        with self.assertRaisesRegex(ValueError,'anchors'):stage.analyze_geometry(c)

    def test_general_checks_reject_floor_penetration(self):
        c=p.build_clip(1);c['frames'][20]['people'][0]['root_position'][2]-=.1
        with self.assertRaisesRegex(ValueError,'floor'):stage.analyze_geometry(c)

    def test_general_checks_reject_actor_overlap(self):
        c=p.build_clip(2)
        for f in c['frames']:f['people'][1]['root_position']=list(f['people'][0]['root_position'])
        with self.assertRaisesRegex(ValueError,'actor boxes'):stage.analyze_geometry(c)

    def test_camera_changes_and_old_fixture_mislabeling_rejected(self):
        c=p.build_clip(1);c['stage']['capture_rig']['cameras'][0]['location_m'][0]+=.01
        with self.assertRaises(ValueError):stage.analyze_clip(c)
        c=stage.build_clip(1);c['frames'][30]['people'][0]['local_rotations']['lumbar']=[1,0,0,0]
        with self.assertRaisesRegex(ValueError,'motion joints'):stage.analyze_clip(c)

    def test_same_inspection_plan_four_cameras(self):
        plan=plan_scene(self.clips['varied']);self.assertEqual(plan['person_states'],1920)
        self.assertEqual(plan['camera_names'],['room_NE','room_NW','room_SW','room_SE'])
        self.assertNotIn('inspection_camera',plan['camera_names'])

    def test_no_second_animation_backend(self):
        text=(ROOT/'src/upper_phrase.py').read_text()
        for forbidden in ('import bpy','keyframe_insert(', 'shape_key_add(', 'def make_actor','def set_actor','import torch'):
            self.assertNotIn(forbidden,text)

class ClearanceTests(unittest.TestCase):
    def test_parallel_skew_crossing_and_points(self):
        for a,b,c,d,want in (
            ((0,0,0),(1,0,0),(0,2,0),(1,2,0),2.),
            ((-1,0,0),(1,0,0),(0,-1,2),(0,1,2),2.),
            ((-1,0,0),(1,0,0),(0,-1,0),(0,1,0),0.),
            ((0,0,0),(1,0,0),(2,0,0),(3,0,0),1.),
            ((0,0,0),(0,0,0),(3,4,0),(3,4,0),5.),
            ((0,0,0),(0,0,0),(-1,1,0),(1,1,0),1.)):
            self.assertAlmostEqual(p.segment_distance(a,b,c,d),want)

    def test_segment_distance_symmetries(self):
        a,b,c,d=(.3,-2,4),(1,3,5),(-5,2,1),(5,-1,3)
        want=p.segment_distance(a,b,c,d)
        for args in ((b,a,c,d),(c,d,a,b),(d,c,b,a)):
            self.assertAlmostEqual(p.segment_distance(*args),want)

    def test_scope_and_deliberate_arm_collision(self):
        rig=make_dancer();pairs=p.arm_clearance_pairs(body_capsules(rig))
        self.assertEqual(len(pairs),95)
        self.assertTrue(all(not ({a.start,a.end}&{b.start,b.end}) for a,b in pairs))
        pos,_=rig.forward(root_position=(0,0,.97));pos['left_wrist']=pos['head'];pos['left_palm']=pos['head']
        self.assertLess(p.arm_clearance(pos,pairs)[0],0.)

    def test_bounds_match_exhaustive_pair_checks(self):
        rig=make_dancer();pairs=p.arm_clearance_pairs(body_capsules(rig));rng=random.Random(33)
        for _ in range(40):
            q=p.upper_rotations(rng.uniform(0,191),rng.choice((0,8,16)),rng.uniform(.8,1),rng.choice((-1,1)))
            pos,_=rig.forward(q,(rng.uniform(-4,4),rng.uniform(-1.2,1.2),.97))
            exhaustive=min((p.segment_distance(pos[a.start],pos[a.end],pos[b.start],pos[b.end])-a.radius-b.radius,a.name,b.name) for a,b in pairs)
            self.assertEqual(p.arm_clearance(pos,pairs),exhaustive)

class ViewPreferenceTests(unittest.TestCase):
    def fixture(self):
        shading=NS(type='SOLID',use_scene_lights_render=False,use_scene_world_render=False,render_pass='AO')
        area=NS(type='VIEW_3D',spaces=NS(active=NS(shading=shading)))
        return NS(data=NS(screens=[NS(areas=[area,NS(type='CONSOLE')])]),context=NS(scene={}))
    def test_unit_settings_roundtrip_not_native_acceptance(self):
        bpy=self.fixture()
        for mode in ('solid','rendered'):
            self.assertEqual(configure_viewports(bpy,mode),1)
            self.assertEqual(verify_viewports(bpy,mode)['requested_mode'],mode.upper())
    def test_wrong_setting_rejected(self):
        bpy=self.fixture();configure_viewports(bpy,'rendered')
        bpy.data.screens[0].areas[0].spaces.active.shading.type='SOLID'
        with self.assertRaises(RuntimeError):verify_viewports(bpy,'rendered')
    def test_missing_view_and_invalid_mode_rejected(self):
        bpy=self.fixture()
        with self.assertRaises(ValueError):configure_viewports(bpy,'studio')
        bpy.data.screens=[]
        with self.assertRaises(RuntimeError):configure_viewports(bpy,'rendered')

if __name__=='__main__':unittest.main(verbosity=2)
