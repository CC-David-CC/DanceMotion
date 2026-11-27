#!/usr/bin/env python3
"""Reference, checkpoint and architecture tests. No native physics."""
import argparse,ast,copy,hashlib,json,math,sys,tempfile,unittest
from pathlib import Path
sys.dont_write_bytecode=True
import joint_timeline as jt
import timeline_metrics as tm
import torso_study as study
from test_support import context,reference
P=argparse.ArgumentParser();P.add_argument('--project',default='.');args,remaining=P.parse_known_args();ROOT=Path(args.project).resolve()

class TimelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=context(ROOT)
    def test_previous_five_arm_recipes_use_identical_targets(self):
        for sides,offsets in [(('left','right'),{'left':0.,'right':0.}),(('left',),{'left':0.}),(('right',),{'right':0.}),(('left','right'),{'left':0.,'right':2.}),(('left','right'),{'left':2.,'right':0.})]:
            plan=jt.arm_recipe(sides,offsets);ref=reference(self.c,plan)
            for i in range(round(plan['duration_s']*100)+1):
                t=i/100.;old=self.c.old_ref.person_at(self.c.neutral,t,sides,start_offsets_s=offsets)
                actual=ref.person_at(t)
                self.assertEqual(actual,old)
    def test_two_spine_joints_and_no_root_target_change(self):
        ref=reference(self.c);p=ref.person_at(3.5);neutral=self.c.neutral
        self.assertEqual(p['root_position'],neutral['root_position'])
        for j in neutral['local_rotations']:
            if j not in ('lumbar','thoracic'):self.assertEqual(p['local_rotations'][j],neutral['local_rotations'][j])
        for j in ('lumbar','thoracic'):self.assertAlmostEqual(jt.rotation_component_deg(p['local_rotations'][j],[0,0,1]),5.)
    def test_chest_relative_turns_ten_degrees_each_way(self):
        ref=reference(self.c)
        for t,v in [(0,0),(3.5,10),(6.5,0),(9.5,-10),(13,0)]:
            q,_=tm.relative_rotation(self.c.rig,ref.person_at(t),'pelvis','chest');self.assertAlmostEqual(jt.heading_deg(q),v,places=10)
    def test_root_yaw_does_not_count_as_spine_turn(self):
        p=copy.deepcopy(self.c.neutral);p['local_rotations']['pelvis']=jt.axis_quaternion([0,0,1],65)
        q,_=tm.relative_rotation(self.c.rig,p,'pelvis','chest');self.assertAlmostEqual(jt.heading_deg(q),0.,places=10)
    def test_nontrivial_root_orientation_cancels_from_relative_measurement(self):
        p=reference(self.c).person_at(3.5);p['local_rotations']['pelvis']=jt.axis_quaternion([1,2,3],65)
        q,_=tm.relative_rotation(self.c.rig,p,'pelvis','chest');self.assertAlmostEqual(jt.heading_deg(q),10.,places=10)
    def test_sign_equivalent_quaternions(self):
        q=jt.axis_quaternion([0,0,1],-10);n=[-x for x in q]
        self.assertAlmostEqual(jt.heading_deg(q),jt.heading_deg(n));self.assertEqual(jt.rotation_distance_deg(q,n),0.)
    def test_inputs_and_factory_outputs_independent(self):
        plan=jt.torso_recipe();old=copy.deepcopy(plan);neutral=copy.deepcopy(self.c.neutral);ref=reference(self.c,plan)
        plan['tracks']['lumbar']['knots'][2][1]=20
        p=ref.person_at(3.5);p['local_rotations']['lumbar'][0]=0
        self.assertEqual(ref.specification()['timeline'],old);self.assertEqual(self.c.neutral,neutral);self.assertEqual(jt.torso_recipe(),old)
    def test_c2_joins_and_speed_bound(self):
        plan=jt.torso_recipe();knots=plan['tracks']['lumbar']['knots'];h=1e-4
        for t,v in knots[1:-1]:
            speed=(jt.angle_at(knots,t+h)-jt.angle_at(knots,t-h))/(2*h)
            accel=(jt.angle_at(knots,t+h)-2*v+jt.angle_at(knots,t-h))/h**2
            self.assertLess(abs(speed),1e-5);self.assertLess(abs(accel),.01)
        self.assertEqual(jt.specification(plan)['maximum_command_speed_deg_s']['lumbar'],4.6875)
    def test_out_of_order_reference_queries_do_not_retain_state(self):
        ref=reference(self.c)
        self.assertEqual(ref(3.5),ref(3.5));ref(9.5);self.assertEqual(ref.person_at(0),self.c.neutral)
    def test_fixed_frame_and_root_tracks_rejected(self):
        for name in ('pelvis','chest','head'):
            p=jt.torso_recipe();p['tracks'][name]=p['tracks'].pop('lumbar')
            with self.assertRaises(ValueError):reference(self.c,p)
    def test_unknown_joint_rejected(self):
        p=jt.torso_recipe();p['tracks']['invented']=p['tracks'].pop('lumbar')
        with self.assertRaises(ValueError):reference(self.c,p)
    def test_hinge_axis_mismatch_rejected(self):
        p=jt.arm_recipe();p['tracks']['left_elbow']['axis']=[0,0,1]
        with self.assertRaises(ValueError):reference(self.c,p)
    def test_engineering_joint_range_not_relaxed(self):
        p=jt.torso_recipe()
        for j in p['tracks']:
            for k in p['tracks'][j]['knots']:k[1]*=10
            for h in p['tracks'][j]['holds']:h['angle_deg']*=10
        with self.assertRaises(ValueError):reference(self.c,p)
    def test_invalid_clocks_and_angles_rejected(self):
        ref=reference(self.c)
        for v in (-1.,float('nan'),float('inf'),True,'2'):
            with self.assertRaises(ValueError):ref(v)
        for value in (float('nan'),True,180.):
            p=jt.torso_recipe();p['tracks']['lumbar']['knots'][2][1]=value
            with self.assertRaises(ValueError):jt.validate(p)
    def test_empty_duplicate_nonincreasing_knots_rejected(self):
        for change in ('empty','duplicate','reverse'):
            p=jt.torso_recipe();k=p['tracks']['lumbar']['knots']
            if change=='empty':p['tracks']={}
            elif change=='duplicate':k[2][0]=k[1][0]
            else:k.reverse()
            with self.assertRaises(ValueError):jt.validate(p)
    def test_narrowed_scoring_window_rejected(self):
        p=jt.torso_recipe();p['tracks']['lumbar']['active_window_s']=[3.,10.]
        with self.assertRaises(ValueError):jt.validate(p)
    def test_wrong_sign_hold_or_omitted_direction_rejected(self):
        for corrupt in ('wrong','omit'):
            p=jt.torso_recipe()
            if corrupt=='wrong':p['tracks']['lumbar']['holds'][1]['angle_deg']=5.
            else:p['tracks']['lumbar']['holds'].pop()
            with self.assertRaises(ValueError):jt.validate(p)
    def test_final_rest_cannot_be_omitted(self):
        p=jt.torso_recipe();p['tracks']['lumbar']['knots'][-2]=[13.9,1.]
        with self.assertRaises(ValueError):jt.validate(p)
    def test_desired_torso_geometry_and_lower_body(self):
        c=self.c;g=jt.geometry(reference(c),c.geoms,c.upper,c.surface,c.policy)
        self.assertEqual(g['samples'],1401);self.assertEqual(g['maximum_lower_joint_displacement_m'],0.);self.assertGreater(g['minimum_enabled_capsule_gap_m'],0.)
    def test_reference_measurement_targets_are_derived(self):
        probe=tm.relative_probe(reference(self.c));self.assertEqual([h['window_s'] for h in probe['holds']],[[3.,4.],[9.,10.]])
        for got,want in zip([h['angle_deg'] for h in probe['holds']],[10.,-10.]):self.assertAlmostEqual(got,want)

class EvidenceTests(unittest.TestCase):
    def test_actual_checkpoint_and_no_source_transition(self):
        r,b,canonical,xml,snap=study.checkpoint(ROOT)
        self.assertTrue(r['outcome']['passed']);self.assertEqual(study.digest(xml),r['model_sha256'])
        self.assertEqual(study.digest(canonical),b['canonical_sha256']);self.assertGreater(len(snap),50)
    def test_three_fixed_trials_and_budget(self):
        self.assertEqual(len(study.TRIALS),3);self.assertEqual(sum(round(d/dt) for _,_,dt,d in study.TRIALS),54000)
    def test_both_timestep_results_required(self):
        trials=[{'label':n,'timestep_s':dt,'completed':True,'motion_verdict':{'passed':True}} for n,_,dt,_ in study.TRIALS]
        self.assertTrue(study.overall_outcome(trials)['passed']);trials[-1]['motion_verdict']['passed']=False
        self.assertFalse(study.overall_outcome(trials)['passed'])
        with self.assertRaises(ValueError):study.overall_outcome(trials[:-1])
    def test_unsafe_paths_and_symlinks_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'link').symlink_to('/tmp',target_is_directory=True)
            for path in ('../x','/tmp/x','link/file'):
                with self.assertRaises(ValueError):study.ordinary(root,path)
        for name in ('','..','../x','a/b'):
            with self.assertRaises(ValueError):study.valid_name(name)
    def test_duplicate_and_nonfinite_json(self):
        for raw in ('{"a":1,"a":2}','{"a":NaN}','{"a":Infinity}'):
            with self.assertRaises(ValueError):study.strict_json(raw)
    def test_no_native_calls_in_reference_or_scorer(self):
        for file in ('joint_timeline.py','timeline_metrics.py'):
            text=(Path(__file__).parent/file).read_text()
            for prohibited in ('mj_step(', 'mj_forward(', 'MjData(', '.qpos[:]', '.qvel[:]'):
                self.assertNotIn(prohibited,text)
    def test_orchestrator_reuses_the_one_runner(self):
        tree=ast.parse((Path(__file__).parent/'torso_study.py').read_text())
        run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        calls=[n for n in ast.walk(run) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        self.assertEqual(sum(n.func.attr=='run_trial' for n in calls),1)
        self.assertFalse(any(n.func.attr in ('mj_step','mj_step1','mj_step2','mj_resetData') for n in calls))
    def test_existing_output_stops_before_engine(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td)/'data/used').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'Output exists'):study.run(argparse.Namespace(project=td,output_name='used'))
    def test_all_sources_compile(self):
        for p in Path(__file__).parent.glob('*.py'):compile(p.read_bytes(),str(p),'exec')

if __name__=='__main__':
    print('Constructed reference/measurement checks; no native engine or torso success claim.',flush=True)
    unittest.main(argv=[sys.argv[0],*remaining],verbosity=2)
