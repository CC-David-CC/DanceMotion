#!/usr/bin/env python3
"""Combined-reference contracts and deliberately artificial state traces.

No native stepping. A constructed ideal trace is a test fixture, not evidence
that this mannequin can perform the new combined motion.
"""
from __future__ import annotations
import argparse,ast,copy,hashlib,json,math,sys,tempfile,unittest
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
import combined_study as study
p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--measurement-dir');args,rest=p.parse_known_args();ROOT=Path(args.project).resolve()
jt,tm,torso,previous,shared=study.bind_shared(ROOT,args.measurement_dir)
from combined_reference import compose,references,validate_mirror
from test_support import context,reference,trace

class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=context(ROOT)
    def test_six_unique_controlled_tracks(self):
        for name in ('left_lead_turn','right_lead_turn'):
            self.assertEqual(set(references()[name]['tracks']),{'lumbar','thoracic','left_shoulder','left_elbow','right_shoulder','right_elbow'})
    def test_components_share_one_clock_no_retiming(self):
        all=references();p=all['left_lead_turn']
        for j,t in all['arms_reference']['tracks'].items():self.assertEqual(p['tracks'][j],t)
        for j,t in all['torso_reference']['tracks'].items():self.assertEqual(p['tracks'][j],t)
    def test_both_component_tracks_preserved_at_all_1401_times(self):
        c=self.c;plans=references();r=reference(c,plans['left_lead_turn'])
        arm=reference(c,plans['arms_reference']);tor=reference(c,plans['torso_reference'])
        for i in range(1401):
            t=i/100.;a,b,got=arm.person_at(t),tor.person_at(t),r.person_at(t)
            for j in plans['arms_reference']['tracks']:self.assertEqual(got['local_rotations'][j],a['local_rotations'][j])
            for j in plans['torso_reference']['tracks']:self.assertEqual(got['local_rotations'][j],b['local_rotations'][j])
            self.assertEqual(got['root_position'],c.neutral['root_position'])
    def test_named_arm_baseline_equals_accepted_scheduled_helper(self):
        c=self.c;r=reference(c,references()['arms_reference'])
        for i in range(1401):self.assertEqual(r.person_at(i/100.),c.old_ref.person_at(c.neutral,i/100.,start_offsets_s={'left':0.,'right':2.}))
    def test_right_combination_is_true_geometric_mirror(self):
        result=validate_mirror(self.c.rig,self.c.neutral,references(),previous.compare_pose,jt.evaluate)
        self.assertLess(result['maximum_joint_position_difference_m'],1e-12)
    def test_missing_spine_sign_reflection_detected(self):
        plans=references()
        for j in ('lumbar','thoracic'):plans['right_lead_turn']['tracks'][j]=copy.deepcopy(plans['torso_reference']['tracks'][j])
        with self.assertRaisesRegex(ValueError,'mirrors'):validate_mirror(self.c.rig,self.c.neutral,plans,previous.compare_pose,jt.evaluate)
    def test_duplicate_writer_rejected(self):
        t=jt.torso_recipe()
        with self.assertRaisesRegex(ValueError,'writers'):compose('bad',t,t)
    def test_different_duration_rejected(self):
        with self.assertRaisesRegex(ValueError,'duration'):compose('bad',jt.arm_recipe(),jt.torso_recipe())
    def test_empty_composition_rejected(self):
        with self.assertRaises(ValueError):compose('empty')
    def test_no_input_mutation_or_shared_outputs(self):
        a,b=jt.arm_recipe(offsets={'left':0.,'right':2.}),jt.torso_recipe();saved=copy.deepcopy((a,b));c=compose('test',a,b)
        c['tracks']['lumbar']['knots'][2][1]=50
        self.assertEqual((a,b),saved);self.assertEqual(references(),references())
    def test_relative_probe_does_not_depend_on_unrelated_arm_tracks(self):
        c=self.c;plans=references();a=reference(c,plans['left_lead_turn']);b=reference(c,plans['torso_reference'])
        self.assertEqual(tm.relative_probe(a),tm.relative_probe(b))
        for i in range(1401):
            qa,_=tm.relative_rotation(c.rig,a.person_at(i/100.),'pelvis','chest');qb,_=tm.relative_rotation(c.rig,b.person_at(i/100.),'pelvis','chest')
            self.assertLess(jt.rotation_distance_deg(qa,qb),1e-10)
    def test_missing_spine_track_still_rejected(self):
        plan=references()['left_lead_turn'];del plan['tracks']['lumbar']
        with self.assertRaisesRegex(ValueError,'both spine'):tm.relative_probe(reference(self.c,plan))
    def test_different_spine_windows_still_rejected(self):
        plan=references()['left_lead_turn'];plan['tracks']['lumbar']['active_window_s'][0]=.5
        with self.assertRaisesRegex(ValueError,'windows'):tm.relative_probe(reference(self.c,plan))
    def test_six_tracks_include_opposite_signed_torso_holds(self):
        for name,sign in [('left_lead_turn',1),('right_lead_turn',-1)]:
            p=tm.relative_probe(reference(self.c,references()[name]));self.assertAlmostEqual(p['holds'][0]['angle_deg'],10*sign);self.assertAlmostEqual(p['holds'][1]['angle_deg'],-10*sign)
    def test_no_new_amplitude_or_speed(self):
        spec=jt.specification(references()['left_lead_turn'])
        self.assertEqual(spec['maximum_command_speed_deg_s']['lumbar'],4.6875)
        self.assertEqual(spec['maximum_command_speed_deg_s']['left_elbow'],28.125)
        self.assertEqual(spec['maximum_command_speed_deg_s']['right_shoulder'],18.75)
    def test_union_phase_grid_and_final_recovery(self):
        spec=jt.specification(references()['left_lead_turn']);self.assertEqual(spec['recovery_window_s'],[13.,14.])
        self.assertIn([7.,8.],spec['phase_windows_s']);self.assertIn([9.,10.],spec['phase_windows_s'])
    def test_sampled_combined_geometry(self):
        for name in ('left_lead_turn','right_lead_turn'):
            c=self.c;r=reference(c,references()[name]);g=jt.geometry(r,c.geoms,c.upper,c.surface,c.policy)
            self.assertEqual(g['samples'],1401);self.assertEqual(g['maximum_lower_joint_displacement_m'],0.);self.assertGreaterEqual(g['minimum_enabled_capsule_gap_m'],0.)
    def test_global_root_rotation_not_counted_as_spine(self):
        c=self.c;p=reference(c,references()['left_lead_turn']).person_at(3.5)
        a,_=tm.relative_rotation(c.rig,p,'pelvis','chest');p['local_rotations']['pelvis']=jt.axis_quaternion([1,2,3],40)
        b,_=tm.relative_rotation(c.rig,p,'pelvis','chest');self.assertLess(jt.rotation_distance_deg(a,b),1e-10)

class MetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=context(ROOT)
    def evaluate(self,modify=None,end=None,name='left_lead_turn'):
        c=self.c;r=reference(c,references()[name]);p=tm.relative_probe(r)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);s,i,mj=trace(c,r,out,modify,end)
            m=tm.analyze(mj,np,c.model,out,s,r,c.bindings,c.mapping,c.bridge,p)
            v=tm.verdict(s,m,i,r,c.old_metrics.NOMINAL_LIMITS,p)
        return s,m,i,v,r,p
    def test_constructed_perfect_combination_passes_both_not_native_evidence(self):
        for name in ('left_lead_turn','right_lead_turn'):
            s,m,i,v,r,p=self.evaluate(name=name);self.assertTrue(v['passed']);self.assertEqual(len(m['active_per_joint_rms_deg']),6)
    def test_arms_only_cannot_count_as_combination(self):
        def bad(t,p):
            for j in ('lumbar','thoracic'):p['local_rotations'][j]=[1.,0.,0.,0.]
            return p
        s,m,i,v,r,p=self.evaluate(bad);self.assertFalse(v['checks']['every_signed_hold_reached']);self.assertFalse(v['checks']['chest_turns_relative_to_pelvis_both_directions'])
    def test_torso_only_cannot_count_as_combination(self):
        def bad(t,p):
            for j in ('left_shoulder','left_elbow','right_shoulder','right_elbow'):p['local_rotations'][j]=[1.,0.,0.,0.]
            return p
        self.assertFalse(self.evaluate(bad)[3]['checks']['every_signed_hold_reached'])
    def test_whole_body_swivel_with_good_arms_does_not_pass(self):
        def bad(t,p):
            v=sum(jt.rotation_component_deg(p['local_rotations'][j],[0,0,1]) for j in ('lumbar','thoracic'))
            for j in ('lumbar','thoracic'):p['local_rotations'][j]=[1.,0.,0.,0.]
            p['local_rotations']['pelvis']=jt.axis_quaternion([0,0,1],v);return p
        self.assertFalse(self.evaluate(bad)[3]['checks']['chest_turns_relative_to_pelvis_both_directions'])
    def test_wrong_spine_direction_fails(self):
        def bad(t,p):
            for j in ('lumbar','thoracic'):p['local_rotations'][j]=list(jt.inverse(p['local_rotations'][j]))
            return p
        self.assertFalse(self.evaluate(bad)[3]['checks']['every_signed_hold_reached'])
    def test_hidden_bad_transition_fails_phase_gate(self):
        def bad(t,p):
            if 7<=t<=8:p['local_rotations']['lumbar']=list(jt.multiply(p['local_rotations']['lumbar'],jt.axis_quaternion([0,0,1],8)))
            return p
        s,m,i,v,r,p=self.evaluate(bad)
        self.assertTrue(v['checks']['each_commanded_joint_tracks']);self.assertFalse(v['checks']['every_phase_tracks']);self.assertFalse(v['checks']['relative_orientation_every_phase'])
    def test_uncommanded_leg_error_has_separate_gate(self):
        def bad(t,p):p['local_rotations']['left_hip']=jt.axis_quaternion([1,0,0],8);return p
        self.assertFalse(self.evaluate(bad)[3]['checks']['uncommanded_joints_track_neutral'])
    def test_early_fall_stays_behavioral_failure(self):
        s,m,i,v,r,p=self.evaluate(end=7.5);self.assertFalse(v['passed']);self.assertFalse(v['checks']['complete_duration'])
    def test_missing_relative_measurement_rejected(self):
        s,m,i,v,r,p=self.evaluate();m['relative_orientation']=None
        with self.assertRaises(ValueError):tm.verdict(s,m,i,r,self.c.old_metrics.NOMINAL_LIMITS,p)
    def test_changed_probe_window_rejected(self):
        s,m,i,v,r,p=self.evaluate();p['holds'][0]['window_s']=[2.,3.]
        with self.assertRaises(ValueError):tm.verdict(s,m,i,r,self.c.old_metrics.NOMINAL_LIMITS,p)
    def test_unchanged_contact_and_no_state_reset_requirements(self):
        s,m,i,v,r,p=self.evaluate()
        for field,value,key in [('minimum_contact_distance_m',-.0051,'floor_contact_budget'),('pose_assignments_after_initialization',1,'no_external_support_or_state_overwrite')]:
            bad=copy.deepcopy(s);bad[field]=value;self.assertFalse(tm.verdict(bad,m,i,r,self.c.old_metrics.NOMINAL_LIMITS,p)['checks'][key])
    def test_metrics_do_not_mutate_evidence(self):
        s,m,i,v,r,p=self.evaluate();old=copy.deepcopy((s,m,i,p));tm.verdict(s,m,i,r,self.c.old_metrics.NOMINAL_LIMITS,p);self.assertEqual((s,m,i,p),old)

class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=context(ROOT)
    def test_all_four_combined_trials_required(self):
        t=[{'label':n,'completed':True,'motion_verdict':{'passed':True}} for n,*_ in study.TRIALS]
        self.assertTrue(study.overall_outcome(t)['passed'])
        for n in range(2,6):
            bad=copy.deepcopy(t);bad[n]['motion_verdict']['passed']=False;self.assertFalse(study.overall_outcome(bad)['passed'])
        with self.assertRaises(ValueError):study.overall_outcome(t[:-1])
        with self.assertRaises(ValueError):study.overall_outcome(t+[t[-1]])
    def test_failed_component_blocks_combination(self):
        t=[{'label':n,'completed':True,'motion_verdict':{'passed':True}} for n,*_ in study.TRIALS];t[1]['motion_verdict']['passed']=False
        with self.assertRaises(ValueError):study.overall_outcome(t)
    def test_plan_budget_and_fixed_model(self):
        p=study.plan_record(self.c.control,self.c.old_metrics);self.assertEqual(p['maximum_integration_steps'],112000)
        self.assertEqual(len(p['trial_plan']),6);self.assertFalse(p['controller_changed']);self.assertFalse(p['automatic_retuning'])
    def test_one_existing_integration_loop(self):
        tree=ast.parse((study.HERE/'combined_study.py').read_text());run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        calls=[n.func.attr for n in ast.walk(run) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        self.assertEqual(calls.count('run_trial'),1)
        self.assertFalse(set(calls)&{'mj_step','mj_step1','mj_step2','mj_resetData','mj_integratePos'})
    def test_one_small_scorer_change_only(self):
        m=study.strict_json((study.HERE/'measurement_manifest.json').read_bytes());self.assertEqual(set(m['files']),{study.REPLACEMENT})
    def test_output_collision_rejected_before_engine(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td)/'data/used').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'Output exists'):study.run(argparse.Namespace(project=td,output_name='used'))
    def test_safe_names(self):
        for name in ('../old','','a/b','.',False):
            with self.assertRaises(ValueError):study.valid_name(name)
    def test_duplicate_nonfinite_json_rejected(self):
        for raw in ('{"a":1,"a":2}','{"x":NaN}','{"x":Infinity}'):
            with self.assertRaises(ValueError):study.strict_json(raw)
    def test_symlink_input_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'real').write_text('a');(root/'alias').symlink_to(root/'real')
            with self.assertRaises(ValueError):study.ordinary(root,'alias')
    def test_actual_checkpoint_consistency_without_missing_new_traces(self):
        m=study.strict_json((study.HERE/'measurement_manifest.json').read_bytes());b=(ROOT/study.REPLACEMENT).read_bytes()
        r,baselines,xml,snap=study.checkpoint(ROOT,installed=study.digest(b)==m['files'][study.REPLACEMENT]['after_sha256'],recordings=False)
        self.assertEqual(set(baselines),{'arms_reference_1000hz','torso_reference_1000hz'});self.assertTrue(r['outcome']['passed'])
    def component_fixture(self):
        c=self.c;r=reference(c,references()['torso_reference'])
        report=study.strict_json((ROOT/'data/mujoco_step44/report.json').read_bytes())
        old=copy.deepcopy(next(t for t in report['trials'] if t['label']=='torso_turn_1000hz'))
        rows=[{'time_seconds':i/100.,'person':r.person_at(i/100.)} for i in range(1401)]
        return old,rows
    def test_component_baseline_uses_duration_not_1201(self):
        old,rows=self.component_fixture()
        got=study.compare_component(old,copy.deepcopy(old),rows,copy.deepcopy(rows),self.c.rig,previous)
        self.assertTrue(got['passed']);self.assertEqual(got['trajectory_comparison']['common_samples'],1401)
    def test_component_middle_pose_corruption_rejected(self):
        old,rows=self.component_fixture();new=copy.deepcopy(rows);new[700]['person']['root_position'][0]+=.001
        got=study.compare_component(old,copy.deepcopy(old),rows,new,self.c.rig,previous)
        self.assertFalse(got['passed']);self.assertFalse(got['checks']['all_sample_positions'])
    def test_component_incomplete_clock_rejected(self):
        old,rows=self.component_fixture();new=copy.deepcopy(old);new['completed']=False;new['duration_s']=7.
        got=study.compare_component(old,new,rows,rows[:701],self.c.rig,previous)
        self.assertFalse(got['passed']);self.assertFalse(got['checks']['full_clock'])
    def test_relative_metric_change_breaks_component_reproduction(self):
        old,rows=self.component_fixture();new=copy.deepcopy(old);new['motion_metrics']['relative_orientation']['active_rms_deg']+=.01
        got=study.compare_component(old,new,rows,rows,self.c.rig,previous)
        self.assertFalse(got['checks']['tracking_metrics'])
    def test_sources_compile(self):
        for p in study.HERE.rglob('*.py'):compile(p.read_bytes(),str(p),'exec')

if __name__=='__main__':
    print('Constructed combined-reference/trace checks; no native physical result.',flush=True)
    unittest.main(argv=[sys.argv[0],*rest],verbosity=2)
