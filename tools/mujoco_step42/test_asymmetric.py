#!/usr/bin/env python3
"""Reference, receipt and artificial-recording tests. NO native dynamics."""
from __future__ import annotations
import argparse
import ast
import copy
import gzip
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser();parser.add_argument('--project',default='.');parser.add_argument('--reference-dir')
args,_=parser.parse_known_args();ROOT=Path(args.project).resolve()
REFERENCE_DIR=Path(args.reference_dir).resolve() if args.reference_dir else ROOT/'tools/mujoco_step38'
sys.path.insert(0,str(REFERENCE_DIR))
# Reuse the inherited artificial tangent-space test model; not a simulator.
import test_moving_reference as base
import test_recorded_motion as fake
import arm_reference as ref
import motion_measurements as metrics
sys.path.insert(0,str(HERE))
import asymmetric_study as study


def reference(sides):
    return ref.ArmReference(base.RIG,base.PROFILE,base.MAPPING,base.PP,base.MODEL.nq,base.NEUTRAL,sides)


def fabricated(out,sides,mode='ideal',corruption=None):
    r=reference(sides);rows=[]
    for i in range(1201):
        t=i/100.;expected=np.asarray(r(t));actual=expected.copy()
        if mode=='stationary':actual=np.asarray(r(0.))
        if mode=='held_drift' and 1<=t<=10:
            # Six-degree inactive elbow error: below whole-body 15 deg, above per-arm 5 deg RMS.
            held_side='right' if sides==('left',) else 'left'
            actual[base.MAPPING[held_side+'_elbow']['qpos_address']]=math.radians(6.)
        error=np.empty(base.MODEL.nv);fake.PoseMathDouble.mj_differentiatePos(base.MODEL,error,1.,actual,expected)
        rms,worst=base.control.joint_error_metrics(error,base.BINDINGS)
        row={'time_seconds':t,'qpos':actual.tolist(),'target_qpos':expected.tolist(),
             'joint_rms_error_rad':rms,'joint_max_error_rad':worst,'root_tilt_deg':0.,'pelvis_z_m':.970,
             'saturated_channels':0,'active_floor_contacts':4}
        rows.append(row)
    if corruption:corruption(rows)
    raw=gzip.compress(('\n'.join(json.dumps(row,allow_nan=True) for row in rows)+'\n').encode())
    (out/'artificial.jsonl.gz').write_bytes(raw)
    summary,_,independent=base.good()
    summary.update(trace_file='artificial.jsonl.gz',trace_sha256=study.digest(raw),
                   trace_samples=len(rows),integration_steps=len(rows)-1,timestep_s=.01,
                   duration_s=rows[-1]['time_seconds'])
    if len(rows)<1201:summary.update(completed=False,tail={'samples':0})
    return summary,independent,r


def analyze(out,s,r):
    return metrics.analyze_recording(fake.PoseMathDouble,np,base.MODEL,out,s,r,
                                    base.BINDINGS,base.MAPPING,base.BRIDGE)


class ReferenceTests(unittest.TestCase):
    def test_one_arm_only_changes_its_shoulder_and_elbow(self):
        for side in ('left','right'):
            for i in range(1201):
                state=ref.person_at(base.NEUTRAL,i/100.,(side,))
                self.assertEqual(state['root_position'],base.NEUTRAL['root_position'])
                for joint,q in base.NEUTRAL['local_rotations'].items():
                    if joint not in ref.moving_joints((side,)):
                        self.assertEqual(state['local_rotations'][joint],q)
    def test_default_bilateral_curve_is_identical_to_original_formula(self):
        for i in range(1201):
            t=i/100.;lift,bend=ref.angles(t);old=copy.deepcopy(base.NEUTRAL)
            for side,sign in (('left',-1),('right',1)):
                old['local_rotations'][side+'_shoulder']=ref.axis_quaternion((0.,1.,0.),-sign*lift)
                old['local_rotations'][side+'_elbow']=ref.axis_quaternion((1.,0.,sign),bend)
            self.assertEqual(ref.person_at(base.NEUTRAL,t),old)
            self.assertEqual(reference(('left','right'))(t),base.PP.encode_qpos(base.RIG,old,base.MAPPING,base.PROFILE,base.MODEL.nq))
    def test_unilateral_peaks_and_return(self):
        for side in ('left','right'):
            r=reference((side,))
            self.assertEqual(r(0.),r(12.))
            self.assertAlmostEqual(r(5.5)[base.MAPPING[side+'_elbow']['qpos_address']],math.radians(30.))
            self.assertEqual(r.specification()['knots'],ref.specification()['knots'])
    def test_reference_clocks_and_amplitudes_not_new_parameters(self):
        for side in ('left','right'):
            s=ref.specification((side,));self.assertEqual(s['duration_s'],12.)
            self.assertEqual(s['maximum_command_speed_deg_s'],{'shoulder':18.75,'elbow':28.125})
            self.assertEqual(len(s['moving_joints']),2);self.assertEqual(len(s['held_arm_joints']),3)
    def test_reference_scope_rejects_empty_duplicate_and_unknown(self):
        for sides in ((),[],('left','left'),('right','bad'),('left','right','left'),'left',None,True):
            with self.assertRaises(ValueError):ref.checked_sides(sides)
    def test_canonical_order_no_aliases(self):
        self.assertEqual(ref.checked_sides(['right','left']),('left','right'))
        sides=['left'];r=reference(sides);sides.append('right')
        self.assertEqual(r.sides,('left',))
        p=r.person_at(5.);p['root_position'][2]=100.
        self.assertNotEqual(r.person_at(5.)['root_position'][2],100.)
    def test_all_desired_samples_are_geometric_mirrors(self):
        r=study.validate_reference_mirror(base.RIG,base.NEUTRAL,ref)
        self.assertLessEqual(r['maximum_joint_position_difference_m'],1e-12)
    def test_quaternion_reflection_is_not_whole_angle_negation(self):
        l=ref.person_at(base.NEUTRAL,5.5,('left',));r=ref.person_at(base.NEUTRAL,5.5,('right',))
        r['local_rotations']['right_elbow']=l['local_rotations']['left_elbow']
        self.assertGreater(study.compare_pose(base.RIG,l,r,True)[0],.01)
    def test_reference_geometry_unchanged_lower_body_and_clear_pairs(self):
        for side in ('left','right'):
            g=ref.reference_geometry(base.NEUTRAL,base.RIG,base.PROFILE,base.PP,base.GEOMS,
                         base.upper,base.surface,base.POLICY,(side,))
            self.assertEqual(g['pairs_per_sample'],265)
            self.assertEqual(g['maximum_lower_joint_displacement_m'],0.)
            self.assertGreater(g['minimum_enabled_capsule_gap_m'],0.)
    def test_spec_must_match_curve(self):
        s=ref.specification(('left',));s['knots'][3][1]=2.
        with self.assertRaises(ValueError):metrics.reference_scope(s)
    def test_no_neutral_input_mutation(self):
        before=copy.deepcopy(base.NEUTRAL)
        reference(('left',))(3.);reference(('right',))(4.)
        self.assertEqual(base.NEUTRAL,before)


class ScoringTests(unittest.TestCase):
    def test_artificial_ideal_both_unilateral_sides(self):
        for side in ('left','right'):
            with tempfile.TemporaryDirectory() as d:
                out=Path(d);s,ind,r=fabricated(out,(side,));m=analyze(out,s,r)
                v=metrics.moving_verdict(s,m,ind,r.specification())
                self.assertTrue(v['passed']);self.assertEqual(len(m['active_per_joint_rms_deg']),2)
                self.assertEqual(len(m['active_held_arm_rms_deg']),3)
    def test_inactive_arm_cannot_hide_in_body_average(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,('left',),'held_drift');m=analyze(out,s,r)
            v=metrics.moving_verdict(s,m,ind,r.specification())
            self.assertFalse(v['passed']);self.assertIn('nonmoving_arm_tracks_neutral',v['failed_checks'])
    def test_unmoving_selected_arm_is_not_a_pass(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,('right',),'stationary');m=analyze(out,s,r)
            self.assertIn('each_joint_moves',metrics.moving_verdict(s,m,ind,r.specification())['failed_checks'])
    def test_missing_held_joint_metric_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,('left',));m=analyze(out,s,r)
            m['active_held_arm_rms_deg'].pop('right_wrist')
            with self.assertRaises(ValueError):metrics.moving_verdict(s,m,ind,r.specification())
    def test_bilateral_metadata_cannot_masquerade_as_unilateral(self):
        s,m,ind=base.good()
        with self.assertRaises(ValueError):metrics.moving_verdict(s,m,ind,ref.specification(('left',)))
    def test_stored_target_side_swap_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,('left',),corruption=lambda rows:rows[550].update(target_qpos=reference(('right',))(5.5)))
            with self.assertRaises(ValueError):analyze(out,s,r)
    def test_modified_target_timestamp_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,('left',),corruption=lambda rows:rows[300].update(time_seconds=3.01))
            with self.assertRaises(ValueError):analyze(out,s,r)
    def test_partial_fall_stays_a_behavioral_failure(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,('left',),corruption=lambda rows:rows.__delitem__(slice(51,None)))
            m=analyze(out,s,r);v=metrics.moving_verdict(s,m,ind,r.specification())
            self.assertFalse(v['passed']);self.assertIn('complete_duration',v['failed_checks'])
    def test_numeric_bounds_match_step38(self):
        prior=json.loads((ROOT/'data/mujoco_step38/report.json').read_text())
        for side in ('left','right'):
            self.assertEqual(metrics.criteria_record(base.control.CRITERIA,ref.specification((side,)))['full_trajectory_bounds'],
                             prior['plan']['criteria']['full_trajectory_bounds'])
    def test_invalid_metrics_cannot_pass(self):
        for value in (-1.,math.nan,math.inf):
            s,m,ind=base.good();m['active_per_joint_rms_deg']['left_elbow']=value
            with self.assertRaises(ValueError):metrics.moving_verdict(s,m,ind)
    def test_verdict_does_not_modify_inputs(self):
        s,m,ind=base.good();before=copy.deepcopy((s,m,ind));metrics.moving_verdict(s,m,ind)
        self.assertEqual((s,m,ind),before)


class EvidenceTests(unittest.TestCase):
    def test_fixed_plan_has_five_trials_and_no_retuning(self):
        p=study.plan_record(base.control.CRITERIA,ref,metrics)
        self.assertEqual(p['maximum_integration_steps'],84000);self.assertEqual(len(p['trial_plan']),5)
        self.assertFalse(p['controller_changed']);self.assertFalse(p['automatic_retuning'])
    def test_all_four_asymmetric_trials_must_pass(self):
        t=[{'label':label,'motion_verdict':{'passed':True}} for label,_,_ in study.TRIALS]
        self.assertTrue(study.overall_outcome(t)['passed'])
        for i in range(1,5):
            x=copy.deepcopy(t);x[i]['motion_verdict']['passed']=False
            self.assertFalse(study.overall_outcome(x)['passed'])
            self.assertIn(x[i]['label'],study.overall_outcome(x)['failed_trials'])
    def test_trial_coverage_rejected(self):
        t=[{'label':label,'motion_verdict':{'passed':True}} for label,_,_ in study.TRIALS]
        for x in (t[:-1],t+[t[-1]]):
            with self.assertRaises(ValueError):study.overall_outcome(x)
    def test_real_checkpoint_and_xml_hash(self):
        manifest=json.loads((HERE/'reference_manifest.json').read_text())
        first=next(iter(manifest['files']))
        state='after' if study.digest((ROOT/first).read_bytes())==manifest['files'][first]['after_sha256'] else 'before'
        r,b,raw,xml,snap=study.checkpoint(ROOT,state)
        self.assertEqual(r['model_sha256'],study.digest(xml));self.assertEqual(b['canonical_samples'],1201)
        base.BRIDGE.ensure_unchanged(snap)
    def test_all_actual_symmetric_samples_compare_to_themselves(self):
        r=json.loads((ROOT/'data/mujoco_step38/report.json').read_text())
        b=next(t for t in r['trials'] if t['label']=='arm_motion_1000hz')
        rows=study.canonical_rows((ROOT/'data/mujoco_step38'/b['canonical_file']).read_bytes(),b,base.RIG)
        compared=study.compare_baseline(b,b,rows,rows,base.RIG)
        self.assertTrue(compared['passed']);self.assertEqual(compared['trajectory_comparison']['common_samples'],1201)
    def test_midtrajectory_corruption_not_hidden_by_same_endpoint(self):
        r=json.loads((ROOT/'data/mujoco_step38/report.json').read_text());b=next(t for t in r['trials'] if t['label']=='arm_motion_1000hz')
        rows=study.canonical_rows((ROOT/'data/mujoco_step38'/b['canonical_file']).read_bytes(),b,base.RIG)
        changed=copy.deepcopy(rows);changed[500]['person']['root_position'][0]+=.002
        self.assertFalse(study.compare_baseline(b,b,rows,changed,base.RIG)['passed'])
    def test_baseline_early_fall_produces_failed_reproduction_not_crash(self):
        r=json.loads((ROOT/'data/mujoco_step38/report.json').read_text());b=next(t for t in r['trials'] if t['label']=='arm_motion_1000hz')
        rows=study.canonical_rows((ROOT/'data/mujoco_step38'/b['canonical_file']).read_bytes(),b,base.RIG)
        current=copy.deepcopy(b);current['completed']=False;current['motion_verdict']['passed']=False
        for key in ('active_per_joint_rms_deg','tail_per_joint_rms_deg'):
            current['motion_metrics'][key]={j:None for j in current['motion_metrics'][key]}
        x=study.compare_baseline(b,current,rows,rows[:51],base.RIG)
        self.assertFalse(x['passed']);self.assertIn('tracking_metrics',x['failed_checks'])
    def test_failed_trial_cannot_be_dropped_by_reordering(self):
        trials=[{'label':label,'motion_verdict':{'passed':True}} for label,_,_ in study.TRIALS]
        trials[1]['motion_verdict']['passed']=False
        result=study.overall_outcome(trials[1:]+trials[:1])
        self.assertFalse(result['passed']);self.assertIn('left_arm_1000hz',result['failed_trials'])
    def test_canonical_clock_corruption_rejected_with_fresh_digest(self):
        r=json.loads((ROOT/'data/mujoco_step38/report.json').read_text());b=copy.deepcopy(next(t for t in r['trials'] if t['label']=='arm_motion_1000hz'))
        raw=(ROOT/'data/mujoco_step38'/b['canonical_file']).read_bytes();rows=[json.loads(l) for l in gzip.decompress(raw).splitlines()]
        rows[500]['time_seconds']+=.001
        raw=gzip.compress(('\n'.join(json.dumps(row) for row in rows)+'\n').encode());b['canonical_sha256']=study.digest(raw)
        with self.assertRaises(ValueError):study.canonical_rows(raw,b,base.RIG)
    def test_incomplete_rotation_set_rejected(self):
        p=ref.person_at(base.NEUTRAL,0.);p['local_rotations'].pop('left_elbow')
        raw=gzip.compress(json.dumps({'time_seconds':0.,'person':p}).encode());s={'canonical_sha256':study.digest(raw),
            'canonical_samples':1,'duration_s':0.,'completed':False}
        with self.assertRaises(ValueError):study.canonical_rows(raw,s,base.RIG)
    def test_mirror_comparison_and_quaternion_sign(self):
        l=[];r=[]
        for t in (0.,2.,5.5,9.,12.):
            l.append({'time_seconds':t,'person':ref.person_at(base.NEUTRAL,t,('left',))})
            person=ref.person_at(base.NEUTRAL,t,('right',))
            person['local_rotations']={k:[-v for v in q] for k,q in person['local_rotations'].items()}
            r.append({'time_seconds':t,'person':person})
        x=study.compare_trajectories(base.RIG,l,r,True)
        self.assertLess(x['maximum_joint_position_difference_m'],1e-12)
        self.assertLess(x['maximum_world_orientation_difference_deg'],1e-8)
    def test_mirror_diagnostic_never_truncates_into_full_claim(self):
        l=[{'time_seconds':t,'person':ref.person_at(base.NEUTRAL,t,('left',))} for t in (0.,1.,2.)]
        r=[{'time_seconds':t,'person':ref.person_at(base.NEUTRAL,t,('right',))} for t in (0.,1.)]
        x=study.compare_trajectories(base.RIG,l,r,True)
        self.assertFalse(x['complete_clock_coverage']);self.assertEqual(x['common_samples'],2)
    def test_compare_does_not_mutate_recordings(self):
        l=ref.person_at(base.NEUTRAL,5.,('left',));r=ref.person_at(base.NEUTRAL,5.,('right',));before=copy.deepcopy((l,r))
        study.compare_pose(base.RIG,l,r,True);self.assertEqual((l,r),before)
    def test_duplicate_and_nonfinite_json_rejected(self):
        for raw in ('{"a":1,"a":2}','{"a":NaN}','{"a":Infinity}'):
            with self.assertRaises(ValueError):study.strict_json(raw)
    def test_paths_and_output_names_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'real').mkdir();(root/'linked').symlink_to(root/'real')
            for s in ('../x','/tmp/x','linked/x'):
                with self.assertRaises(ValueError):study.ordinary(root,s)
        for s in ('','.','..','x/y','x y'):
            with self.assertRaises(ValueError):study.valid_name(s)
    def test_one_existing_integrator_and_controller(self):
        tree=ast.parse((HERE/'asymmetric_study.py').read_text());calls=[ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
        self.assertIn('exp.run_trial',calls)
        for call in ('mj.mj_step','mj.mj_step1','mj.mj_step2','control.apply_controller'):self.assertNotIn(call,calls)
        for n in ast.walk(tree):
            if isinstance(n,ast.Assign):
                for target in n.targets:
                    self.assertFalse(any(x in ast.unparse(target) for x in ('data.qpos','data.qvel','data.ctrl','data.qfrc_applied','data.xfrc_applied')))
    def test_replay_uses_existing_accepted_interface(self):
        with tempfile.TemporaryDirectory() as d:
            report={'schema':study.SCHEMA,'status':'MOVING_TARGET_EXPERIMENT_COMPLETE',
                'actuation_status':'MUJOCO_ACTUATION_VERIFIED','motion_status':'ASYMMETRIC_ARM_MOTION_NOT_ESTABLISHED'}
            out=Path(d);(out/'report.json').write_text(json.dumps(report))
            self.assertEqual(base.replay.completed_report(out,base.BRIDGE),report)


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    base.BRIDGE.ensure_unchanged(base.SNAPSHOTS)
    print('STEP42_CONTRACT_TESTS_PASS' if result.wasSuccessful() else 'STEP42_CONTRACT_TESTS_FAILED',flush=True)
    print('Reference/receipt/artificial-trace checks; no new native physical result.',flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)
