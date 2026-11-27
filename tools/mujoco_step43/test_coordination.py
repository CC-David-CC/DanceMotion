#!/usr/bin/env python3
"""Scheduled reference, whole-clock, and artificial-trace tests; NOT native dynamics."""
from __future__ import annotations
import argparse
import ast
import copy
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--project',default='.')
parser.add_argument('--reference-dir'); parser.add_argument('--comparison-dir')
args,_ = parser.parse_known_args(); ROOT = Path(args.project).resolve()
REFDIR = Path(args.reference_dir).resolve() if args.reference_dir else ROOT/'tools/mujoco_step38'
COMPDIR = Path(args.comparison_dir).resolve() if args.comparison_dir else ROOT/'tools/mujoco_step42'
sys.path.insert(0,str(REFDIR)); sys.path.insert(0,str(COMPDIR))
import test_moving_reference as base
import test_recorded_motion as fake
import arm_reference as ref
import motion_measurements as metrics
import asymmetric_study as previous
sys.path.insert(0,str(HERE))
import coordinated_study as study


def reference(name='left_lead'):
    return ref.ArmReference(base.RIG,base.PROFILE,base.MAPPING,base.PP,base.MODEL.nq,
                            base.NEUTRAL,start_offsets_s=study.RECIPES[name])


def fabricated(out, name='left_lead', mode='ideal', corrupt=None, end=14.):
    r = reference(name); rows = []
    for i in range(round(end*100)+1):
        t = i/100.; target = np.asarray(r(t)); actual = target.copy()
        if mode == 'stationary': actual = np.asarray(r(0.))
        if mode == 'synchronized': actual = np.asarray(reference('bilateral')(t))
        if mode == 'short_bad_phase' and 6.-1e-9 <= t <= 7.+1e-9:
            # Six-degree error for one phase: can be diluted below 5 deg over 9 s.
            actual[base.MAPPING['left_elbow']['qpos_address']] += math.radians(6.)
        e = np.empty(base.MODEL.nv)
        fake.PoseMathDouble.mj_differentiatePos(base.MODEL,e,1.,actual,target)
        rms,worst = base.control.joint_error_metrics(e,base.BINDINGS)
        rows.append({'time_seconds':t,'qpos':actual.tolist(),'target_qpos':target.tolist(),
                     'joint_max_error_rad':worst,'joint_rms_error_rad':rms,'root_tilt_deg':0.,
                     'pelvis_z_m':.970,'saturated_channels':0,'active_floor_contacts':4})
    if corrupt: corrupt(rows)
    raw = gzip.compress(('\n'.join(json.dumps(row,allow_nan=True) for row in rows)+'\n').encode())
    path = out/'artificial.jsonl.gz'; path.write_bytes(raw)
    summary,_,independent = base.good()
    summary.update(trace_file=path.name,trace_sha256=study.digest(raw),timestep_s=.01,
                   trace_samples=len(rows),integration_steps=len(rows)-1,duration_s=rows[-1]['time_seconds'],
                   completed=(end==14.))
    if end<13.: summary['tail'] = {'samples':0}
    return summary,independent,r


def analyze(out,summary,r):
    return metrics.analyze_recording(fake.PoseMathDouble,np,base.MODEL,out,summary,r,
                                    base.BINDINGS,base.MAPPING,base.BRIDGE)


class ScheduleTests(unittest.TestCase):
    def test_one_offset_per_selected_arm(self):
        for offsets in ({},{'left':0.},{'left':0.,'right':2.,'neck':0.},[],None):
            if offsets is None: continue
            with self.assertRaises(ValueError): ref.checked_offsets(start_offsets_s=offsets)
    def test_invalid_offsets(self):
        for value in (-1.,float('nan'),float('inf'),True,'2',61.):
            with self.assertRaises(ValueError): ref.checked_offsets(start_offsets_s={'left':0.,'right':value})
    def test_invalid_global_time_not_hidden_by_prestart_clamp(self):
        for value in (-1.,math.nan,math.inf,True,'1'):
            with self.assertRaises(ValueError): reference()(value)
    def test_delay_changes_timing_not_shape_or_other_joints(self):
        offsets = study.RECIPES['left_lead']
        for i in range(1401):
            t=i/100.; state=ref.person_at(base.NEUTRAL,t,start_offsets_s=offsets)
            self.assertEqual(state['root_position'],base.NEUTRAL['root_position'])
            for side in ref.SIDES:
                one=ref.person_at(base.NEUTRAL,max(0.,t-offsets[side]),(side,))
                for part in ('shoulder','elbow'):
                    self.assertEqual(state['local_rotations'][side+'_'+part],one['local_rotations'][side+'_'+part])
            for joint,q in base.NEUTRAL['local_rotations'].items():
                if joint not in ref.MOVING_JOINTS:self.assertEqual(state['local_rotations'][joint],q)
    def test_before_after_and_immutable_inputs(self):
        offsets={'left':0.,'right':2.}; before=copy.deepcopy(base.NEUTRAL)
        r=ref.ArmReference(base.RIG,base.PROFILE,base.MAPPING,base.PP,base.MODEL.nq,base.NEUTRAL,start_offsets_s=offsets)
        offsets['right']=20.
        self.assertEqual(r.specification()['duration_s'],14.)
        self.assertEqual(r(0.),r(14.));self.assertEqual(r(14.),r(20.))
        self.assertEqual(base.NEUTRAL,before)
        x=r.specification();x['arm_start_offsets_s']['right']=10.
        self.assertEqual(r.specification()['arm_start_offsets_s']['right'],2.)
    def test_zero_offsets_keep_all_old_desired_states_exact(self):
        for sides in (('left',),('right',),ref.SIDES):
            for i in range(1201):
                self.assertEqual(ref.person_at(base.NEUTRAL,i/100.,sides),
                                 ref.person_at(base.NEUTRAL,i/100.,sides,start_offsets_s={s:0. for s in sides}))
    def test_per_joint_scoring_windows_derive_from_schedule(self):
        s=reference().specification()
        self.assertEqual(s['active_windows_s']['left_elbow'],[1.,10.])
        self.assertEqual(s['active_windows_s']['right_elbow'],[3.,12.])
        self.assertEqual(s['peak_hold_windows_s']['left_shoulder'],[5.,6.])
        self.assertEqual(s['peak_hold_windows_s']['right_shoulder'],[7.,8.])
        self.assertEqual(s['recovery_window_s'],[13.,14.])
    def test_overlap_and_left_return_while_right_held(self):
        r=reference()
        a=r.person_at(7.5); b=r.person_at(7.)
        self.assertNotEqual(a['local_rotations']['left_shoulder'],b['local_rotations']['left_shoulder'])
        self.assertEqual(a['local_rotations']['right_shoulder'],b['local_rotations']['right_shoulder'])
        self.assertNotEqual(a['local_rotations']['left_shoulder'],base.NEUTRAL['local_rotations']['left_shoulder'])
    def test_delay_has_c2_joins(self):
        h=1e-4
        for offset in (0.,2.):
            for t,_,_ in ref.KNOTS[1:-1]:
                for channel in (0,1):
                    vals=[ref.angles(max(0.,t+offset+d-offset))[channel] for d in (-h,0.,h)]
                    self.assertLess(abs((vals[2]-vals[0])/(2*h)),1e-4)
                    self.assertLess(abs((vals[2]-2*vals[1]+vals[0])/h**2),.02)
    def test_speed_bounds_preserved(self):
        self.assertEqual(reference().specification()['maximum_command_speed_deg_s'],
                         ref.specification()['maximum_command_speed_deg_s'])
    def test_reference_metadata_cannot_change_curve_or_windows(self):
        for field in ('duration_s','active_windows_s','arm_start_offsets_s','phase_windows_s'):
            s=reference().specification();s[field]=0
            with self.assertRaises((ValueError,TypeError)): metrics.reference_scope(s)
    def test_leading_side_references_are_true_mirrors(self):
        for i in range(1401):
            a=reference('left_lead').person_at(i/100.);b=reference('right_lead').person_at(i/100.)
            position,angle,_,_=previous.compare_pose(base.RIG,a,b,True)
            self.assertLess(position,1e-12);self.assertLess(angle,1e-8)
    def test_both_reference_geometries_clear_lower_body_unchanged(self):
        for name in ('left_lead','right_lead'):
            g=ref.reference_geometry(base.NEUTRAL,base.RIG,base.PROFILE,base.PP,base.GEOMS,
                                    base.upper,base.surface,base.POLICY,start_offsets_s=study.RECIPES[name])
            self.assertEqual(g['samples'],1401);self.assertEqual(g['duration_s'],14.)
            self.assertEqual(g['maximum_lower_joint_displacement_m'],0.)
            self.assertGreater(g['minimum_enabled_capsule_gap_m'],.006)
    def test_geometry_rejects_non_grid_final_time(self):
        with self.assertRaisesRegex(ValueError,'100 Hz'):
            ref.reference_geometry(base.NEUTRAL,base.RIG,base.PROFILE,base.PP,base.GEOMS,
                    base.upper,base.surface,base.POLICY,start_offsets_s={'left':0.,'right':.001})


class MeasurementTests(unittest.TestCase):
    def test_constructed_ideal_schedule_passes_both_leads(self):
        for name in ('left_lead','right_lead'):
            with tempfile.TemporaryDirectory() as d:
                out=Path(d);s,ind,r=fabricated(out,name);m=analyze(out,s,r)
                v,p=study.coordinated_verdict(s,m,ind,r.specification(),metrics)
                self.assertTrue(v['passed']);self.assertTrue(p['passed'])
                self.assertEqual(set(m['active_per_joint_samples'].values()),{901})
                self.assertEqual(m['active_samples'],1101);self.assertEqual(m['tail_samples'],101)
    def test_stationary_body_fails_reach(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,mode='stationary');m=analyze(out,s,r)
            v,_=study.coordinated_verdict(s,m,ind,r.specification(),metrics)
            self.assertFalse(v['passed']);self.assertIn('each_joint_moves',v['failed_checks'])
    def test_wrong_synchronous_motion_cannot_pass_delayed_schedule(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,mode='synchronized');m=analyze(out,s,r)
            v,_=study.coordinated_verdict(s,m,ind,r.specification(),metrics)
            self.assertFalse(v['passed'])
    def test_bad_short_phase_cannot_hide_in_whole_motion_average(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,mode='short_bad_phase');m=analyze(out,s,r)
            self.assertLess(m['active_per_joint_rms_deg']['left_elbow'],5.)
            self.assertTrue(metrics.moving_verdict(s,m,ind,r.specification())['passed'])
            v,p=study.coordinated_verdict(s,m,ind,r.specification(),metrics)
            self.assertFalse(v['passed']);self.assertFalse(p['passed'])
            self.assertIn('every_scheduled_phase_tracks',v['failed_checks'])
    def test_early_fall_remains_failed_outcome_not_missing_phase_exception(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,end=.51);m=analyze(out,s,r)
            v,p=study.coordinated_verdict(s,m,ind,r.specification(),metrics)
            self.assertFalse(v['passed']);self.assertFalse(p['passed'])
    def test_12_second_truncation_cannot_pass_14_second_schedule(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,end=12.);m=analyze(out,s,r)
            v,_=study.coordinated_verdict(s,m,ind,r.specification(),metrics)
            self.assertIn('complete_duration',v['failed_checks'])
    def test_stored_targets_cannot_use_one_clock_for_both_arms(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,corrupt=lambda rows:rows[500].update(target_qpos=reference('bilateral')(5.)))
            with self.assertRaisesRegex(ValueError,'Recorded target'):analyze(out,s,r)
    def test_clock_reset_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,corrupt=lambda rows:rows[701].update(time_seconds=0.))
            with self.assertRaisesRegex(ValueError,'clock'):analyze(out,s,r)
    def test_malformed_phase_metrics_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out);m=analyze(out,s,r)
            for field,value in (('samples',-1),('samples',True),('window_s',[99.,100.]),('per_joint_rms_deg',{})):
                changed=copy.deepcopy(m);changed['phase_tracking'][0][field]=value
                with self.assertRaises(ValueError):study.phase_verdict(s,changed,r.specification(),metrics)
            changed=copy.deepcopy(m);changed['phase_tracking'].pop()
            with self.assertRaises(ValueError):study.phase_verdict(s,changed,r.specification(),metrics)
    def test_nonfinite_phase_error_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out);m=analyze(out,s,r)
            m['phase_tracking'][0]['per_joint_rms_deg']['left_shoulder']=math.nan
            with self.assertRaises(ValueError):study.phase_verdict(s,m,r.specification(),metrics)
    def test_invalid_saturation_count_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out,corrupt=lambda rows:rows[500].update(saturated_channels=36))
            with self.assertRaises(ValueError):analyze(out,s,r)
    def test_no_verdict_mutation_or_loosened_limits(self):
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);s,ind,r=fabricated(out);m=analyze(out,s,r);before=copy.deepcopy((s,m,ind))
            study.coordinated_verdict(s,m,ind,r.specification(),metrics)
            self.assertEqual(before,(s,m,ind))
            old=json.loads((ROOT/'data/mujoco_step38/report.json').read_text())
            self.assertEqual(metrics.criteria_record(base.control.CRITERIA,r.specification())['full_trajectory_bounds'],
                             old['plan']['criteria']['full_trajectory_bounds'])


class RecordingAndPlanTests(unittest.TestCase):
    def test_complete_clock_reader_handles_both_durations(self):
        for name,duration in (('bilateral',12.),('left_lead',14.)):
            r=reference(name)
            rows=[{'time_seconds':i/100.,'person':base.PP.canonical_from_qpos(
                base.RIG,r(i/100.),base.MAPPING,base.PROFILE,base.NEUTRAL['id'])} for i in range(round(duration*100)+1)]
            raw=gzip.compress(('\n'.join(json.dumps(x) for x in rows)+'\n').encode())
            summary={'canonical_sha256':study.digest(raw),'canonical_samples':len(rows),'duration_s':duration,'completed':True}
            self.assertEqual(previous.canonical_rows(raw,summary,base.RIG),rows)
    def test_complete_clock_missing_last_seconds_rejected(self):
        r=reference();rows=[{'time_seconds':i/100.,'person':base.PP.canonical_from_qpos(
            base.RIG,r(i/100.),base.MAPPING,base.PROFILE,base.NEUTRAL['id'])} for i in range(1201)]
        raw=gzip.compress(('\n'.join(json.dumps(x) for x in rows)+'\n').encode())
        s={'canonical_sha256':study.digest(raw),'canonical_samples':1201,'duration_s':14.,'completed':True}
        with self.assertRaises(ValueError):previous.canonical_rows(raw,s,base.RIG)
    def test_canonical_clock_hole_rejected_with_fresh_hash(self):
        r=reference();rows=[{'time_seconds':i/100.,'person':base.PP.canonical_from_qpos(
            base.RIG,r(i/100.),base.MAPPING,base.PROFILE,base.NEUTRAL['id'])} for i in range(1401)]
        del rows[1300]
        raw=gzip.compress(('\n'.join(json.dumps(x) for x in rows)+'\n').encode())
        s={'canonical_sha256':study.digest(raw),'canonical_samples':len(rows),'duration_s':14.,'completed':True}
        with self.assertRaises(ValueError):previous.canonical_rows(raw,s,base.RIG)
    def test_plan_has_fixed_step_budget_and_trial_count(self):
        p=study.plan_record(base.control.CRITERIA,ref,metrics)
        self.assertEqual(len(p['trial_plan']),5);self.assertEqual(p['maximum_integration_steps'],96000)
        self.assertFalse(p['automatic_retuning']);self.assertFalse(p['between_phase_state_resets'])
        self.assertEqual(p['references']['left_lead']['duration_s'],14.)
    def test_every_lead_and_timestep_required(self):
        trials=[{'label':label,'motion_verdict':{'passed':True}} for label,*_ in study.TRIALS]
        self.assertTrue(study.overall_outcome(trials)['passed'])
        for i in range(1,5):
            copyt=copy.deepcopy(trials);copyt[i]['motion_verdict']['passed']=False
            result=study.overall_outcome(copyt)
            self.assertFalse(result['passed']);self.assertIn(copyt[i]['label'],result['failed_trials'])
        for bad in (trials[:-1],trials+[trials[-1]]):
            with self.assertRaises(ValueError):study.overall_outcome(bad)
    def test_checkpoint_matches_supplied_accepted_report_and_original_baseline(self):
        manifest=json.loads((HERE/'schedule_manifest.json').read_text())
        rel='tools/mujoco_step38/arm_reference.py'
        state='after' if study.digest((ROOT/rel).read_bytes())==manifest['files'][rel]['after_sha256'] else 'before'
        report,baseline,raw,xml,snaps=study.checkpoint(ROOT,state)
        self.assertTrue(report['outcome']['passed']);self.assertEqual(baseline['canonical_samples'],1201)
        self.assertEqual(study.digest(xml),report['model_sha256'])
        rows=previous.canonical_rows(raw,baseline,base.RIG)
        self.assertTrue(previous.compare_baseline(baseline,baseline,rows,rows,base.RIG)['passed'])
        base.BRIDGE.ensure_unchanged(snaps)
    def test_only_existing_trial_runner_steps_physics(self):
        tree=ast.parse((HERE/'coordinated_study.py').read_text())
        calls=[ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
        self.assertEqual(calls.count('exp.run_trial'),1)
        for name in ('mj.mj_step','mj.mj_step1','mj.mj_step2','control.apply_controller','mj.mj_resetData'):
            self.assertNotIn(name,calls)
        for n in ast.walk(tree):
            if isinstance(n,ast.Assign):
                for target in n.targets:
                    self.assertFalse(any(x in ast.unparse(target) for x in ('data.qpos','data.qvel','data.ctrl','data.time')))
    def test_only_declared_three_existing_files_are_replaced(self):
        manifest=json.loads((HERE/'schedule_manifest.json').read_text())
        self.assertEqual(set(manifest['files']),study.REPLACEMENTS)
        self.assertFalse(any('experiment.py' in p or 'posture_control' in p or p.startswith('src/') for p in study.REPLACEMENTS))
    def test_whole_phrase_not_spliced_references(self):
        r=reference();sampler=base.exp.make_target_sampler(base.ENGINE,np,base.MODEL,r)
        for t in (0.,1.,3.,5.,6.,7.,8.,10.,12.,14.):
            self.assertEqual(sampler(t).tolist(),r(t))
        self.assertEqual(r(0.),r(14.))
    def test_one_continuous_runner_call_crosses_all_phase_boundaries(self):
        class SpyEngine(fake.DummyEngine):
            def __init__(self):
                super().__init__(); self.creations=0; self.steps=0
            def MjData(self,model):
                self.creations+=1; return fake.DummyData(model)
            def mj_step(self,model,data):
                self.steps+=1; return super().mj_step(model,data)
        seen=[]
        def curve(t):
            seen.append(t)
            value=math.radians(ref.angles(max(0.,t-2.))[1])
            return [0.,0.,.971,1.,0.,0.,0.,value]
        engine=SpyEngine()
        with tempfile.TemporaryDirectory() as d:
            summary=fake.RunnerFlowTests().call(engine,d,duration=14.,curve=curve)
            rows=[json.loads(line) for line in gzip.decompress((Path(d)/summary['trace_file']).read_bytes()).splitlines()]
            self.assertTrue(summary['completed']);self.assertEqual(engine.creations,1)
            self.assertEqual(engine.steps,14000);self.assertEqual(len(rows),14001)
            self.assertEqual(len(seen),14001)
            self.assertTrue(all(row['qpos'][7]==0. for row in rows))
            self.assertAlmostEqual(rows[7000]['target_qpos'][7],math.radians(30.))
            self.assertEqual(summary['pose_assignments_after_initialization'],0)

    def test_bad_paths_and_duplicate_json(self):
        for raw in ('{"x":1,"x":2}','{"x":NaN}'):
            with self.assertRaises(ValueError):study.strict_json(raw)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'real').mkdir();(root/'link').symlink_to(root/'real')
            for value in ('../x','/tmp/x','link/x'):
                with self.assertRaises(ValueError):study.ordinary(root,value)
    def test_replay_accepts_completed_failed_coordination(self):
        with tempfile.TemporaryDirectory() as d:
            report={'schema':study.SCHEMA,'status':'MOVING_TARGET_EXPERIMENT_COMPLETE',
                    'actuation_status':'MUJOCO_ACTUATION_VERIFIED','motion_status':'COORDINATED_ARM_MOTION_NOT_ESTABLISHED'}
            out=Path(d);(out/'report.json').write_text(json.dumps(report))
            self.assertEqual(base.replay.completed_report(out,base.BRIDGE),report)


if __name__ == '__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    base.BRIDGE.ensure_unchanged(base.SNAPSHOTS)
    print('STEP43_CONTRACT_TESTS_PASS' if result.wasSuccessful() else 'STEP43_CONTRACT_TESTS_FAILED',flush=True)
    print('Reference/receipt/artificial recording checks, not a native dynamics result.',flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)
