#!/usr/bin/env python3
"""Artificial traces test scoring and corruption handling, NOT physical motion."""
import argparse,copy,gzip,hashlib,json,math,sys,tempfile,unittest
from pathlib import Path
sys.dont_write_bytecode=True
import numpy as np
import joint_timeline as jt
import timeline_metrics as tm
from test_support import context,reference,trace
P=argparse.ArgumentParser();P.add_argument('--project',default='.');args,remaining=P.parse_known_args();ROOT=Path(args.project).resolve()

class MetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=context(ROOT)
    def evaluate(self,modifier=None,end=None,recipe=None):
        c=self.c;ref=reference(c,recipe);probe=tm.relative_probe(ref) if recipe is None else None
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);summary,independent,mj=trace(c,ref,out,modifier,end)
            metrics=tm.analyze(mj,np,c.model,out,summary,ref,c.bindings,c.mapping,c.bridge,probe)
            verdict=tm.verdict(summary,metrics,independent,ref,c.old_metrics.NOMINAL_LIMITS,probe)
        return summary,metrics,independent,verdict,ref,probe
    def test_constructed_perfect_torso_is_not_native_evidence(self):
        s,m,i,v,r,p=self.evaluate();self.assertTrue(v['passed']);self.assertEqual(m['samples_recomputed'],1401)
        self.assertLess(m['relative_orientation']['active_rms_deg'],1e-10)
    def test_constructed_arm_baseline_uses_same_generic_scorer(self):
        s,m,i,v,r,p=self.evaluate(recipe=jt.arm_recipe());self.assertTrue(v['passed'])
        self.assertAlmostEqual(m['peak_hold_reach_deg']['right_shoulder'],20.)
    def test_stationary_body_cannot_pass(self):
        s,m,i,v,r,p=self.evaluate(lambda t,p:copy.deepcopy(self.c.neutral));self.assertFalse(v['passed'])
        self.assertFalse(v['checks']['every_signed_hold_reached'])
    def test_root_only_turn_cannot_masquerade_as_spine_motion(self):
        def root_only(t,p):
            angle=sum(jt.rotation_component_deg(p['local_rotations'][j],[0,0,1]) for j in ('lumbar','thoracic'))
            for j in ('lumbar','thoracic'):p['local_rotations'][j]=[1.,0.,0.,0.]
            p['local_rotations']['pelvis']=jt.axis_quaternion([0,0,1],angle);return p
        s,m,i,v,r,p=self.evaluate(root_only)
        self.assertFalse(v['checks']['chest_turns_relative_to_pelvis_both_directions'])
        self.assertAlmostEqual(max(abs(x) for x in m['relative_orientation']['yaw_range_deg']),0.)
        self.assertGreater(m['relative_orientation']['maximum_absolute_pelvis_world_yaw_deg'],9.9)
    def test_relative_measurement_is_invariant_to_arbitrary_global_yaw(self):
        def yaw(t,p):p['local_rotations']['pelvis']=jt.axis_quaternion([0,0,1],35.);return p
        s,m,i,v,r,p=self.evaluate(yaw);self.assertTrue(v['passed']);self.assertLess(m['relative_orientation']['active_rms_deg'],1e-10)
    def test_equal_and_opposite_spine_rotations_do_not_count(self):
        def cancel(t,p):p['local_rotations']['thoracic']=[p['local_rotations']['thoracic'][0],0.,0.,-p['local_rotations']['thoracic'][3]];return p
        s,m,i,v,r,p=self.evaluate(cancel);self.assertFalse(v['checks']['chest_turns_relative_to_pelvis_both_directions'])
    def test_wrong_sign_return_not_hidden_by_absolute_angle(self):
        def positive_only(t,p):
            for j in ('lumbar','thoracic'):p['local_rotations'][j][3]=abs(p['local_rotations'][j][3])
            return p
        s,m,i,v,r,p=self.evaluate(positive_only);self.assertFalse(v['checks']['every_signed_hold_reached'])
        self.assertFalse(v['checks']['chest_turns_relative_to_pelvis_both_directions'])
    def test_brief_bad_phase_not_diluted_by_whole_phrase(self):
        def bad(t,p):
            if 3.-1e-9<=t<=4.+1e-9:
                p['local_rotations']['lumbar']=jt.axis_quaternion([0,0,1],13.)
            return p
        s,m,i,v,r,p=self.evaluate(bad)
        self.assertTrue(v['checks']['each_commanded_joint_tracks']);self.assertTrue(v['checks']['whole_trajectory_joint_error'])
        self.assertFalse(v['checks']['every_phase_tracks']);self.assertFalse(v['checks']['relative_orientation_every_phase'])
    def test_neutral_arm_error_has_own_score(self):
        def bad(t,p):p['local_rotations']['left_shoulder']=jt.axis_quaternion([0,1,0],8.);return p
        s,m,i,v,r,p=self.evaluate(bad);self.assertFalse(v['checks']['uncommanded_joints_track_neutral'])
    def test_quaternion_sign_equivalence(self):
        def signs(t,p):
            for j in ('lumbar','thoracic'):p['local_rotations'][j]=[-x for x in p['local_rotations'][j]]
            return p
        s,m,i,v,r,p=self.evaluate(signs);self.assertTrue(v['passed'])
    def test_early_fall_is_behavioral_failure_not_missing_data_crash(self):
        s,m,i,v,r,p=self.evaluate(end=4.5);self.assertFalse(v['passed']);self.assertFalse(v['checks']['complete_duration']);self.assertFalse(v['checks']['every_phase_tracks'])
    def test_actual_integration_trace_digest_corruption_rejected(self):
        c=self.c;ref=reference(c)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);s,i,mj=trace(c,ref,out);(out/s['trace_file']).write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'digest'):tm.analyze(mj,np,c.model,out,s,ref,c.bindings,c.mapping,c.bridge,tm.relative_probe(ref))
    def corrupt_trace(self,mutate):
        c=self.c;ref=reference(c)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);s,i,mj=trace(c,ref,out);p=out/s['trace_file']
            rows=[json.loads(x) for x in gzip.decompress(p.read_bytes()).splitlines()];mutate(rows)
            raw=gzip.compress(('\n'.join(json.dumps(x) for x in rows)+'\n').encode());p.write_bytes(raw);s['trace_sha256']=hashlib.sha256(raw).hexdigest()
            with self.assertRaises((ValueError,KeyError)):tm.analyze(mj,np,c.model,out,s,ref,c.bindings,c.mapping,c.bridge,tm.relative_probe(ref))
    def test_changed_target_rejected_even_with_fresh_digest(self):self.corrupt_trace(lambda rows:rows[350]['target_qpos'].__setitem__(7,.8))
    def test_changed_clock_rejected(self):self.corrupt_trace(lambda rows:rows[350].__setitem__('time_seconds',3.501))
    def test_truncated_trace_rejected(self):self.corrupt_trace(lambda rows:rows.pop())
    def test_nonfinite_actual_rejected(self):self.corrupt_trace(lambda rows:rows[350]['qpos'].__setitem__(7,float('nan')))
    def test_invalid_counts_rejected(self):self.corrupt_trace(lambda rows:rows[350].__setitem__('saturated_channels',-1))
    def test_missing_phase_or_joint_metrics_cannot_pass(self):
        s,m,i,v,r,p=self.evaluate()
        for change in ('phase','joint','relative'):
            bad=copy.deepcopy(m)
            if change=='phase':bad['phase_tracking'].pop()
            elif change=='joint':bad['held_joint_rms_deg'].pop('left_shoulder')
            else:bad['relative_orientation']=None
            with self.assertRaises(ValueError):tm.verdict(s,bad,i,r,self.c.old_metrics.NOMINAL_LIMITS,p)
    def test_false_phase_count_rejected(self):
        s,m,i,v,r,p=self.evaluate();m['phase_tracking'][0]['samples']+=1
        with self.assertRaises(ValueError):tm.verdict(s,m,i,r,self.c.old_metrics.NOMINAL_LIMITS,p)
    def test_independent_geometry_failure_overrules_native_summary(self):
        s,m,i,v,r,p=self.evaluate();i['all_enabled_capsule_pairs'].update(minimum_gap_m=-.006,within_experimental_5mm_contact_budget=False)
        self.assertFalse(tm.verdict(s,m,i,r,self.c.old_metrics.NOMINAL_LIMITS,p)['checks']['independent_capsule_budget'])
    def test_existing_physical_gates_not_relaxed(self):
        s,m,i,v,r,p=self.evaluate()
        mutations=[('maximum_limit_excess_deg',1.01,'joint_limit_excess'),('minimum_contact_distance_m',-.0051,'floor_contact_budget'),('foot_landmark_drift_after_half_second_m',.021,'feet_not_sliding'),('nonsole_support_samples',1,'feet_only_support'),('pose_assignments_after_initialization',1,'no_external_support_or_state_overwrite')]
        for field,value,key in mutations:
            bad=copy.deepcopy(s);bad[field]=value
            self.assertFalse(tm.verdict(bad,m,i,r,self.c.old_metrics.NOMINAL_LIMITS,p)['checks'][key])
    def test_verdict_does_not_modify_evidence(self):
        s,m,i,v,r,p=self.evaluate();before=copy.deepcopy((s,m,i,p));tm.verdict(s,m,i,r,self.c.old_metrics.NOMINAL_LIMITS,p);self.assertEqual(before,(s,m,i,p))

if __name__=='__main__':
    print('Artificial arrays and ideal/corrupted traces; NOT native MuJoCo motion.',flush=True)
    unittest.main(argv=[sys.argv[0],*remaining],verbosity=2)
