#!/usr/bin/env python3
"""Standard-library contract checks. These do NOT compile or step MuJoCo."""
import argparse
import ast
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from types import SimpleNamespace

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
from bind_existing import bind, accepted_inputs, ordinary, EXPECTED
import posture_control as control

parser = argparse.ArgumentParser()
parser.add_argument('--project', default='.')
args, other = parser.parse_known_args()
ROOT = Path(args.project).resolve()
BRIDGE, RIG, PP, GROUND, VALIDATE, SNAPSHOTS = bind(ROOT)
CLIP, REPORT, XML, PROFILE, GEOMS, MASS = accepted_inputs(
    ROOT, BRIDGE, RIG, PP, GROUND, VALIDATE, SNAPSHOTS)
CHANNELS = control.channels_for(PROFILE)


def good_summary():
    return {'completed': True, 'duration_s': 4., 'initial_pelvis_z_m': .971,
        'maximum_limit_excess_deg': .1, 'weight_N': 686.7,
        'nonsole_support_samples': 0, 'minimum_contact_distance_m': -.002,
        'foot_landmark_drift_after_half_second_m': .003,
        'tail': {'samples': 1001, 'minimum_pelvis_z_m': .969, 'maximum_root_tilt_deg': 1.,
                 'joint_rms_error_deg': 1., 'maximum_joint_error_deg': 3.,
                 'com_speed_rms_m_s': .01, 'mean_floor_force_N': 686.7,
                 'saturation_fraction': 0.}}


class XmlTests(unittest.TestCase):
    def test_exact_channel_coverage_no_free_or_fixed(self):
        self.assertEqual(len(CHANNELS), 35)
        for name, spec in PROFILE.items():
            ch = [c for c in CHANNELS if c['joint'] == name]
            self.assertEqual(len(ch), {'ball':3,'hinge':1,'free':0,'fixed':0}[spec['type']])

    def test_positive_units_explicit_and_bounded(self):
        for c in CHANNELS:
            self.assertGreater(c['kp_Nm_per_rad'], 0)
            self.assertGreater(c['kd_Nm_s_per_rad'], 0)
            self.assertGreater(c['limit_Nm'], 0)

    def test_deterministic_no_mutation(self):
        before = copy.deepcopy(CHANNELS)
        self.assertEqual(control.make_actuated_xml(XML, CHANNELS), control.make_actuated_xml(XML, CHANNELS))
        self.assertEqual(CHANNELS, before)

    def test_base_mechanics_preserved(self):
        new = control.make_actuated_xml(XML, CHANNELS)
        control.assert_only_actuation_added(XML, new, CHANNELS)
        self.assertEqual(ET.fromstring(XML).find('option').attrib,
                         ET.fromstring(new).find('option').attrib)

    def test_no_root_support_or_mocap(self):
        root = ET.fromstring(control.make_actuated_xml(XML, CHANNELS))
        self.assertIsNone(root.find('equality'))
        self.assertIsNone(root.find('tendon'))
        self.assertFalse(any(n.attrib.get('mocap') == 'true' for n in root.iter('body')))
        self.assertTrue(all(x.attrib['joint'] != 'joint_pelvis' for x in root.find('actuator')))

    def test_exact_native_law_and_limit(self):
        root = ET.fromstring(control.make_actuated_xml(XML, CHANNELS))
        for motor, channel in zip(root.find('actuator'), CHANNELS):
            self.assertEqual(motor.tag, 'general')
            self.assertEqual(motor.attrib['gaintype'], 'fixed')
            self.assertEqual(motor.attrib['biastype'], 'affine')
            self.assertEqual(float(motor.attrib['gainprm']), 1.)
            self.assertEqual(list(map(float,motor.attrib['biasprm'].split())), [0,0,-channel['kd_Nm_s_per_rad']])
            self.assertEqual(list(map(float,motor.attrib['forcerange'].split())), [-channel['limit_Nm'],channel['limit_Nm']])
            self.assertEqual(motor.attrib['forcelimited'], 'true')

    def test_ball_gears_are_orthogonal_child_axes(self):
        for name,spec in PROFILE.items():
            if spec['type']=='ball':
                gears=[c['gear'] for c in CHANNELS if c['joint']==name]
                for i,g in enumerate(gears):
                    self.assertEqual(g,[float(j==i) for j in range(6)])

    def test_changed_mass_or_contact_rejected(self):
        original=control.make_actuated_xml(XML, CHANNELS)
        for tag,key,value in [('compiler','settotalmass','71'),('option','gravity','0 0 0'),
                              ('default/geom','friction','0 0 0')]:
            tree=ET.fromstring(original);tree.find(tag).attrib[key]=value
            with self.assertRaises(ValueError):control.assert_only_actuation_added(XML,ET.tostring(tree,encoding='unicode'),CHANNELS)

    def test_duplicate_native_actuator_input_rejected(self):
        xml=control.make_actuated_xml(XML,CHANNELS)
        with self.assertRaises(ValueError):control.make_actuated_xml(xml,CHANNELS)

    def test_free_root_channel_rejected(self):
        invalid=copy.deepcopy(CHANNELS);invalid[0]['joint']='pelvis';invalid[0]['kind']='free'
        with self.assertRaises(ValueError):control.make_actuated_xml(XML,invalid)

    def test_bad_parameter_rejected(self):
        for v in [0,-1,math.nan,math.inf]:
            invalid=copy.deepcopy(CHANNELS);invalid[0]['limit_Nm']=v
            with self.assertRaises(ValueError):control.make_actuated_xml(XML,invalid)

    def test_factory_no_shared_mutable_outputs(self):
        a=control.channels_for(PROFILE);a[0]['gear'][0]=42
        self.assertNotEqual(a,control.channels_for(PROFILE))


class ForceLawTests(unittest.TestCase):
    def test_zero_command_and_velocity(self):
        for c in CHANNELS:self.assertEqual(control.expected_torque(0,0,c),(0,False))

    def test_damping_sign_and_positive_negative_saturation(self):
        c=CHANNELS[0];limit=c['limit_Nm']
        self.assertLess(control.expected_torque(0,.1,c)[0],0)
        self.assertGreater(control.expected_torque(0,-.1,c)[0],0)
        self.assertEqual(control.expected_torque(4*limit,0,c),(limit,True))
        self.assertEqual(control.expected_torque(-4*limit,0,c),(-limit,True))

    def test_velocity_cancels_command_before_clipping(self):
        c=CHANNELS[0]
        self.assertEqual(control.expected_torque(c['kd_Nm_s_per_rad']*.25,.25,c),(0.,False))

    def test_nonfinite_rejected(self):
        for v in (math.nan,math.inf,-math.inf):
            with self.assertRaises(ValueError):control.expected_torque(v,0,CHANNELS[0])
            with self.assertRaises(ValueError):control.expected_torque(0,v,CHANNELS[0])

    def test_error_metric_is_per_joint_geodesic_norm(self):
        b=[{'joint':'ball','dof_address':i} for i in range(3)]+[{'joint':'hinge','dof_address':3}]
        rms,worst=control.joint_error_metrics([3.,4.,0.,1.],b)
        self.assertAlmostEqual(rms,math.sqrt(13.))
        self.assertEqual(worst,5.)

    def test_controller_writes_only_controls_no_root_terms(self):
        class FakeNumpy:
            @staticmethod
            def empty(n):return [0.]*n
            @staticmethod
            def isfinite(x):return [math.isfinite(v) for v in x]
            all=staticmethod(all)
        class FakeMj:
            @staticmethod
            def mj_differentiatePos(model,error,dt,current,target):
                error[:]=[999.]*6+[.2,-.1]
        d=SimpleNamespace(qpos=[1.,2.],qvel=[0.]*8,time=3.,ctrl=[0.,0.],qfrc_bias=[777.]*6+[4.,5.])
        model=SimpleNamespace(nv=8)
        bindings=[{'actuator_id':i,'dof_address':6+i,'kp_Nm_per_rad':10.} for i in range(2)]
        old=copy.deepcopy((d.qpos,d.qvel,d.time))
        control.apply_controller(FakeMj,FakeNumpy,model,d,[0.,0.],bindings)
        self.assertEqual(d.ctrl,[6.,4.]);self.assertEqual(old,(d.qpos,d.qvel,d.time))


class OutcomeTests(unittest.TestCase):
    def test_declared_nominal_pass(self):
        self.assertTrue(control.hold_verdict(good_summary())['passed'])

    def test_fall_is_failed_outcome_not_exception(self):
        s=good_summary();s['completed']=False;s['duration_s']=.7
        s['tail']={key:None for key in s['tail']};s['tail']['samples']=0
        result=control.hold_verdict(s)
        self.assertFalse(result['passed']);self.assertIn('complete_duration',result['failed_checks'])
        self.assertIn('tail_available',result['failed_checks'])

    def test_each_behavioral_gate_can_fail(self):
        cases=[('tail','minimum_pelvis_z_m',.7,'pelvis_height'),
               ('tail','maximum_root_tilt_deg',20,'pelvis_upright'),
               ('tail','joint_rms_error_deg',6,'joint_rms_tracking'),
               ('tail','maximum_joint_error_deg',20,'joint_worst_tracking'),
               ('tail','com_speed_rms_m_s',.2,'quiet_com'),
               ('tail','mean_floor_force_N',10,'floor_support'),
               ('tail','saturation_fraction',.2,'limited_saturation'),
               (None,'maximum_limit_excess_deg',2,'joint_limit_excess'),
               (None,'nonsole_support_samples',1,'feet_only_support'),
               (None,'minimum_contact_distance_m',-.02,'contact_budget'),
               (None,'foot_landmark_drift_after_half_second_m',.05,'feet_not_sliding')]
        for container,key,v,expected in cases:
            s=good_summary();(s[container] if container else s)[key]=v
            r=control.hold_verdict(s)
            self.assertFalse(r['passed']);self.assertIn(expected,r['failed_checks'])

    def test_verdict_does_not_change_criteria_or_summary(self):
        s=good_summary();a=copy.deepcopy(s);c=copy.deepcopy(control.CRITERIA)
        control.hold_verdict(s);self.assertEqual(a,s);self.assertEqual(c,control.CRITERIA)


class EvidenceTests(unittest.TestCase):
    def test_step35_received_trace_hashes_and_complete_counts(self):
        for r in REPORT['unpowered_drops']:
            path=ROOT/'data/mujoco_step35'/r['trace_file'];raw=path.read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(),r['trace_sha256'])
            rows=[json.loads(line) for line in raw.splitlines()]
            self.assertEqual(len(rows),r['simulation_steps']+1)
            self.assertEqual(sum(x['active_floor_contacts'] for x in rows),r['active_contact_samples'])

    def test_profile_and_model_match_accepted_generator(self):
        self.assertEqual(XML,PP.make_xml(RIG,PROFILE,GEOMS))
        self.assertEqual(sum(r['mass_kg'] for r in MASS['bodies']),70.)
        self.assertEqual(REPORT['source_states_checked'],1920)

    def test_symlinks_and_escape_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'link').symlink_to('/tmp')
            for rel in ('../escape','/tmp/escape','link/escape'):
                with self.assertRaises(ValueError):ordinary(root,rel)

    def test_publication_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'r.json';BRIDGE.save_json_new(p,{'value':1})
            with self.assertRaises(FileExistsError):BRIDGE.save_json_new(p,{'value':2})
            self.assertEqual(json.loads(p.read_text()),{'value':1})

    def test_changed_snapshot_detected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'in';p.write_bytes(b'a');saved={str(p):b'a'};p.write_bytes(b'b')
            with self.assertRaises(ValueError):BRIDGE.ensure_unchanged(saved)

    def test_nonfinite_and_duplicate_json_rejected(self):
        for raw in ('{"a":1,"a":2}','{"a":NaN}'):
            with self.assertRaises(ValueError):BRIDGE.strict_json(raw)

    def test_no_dependency_install_source_edits_or_blender(self):
        script=(HERE/'run.sh').read_text()
        self.assertNotIn('pip install',script);self.assertNotIn('uv pip',script)
        self.assertNotIn('blender -',script);self.assertIn('mujoco_step34/.venv',script)

    def test_integration_loop_does_not_assign_pose_or_velocity(self):
        tree=ast.parse((HERE/'experiment.py').read_text())
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_trial')
        loops=[n for n in ast.walk(fn) if isinstance(n,(ast.For,ast.While))]
        for loop in loops:
            for node in ast.walk(loop):
                if isinstance(node,(ast.Assign,ast.AugAssign,ast.AnnAssign)):
                    targets=node.targets if isinstance(node,ast.Assign) else [node.target]
                    for target in targets:
                        text=ast.unparse(target)
                        self.assertFalse(any(x in text for x in ('data.qpos','data.qvel','data.time','data.xfrc_applied','data.qfrc_applied')),text)
        calls=[ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n,ast.Call)]
        self.assertIn('mj.mj_step',calls);self.assertNotIn('mj.mj_resetData',calls)

    def test_replay_never_integrates_or_writes_state_to_files(self):
        tree=ast.parse((HERE/'replay.py').read_text())
        calls=[ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
        self.assertNotIn('mj.mj_step',calls)
        self.assertFalse(any(c.endswith(('write_bytes','write_text','save_json_new')) for c in calls))

    def test_behavioral_failure_is_separate_from_actuation(self):
        text=(HERE/'experiment.py').read_text()
        self.assertIn("'STANDING_NOT_ESTABLISHED'",text)
        self.assertIn("'POSTURE_HOLD_EXPERIMENT_COMPLETE'",text)
        self.assertIn("'actuation_status': native['status']",text)
        self.assertIn('BOUNDED_POSTURE_HOLD_ESTABLISHED',text)

    def test_canonical_trace_uses_existing_decoder(self):
        text=(HERE/'experiment.py').read_text()
        self.assertIn('pp.canonical_from_qpos',text);self.assertIn('bridge.compare_world',text)
        self.assertNotIn('rig.forward =',text)

    def test_package_sources_compile(self):
        for path in HERE.glob('*.py'):compile(path.read_text(),str(path),'exec')


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    BRIDGE.ensure_unchanged(SNAPSHOTS)
    print('STEP36_CONTRACT_TESTS_PASS' if result.wasSuccessful() else 'STEP36_CONTRACT_TESTS_FAILED',flush=True)
    print('Standard-library checks only. No native actuation or standing established.',flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)
