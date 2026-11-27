#!/usr/bin/env python3
"""Regression of audit semantics and recovery. NumPy required; NO native physics.

Native on/off/on acceptance is part of experiment.native_actuator_probe and
cannot be replaced by this unit suite or its explicit artificial engine.
"""
from __future__ import annotations
import ast
import copy
import io
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
sys.dont_write_bytecode = True
import experiment as exp
import replay
from posture_control import expected_torque

BIT = 1 << 11
ENGINE = SimpleNamespace(mjtDisableBit=SimpleNamespace(mjDSBL_ACTUATION=BIT))


def fixture(enabled=True):
    bindings = [dict(name=f'joint_axis_{i}', joint='ball' if i<3 else 'hinge',
        axis=i if i<3 else 0, actuator_id=i, dof_address=6+i,
        kp_Nm_per_rad=10., kd_Nm_s_per_rad=2., limit_Nm=5.) for i in range(4)]
    model = SimpleNamespace(nv=10, nu=4, opt=SimpleNamespace(disableflags=65536 | (0 if enabled else BIT)))
    data = SimpleNamespace(qpos=np.zeros(12), qvel=np.linspace(.1,1.,10), ctrl=np.array([.3,-.2,.7,-.1]),
        actuator_velocity=np.zeros(4), actuator_force=np.zeros(4), qfrc_actuator=np.zeros(10),
        qfrc_applied=np.zeros(10), xfrc_applied=np.zeros((4,6)),time=.123)
    forward_fake(model,data,bindings)
    return model,data,bindings,list(range(6))


def forward_fake(model,data,bindings):
    """Artificial interface implementing documented arrays, NOT physics."""
    data.actuator_velocity[:] = 0
    data.actuator_force[:] = 0
    data.qfrc_actuator[:] = 0
    if not (model.opt.disableflags & BIT):
        for ch in bindings:
            a,d=ch['actuator_id'],ch['dof_address']
            data.actuator_velocity[a]=data.qvel[d]
            data.actuator_force[a]=expected_torque(data.ctrl[a],data.qvel[d],ch)[0]
            data.qfrc_actuator[d]=data.actuator_force[a]


class AuditTests(unittest.TestCase):
    def audit(self, model, data, bindings, root):
        return exp.audit_motor_output(ENGINE,np,model,data,bindings,root)

    def test_enabled_nonzero_velocity(self):
        self.assertEqual(self.audit(*fixture()),0)

    def test_disabled_moving_joints_are_not_zero_motor_telemetry(self):
        x=fixture(False);model,data,bindings,root=x
        self.assertTrue(np.any(data.qvel[6:]!=0))
        self.assertTrue(np.all(data.actuator_velocity==0))
        self.assertGreater(max(abs(data.actuator_velocity[i]-data.qvel[ch['dof_address']])
                               for i,ch in enumerate(bindings)),1e-8)
        self.assertEqual(self.audit(*x),0)

    def test_disabled_nonzero_commands_do_not_imply_forces(self):
        x=fixture(False);x[1].ctrl[:]=1e4
        self.assertEqual(self.audit(*x),0)

    def test_disabled_velocity_corruption_rejected(self):
        x=fixture(False);x[1].actuator_velocity[0]=1e-12
        with self.assertRaisesRegex(ValueError,'Disabled actuation must zero actuator_velocity'):self.audit(*x)

    def test_disabled_force_corruption_rejected(self):
        x=fixture(False);x[1].actuator_force[0]=1e-12
        with self.assertRaisesRegex(ValueError,'Disabled actuation must zero actuator_force'):self.audit(*x)

    def test_disabled_generalized_torque_corruption_rejected(self):
        x=fixture(False);x[1].qfrc_actuator[8]=1e-12
        with self.assertRaisesRegex(ValueError,'Disabled actuation must zero qfrc_actuator'):self.audit(*x)

    def test_enabled_velocity_corruption_rejected(self):
        x=fixture();x[1].actuator_velocity[0]+=.0001
        with self.assertRaisesRegex(ValueError,'Enabled actuator velocity mismatch'):self.audit(*x)

    def test_enabled_force_corruption_rejected(self):
        x=fixture();x[1].actuator_force[0]+=.001
        with self.assertRaisesRegex(ValueError,'bounded affine torque law'):self.audit(*x)

    def test_enabled_wrong_joint_generalized_torque_rejected(self):
        x=fixture();x[1].qfrc_actuator[9]+=.001
        with self.assertRaisesRegex(ValueError,'Generalized actuator torque mapping'):self.audit(*x)

    def test_free_root_torque_rejected_in_both_modes(self):
        for enabled in (True,False):
            x=fixture(enabled);x[1].qfrc_actuator[0]=.01
            with self.assertRaises(ValueError):self.audit(*x)

    def test_sub_generalized_tolerance_root_torque_still_rejected(self):
        x=fixture();x[1].qfrc_actuator[0]=1e-9
        with self.assertRaisesRegex(ValueError,'Free-root'):self.audit(*x)

    def test_external_support_rejected_in_both_modes(self):
        for enabled in (True,False):
            for field in ('qfrc_applied','xfrc_applied'):
                x=fixture(enabled);getattr(x[1],field).reshape(-1)[0]=1e-10
                with self.assertRaisesRegex(ValueError,'External force'):self.audit(*x)

    def test_nonfinite_all_audited_fields_both_modes(self):
        for enabled in (True,False):
            for field in ('qvel','ctrl','actuator_velocity','actuator_force','qfrc_actuator','qfrc_applied','xfrc_applied'):
                for v in (np.nan,np.inf,-np.inf):
                    x=fixture(enabled);getattr(x[1],field).reshape(-1)[0]=v
                    with self.assertRaisesRegex(ValueError,'Nonfinite motor audit field'):self.audit(*x)

    def test_saturation_law_remains_unchanged(self):
        x=fixture();x[1].ctrl[:]=[100,-100,100,-100]
        forward_fake(x[0],x[1],x[2]);self.assertEqual(self.audit(*x),4)
        np.testing.assert_array_equal(x[1].actuator_force,[5,-5,5,-5])

    def test_only_engine_flag_selects_mode(self):
        x=fixture();x[0].opt.disableflags |= BIT
        with self.assertRaises(ValueError):self.audit(*x)
        forward_fake(x[0],x[1],x[2]);self.assertEqual(self.audit(*x),0)
        x[0].opt.disableflags &= ~BIT
        with self.assertRaises(ValueError):self.audit(*x)
        forward_fake(x[0],x[1],x[2]);self.assertEqual(self.audit(*x),0)

    def test_unrelated_flags_do_not_select_mode(self):
        for enabled in (True,False):
            x=fixture(enabled);x[0].opt.disableflags|=16
            self.assertEqual(exp.actuation_enabled(ENGINE,x[0]),enabled)
            self.audit(*x)

    def test_audit_does_not_repair_state_telemetry_or_flags(self):
        for enabled in (True,False):
            x=fixture(enabled);before=copy.deepcopy(vars(x[1]));flags=x[0].opt.disableflags
            self.audit(*x)
            for key,value in before.items():np.testing.assert_array_equal(value,getattr(x[1],key))
            self.assertEqual(flags,x[0].opt.disableflags)


class ProbeFlowTests(unittest.TestCase):
    def engine(self, fail=False):
        model,data,bindings,roots=fixture()
        class Fake:
            mjtDisableBit=ENGINE.mjtDisableBit
            @staticmethod
            def MjData(model):return fixture()[1]
            @staticmethod
            def mj_forward(model,data):
                if fail and model.opt.disableflags & BIT:raise RuntimeError('injected native error')
                forward_fake(model,data,bindings)
        return Fake,model,bindings,roots

    def test_on_off_on_probe_flow_on_artificial_arrays(self):
        fake,model,bindings,roots=self.engine();flags=model.opt.disableflags
        with redirect_stdout(io.StringIO()) as captured:
            r=exp.native_actuation_modes_probe(fake,np,model,bindings,roots)
        self.assertIn('MUJOCO_ACTUATION_MODES_VERIFIED',captured.getvalue())
        self.assertEqual(len(r['cases']),6)
        self.assertEqual(len(r['corruption_cases_rejected']),30)
        self.assertEqual([x['enabled'] for x in r['cases']],[True,False,True]*2)
        self.assertTrue(r['legacy_disabled_velocity_assertion_reproduced'])
        self.assertEqual(flags,model.opt.disableflags)

    def test_failed_probe_restores_flags(self):
        fake,model,bindings,roots=self.engine(True);flags=model.opt.disableflags
        with self.assertRaisesRegex(RuntimeError,'injected native error'):
            exp.native_actuation_modes_probe(fake,np,model,bindings,roots)
        self.assertEqual(flags,model.opt.disableflags)

    def test_trial_mode_disagreement_rejected_before_output(self):
        for requested,actual in ((True,False),(False,True)):
            model,*_=fixture(actual)
            with tempfile.TemporaryDirectory() as d:
                out=Path(d)
                with self.assertRaisesRegex(ValueError,'Trial actuation request'):
                    exp.run_trial(ENGINE,np,model,None,None,None,None,None,None,
                        None,None,None,None,'unit',.1,requested,out)
                self.assertEqual(list(out.iterdir()),[])


class ReplayTests(unittest.TestCase):
    bridge=SimpleNamespace(strict_json=json.loads,require=lambda ok,msg: None if ok else (_ for _ in ()).throw(ValueError(msg)))

    def test_no_report_yields_actionable_error(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'Run the experiment first'):
                replay.completed_report(Path(d),self.bridge)

    def test_failure_receipt_explains_absent_hold(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'failure.json').write_text(json.dumps({'error':'test actuator mismatch'}))
            with self.assertRaisesRegex(ValueError,'test actuator mismatch'):
                replay.completed_report(p,self.bridge)
            self.assertFalse((p/'report.json').exists())

    def test_incomplete_report_is_not_playable(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'report.json').write_text('{"status":"STEP36_EXECUTION_FAILED"}')
            with self.assertRaisesRegex(ValueError,'No complete experiment'):replay.completed_report(p,self.bridge)

    def test_failed_standing_in_complete_experiment_is_playable(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);r={'status':'POSTURE_HOLD_EXPERIMENT_COMPLETE',
                         'actuation_status':'MUJOCO_ACTUATION_VERIFIED','standing_status':'STANDING_NOT_ESTABLISHED'}
            raw=json.dumps(r);(p/'report.json').write_text(raw)
            self.assertEqual(replay.completed_report(p,self.bridge),r)
            self.assertEqual((p/'report.json').read_text(),raw)


class ArchitectureTests(unittest.TestCase):
    def test_native_probe_is_required_before_trials(self):
        tree=ast.parse(Path(exp.__file__).read_text())
        fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='native_actuator_probe')
        self.assertTrue(any(isinstance(x,ast.Call) and ast.unparse(x.func)=='native_actuation_modes_probe'
                            for x in ast.walk(fn)))
        run=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='run')
        calls=[(x.lineno,ast.unparse(x.func)) for x in ast.walk(run) if isinstance(x,ast.Call)]
        self.assertLess(next(n for n,name in calls if name=='native_actuator_probe'),
                        next(n for n,name in calls if name=='run_trial'))

    def test_motor_audit_has_no_caller_supplied_mode(self):
        import inspect
        self.assertNotIn('enabled',inspect.signature(exp.audit_motor_output).parameters)
        self.assertIn('actuation_enabled',inspect.getsource(exp.audit_motor_output))

    def test_no_motor_gain_or_criteria_changes_in_repair(self):
        import posture_control
        import hashlib
        self.assertEqual(hashlib.sha256(Path(posture_control.__file__).read_bytes()).hexdigest(),
                         '442812e6115d7ed472ead6a58d31016858e6d725fc81eef1915997a8de5e9d10')

if __name__=='__main__':
    unittest.main(verbosity=2)
