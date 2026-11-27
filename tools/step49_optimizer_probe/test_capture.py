#!/usr/bin/env python3
"""Constructed diagnostic tests + real cold source binding. No native evidence."""
from __future__ import annotations
import argparse
import ast
import copy
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from zipfile import ZipFile
import numpy as np
sys.dont_write_bytecode=True
import capture_optimizer as cap
import diagnostic_core as core
p=argparse.ArgumentParser();p.add_argument('--project',required=True);args,rest=p.parse_known_args()
ROOT=Path(args.project).resolve()
cp,checkpoint,r,bm,bp,study=cap.bind_original(ROOT)


def problem():
    return bm.problem(np.eye(3),np.zeros(3),[('known',np.eye(3),np.array([2.,-.3,.7]),1.,1.)],2,1)


def solution(p):
    x=np.clip(-p['g']/np.diag(p['H']),p['lower'],p['upper'])
    return x/p['scale']


class WrongEngine:
    @staticmethod
    def mju_boxQP(z,R,index,H,g,lo,hi):return len(z)  # constructed nonconverged return


class DiagonalEngine:
    calls=0
    def mju_boxQP(self,z,R,index,H,g,lo,hi):
        self.calls+=1;z[:]=np.clip(-g/np.diag(H),lo,hi);return len(z)


class SyntheticPolicy:
    def __init__(self,calls=3,error=None,mutate=False):self.calls=calls;self.error=error;self.mutate=mutate
    def __call__(self,mj,np_arg,model,data,target,bindings):
        if self.mutate:data.ctrl[0]=999.
        if self.error is not None:raise ValueError(self.error)
        p=problem();bm.solve_native(mj,p)
        data.ctrl[:]=3.  # unreachable with WrongEngine
        return np.zeros(3)


def data():
    fields=('qpos','qvel','ctrl','qfrc_applied','xfrc_applied','qacc','qacc_warmstart','qfrc_bias',
            'qfrc_passive','qfrc_constraint','qfrc_actuator','actuator_force','xpos','xmat','xipos','subtree_com')
    d=NS(**{k:np.zeros(3) for k in fields});d.time=.003;d.ncon=0;return d


def prefix(passed=True):return NS(report=lambda:{'passed':passed})


def trace_row(i):
    row={'time_seconds':i*.001}
    for k in ('qpos','qvel','ctrl','actuator_force_Nm','com_m','com_velocity_m_s','floor_force_world_N'):row[k]=[0.,0.,0.]
    return row


class ResidualTests(unittest.TestCase):
    def test_independent_residual_matches_original(self):
        p=problem();z=np.zeros(3);a=core.assess(bm,p,z)
        self.assertFalse(a['accepted_by_unchanged_check']);self.assertEqual(a['original_check_error'],core.KKT_ERROR)
        self.assertGreater(a['normalized_kkt_residual_recomputed'],2e-6)
    def test_original_correct_solution_still_passes(self):
        p=problem();self.assertTrue(core.assess(bm,p,solution(p))['accepted_by_unchanged_check'])
    def test_bound_gradient_signs(self):
        H=np.eye(3);z=np.array([0.,1.,.5]);g=np.array([2.,-3.,-.5])
        _,res,ratio=core.projected_gradient(H,g,z,np.zeros(3),np.ones(3))
        self.assertEqual(ratio,0.);self.assertTrue(np.array_equal(res,np.zeros(3)))
    def test_wrong_bound_gradient_is_not_discarded(self):
        _,res,ratio=core.projected_gradient(np.eye(2),[-1.,1.],[0.,1.],[0.,0.],[1.,1.])
        self.assertGreater(ratio,0);self.assertTrue(np.all(res!=0))
    def test_outside_bounds_not_accepted(self):
        p=problem();z=solution(p);z[0]=p['solver_upper'][0]+.01
        self.assertFalse(core.assess(bm,p,z)['accepted_by_unchanged_check'])
    def test_nonfinite_rejected(self):
        p=problem()
        with self.assertRaises(ValueError):core.assess(bm,p,np.array([np.nan,0.,0.]))
    def test_capture_does_not_change_profile_or_problem(self):
        profile=copy.deepcopy(bm.PROFILE);p=problem();h=core.problem_digest(p);z=np.zeros(3)
        core.assess(bm,p,z);core.conditioning(p)
        self.assertEqual(bm.PROFILE,profile);self.assertEqual(core.problem_digest(p),h);self.assertTrue(np.all(z==0))
    def test_scaled_coordinate_reconstruction(self):
        a=core.conditioning(problem())
        self.assertLess(a['scaled_H_reconstruction_error'],1e-12)
        self.assertLess(a['scaled_g_reconstruction_error'],1e-12)
        self.assertLess(a['normal_equation_reconstruction_error'],1e-12)
        self.assertTrue(a['solver_coordinates']['positive_definite_by_eigenvalues'])


class ExceptionCaptureTests(unittest.TestCase):
    def capture(self,policy=None,good=True,step=3):
        policy=policy or SyntheticPolicy();wrapper=core.CapturePolicy(policy,bm,step,prefix(good));d=data()
        with self.assertRaises(core.DiagnosticCaptured):
            wrapper(WrongEngine(),np,NS(opt=NS(timestep=.001)),d,np.zeros(3),[{},{}])
        return wrapper,d
    def test_reads_real_original_solver_and_audit_frames(self):
        wrapper,d=self.capture();p,z,state,extras,info=wrapper.captured
        self.assertEqual(info['native_returned_rank'],3)
        self.assertGreater(info['original_local_relative_residual'],2e-6)
        self.assertEqual(core.assess(bm,p,z)['normalized_kkt_residual_recomputed'],info['original_local_relative_residual'])
    def test_rejected_command_not_applied(self):
        wrapper,d=self.capture();self.assertTrue(np.all(d.ctrl==0));self.assertEqual(wrapper.policy.calls,3)
    def test_original_state_and_clock_retained(self):
        wrapper,d=self.capture();self.assertEqual(d.time,.003);self.assertTrue(np.all(d.qpos==0))
        self.assertEqual(float(wrapper.captured[2]['time_seconds']),.003)
    def test_capture_owns_numeric_copies(self):
        wrapper,d=self.capture();d.qpos[0]=1.;self.assertEqual(wrapper.captured[2]['qpos'][0],0.)
    def test_different_rejection_index_stops(self):
        wrapper=core.CapturePolicy(SyntheticPolicy(),bm,4,prefix())
        with self.assertRaisesRegex(ValueError,'different integration index'):
            wrapper(WrongEngine(),np,NS(opt=NS(timestep=.001)),data(),np.zeros(3),[{},{}])
        self.assertIsNone(wrapper.captured)
    def test_unverified_prefix_stops(self):
        wrapper=core.CapturePolicy(SyntheticPolicy(),bm,3,prefix(False))
        with self.assertRaisesRegex(ValueError,'prefix did not reproduce'):
            wrapper(WrongEngine(),np,NS(opt=NS(timestep=.001)),data(),np.zeros(3),[{},{}])
    def test_mutating_rejected_policy_stops(self):
        wrapper=core.CapturePolicy(SyntheticPolicy(mutate=True),bm,3,prefix())
        with self.assertRaisesRegex(ValueError,'changed physical state'):
            wrapper(WrongEngine(),np,NS(opt=NS(timestep=.001)),data(),np.zeros(3),[{},{}])
    def test_other_errors_propagate_unlabelled(self):
        wrapper=core.CapturePolicy(SyntheticPolicy(error='other failure'),bm,3,prefix())
        with self.assertRaisesRegex(ValueError,'other failure'):
            wrapper(WrongEngine(),np,NS(opt=NS(timestep=.001)),data(),np.zeros(3),[{},{}])
        self.assertIsNone(wrapper.captured)
    def test_error_without_original_solver_frames_rejected(self):
        try:raise ValueError(core.KKT_ERROR)
        except ValueError as exc:
            with self.assertRaisesRegex(ValueError,'traceback is missing'):core.traceback_problem(exc,bm)


class PostmortemTests(unittest.TestCase):
    def test_calls_bounded_and_vectors_not_applied(self):
        p=problem();z=np.zeros(3);mj=DiagonalEngine();old=core.problem_digest(p)
        rows,vectors=core.postmortem_solves(mj,bm,p,z)
        self.assertEqual(mj.calls,5);self.assertEqual(len(rows),5)
        self.assertTrue(all(r['accepted_by_unchanged_check'] for r in rows))
        self.assertTrue(np.all(z==0));self.assertEqual(core.problem_digest(p),old)
    def test_nonconvergence_is_reported_not_accepted(self):
        rows,_=core.postmortem_solves(WrongEngine(),bm,problem(),np.zeros(3))
        self.assertTrue(all(not r['accepted_by_unchanged_check'] for r in rows))
    def test_native_failure_stops_warm_series(self):
        class Failure:
            @staticmethod
            def mju_boxQP(*args):return -1
        rows,_=core.postmortem_solves(Failure(),bm,problem(),np.zeros(3))
        self.assertEqual(len(rows),2);self.assertTrue(all(r['native_rank_failed'] for r in rows))
    def test_mutated_solver_input_rejected(self):
        class Mutates:
            @staticmethod
            def mju_boxQP(z,R,index,H,g,lo,hi):H[0,0]+=1.;return len(z)
        with self.assertRaisesRegex(ValueError,'mutated QP'):core.postmortem_solves(Mutates(),bm,problem(),np.zeros(3))
    def test_npz_uses_numeric_only_no_pickle(self):
        p=problem();arrays=core.npz_payload(p,np.zeros(3),{'qpos':np.zeros(3),'time_seconds':.003},{})
        buf=io.BytesIO();np.savez_compressed(buf,**arrays);buf.seek(0)
        with np.load(buf,allow_pickle=False) as saved:
            self.assertTrue(np.array_equal(saved['solver_H'],p['solver_H']))
            self.assertEqual(float(saved['state_time_seconds']),.003)
    def test_private_problem_copies_no_aliases(self):
        p=problem();q=core.copy_problem(p);q['H'][0,0]+=1.;q['tasks'][0][1][0,0]+=2.
        self.assertNotEqual(q['H'][0,0],p['H'][0,0]);self.assertNotEqual(q['tasks'][0][1][0,0],p['tasks'][0][1][0,0])


class FilesAndStartupTests(unittest.TestCase):
    def test_manifest_and_sources_compile(self):
        cap.verify_package()
        for p in cap.HERE.glob('*.py'):compile(p.read_bytes(),str(p),'exec')
    def test_complete_bounded_prefix_clock(self):
        self.assertEqual(cap.validate_prefix([trace_row(i) for i in range(20)]),.02)
    def test_empty_or_long_prefix_rejected(self):
        for rows in ([],[trace_row(i) for i in range(core.MAX_EARLY_STEPS+1)]):
            with self.assertRaises(ValueError):cap.validate_prefix(rows)
    def test_missing_prefix_time_rejected(self):
        with self.assertRaisesRegex(ValueError,'clock'):cap.validate_prefix([trace_row(0),trace_row(2)])
    def test_nonfinite_prefix_rejected(self):
        row=trace_row(0);row['qvel'][0]=float('inf')
        with self.assertRaises(ValueError):cap.validate_prefix([row])
    def test_duplicate_and_nonfinite_json_rejected(self):
        for raw in ('{"x":1,"x":2}','{"x":NaN}'):
            with self.assertRaises(ValueError):cap.strict(raw)
    def test_create_only_json(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'x.json';cap.write_new(p,{'a':1})
            with self.assertRaises(FileExistsError):cap.write_new(p,{'a':2})
            self.assertEqual(json.loads(p.read_text()),{'a':1})
    def test_path_escape_and_symlinks_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'link').symlink_to(root,target_is_directory=True)
            for name in ('../escape','/absolute','link/file'):
                with self.assertRaises(ValueError):cap.safe(root,name)
    def test_bundle_hashes_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'out';out.mkdir();cap.write_new(out/'report.json',{'status':'constructed'})
            before=(out/'report.json').read_bytes();bundle=root/'return.zip';cap.make_bundle(out,bundle)
            self.assertEqual((out/'report.json').read_bytes(),before)
            with ZipFile(bundle) as z:
                self.assertEqual(json.loads(z.read('files.json'))['sha256']['report.json'],cap.sha(before))
    def test_one_shared_runner_no_solver_replacement(self):
        tree=ast.parse((cap.HERE/'capture_optimizer.py').read_text())
        calls=[ast.unparse(x.func) for x in ast.walk(tree) if isinstance(x,ast.Call)]
        self.assertEqual(calls.count('r.exp.run_trial'),1)
        self.assertFalse(any(c.endswith(('.mj_step','.mj_step1','.mj_step2','.mj_resetData')) for c in calls))
        for file in ('capture_optimizer.py','diagnostic_core.py'):
            tree=ast.parse((cap.HERE/file).read_text())
            for node in ast.walk(tree):
                if isinstance(node,(ast.Assign,ast.AnnAssign,ast.AugAssign)):
                    targets=node.targets if isinstance(node,ast.Assign) else [node.target]
                    self.assertFalse(any(ast.unparse(t).startswith(('bm.','bp.','data.')) for t in targets))
    def test_existing_output_rejected_before_binding(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'data'/cap.OUTPUT).mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'outputs exist'):cap.run(NS(project=str(root)))
    def test_real_cold_binding_without_native_engine(self):
        code='''import sys\nfrom pathlib import Path\nclass Block:\n def find_spec(self,name,*args):\n  if name=="mujoco" or name.startswith("mujoco."):raise RuntimeError("native engine imported during cold bind")\nsys.meta_path.insert(0,Block())\nsys.path.insert(0,sys.argv[1])\nimport capture_optimizer as cap\ncap.bind_original(Path(sys.argv[2]))\nassert "mujoco" not in sys.modules\nprint("REAL_SHARED_COLD_BINDING_PASS")\n'''
        p=subprocess.run([sys.executable,'-I','-B','-c',code,str(cap.HERE),str(ROOT)],text=True,capture_output=True)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
    def test_foreign_module_rejected_in_cold_process(self):
        code='''import sys,types\nfrom pathlib import Path\nsys.path.insert(0,sys.argv[1])\nimport capture_optimizer as cap\nsys.modules["balance_math"]=types.SimpleNamespace(__file__="/tmp/foreign.py")\ntry:cap.bind_original(Path(sys.argv[2]))\nexcept ValueError as e:assert "Foreign imported module" in str(e)\nelse:raise AssertionError("foreign module accepted")\n'''
        p=subprocess.run([sys.executable,'-I','-B','-c',code,str(cap.HERE),str(ROOT)],text=True,capture_output=True)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)


class RetainedEvidenceTests(unittest.TestCase):
    def fixture(self,root):
        out=root/'data'/cap.OLD;out.mkdir(parents=True)
        failure={'status':'SUPPORT_AWARE_CONTROL_EXECUTION_FAILED','error':core.KKT_ERROR,
                 'current_trial':cap.OLD_TRIAL,'completed_trials':['old_bend_1000hz','old_bend_2000hz']}
        reference={'constructed':'reference'}
        cap.write_new(out/'failure.json',failure)
        cap.write_new(out/'plan.json',{'controller':bm.PROFILE,'reference':reference})
        (out/'actuated_model.xml').write_bytes(b'constructed model')
        for label in failure['completed_trials']:
            cap.write_new(out/(label+'_evaluation.json'),{'label':label,'completed':True,'prefix_reproduction':{'passed':True}})
        import gzip
        (out/(cap.OLD_TRIAL+'.jsonl.gz')).write_bytes(gzip.compress(
            ('\n'.join(json.dumps(trace_row(i)) for i in range(5))+'\n').encode()))
        checkpoint=NS(lower={'plan':{'references':{'bend_rise':reference}}},xml=b'constructed model')
        cp=NS(ordinary=cap.safe)
        return out,cp,checkpoint
    def test_exact_evidence_read_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out,cp,ck=self.fixture(root)
            before={p:p.read_bytes() for p in out.iterdir()}
            failure,rows,snap=cap.retained_failure(root,cp,ck,bm)
            self.assertEqual(len(rows),5);self.assertEqual(len(snap),6)
            self.assertEqual(before,{p:p.read_bytes() for p in out.iterdir()})
    def test_changed_model_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out,cp,ck=self.fixture(root);(out/'actuated_model.xml').write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'model differs'):cap.retained_failure(root,cp,ck,bm)
    def test_changed_profile_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out,cp,ck=self.fixture(root)
            plan=json.loads((out/'plan.json').read_text());plan['controller']['normalized_kkt_tolerance']=.1
            (out/'plan.json').write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError,'descriptor differs'):cap.retained_failure(root,cp,ck,bm)
    def test_incomplete_old_baseline_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out,cp,ck=self.fixture(root);p=out/'old_bend_2000hz_evaluation.json'
            row=json.loads(p.read_text());row['completed']=False;p.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError,'baseline reproduction'):cap.retained_failure(root,cp,ck,bm)
    def test_completed_original_experiment_not_misused(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out,cp,ck=self.fixture(root);cap.write_new(out/'report.json',{})
            with self.assertRaisesRegex(ValueError,'completed experiment'):cap.retained_failure(root,cp,ck,bm)
    def test_corrupted_partial_compression_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out,cp,ck=self.fixture(root);(out/(cap.OLD_TRIAL+'.jsonl.gz')).write_bytes(b'not gzip')
            with self.assertRaises(Exception):cap.retained_failure(root,cp,ck,bm)


class SharedRunnerCaptureTest(unittest.TestCase):
    def test_actual_shared_runner_stops_at_rejection_and_closes_partial_trace(self):
        # Use the original package's explicitly artificial runner fixture. No
        # mechanics are inferred from this control-flow integration test.
        import gzip
        import test_balance as old
        from contextlib import redirect_stdout
        class Data(old.FakeData):
            def __init__(self,m):
                super().__init__(m)
                for k in ('qacc_warmstart','qfrc_passive','qfrc_constraint'):setattr(self,k,np.zeros(m.nv))
                self.xipos=self.xpos.copy()
        class Engine(old.FakeEngine,WrongEngine):
            MjData=Data
            def __init__(self):super().__init__();self.steps=0
            def mj_step(self,m,d):self.steps+=1;super().mj_step(m,d)
        m=NS(nq=8,nv=7,njnt=2,jnt_type=[0,3],jnt_qposadr=[0,7],
             opt=NS(timestep=.001,gravity=np.array([0.,0.,-9.81]),disableflags=0),body_mass=np.array([0.,70.]))
        mapping={n:{'body_id':i+1,'qpos_address':None,'kind':'fixed'} for i,n in enumerate(['pelvis','left_ankle','left_mtp','right_ankle','right_mtp'])}
        mapping['pelvis']={'body_id':1,'qpos_address':0,'kind':'free'}
        profile={n:{'type':'fixed'} for n in mapping};profile['pelvis']={'type':'free'}
        rig=NS(root='pelvis',forward=lambda *a:({},{}))
        pp=NS(encode_qpos=lambda *a:[0,0,.971,1,0,0,0,0],canonical_from_qpos=lambda *a:{'local_rotations':{},'root_position':[0,0,.971]})
        bridge=NS(compare_world=lambda *a:None,read_world=lambda *a:({},{}),digest=cap.sha,save_json_new=cap.write_new)
        b=[{'name':'test','joint':'test','actuator_id':0,'dof_address':6,'kp_Nm_per_rad':10.,'kd_Nm_s_per_rad':2.,'limit_Nm':5.}]
        ref=lambda t:[0,0,.971,1,0,0,0,t]
        def zero(mj,np,m,d,target,b):
            err=np.zeros(m.nv);mj.mj_differentiatePos(m,err,1.,d.qpos,target);d.ctrl[:]=0;return err
        def call(mj,path,observer,policy):
            return r.exp.run_trial(mj,np,m,mapping,rig,profile,pp,None,bridge,b,list(range(6)),{'id':'test'},ref,
                                   'prefix',.003,True,path,check_fall=False,contact_observer=observer,control_policy=policy)
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as out:
            with redirect_stdout(io.StringIO()):call(Engine(),Path(a),old.DummyObserver(m),zero)
            rows=[json.loads(v) for v in gzip.decompress((Path(a)/'prefix.jsonl.gz').read_bytes()).splitlines()][:3]
            comparison=r.fm.PrefixCheck(rows,.001,.002)
            class Policy:
                calls=0
                def __call__(self,mj,np,m,d,target,bindings):
                    if self.calls==3:bm.solve_native(mj,problem())
                    return zero(mj,np,m,d,target,bindings)
            policy=Policy();wrapper=core.CapturePolicy(policy,bm,3,comparison)
            class Obs(old.DummyObserver):
                def measure(self,d,threshold):
                    row=super().measure(d,threshold)
                    current={'time_seconds':d.time,'qpos':d.qpos.tolist(),'qvel':d.qvel.tolist(),
                             'ctrl':d.ctrl.tolist(),'actuator_force_Nm':d.actuator_force.tolist(),
                             'com_m':d.subtree_com[1].tolist(),'com_velocity_m_s':d.subtree_linvel[1].tolist(),
                             'floor_force_world_N':row['floor_force_world_N'].tolist()}
                    comparison.check(policy.calls,current);policy.calls+=1
                    return row
            engine=Engine()
            with redirect_stdout(io.StringIO()):
                with self.assertRaises(core.DiagnosticCaptured):call(engine,Path(out),Obs(m),wrapper)
            self.assertEqual(engine.steps,3);self.assertTrue(comparison.report()['passed'])
            saved=[json.loads(v) for v in gzip.decompress((Path(out)/'prefix.jsonl.gz').read_bytes()).splitlines()]
            self.assertEqual(saved,rows);self.assertEqual(wrapper.captured[4]['integration_index'],3)
            self.assertTrue(np.all(wrapper.captured[2]['ctrl']==0))
            self.assertFalse((Path(out)/'report.json').exists())


if __name__=='__main__':
    print('Constructed solver/capture tests and real cold binding; NOT native optimizer or bend evidence.',flush=True)
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise SystemExit(1)
    print('STEP49_OPTIMIZER_CAPTURE_CONTRACTS_PASS tests='+str(result.testsRun),flush=True)
