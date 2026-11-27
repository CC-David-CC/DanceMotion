#!/usr/bin/env python3
"""Constructed tests and real source binding. NOT native whole-body evidence."""
from __future__ import annotations
import argparse,ast,copy,gzip,hashlib,importlib.util,io,json,math,subprocess,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
sys.dont_write_bytecode=True
P=argparse.ArgumentParser();P.add_argument('--project',default='.');P.add_argument('--cold-only',action='store_true');args,remaining=P.parse_known_args()
ROOT=Path(args.project).resolve()
import whole_checkpoint as wc
R=wc.bind_runtime(ROOT)
import whole_reference as wr
import whole_study as ws
JT=R.jt


def context():
    mapping={};dofs={};a=d=0
    for index,j in enumerate(R.rig.order):
        kind=R.profile[j]['type'];w={'free':7,'ball':4,'hinge':1,'fixed':0}[kind];dw={'free':6,'ball':3,'hinge':1,'fixed':0}[kind]
        mapping[j]={'body_id':index+1,'qpos_address':a if w else None,'qpos_width':w,'kind':kind}
        if kind in ('ball','hinge'):dofs[j]=list(range(d,d+dw))
        a+=w;d+=dw
    initial=copy.deepcopy(R.clip['frames'][0]['people'][0]);initial['id']='physics_dancer_001';initial['root_position'][:2]=[0.,0.]
    initial['root_position'][2]+=.001-R.pp.proxy_minimum_z(R.geoms,*R.rig.forward(initial['local_rotations'],initial['root_position']))
    bindings=[{'joint':j,'dof_address':v} for j,vs in dofs.items() for v in vs]
    c=NS(rig=R.rig,pp=R.pp,profile=R.profile,geoms=R.geoms,model=NS(nq=a,nv=d),mapping=mapping,bindings=bindings,
         dofs=dofs,neutral=initial,control=R.control,bridge=R.bridge,old_metrics=R.mm,policy=wc.strict((ROOT/'data/mujoco_step37/collision_policy.json').read_bytes()))
    c.refs=wr.bind_all(R,mapping,a,initial)
    return c
C=context()


def before_module(name, file):
    spec=importlib.util.spec_from_file_location(name,wc.HERE/'fixtures'/file)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


class Difference:
    """Quaternion-coordinate test oracle; does not implement physical dynamics."""
    def mj_differentiatePos(self,m,out,dt,actual,expected):
        out[:]=0.;out[:3]=(np.asarray(expected[:3])-np.asarray(actual[:3]))/dt
        for j in C.rig.order:
            kind=C.profile[j]['type'];entry=C.mapping[j];a=entry['qpos_address']
            if kind=='fixed':continue
            if kind=='hinge':out[C.dofs[j][0]]=(expected[a]-actual[a])/dt;continue
            ids=range(3,6) if kind=='free' else C.dofs[j]
            if kind=='free':a+=3
            q=JT.multiply(JT.inverse(tuple(actual[a:a+4])),JT.unit(tuple(expected[a:a+4])))
            if q[0]<0:q=tuple(-v for v in q)
            n=math.hypot(*q[1:]);angle=2*math.atan2(n,q[0])
            for k,i in enumerate(ids):out[i]=angle*q[k+1]/(n*dt) if n>1e-15 else 0.


def fake_trace(reference,out,modifier=None,end=None):
    # Reuse the preceding explicit artificial trace generator, not a simulation.
    support=wc.imported(ROOT,'mujoco_step44','test_support')
    summary,independent,mj=support.trace(C,reference,out,modifier=modifier,end=end)
    rows=[wc.strict(line) for line in gzip.decompress((out/summary['trace_file']).read_bytes()).splitlines()]
    origin=None;drift=0.
    for row in rows:
        if row['time_seconds']<.5-1e-9:continue
        person=C.pp.canonical_from_qpos(C.rig,row['qpos'],C.mapping,C.profile,C.neutral['id'])
        observed=R.lm.observed_pose(C.rig,person)
        if origin is None:origin=observed
        drift=max(drift,*(math.dist(p[:2],origin['markers_world_m'][n][:2]) for n,p in observed['markers_world_m'].items()))
    summary['foot_landmark_drift_after_half_second_m']=drift
    return summary,independent,mj


def evaluate(name='whole_left',modifier=None,end=None):
    ref=C.refs[name];probe=R.tm.relative_probe(ref) if name!='bend_regression' else None
    with tempfile.TemporaryDirectory() as td:
        out=Path(td);s,i,mj=fake_trace(ref,out,modifier,end)
        metrics=R.tm.analyze(mj,np,C.model,out,s,ref,C.bindings,C.mapping,C.bridge,probe)
        base=R.tm.verdict(s,metrics,i,ref,R.mm.NOMINAL_LIMITS,probe)
        lower=None;lm=None
        if not name.startswith('upper_'):
            lm=R.lm.analyze(out,s,ref,C.bridge);lower=R.lm.verdict(s,lm,ref)
        result=ws.combine_verdict(base,lower,{'fall_detected':False})
        return s,metrics,lm,result


class ColdTests(unittest.TestCase):
    def test_real_checkpoint_and_complete_module_graph(self):
        cp=wc.load(ROOT,True);self.assertTrue(cp.prior['outcome']['passed']);self.assertNotIn('mujoco',sys.modules)
    def test_isolated_process_refuses_native_import(self):
        code='''import sys\nfrom pathlib import Path\nsys.path.insert(0,sys.argv[1])\nclass Block:\n def find_spec(self,name,*args):\n  if name=="mujoco" or name.startswith("mujoco."):raise AssertionError("Native import during cold binding")\nsys.meta_path.insert(0,Block())\nimport whole_checkpoint as w\nc=w.load(Path(sys.argv[2]),True);r=w.bind_runtime(Path(sys.argv[2]));import whole_reference as f\nassert len(f.plan_trials())==10 and "mujoco" not in sys.modules\n'''
        p=subprocess.run([sys.executable,'-I','-B','-c',code,str(wc.HERE),str(ROOT)],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
    def test_foreign_controller_module_rejected(self):
        code='''import sys\nfrom pathlib import Path\nfrom types import SimpleNamespace\nsys.path.insert(0,sys.argv[1]);import whole_checkpoint as w\nsys.modules["balance_policy"]=SimpleNamespace(__file__="/tmp/foreign_policy.py")\ntry:w.bind_runtime(Path(sys.argv[2]))\nexcept ValueError as e:assert "Foreign module" in str(e)\nelse:raise AssertionError("Foreign policy accepted")\n'''
        p=subprocess.run([sys.executable,'-I','-B','-c',code,str(wc.HERE),str(ROOT)],capture_output=True,text=True)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)


class ReferenceTests(unittest.TestCase):
    def test_exact_accepted_bend_specification(self):
        prior=wc.strict((ROOT/'data/mujoco_step49_r2/report.json').read_bytes())
        for t in prior['trials'][2:]:self.assertEqual(C.refs['bend_regression'].specification(),t['reference'])
    def test_exact_accepted_upper_specifications(self):
        prior=wc.strict((ROOT/'data/mujoco_step45/report.json').read_bytes())
        for side in ('left','right'):
            t=next(t for t in prior['trials'] if t['label']==side+'_lead_turn_1000hz')
            self.assertTrue(wr.verify_upper_binding(C.refs['upper_'+side],t['reference'])['historical_descriptor_fields_equal'])
    def test_all_component_values_preserved(self):
        cp=wc.load(ROOT,True);result=wr.verify_components(R,C.refs,cp.upper,cp.lower)
        self.assertTrue(all(x<1e-12 for x in result['maxima'].values()))
    def test_all_desired_mirrors(self):
        result=wr.verify_mirrors(R,C.refs)
        self.assertTrue(all(x['maximum_joint_position_difference_m']<1e-12 for x in result['groups'].values()))
    def test_twelve_disjoint_commanded_tracks(self):
        p=wr.references();self.assertEqual(len(p['whole_left']['tracks']),12)
        self.assertFalse(set(p['bend_regression']['tracks']) & set(p['upper_left']['tracks']))
    def test_duplicate_joint_writer_rejected(self):
        bend=R.lr.recipe()
        with self.assertRaisesRegex(ValueError,'Two writers'):R.combined.compose('bad',bend,bend)
    def test_only_neutral_tail_is_added(self):
        a=R.lr.recipe();b=wr.extend_neutral_tail(a,14.)
        self.assertEqual(a['duration_s'],12.)
        for name,t in a['tracks'].items():
            self.assertEqual(b['tracks'][name]['knots'][:-1],t['knots']);self.assertEqual(b['tracks'][name]['holds'],t['holds'])
            self.assertEqual(b['tracks'][name]['active_window_s'],t['active_window_s'])
    def test_tail_cannot_shorten_or_mutate(self):
        a=R.lr.recipe();before=copy.deepcopy(a)
        with self.assertRaises(ValueError):wr.extend_neutral_tail(a,10.)
        self.assertEqual(a,before)
    def test_factories_do_not_share_state(self):
        a=wr.references();a['whole_left']['tracks']['left_knee']['knots'][2][1]=99.
        self.assertEqual(wr.references()['whole_left']['tracks']['left_knee']['knots'][2][1],30.)
    def test_reference_knots_not_state_splicing(self):
        p=C.refs['whole_left'].person_at(5.)
        for j in ('left_knee','right_knee'):self.assertAlmostEqual(JT.rotation_component_deg(p['local_rotations'][j],[-1,0,0]),30.)
        self.assertGreater(JT.rotation_component_deg(p['local_rotations']['left_shoulder'],[0,1,0]),19.9)
        self.assertGreater(JT.rotation_component_deg(p['local_rotations']['right_elbow'],[1,0,1]),29.9)
    def test_full_schedule_geometry_and_anchors(self):
        for name in ('whole_left','whole_right'):
            g=JT.geometry(C.refs[name],R.geoms,R.upper,R.surface,C.policy)
            self.assertEqual(g['samples'],1401);self.assertGreater(g['minimum_enabled_capsule_gap_m'],0.)
            self.assertLess(g['maximum_declared_anchor_error_m'],1e-12)
    def test_actual_reference_extension_remains_neutral(self):
        for name in ('whole_left','whole_right'):
            ref=C.refs[name]
            self.assertEqual(ref.person_at(12.),ref.person_at(14.))
            self.assertEqual(ref.specification()['recovery_window_s'],[13.,14.])


class ClockTests(unittest.TestCase):
    def test_all_1201_old_derivative_values_exact(self):
        old=before_module('step50_old_derivatives','support_probe_before.py');mj=Difference();ref=C.refs['bend_regression']
        for i in range(1201):
            a=old.derivatives(mj,np,C.model,ref,i/100.);b=R.sp.derivatives(mj,np,C.model,ref,i/100.)
            for x,y in zip(a,b):self.assertTrue(np.array_equal(x,y))
    def test_fourteen_second_reference_accepts_late_clock(self):
        for name in ('upper_left','whole_left'):
            for t in (12.,12.5,13.,14.):
                q,v,a=R.sp.derivatives(Difference(),np,C.model,C.refs[name],t)
                self.assertTrue(np.array_equal(q,C.refs[name](t)));self.assertTrue(np.all(np.isfinite(v)));self.assertTrue(np.all(np.isfinite(a)))
    def test_late_motion_is_not_frozen_at_twelve(self):
        p=wr.references()['upper_left'];p['name']='constructed_late_test'
        for track in p['tracks'].values():
            track['knots']=[[t+4,v] for t,v in track['knots']];track['knots'].insert(0,[0.,0.])
            track['active_window_s']=[t+4 for t in track['active_window_s']]
            for h in track['holds']:h['window_s']=[t+4 for t in h['window_s']]
        p['duration_s']=18.
        ref=JT.BoundTimeline(C.rig,C.profile,C.mapping,C.pp,C.model.nq,C.neutral,p)
        q,v,a=R.sp.derivatives(Difference(),np,C.model,ref,13.)
        self.assertFalse(np.array_equal(q,ref(12.)));self.assertGreater(np.max(np.abs(v)),.01)
    def test_derivative_outside_declared_clock_rejected(self):
        for t in (-.1,14.01,float('nan')):
            with self.assertRaises(ValueError):R.sp.derivatives(Difference(),np,C.model,C.refs['whole_left'],t)
    def test_endpoint_extension_is_stationary(self):
        for t in (0.,14.):
            _,v,a=R.sp.derivatives(Difference(),np,C.model,C.refs['whole_left'],t)
            self.assertTrue(np.all(v==0));self.assertTrue(np.all(a==0))
    def test_policy_passes_actual_thirteen_second_clock(self):
        oldtests=wc.imported(ROOT,'mujoco_step49_r2','test_balance')
        mj,m,d,b,ref,ctl,stream=oldtests.PolicyBoundaryTests().fixture(False)
        observed=[]
        def derivative(mj,np,m,ref,t):observed.append(t);return ref(t),np.zeros(7),np.zeros(7)
        ctl.derivatives=derivative;ctl.calls=13000;d.time=13.
        ctl(mj,np,m,d,ref(13.),b)
        self.assertEqual(observed,[13.]);self.assertEqual(d.time,13.)
    def test_lower_recovery_uses_final_second(self):
        s,m,lm,v=evaluate()
        self.assertEqual(lm['window_samples']['recovery'],101);self.assertTrue(v['passed'])
        # Corrupt only the actual lower pose after 13 s. This must not be hidden
        # by the preceding leg recipe's former 11..12 s recovery window.
        def bad(t,p):
            if t>=13.-1e-9:
                for side in ('left','right'):
                    p['local_rotations'][side+'_hip']=JT.axis_quaternion([1,0,0],15)
                    p['local_rotations'][side+'_knee']=JT.axis_quaternion([-1,0,0],30)
                    p['local_rotations'][side+'_ankle']=JT.axis_quaternion([1,0,0],15)
            return p
        s,m,lm,v=evaluate(modifier=bad)
        self.assertFalse(v['checks']['leg_height_returns'])
    def test_old_lower_measurements_unchanged(self):
        old=before_module('step50_old_lower_metrics','lower_metrics_before.py');ref=C.refs['bend_regression']
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);s,ind,mj=fake_trace(ref,out)
            a=old.analyze(out,s,ref,C.bridge);b=R.lm.analyze(out,s,ref,C.bridge)
            self.assertEqual(a,b);self.assertEqual(old.verdict(s,a,ref),R.lm.verdict(s,b,ref))


class ScoringTests(unittest.TestCase):
    def test_constructed_whole_body_pass_is_not_native_evidence(self):
        s,m,lm,v=evaluate();self.assertTrue(v['passed']);self.assertEqual(s['trace_samples'],1401)
        self.assertEqual(len(m['active_per_joint_rms_deg']),12)
    def test_stationary_body_fails(self):
        s,m,lm,v=evaluate(modifier=lambda t,p:copy.deepcopy(C.neutral));self.assertFalse(v['passed'])
        self.assertFalse(v['checks']['pelvis_descends_relative_to_feet']);self.assertFalse(v['checks']['every_signed_hold_reached'])
    def test_arms_and_torso_without_bend_fail(self):
        def bad(t,p):
            for j in R.lr.recipe()['tracks']:p['local_rotations'][j]=[1.,0.,0.,0.]
            return p
        s,m,lm,v=evaluate(modifier=bad);self.assertFalse(v['checks']['pelvis_descends_relative_to_feet'])
    def test_bend_without_upper_phrase_fails(self):
        s,m,lm,v=evaluate(modifier=lambda t,p:C.refs['bend_regression'].person_at(min(t,12.)))
        self.assertFalse(v['checks']['every_signed_hold_reached']);self.assertFalse(v['checks']['chest_turns_relative_to_pelvis_both_directions'])
    def test_pelvis_swivel_cannot_replace_spine(self):
        def bad(t,p):
            angle=sum(JT.rotation_component_deg(p['local_rotations'][j],[0,0,1]) for j in ('lumbar','thoracic'))
            for j in ('lumbar','thoracic'):p['local_rotations'][j]=[1.,0.,0.,0.]
            p['local_rotations']['pelvis']=JT.axis_quaternion([0,0,1],angle);return p
        s,m,lm,v=evaluate(modifier=bad);self.assertFalse(v['checks']['chest_turns_relative_to_pelvis_both_directions'])
    def test_wrong_direction_torso_fails(self):
        def bad(t,p):
            for j in ('lumbar','thoracic'):p['local_rotations'][j][3]=abs(p['local_rotations'][j][3])
            return p
        s,m,lm,v=evaluate(modifier=bad);self.assertFalse(v['checks']['every_signed_hold_reached'])
    def test_one_bad_phase_not_hidden_by_average(self):
        def bad(t,p):
            if 4.-1e-9<=t<=5.+1e-9:
                p['local_rotations']['left_knee']=JT.axis_quaternion([-1,0,0],38.)
            return p
        s,m,lm,v=evaluate(modifier=bad);self.assertTrue(v['checks']['each_commanded_joint_tracks']);self.assertFalse(v['checks']['every_phase_tracks'])
    def test_upper_transfer_requires_no_fake_bend(self):
        for name in ('upper_left','upper_right'):
            s,m,lm,v=evaluate(name);self.assertIsNone(lm);self.assertTrue(v['passed'])
    def test_early_stop_is_failure(self):
        s,m,lm,v=evaluate(end=5.5);self.assertFalse(v['passed']);self.assertFalse(v['checks']['complete_duration'])
    def test_latched_fall_cannot_be_cleared_by_good_end(self):
        base={'checks':{'complete':True},'passed':True};v=ws.combine_verdict(base,None,{'fall_detected':True})
        self.assertFalse(v['passed']);self.assertTrue(base['passed'])
    def test_duplicate_measurement_requirement_rejected(self):
        with self.assertRaises(ValueError):ws.combine_verdict({'checks':{'same':True}},{'checks':{'same':False}},{'fall_detected':False})
    def test_all_groups_and_timesteps_required(self):
        plan=wr.plan_trials();rows=[{'label':p['label'],'completed':True,'motion_verdict':{'passed':True},'prefix_reproduction':{'passed':True}} for p in plan]
        self.assertTrue(ws.overall(rows,plan)['passed'])
        for i in range(len(rows)):
            changed=copy.deepcopy(rows);changed[i]['motion_verdict']['passed']=False
            self.assertFalse(ws.overall(changed,plan)['passed'])
        with self.assertRaises(ValueError):ws.overall(rows[:-1],plan)
    def test_one_failed_bend_regression_stops(self):
        plan=wr.plan_trials();rows=[{'label':p['label'],'completed':True,'motion_verdict':{'passed':True},'prefix_reproduction':{'passed':True}} for p in plan]
        rows[1]['prefix_reproduction']['passed']=False
        with self.assertRaises(ValueError):ws.overall(rows,plan)
    def test_whole_plan_fixed_no_search(self):
        plan=wr.plan_trials();self.assertEqual(len(plan),10);self.assertEqual(sum(round(p['duration_s']/p['timestep_s']) for p in plan),204000)
        self.assertEqual([p['group'] for p in plan].count('combined'),4)


class IntegrityTests(unittest.TestCase):
    def test_manifest_and_syntax(self):
        wc.package_check()
        for p in wc.HERE.rglob('*.py'):compile(p.read_bytes(),str(p),'exec')
    def test_exact_three_clock_updates(self):
        migration=wc.strict((wc.HERE/'migration.json').read_bytes());self.assertEqual(set(migration['files']),set(wc.REPLACEMENTS))
        # All non-clock mechanics/numerical source files retain their checkpoint digests.
        for rel in ('tools/mujoco_step49_r2/balance_math.py','tools/mujoco_step49_r2/bounded_lsq.py','tools/mujoco_step36/experiment.py'):
            cp=wc.strict((wc.HERE/'checkpoint.json').read_bytes());self.assertEqual(wc.digest((ROOT/rel).read_bytes()),cp['files'][rel])
    def test_no_second_integrator_or_external_force(self):
        for name in ('whole_study.py','whole_reference.py'):
            tree=ast.parse((wc.HERE/name).read_text());calls=[ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
            self.assertFalse(any(c.endswith(('.mj_step','.mj_step1','.mj_step2','.mj_resetData')) for c in calls))
        text=(wc.HERE/'whole_study.py').read_text();self.assertEqual(text.count('r.exp.run_trial('),1)
        self.assertIn('check_fall=False',text);self.assertNotIn('apply_controller(',text)
    def test_limits_and_feedback_profile_unchanged(self):
        prior=wc.load(ROOT,True).prior
        self.assertEqual(R.bm.PROFILE,prior['plan']['controller']);self.assertEqual(R.bm.SOLVER,prior['plan']['numerical_solver'])
        self.assertEqual(R.mm.NOMINAL_LIMITS,prior['plan']['original_joint_contact_limits'])
        self.assertEqual(R.lm.LIMITS,prior['plan']['lower_body_limits'])
    def test_duplicate_and_nonfinite_json(self):
        for s in ('{"a":1,"a":2}','{"a":NaN}'):
            with self.assertRaises(ValueError):wc.strict(s)
    def test_path_escape_and_symlink_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'link').symlink_to('/tmp')
            for rel in ('../x','/tmp/x','link/x'):
                with self.assertRaises(ValueError):wc.ordinary(root,rel)
    def test_create_only_report(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'report.json';wc.save_new(p,{'a':1});before=p.read_bytes()
            with self.assertRaises(FileExistsError):wc.save_new(p,{'a':2})
            self.assertEqual(p.read_bytes(),before)
    def test_no_overwrite_before_native_import(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'data/taken').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'Outputs exist'):ws.run(NS(project=str(root),output_name='taken'))
    def test_report_cannot_claim_training_qualification(self):
        plan=wr.plan_trials();rows=[{'label':p['label'],'completed':True,'motion_verdict':{'passed':True},'prefix_reproduction':{'passed':True}} for p in plan]
        o=ws.overall(rows,plan);self.assertFalse(o['impact_model_qualified']);self.assertFalse(o['approved_as_training_data']);self.assertFalse(o['automatic_promotion'])
    def test_complete_baseline_bytes_required(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'data/mujoco_step49_r2').mkdir(parents=True)
            trial={'label':'balance_bend_1000hz','completed':True,'motion_verdict':{'passed':True},'trace_file':'balance_bend_1000hz.jsonl.gz','trace_sha256':'0'*64}
            (root/'data/mujoco_step49_r2'/trial['trace_file']).write_bytes(gzip.compress(b'{}\n'))
            with self.assertRaisesRegex(ValueError,'recording changed'):ws.baseline_records(root,{'trials':[trial]}, {})


if __name__=='__main__':
    print('Constructed trajectories and source checks; NOT native Step50 dynamics.',flush=True)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ColdTests) if args.cold_only else unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    print('STEP50_CONTRACT_TESTS_PASS' if result.wasSuccessful() else 'STEP50_CONTRACT_TESTS_FAILED',flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)
