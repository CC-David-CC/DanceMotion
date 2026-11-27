#!/usr/bin/env python3
"""Constructed algebra/runner tests and cold binding. NOT native balance evidence."""
from __future__ import annotations
import argparse,ast,copy,gzip,hashlib,importlib.util,io,itertools,json,math,subprocess,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import redirect_stdout
import numpy as np
sys.dont_write_bytecode=True
from checkpoint import HERE,require,load,bind_runtime,strict,ordinary,digest,package_check
import balance_math as bm
from balance_policy import eligible_contacts,BalancePolicy
from balance_study import overall,ObservedPolicy
p=argparse.ArgumentParser();p.add_argument('--project',default='.');args,rest=p.parse_known_args();ROOT=Path(args.project).resolve()


def enumeration(H,g,lo,hi):
    """Tiny independent test oracle only (<=5 variables), never a runtime solver."""
    n=len(g);assert n<=5;best=None
    for status in itertools.product((-1,0,1),repeat=n):
        x=np.zeros(n);free=[i for i,s in enumerate(status) if s==0];fixed=[i for i,s in enumerate(status) if s!=0]
        for i in fixed:x[i]=lo[i] if status[i]<0 else hi[i]
        if free:x[free]=np.linalg.solve(H[np.ix_(free,free)],-g[free]-H[np.ix_(free,fixed)]@x[fixed])
        if np.any(x<lo-1e-8) or np.any(x>hi+1e-8):continue
        val=.5*x@H@x+g@x
        if best is None or val<best[0]:best=(val,x)
    assert best is not None
    return best[1]

class BoxDouble:
    @staticmethod
    def mju_boxQP(z,R,index,H,g,lo,hi):z[:]=enumeration(H,g,lo,hi);return len(z)

class AlgebraTests(unittest.TestCase):
    def test_force_rays_inside_circular_cone(self):
        R=bm.rays([0,0,1],.8);rng=np.random.default_rng(4)
        for _ in range(100):
            f=R@rng.uniform(0,100,4);self.assertGreater(f[2],0);self.assertLessEqual(np.linalg.norm(f[:2]),.8*f[2]+1e-10)
    def test_cone_rotation_covariance(self):
        n=np.array([.6,0,.8]);R=bm.rays(n,.4)
        for f in R.T:self.assertAlmostEqual(f@n,1);self.assertAlmostEqual(np.linalg.norm(f-(f@n)*n),.4)
    def test_invalid_cones_rejected(self):
        for n,mu in (([0,0,2],.8),([0,0,1],0),([0,0,1],True),([0,0,float('nan')],.8)):
            with self.assertRaises(ValueError):bm.rays(n,mu)
    def test_motor_matrix_has_no_root_actuation(self):
        b=[{'dof_address':6,'limit_Nm':20}];S,lim,dofs=bm.motor_matrix(7,b,list(range(6)))
        self.assertTrue(np.all(S[:6]==0));self.assertEqual(S[6,0],20)
    def test_duplicate_root_or_missing_channels_rejected(self):
        for b in ([{'dof_address':0,'limit_Nm':20}],[],[{'dof_address':6,'limit_Nm':20}]*2):
            with self.assertRaises(ValueError):bm.motor_matrix(7,b,list(range(6)))
    def test_negative_torque_limit_rejected(self):
        with self.assertRaises(ValueError):bm.motor_matrix(7,[{'dof_address':6,'limit_Nm':-1}],list(range(6)))
    def test_affine_dynamics_exact(self):
        rng=np.random.default_rng(2);Q=rng.normal(size=(7,7));M=Q.T@Q+np.eye(7);G=rng.normal(size=(7,3));h=rng.normal(size=7)
        B=np.linalg.solve(M,G);b=np.linalg.solve(M,-h);x=rng.normal(size=3)
        self.assertLess(np.max(np.abs(M@(B@x+b)+h-G@x)),1e-12)
    def test_no_contact_cannot_invent_weight_support(self):
        M=np.eye(7);G=np.zeros((7,1));G[6,0]=10.;b=np.array([0,0,-9.81,0,0,0,0])
        prob=bm.problem(G,b,[('com',np.eye(7)[[2]],np.array([0.]),1.,1.)],1,0)
        x,a,_=bm.solve_bounded(prob);self.assertEqual(a[2],-9.81)
    def test_bounded_solver_known_answer(self):
        prob=bm.problem(np.eye(3),np.zeros(3),[('task',np.eye(3),[2,-.3,.7],1.,1.)],2,1)
        x,a,_=bm.solve_bounded(prob)
        self.assertTrue(np.allclose(x,[1,-.3/1.001,.7/1.001],atol=1e-9))
    def test_torque_limit_inside_optimization_not_after_clipping(self):
        prob=bm.problem(np.eye(2),np.zeros(2),[('task',[[1,1]],[3],1,1)],2,0)
        x,_,_=bm.solve_bounded(prob);self.assertTrue(np.allclose(x,[1,1]))
    def test_negative_support_disallowed(self):
        prob=bm.problem(np.eye(2),np.zeros(2),[('task',np.eye(2),[.1,-20],1,1)],1,1)
        x,_,_=bm.solve_bounded(prob);self.assertEqual(x[1],0.)
    def test_kkt_wrong_solution_rejected(self):
        prob=bm.problem(np.eye(2),np.zeros(2),[('task',np.eye(2),[.4,.2],1,1)],1,1)
        with self.assertRaisesRegex(ValueError,'KKT'):bm.check_solution(prob,np.zeros(2))
    def test_outside_bound_rejected(self):
        prob=bm.problem(np.eye(2),np.zeros(2),[('task',np.eye(2),[.4,.2],1,1)],1,1)
        with self.assertRaisesRegex(ValueError,'bound'):bm.check_solution(prob,prob['solver_upper']+1)
    def test_failed_optimizer_rejected(self):
        from unittest.mock import patch
        from bounded_lsq import NumericalFailure
        prob=bm.problem(np.eye(1),np.zeros(1),[('a',[[1]],[0],1,1)],1,0)
        with patch('balance_math.solve_box_lsq',side_effect=NumericalFailure('factorization failed')):
            with self.assertRaisesRegex(NumericalFailure,'factorization failed'):
                bm.solve_bounded(prob)
    def test_scaling_preserves_objective(self):
        rng=np.random.default_rng(3)
        for _ in range(20):
            B=rng.normal(size=(4,3));b=rng.normal(size=4);target=rng.normal(size=4)
            prob=bm.problem(B,b,[('t',np.eye(4),target,2,1)],2,1)
            x,_,_=bm.solve_bounded(prob)
            expected=enumeration(prob['H'],prob['g'],prob['lower'],prob['upper'])
            self.assertLess(np.max(np.abs(x-expected)),1e-7)
    def test_nonfinite_problem_rejected(self):
        with self.assertRaises(ValueError):bm.problem([[float('nan')]],np.zeros(1),[('a',[[1]],[0],1,1)],1,0)
    def test_velocity_tracking_uses_desired_velocity(self):
        self.assertEqual(bm.add_feedback([0],[.1],[0],5)[0],1.)
    def test_torque_command_compensates_native_bias(self):
        b=[{'limit_Nm':20.,'dof_address':6,'kd_Nm_s_per_rad':3.}];v=np.zeros(7);v[6]=.5
        cmd=bm.actuator_commands([-7.],v,b);self.assertEqual(cmd[0]-3*.5,-7.)
    def test_motor_conversion_never_clips(self):
        with self.assertRaises(ValueError):bm.actuator_commands([21.],np.zeros(7),[{'limit_Nm':20.,'dof_address':6,'kd_Nm_s_per_rad':3.}])

class ContactTests(unittest.TestCase):
    def fixture(self,dist=0,addr=0,g1=0,g2=1):
        c=NS(geom1=g1,geom2=g2,efc_address=addr,dist=dist,pos=np.array([0.,0.,-.001]),frame=np.eye(3).ravel(),friction=[.8,.8])
        # MuJoCo contact first row is the normal. Horizontal plane normal is +Z.
        c.frame=np.array([[0,0,1],[1,0,0],[0,1,0]]).ravel()
        return NS(geom_bodyid=[0,1,2]),NS(ncon=1,contact=[c]),['floor','sole_left_test','surface_torso']
    def test_zero_force_touching_constraint_is_available(self):
        m,d,n=self.fixture();self.assertEqual(len(eligible_contacts(None,m,d,0,n)),1)
    def test_air_gap_and_inactive_do_not_supply_force(self):
        for dist,addr in ((.001,0),(0,-1)):
            m,d,n=self.fixture(dist,addr);self.assertEqual(eligible_contacts(None,m,d,0,n),[])
    def test_internal_contacts_excluded(self):
        m,d,n=self.fixture(g1=1,g2=2);self.assertEqual(eligible_contacts(None,m,d,0,n),[])
    def test_body_floor_contact_not_silently_ignored(self):
        m,d,n=self.fixture(g2=2);self.assertEqual(eligible_contacts(None,m,d,0,n)[0]['geometry'],'surface_torso')
    def test_geom_order_normal_sign(self):
        m,d,n=self.fixture(g1=1,g2=0);d.contact[0].frame=-d.contact[0].frame
        self.assertTrue(np.allclose(eligible_contacts(None,m,d,0,n)[0]['normal'],[0,0,1]))
    def test_duplicate_points_consolidated_conservatively(self):
        m,d,n=self.fixture();d.contact.append(copy.deepcopy(d.contact[0]));d.contact[1].friction=[.4,.4];d.ncon=2
        a=eligible_contacts(None,m,d,0,n);self.assertEqual(len(a),1);self.assertEqual(a[0]['mu'],.4);self.assertEqual(a[0]['indices'],[0,1])
    def test_removed_contact_not_retained_between_calls(self):
        m,d,n=self.fixture();eligible_contacts(None,m,d,0,n);d.ncon=0;self.assertEqual(eligible_contacts(None,m,d,0,n),[])
    def test_nonfinite_native_contact_rejected(self):
        m,d,n=self.fixture();d.contact[0].pos[0]=float('nan')
        with self.assertRaises(ValueError):eligible_contacts(None,m,d,0,n)

    def test_nonfinite_contact_distance_rejected(self):
        for value in (float('nan'),float('inf'),-float('inf')):
            m,d,n=self.fixture();d.contact[0].dist=value
            with self.assertRaisesRegex(ValueError,'distance'):eligible_contacts(None,m,d,0,n)


class PolicyArrayData:
    def __init__(self,m):
        self.qpos=np.array([0.,0.,1.,1.,0.,0.,0.,0.]);self.qvel=np.zeros(7);self.ctrl=np.zeros(1)
        self.qfrc_bias=np.array([0.,0.,58.86,0.,0.,0.,0.]);self.qfrc_passive=np.zeros(7)
        self.xipos=np.zeros((3,3));self.subtree_com=np.zeros((3,3));self.qacc=np.zeros(7)
        self.actuator_force=np.zeros(1);self.time=0.;self.ncon=0;self.contact=[]
class PolicyArrayEngine(BoxDouble):
    """Constant synthetic matrices: interface/algebra coverage, NOT body mechanics."""
    MjData=PolicyArrayData;mjtObj=NS(mjOBJ_GEOM=0)
    def __init__(self):self.M=np.diag([6.,6.,6.,1.,1.,1.,.5])
    def mj_name2id(self,*a):return 0
    def mj_id2name(self,m,kind,i):return ['floor','sole_left_test'][i]
    def mj_differentiatePos(self,m,e,dt,current,target):
        e[:]=0.;e[:3]=(target[:3]-current[:3])/dt;e[6]=(target[7]-current[7])/dt
    def mj_kinematics(self,m,d):
        d.xipos[:]=d.qpos[:3];d.xipos[:,1]+=.1*d.qpos[7]
    def mj_comPos(self,m,d):d.subtree_com[:]=d.xipos
    def mj_comVel(self,*a):pass
    def mj_jacSubtreeCom(self,m,d,J,b):J[:]=0.;J[:3,:3]=np.eye(3);J[1,6]=.1
    def mj_jacDot(self,m,d,D,unused,p,b):D[:]=0.
    def mj_jac(self,m,d,J,unused,p,b):
        J[:]=0.;J[:3,:3]=np.eye(3);J[1,3]=1.;J[1,6]=.1
    def mj_solveM(self,m,d,X,Y):X[:]=np.linalg.solve(self.M,Y.T).T
    def mj_mulM(self,m,d,out,a):out[:]=self.M@a

class PolicyBoundaryTests(unittest.TestCase):
    def fixture(self,touch=True):
        mj=PolicyArrayEngine();m=NS(nq=8,nv=7,nu=1,nbody=3,ngeom=2,body_mass=np.array([0.,5.,1.]),geom_bodyid=[0,2],opt=NS(timestep=.001,gravity=np.array([0.,0.,-9.81])))
        d=mj.MjData(m);mj.mj_kinematics(m,d);mj.mj_comPos(m,d)
        if touch:
            d.ncon=1;d.contact=[NS(geom1=0,geom2=1,efc_address=0,dist=-.0001,pos=np.array([0.,0.,-.00005]),frame=np.array([[0,0,1],[1,0,0],[0,1,0]]),friction=[.8,.8])]
        bindings=[{'actuator_id':0,'dof_address':6,'limit_Nm':20.,'kd_Nm_s_per_rad':2.}]
        q=d.qpos.copy()
        ref=lambda t:q.copy()
        def derivative(mj,np,m,ref,t):return ref(t),np.zeros(7),np.zeros(7)
        stream=io.BytesIO();ctl=BalancePolicy(mj,m,{'pelvis':{'body_id':1,'qpos_address':0}},NS(root='pelvis'),ref,bindings,list(range(6)),derivative,0.,stream)
        return mj,m,d,bindings,ref,ctl,stream
    def measure(self,d,ctl,b):
        d.actuator_force[0]=d.ctrl[0]-b[0]['kd_Nm_s_per_rad']*d.qvel[6]
        ctl.observe(d,np.array([0.,0.,58.86]))
    def test_full_policy_call_only_writes_commands(self):
        mj,m,d,b,ref,ctl,stream=self.fixture();d.qvel[6]=.02
        state=(d.qpos.copy(),d.qvel.copy(),d.time)
        ctl(mj,np,m,d,ref(0),b)
        self.assertTrue(np.array_equal(state[0],d.qpos) and np.array_equal(state[1],d.qvel) and state[2]==d.time)
        self.assertEqual(len(ctl.pending['contact_proposals']),1)
        self.assertLess(ctl.pending['equation_residual_max_N_or_Nm'],1e-8)
        self.measure(d,ctl,b);self.assertEqual(ctl.calls,1)
        self.assertTrue(stream.getvalue());self.assertLessEqual(ctl.summary()['maximum_motor_limit_fraction'],1+1e-9)
    def test_airborne_full_policy_does_not_invent_support(self):
        mj,m,d,b,ref,ctl,stream=self.fixture(False);ctl(mj,np,m,d,ref(0),b)
        self.assertEqual(ctl.pending['contact_proposals'],[])
        self.assertAlmostEqual(ctl.pending['predicted_qacc'][2],-9.81)
        self.measure(d,ctl,b)
    def test_actual_backward_motion_changes_full_policy_command(self):
        commands=[]
        for speed in (0.,-.05):
            mj,m,d,b,ref,ctl,stream=self.fixture();d.qvel[1]=speed
            ctl(mj,np,m,d,ref(0),b);commands.append(d.ctrl[0])
        self.assertGreater(abs(commands[0]-commands[1]),1e-5)
    def test_policy_cannot_skip_observation_or_change_clock(self):
        mj,m,d,b,ref,ctl,stream=self.fixture();ctl(mj,np,m,d,ref(0),b)
        with self.assertRaisesRegex(ValueError,'not observed'):ctl(mj,np,m,d,ref(0),b)
        self.measure(d,ctl,b)
        with self.assertRaisesRegex(ValueError,'clock'):ctl(mj,np,m,d,ref(0),b)
    def test_actual_motor_output_corruption_rejected(self):
        mj,m,d,b,ref,ctl,stream=self.fixture();ctl(mj,np,m,d,ref(0),b);d.actuator_force[0]=1e4
        with self.assertRaisesRegex(ValueError,'motor output'):ctl.observe(d,[0,0,0])
    def test_reference_change_rejected(self):
        mj,m,d,b,ref,ctl,stream=self.fixture();bad=ref(0);bad[-1]+=.01
        with self.assertRaisesRegex(ValueError,'reference mismatch'):ctl(mj,np,m,d,bad,b)


class OptionalComparisonTests(unittest.TestCase):
    def fixture(self,prefix=None):
        r=bind_runtime(ROOT)
        spec=importlib.util.spec_from_file_location('new_fall_observer_for_tests',HERE/'payload/fall_observer.py')
        fo=importlib.util.module_from_spec(spec);spec.loader.exec_module(fo)
        mj,m,d,b,ref,ctl,stream=PolicyBoundaryTests().fixture(False)
        m.jnt_dofadr=np.array([0]);m.geom_type=np.array([0,6]);m.geom_pos=np.zeros((2,3));m.geom_quat=np.tile([1.,0.,0.,0.],(2,1));mj.mjtGeom=NS(mjGEOM_PLANE=0)
        d.xpos=d.xipos.copy();d.xmat=np.tile(np.eye(3).ravel(),(3,1));d.subtree_linvel=np.zeros((3,3))
        class EmptyObserver:
            model=m;floor_id=0;names=['floor','sole_left_test'];states=0
            def measure(self,d,threshold):
                self.states+=1
                return {'floor_force_world_N':np.zeros(3),'active_floor_contacts':0}
            def summary(self):return {'states_checked':self.states}
        stream=io.BytesIO();obs=fo.FallObserver(EmptyObserver(),mj,np,{'pelvis':{'body_id':1,'joint_id':0}},'pelvis',ref,prefix,r.control.CRITERIA,1.,stream)
        return obs,d,stream
    def test_new_trial_records_without_old_trajectory(self):
        obs,d,stream=self.fixture()
        for i in range(3):d.time=i*.001;obs.measure(d,1.)
        rows=[json.loads(s) for s in stream.getvalue().splitlines()]
        self.assertEqual(len(rows),3);self.assertEqual(obs.states,3);self.assertEqual([r['integration_index'] for r in rows],[0,1,2])
    def test_supplied_bad_comparison_still_stops(self):
        class Bad:
            rows=[{}]
            def check(self,*a):raise ValueError('deliberate mismatched prefix')
        obs,d,_=self.fixture(Bad())
        with self.assertRaisesRegex(ValueError,'mismatched prefix'):obs.measure(d,1.)

class SourceTests(unittest.TestCase):
    def test_package_manifest_and_compile(self):
        package_check()
        for p in HERE.rglob('*.py'):compile(p.read_bytes(),str(p),'exec')
    def test_one_physics_loop_and_no_external_support(self):
        for name in ('balance_study.py','balance_policy.py','balance_math.py','native_probe.py'):
            tree=ast.parse((HERE/name).read_text());calls=[ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
            self.assertFalse(any(c.endswith(('.mj_step','.mj_step1','.mj_step2','.mj_resetData')) for c in calls))
        policy=ast.parse((HERE/'balance_policy.py').read_text())
        live=[]
        for n in ast.walk(policy):
            if isinstance(n,(ast.Assign,ast.AugAssign,ast.AnnAssign)):
                for target in (n.targets if isinstance(n,ast.Assign) else [n.target]):
                    if ast.unparse(target).startswith('data.'):live.append(ast.unparse(target))
        self.assertEqual(live,["data.ctrl[ch['actuator_id']]"])
    def test_only_two_declared_replacements(self):
        rev=strict((HERE/'revision.json').read_bytes())
        self.assertEqual(set(rev['files']),{'tools/mujoco_step36/experiment.py','tools/mujoco_step47_r2/fall_observer.py'})
    def test_runner_only_generalizes_controller_boundary(self):
        import difflib
        old=(ROOT/'tools/mujoco_step36/experiment.py').read_text()
        new=(HERE/'payload/experiment.py').read_text()
        self.assertIn('control_policy=None',new);self.assertIn('error = command(',new)
        self.assertEqual(new.count('mj.mj_step(model, data)'),1)
        self.assertIn("'Control policy returned incorrect tracking errors'",new)
    def test_cold_binding_no_native_engine_import(self):
        code='''import sys\nfrom pathlib import Path\nsys.path.insert(0,sys.argv[1])\nclass NoNative:\n def find_spec(self,name,*args):\n  if name=="mujoco" or name.startswith("mujoco."):raise AssertionError("native import in cold binding")\nsys.meta_path.insert(0,NoNative())\nfrom checkpoint import bind_runtime\nr=bind_runtime(Path(sys.argv[2]))\nassert r.exp.run_trial and r.lr.recipe()["duration_s"]==12\nassert "mujoco" not in sys.modules\n'''
        a=subprocess.run([sys.executable,'-I','-B','-c',code,str(HERE),str(ROOT)],capture_output=True,text=True)
        self.assertEqual(a.returncode,0,a.stderr)
    def test_foreign_module_rejected(self):
        code='''import sys\nfrom pathlib import Path\nfrom types import SimpleNamespace\nsys.path.insert(0,sys.argv[1])\nfrom checkpoint import bind_runtime\nsys.modules["joint_timeline"]=SimpleNamespace(__file__="/tmp/foreign.py")\ntry:bind_runtime(Path(sys.argv[2]))\nexcept ValueError as e:assert "Foreign module" in str(e)\nelse:raise AssertionError("foreign module accepted")\n'''
        a=subprocess.run([sys.executable,'-I','-B','-c',code,str(HERE),str(ROOT)],capture_output=True,text=True)
        self.assertEqual(a.returncode,0,a.stderr)
    def test_bound_reference_unchanged(self):
        r=bind_runtime(ROOT);prior=strict((ROOT/'data/mujoco_step46/report.json').read_bytes())
        self.assertEqual(r.lr.recipe(),prior['plan']['references']['bend_rise'])
    def test_checkpoint_checks_real_receipt(self):
        rev=strict((HERE/'revision.json').read_bytes());sha=digest((ROOT/'tools/mujoco_step36/experiment.py').read_bytes())
        self.assertEqual(load(ROOT,sha==rev['files']['tools/mujoco_step36/experiment.py']['after']).prior['support_status'],'SAMPLED_REFERENCE_SUPPORT_WITNESSES_FOUND')
    def test_duplicate_nonfinite_json(self):
        for x in ('{"a":1,"a":2}','{"a":NaN}'):
            with self.assertRaises(ValueError):strict(x)
    def test_path_escape_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'link').symlink_to('/tmp')
            for p in ('../escape','/absolute','link/file'):
                with self.assertRaises(ValueError):ordinary(root,p)
    def test_both_candidates_required(self):
        rows=[{'label':n,'completed':True,'motion_verdict':{'passed':i>=2},'prefix_reproduction':{'passed':True}} for i,(n,*_) in enumerate(__import__('balance_study').TRIALS)]
        self.assertTrue(overall(rows)['passed']);rows[3]['motion_verdict']['passed']=False;self.assertFalse(overall(rows)['passed'])
        with self.assertRaises(ValueError):overall(rows[:3])
    def test_old_failure_not_relabelled(self):
        rows=[{'label':n,'completed':True,'motion_verdict':{'passed':i>=2},'prefix_reproduction':{'passed':True}} for i,(n,*_) in enumerate(__import__('balance_study').TRIALS)]
        self.assertTrue(overall(rows)['old_failure_preserved']);self.assertFalse(overall(rows)['approved_as_training_data'])

# Minimal actual-runner fixtures. The engine intentionally performs no physical
# mechanics; tests exercise command injection, logging and guards ONLY.
class FakeData:
    def __init__(self,m):
        self.qpos=np.array([0.,0.,.971,1.,0.,0.,0.,0.]);self.qvel=np.zeros(7);self.ctrl=np.zeros(1)
        for k in ('qfrc_bias','qfrc_actuator','qfrc_applied','qacc'):setattr(self,k,np.zeros(7))
        self.xfrc_applied=np.zeros((6,6));self.actuator_force=np.zeros(1);self.actuator_velocity=np.zeros(1)
        self.time=0.;self.ncon=0;self.warning=[NS(number=0)];self.xpos=np.zeros((6,3));self.xmat=np.tile(np.eye(3).ravel(),(6,1))
        self.subtree_com=np.zeros((6,3));self.subtree_linvel=np.zeros((6,3))
class FakeEngine:
    mjtDisableBit=NS(mjDSBL_ACTUATION=1<<11);mjtObj=NS(mjOBJ_GEOM=0);mjtWarning=NS(mjNWARNING=1);mjtJoint=NS(mjJNT_FREE=0,mjJNT_BALL=1);MjData=FakeData
    def __init__(self,fall=False):self.fall=fall
    def mj_name2id(self,*a):return 0
    def mj_forward(self,m,d):
        d.xpos[1]=d.qpos[:3];d.subtree_com[1]=d.qpos[:3];d.actuator_velocity[0]=d.qvel[6]
        d.actuator_force[0]=min(5.,max(-5.,d.ctrl[0]-2*d.qvel[6]));d.qfrc_actuator[6]=d.actuator_force[0]
    def mj_subtreeVel(self,*a):pass
    def mj_differentiatePos(self,m,error,dt,current,target):error[:]=0.;error[6]=(target[7]-current[7])/dt
    def mj_step(self,m,d):
        d.time+=m.opt.timestep
        if self.fall:d.qpos[2]=.5
class DummyObserver:
    def __init__(self,m):self.model=m;self.states=0
    def measure(self,d,t):
        self.states+=1
        return {'floor_force_world_N':np.array([0.,0.,686.7]),'minimum_floor_contact_distance_m':-.002,'active_floor_contacts':1,'nonsole_floor_support':False,'self_contacts':[],'self_gap_capped_m':.006,'self_gap_pair':None}
    def summary(self):return {'states_checked':self.states,'minimum_gap_capped_m':.006}

class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r=bind_runtime(ROOT)
        spec=importlib.util.spec_from_file_location('candidate_runner_for_tests',HERE/'payload/experiment.py');cls.exp=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.exp)
    def call(self,out,ctl=None,fall=False,stop=False):
        m=NS(nq=8,nv=7,njnt=2,jnt_type=[0,3],jnt_qposadr=[0,7],opt=NS(timestep=.001,gravity=np.array([0.,0.,-9.81]),disableflags=0),body_mass=np.array([0.,70.]))
        mapping={n:{'body_id':i+1,'qpos_address':None,'kind':'fixed'} for i,n in enumerate(['pelvis','left_ankle','left_mtp','right_ankle','right_mtp'])};mapping['pelvis']={'body_id':1,'qpos_address':0,'kind':'free'}
        profile={n:{'type':'fixed'} for n in mapping};profile['pelvis']={'type':'free'}
        rig=NS(root='pelvis',forward=lambda *a:({},{}));pp=NS(encode_qpos=lambda *a:[0,0,.971,1,0,0,0,0],canonical_from_qpos=lambda *a:{'local_rotations':{},'root_position':[0,0,.971]})
        def save(p,v):
            with p.open('x') as f:json.dump(v,f,allow_nan=False)
        bridge=NS(compare_world=lambda *a:None,read_world=lambda *a:({},{}),digest=lambda b:hashlib.sha256(b).hexdigest(),save_json_new=save)
        bindings=[{'name':'test','joint':'test','actuator_id':0,'dof_address':6,'kp_Nm_per_rad':10.,'kd_Nm_s_per_rad':2.,'limit_Nm':5.}]
        with redirect_stdout(io.StringIO()):return self.exp.run_trial(FakeEngine(fall),np,m,mapping,rig,profile,pp,None,bridge,bindings,list(range(6)),{'id':'test'},lambda t:[0,0,.971,1,0,0,0,t],'trial',.004,True,Path(out),check_fall=stop,contact_observer=DummyObserver(m),control_policy=ctl)
    def test_default_and_explicit_old_policy_identical(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            x=self.call(a);y=self.call(b,self.r.control.apply_controller)
            self.assertEqual(gzip.decompress((Path(a)/x['trace_file']).read_bytes()),gzip.decompress((Path(b)/y['trace_file']).read_bytes()))
    def test_policy_only_changes_command_not_target(self):
        def c(mj,np,m,d,target,b):
            error=np.zeros(m.nv);mj.mj_differentiatePos(m,error,1,d.qpos,target);d.ctrl[0]=2;return error
        with tempfile.TemporaryDirectory() as td:
            result=self.call(td,c);rows=[json.loads(x) for x in gzip.decompress((Path(td)/result['trace_file']).read_bytes()).splitlines()]
            self.assertTrue(all(x['ctrl']==[2.] and x['qpos'][7]==0 for x in rows));self.assertEqual(rows[-1]['target_qpos'][7],.004)
    def test_incorrect_policy_error_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError,'incorrect tracking'):self.call(td,lambda *a:np.ones(7))
    def test_pose_mutating_policy_rejected(self):
        def c(mj,np,m,d,target,b):
            d.qpos[2]+=.01;return self.r.control.apply_controller(mj,np,m,d,target,b)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError,'changed the physical state'):self.call(td,c)
    def test_external_force_policy_rejected(self):
        def c(mj,np,m,d,target,b):
            d.qfrc_applied[0]=1;return self.r.control.apply_controller(mj,np,m,d,target,b)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError,'External force'):self.call(td,c)
    def test_fall_recording_fixed_horizon_retained(self):
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
            stop=self.call(a,fall=True,stop=True);full=self.call(b,fall=True,stop=False)
            self.assertFalse(stop['completed']);self.assertTrue(full['completed']);self.assertEqual(full['integration_steps'],4)
    def test_existing_trace_not_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            r=self.call(td);path=Path(td)/r['trace_file'];raw=path.read_bytes()
            with self.assertRaises(FileExistsError):self.call(td)
            self.assertEqual(raw,path.read_bytes())

if __name__=='__main__':
    print('Constructed algebra/engine tests and real module binding; NOT native closed-loop evidence.',flush=True)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    print('STEP49_CONTRACT_TESTS_PASS' if result.wasSuccessful() else 'STEP49_CONTRACT_TESTS_FAILED',flush=True)
    raise SystemExit(0 if result.wasSuccessful() else 1)
