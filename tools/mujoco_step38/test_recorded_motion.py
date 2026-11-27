#!/usr/bin/env python3
"""Artificial trace + shared-loop orchestration tests. No physical engine."""
import argparse, copy, gzip, hashlib, importlib, io, json, math, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import redirect_stdout
import numpy as np
sys.dont_write_bytecode=True
import test_moving_reference as base
import experiment as exp
import arm_reference as ref
import motion_measurements as metrics
from kinematics import multiply
def conjugate(q):return [q[0],-q[1],-q[2],-q[3]]

class PoseMathDouble:
    """Independent quaternion log for test data only, not a dynamics substitute."""
    @staticmethod
    def mj_differentiatePos(model,error,dt,current,target):
        error[:]=0.;dof=0
        for name in base.RIG.order:
            kind=base.PROFILE[name]['type'];a=base.MAPPING[name]['qpos_address']
            if kind=='fixed':continue
            if kind=='free':dof+=6;continue
            if kind=='hinge':error[dof]=(target[a]-current[a])/dt;dof+=1
            else:
                q=np.array(multiply(conjugate(current[a:a+4]),target[a:a+4]))
                if q[0]<0:q=-q
                n=float(np.linalg.norm(q[1:]));error[dof:dof+3]=(2*math.atan2(n,float(q[0]))/n/dt)*q[1:] if n else 0.
                dof+=3


def artificial_trace(out,stationary=False,corrupt=False):
    path=out/'artificial.jsonl.gz';rows=[]
    for i in range(1201):
        t=i/100.;target=np.asarray(base.REFERENCE(t));actual=np.asarray(base.REFERENCE(0.) if stationary else target)
        e=np.empty(base.MODEL.nv);PoseMathDouble.mj_differentiatePos(base.MODEL,e,1.,actual,target)
        rms,maximum=base.control.joint_error_metrics(e,base.BINDINGS)
        rows.append({'time_seconds':t,'qpos':actual.tolist(),'target_qpos':target.tolist(),
            'joint_max_error_rad':maximum,'joint_rms_error_rad':rms,'root_tilt_deg':0.,
            'pelvis_z_m':.970,'saturated_channels':0,'active_floor_contacts':4})
    if corrupt:rows[200]['target_qpos'][0]+=.001
    raw=gzip.compress(('\n'.join(json.dumps(r) for r in rows)+'\n').encode())
    path.write_bytes(raw)
    summary,_,ind=base.good()
    summary.update(trace_file=path.name,trace_sha256=hashlib.sha256(raw).hexdigest(),
                   trace_samples=1201,integration_steps=1200,timestep_s=.01)
    return summary,ind


class RecordedMetricTests(unittest.TestCase):
 def run_analysis(self,out,summary):
  return metrics.analyze_recording(PoseMathDouble,np,base.MODEL,out,summary,base.REFERENCE,
                                  base.BINDINGS,base.MAPPING,base.BRIDGE)
 def test_ideal_synthetic_trace_passes(self):
  with tempfile.TemporaryDirectory() as td:
   out=Path(td);s,i=artificial_trace(out);m=self.run_analysis(out,s)
   self.assertEqual(m['samples_recomputed'],1201);self.assertTrue(metrics.moving_verdict(s,m,i)['passed'])
 def test_static_synthetic_trace_does_not_pass(self):
  with tempfile.TemporaryDirectory() as td:
   out=Path(td);s,i=artificial_trace(out,stationary=True);m=self.run_analysis(out,s)
   v=metrics.moving_verdict(s,m,i);self.assertFalse(v['passed']);self.assertIn('each_joint_moves',v['failed_checks'])
 def test_changed_declared_target_rejected(self):
  with tempfile.TemporaryDirectory() as td:
   out=Path(td);s,_=artificial_trace(out,corrupt=True)
   with self.assertRaisesRegex(ValueError,'Recorded target'):self.run_analysis(out,s)
 def test_missing_joint_metrics_rejected(self):
  s,m,i=base.good();m['active_per_joint_rms_deg'].pop('left_shoulder')
  with self.assertRaisesRegex(ValueError,'joint metrics'):metrics.moving_verdict(s,m,i)
 def test_trace_digest_corruption_rejected(self):
  with tempfile.TemporaryDirectory() as td:
   out=Path(td);s,_=artificial_trace(out);(out/s['trace_file']).write_bytes(b'bad')
   with self.assertRaisesRegex(ValueError,'digest'):self.run_analysis(out,s)


class DummyData:
 def __init__(self,m):
  self.qpos=np.array([0.,0.,.971,1.,0.,0.,0.,0.]);self.qvel=np.zeros(7);self.ctrl=np.zeros(1);self.qfrc_bias=np.zeros(7)
  self.qfrc_actuator=np.zeros(7);self.qfrc_applied=np.zeros(7);self.xfrc_applied=np.zeros((6,6))
  self.actuator_force=np.zeros(1);self.actuator_velocity=np.zeros(1);self.qacc=np.zeros(7)
  self.time=0.;self.ncon=0;self.warning=[NS(number=0)]
  self.xpos=np.zeros((6,3));self.xmat=np.tile(np.eye(3).ravel(),(6,1))
  self.subtree_com=np.zeros((6,3));self.subtree_linvel=np.zeros((6,3))

class DummyEngine:
 mjtDisableBit=NS(mjDSBL_ACTUATION=1<<11);mjtObj=NS(mjOBJ_GEOM=0);mjtWarning=NS(mjNWARNING=1)
 mjtJoint=NS(mjJNT_FREE=0,mjJNT_BALL=1);MjData=DummyData
 def __init__(self,fall=False,force=False,mutate=False):self.fall=fall;self.force=force;self.mutate=mutate
 def mj_forward(self,m,d):
  if self.mutate:d.qpos[2]+=.001
  d.xpos[1]=d.qpos[:3];d.subtree_com[1]=d.qpos[:3]
  d.actuator_velocity[0]=d.qvel[6]
  d.actuator_force[0]=min(5.,max(-5.,d.ctrl[0]-2.*d.qvel[6]));d.qfrc_actuator[6]=d.actuator_force[0]
 def mj_subtreeVel(self,m,d):pass
 def mj_name2id(self,*args):return 0
 def mj_differentiatePos(self,m,error,dt,current,target):error[:]=0.;error[6]=(target[7]-current[7])/dt
 def mj_step(self,m,d):
  d.time+=m.opt.timestep
  if self.fall:d.qpos[2]=.5
  if self.force:d.qfrc_applied[0]=1.

class DummyObserver:
 def __init__(self,model):self.model=model;self.states=0
 def measure(self,d,threshold):
  self.states+=1
  return {'floor_force_world_N':np.array([0.,0.,686.7]),'minimum_floor_contact_distance_m':-.002,
          'active_floor_contacts':1,'nonsole_floor_support':False,'self_contacts':[],
          'self_gap_capped_m':.006,'self_gap_pair':None}
 def summary(self):return {'states_checked':self.states,'minimum_gap_capped_m':.006}

class RunnerFlowTests(unittest.TestCase):
 def fixtures(self):
  m=NS(nq=8,nv=7,njnt=2,jnt_type=[0,3],jnt_qposadr=[0,7],opt=NS(timestep=.001,gravity=np.array([0.,0.,-9.81]),disableflags=0),body_mass=np.array([0.,70.]))
  mapping={n:{'body_id':i+1,'qpos_address':None,'kind':'fixed'} for i,n in enumerate(['pelvis','left_ankle','left_mtp','right_ankle','right_mtp'])}
  mapping['pelvis']={'body_id':1,'qpos_address':0,'kind':'free'}
  profile={n:{'type':'fixed'} for n in mapping};profile['pelvis']={'type':'free'}
  rig=NS(root='pelvis',forward=lambda *a:({},{}))
  pp=NS(encode_qpos=lambda *a:[0,0,.971,1,0,0,0,0],canonical_from_qpos=lambda *a:{'local_rotations':{},'root_position':[0,0,.971]})
  def save(p,v):
   with p.open('x') as f:json.dump(v,f,allow_nan=False)
  bridge=NS(compare_world=lambda *a:None,read_world=lambda *a:({},{}),digest=lambda b:hashlib.sha256(b).hexdigest(),save_json_new=save)
  binding=[{'name':'test_motor','joint':'test','actuator_id':0,'dof_address':6,'kp_Nm_per_rad':10.,'kd_Nm_s_per_rad':2.,'limit_Nm':5.}]
  return m,mapping,rig,profile,pp,None,bridge,binding
 def call(self,mj,out,duration=.003,curve=None):
  m,mp,rig,profile,pp,gr,b,bindings=self.fixtures();target=curve if curve is not None else np.array([0.,0.,.971,1.,0.,0.,0.,0.])
  with redirect_stdout(io.StringIO()):
   return exp.run_trial(mj,np,m,mp,rig,profile,pp,gr,b,bindings,list(range(6)),{'id':'test'},target,'double',duration,True,Path(out),contact_observer=DummyObserver(m))
 def test_targets_recorded_while_actual_pose_not_overwritten(self):
  def curve(t):return [0.,0.,.971,1.,0.,0.,0.,t]
  with tempfile.TemporaryDirectory() as td:
   r=self.call(DummyEngine(),td,curve=curve)
   rows=[json.loads(x) for x in gzip.decompress((Path(td)/r['trace_file']).read_bytes()).splitlines()]
   self.assertTrue(r['completed']);self.assertEqual([x['target_qpos'][7] for x in rows],[0.,.001,.002,.003])
   self.assertTrue(all(x['qpos'][7]==0 for x in rows));self.assertGreater(rows[-1]['ctrl'][0],0.)
 def test_constant_and_constant_callable_equal_states(self):
  with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b:
   r1=self.call(DummyEngine(),a);r2=self.call(DummyEngine(),b,curve=lambda t:[0.,0.,.971,1.,0.,0.,0.,0.])
   self.assertEqual(gzip.decompress((Path(a)/r1['trace_file']).read_bytes()),gzip.decompress((Path(b)/r2['trace_file']).read_bytes()))
 def test_early_fall_records_endpoint(self):
  with tempfile.TemporaryDirectory() as td:
   r=self.call(DummyEngine(fall=True),td,4.);self.assertFalse(r['completed']);self.assertFalse(r['posture_hold']['passed'])
   self.assertEqual(r['canonical_samples'],2)
 def test_external_force_rejected_and_partial_preserved(self):
  with tempfile.TemporaryDirectory() as td:
   with self.assertRaisesRegex(ValueError,'External force'):self.call(DummyEngine(force=True),td)
   self.assertTrue((Path(td)/'double.jsonl.gz').exists());self.assertFalse((Path(td)/'double_summary.json').exists())
 def test_state_mutation_rejected(self):
  with tempfile.TemporaryDirectory() as td:
   with self.assertRaisesRegex(ValueError,'changed the physical state'):self.call(DummyEngine(mutate=True),td)
 def test_existing_trace_unchanged_on_conflict(self):
  with tempfile.TemporaryDirectory() as td:
   r=self.call(DummyEngine(),td);p=Path(td)/r['trace_file'];old=p.read_bytes()
   with self.assertRaises(FileExistsError):self.call(DummyEngine(),td)
   self.assertEqual(p.read_bytes(),old)

if __name__=='__main__':unittest.main(argv=[sys.argv[0]],verbosity=2)
