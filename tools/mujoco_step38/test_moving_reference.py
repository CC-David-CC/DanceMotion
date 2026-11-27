#!/usr/bin/env python3
"""Contract and artificial-array tests. No native MuJoCo model or simulation."""
from __future__ import annotations
import argparse, ast, copy, gzip, importlib, io, json, math, shutil, sys, tempfile, unittest
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--runner-dir')
a,_=p.parse_known_args();ROOT=Path(a.project).resolve()
RUNNER=Path(a.runner_dir).resolve() if a.runner_dir else ROOT/'tools/mujoco_step36'
sys.path.insert(0,str(RUNNER))
import experiment as exp, posture_control as control, replay
from bind_existing import bind, accepted_inputs
import arm_reference as ref
import moving_target_study as study
import motion_measurements as metrics
BRIDGE,RIG,PP,GROUND,VALIDATE,SNAPSHOTS=bind(ROOT)
CLIP,RECEIPT,BASE_XML,PROFILE,GEOMS,MASS=accepted_inputs(ROOT,BRIDGE,RIG,PP,GROUND,VALIDATE,SNAPSHOTS)
sys.path.insert(0,str(ROOT/'tools/mujoco_step37'))
import collision_policy, upper_phrase as upper, surface_geometry as surface
POLICY=collision_policy.build_policy(RIG,PROFILE,GEOMS,surface.body_capsules(RIG),PP.proxy_world_points)
MAPPING={};jtypes=[];jadr=[];q=0;jid=0;dof=0;BINDINGS=[]
for i,name in enumerate(RIG.order):
 kind=PROFILE[name]['type'];width={'free':7,'ball':4,'hinge':1,'fixed':0}[kind]
 MAPPING[name]={'body_id':i+1,'joint_id':jid if width else -1,'qpos_address':q if width else None,'qpos_width':width,'kind':kind}
 if width:
  jtypes.append({'free':0,'ball':1,'hinge':3}[kind]);jadr.append(q);jid+=1
  if kind!='free':
   for axis in range(3 if kind=='ball' else 1):BINDINGS.append({'joint':name,'dof_address':dof+axis})
  dof+={'free':6,'ball':3,'hinge':1}[kind]
 q+=width
MODEL=NS(nq=q,nv=dof,njnt=jid,jnt_type=np.array(jtypes),jnt_qposadr=np.array(jadr))
ENGINE=NS(mjtJoint=NS(mjJNT_FREE=0,mjJNT_BALL=1))
NEUTRAL=copy.deepcopy(CLIP['frames'][0]['people'][0]);NEUTRAL['root_position'][:2]=[0.,0.];NEUTRAL['root_position'][2]=.971
REFERENCE=ref.ArmReference(RIG,PROFILE,MAPPING,PP,MODEL.nq,NEUTRAL)

class ReferenceTests(unittest.TestCase):
 def test_knots_and_endpoints(self):
  for t,l,e in ref.KNOTS:self.assertEqual(ref.angles(t),(l,e))
  self.assertEqual(ref.angles(14.),(0.,0.))
 def test_clock_not_frame_number(self):
  for i in range(1201):
   t=i*.01;self.assertEqual(ref.angles(t),ref.angles(t))
  self.assertAlmostEqual(ref.angles(2.)[1],15.)
 def test_c2_scalar_joins(self):
  h=1e-4
  for t,_,_ in ref.KNOTS[1:-1]:
   for axis in (0,1):
    a,b,c=ref.angles(t-h)[axis],ref.angles(t)[axis],ref.angles(t+h)[axis]
    self.assertLess(abs((c-a)/(2*h)),1e-4);self.assertLess(abs((c-2*b+a)/h**2),.02)
 def test_speed_bounds(self):
  h=.001
  for i in range(12000):
   before,after=ref.angles(i*h),ref.angles((i+1)*h)
   for k,limit in enumerate((18.75,28.125)):self.assertLessEqual(abs(after[k]-before[k])/h,limit+1e-6)
 def test_invalid_clock(self):
  for t in (-1,math.nan,math.inf,True,'1'):
   with self.assertRaises(ValueError):ref.angles(t)
 def test_only_four_joint_targets_change(self):
  for t in (0.,2.,4.,5.5,7.,9.,12.):
   state=ref.person_at(NEUTRAL,t)
   self.assertEqual(state['root_position'],NEUTRAL['root_position'])
   for name,q in NEUTRAL['local_rotations'].items():
    if name not in ref.MOVING_JOINTS:self.assertEqual(state['local_rotations'][name],q)
 def test_canonical_quaternions_and_symmetry(self):
  state=ref.person_at(NEUTRAL,5.5)
  pos,_=RIG.forward(state['local_rotations'],state['root_position'])
  for name in ('shoulder','elbow','wrist','palm'):
   l,r=pos['left_'+name],pos['right_'+name]
   self.assertAlmostEqual(l[0],-r[0]);self.assertAlmostEqual(l[1],r[1]);self.assertAlmostEqual(l[2],r[2])
  for quat in state['local_rotations'].values():self.assertAlmostEqual(math.hypot(*quat),1.)
 def test_reference_does_not_mutate_inputs(self):
  before=copy.deepcopy((NEUTRAL,PROFILE,MAPPING));a=REFERENCE(2.);a[0]=99
  self.assertNotEqual(REFERENCE(2.)[0],99);self.assertEqual(before,(NEUTRAL,PROFILE,MAPPING))
 def test_named_map_not_iteration_order(self):
  r=ref.ArmReference(RIG,PROFILE,dict(reversed(list(MAPPING.items()))),PP,MODEL.nq,NEUTRAL)
  self.assertEqual(r(4.),REFERENCE(4.))
 def test_incompatible_elbow_axis_rejected(self):
  profile=copy.deepcopy(PROFILE);profile['left_elbow']['axis']=[1.,0.,0.]
  with self.assertRaises(ValueError):ref.ArmReference(RIG,profile,MAPPING,PP,MODEL.nq,NEUTRAL)
 def test_sampled_reference_geometry(self):
  result=ref.reference_geometry(NEUTRAL,RIG,PROFILE,PP,GEOMS,upper,surface,POLICY)
  self.assertGreater(result['minimum_enabled_capsule_gap_m'],.006)
  self.assertEqual(result['maximum_lower_joint_displacement_m'],0.)
 def test_factories_no_shared_mutable_state(self):
  spec=ref.specification();spec['knots'][0][0]=99
  self.assertEqual(ref.specification()['knots'][0][0],0.)

class SamplerTests(unittest.TestCase):
 def test_constant_frozen_not_alias(self):
  q=np.array(REFERENCE(0.));sample=exp.make_target_sampler(ENGINE,np,MODEL,q);q[0]=99
  self.assertEqual(sample(1.)[0],0.);self.assertFalse(sample(0.).flags.writeable)
 def test_timed_target_is_sampled_not_applied(self):
  called=[]
  def curve(t):called.append(t);return REFERENCE(t)
  sampler=exp.make_target_sampler(ENGINE,np,MODEL,curve)
  for t in (0.,3.,5.,12.):self.assertEqual(sampler(t).tolist(),REFERENCE(t))
  self.assertEqual(called,[0.,3.,5.,12.])
 def test_callable_buffer_cannot_alias_previous_sample(self):
  shared=np.array(REFERENCE(0.))
  sampler=exp.make_target_sampler(ENGINE,np,MODEL,lambda t:shared)
  before=sampler(0.);shared[0]=5;self.assertEqual(before[0],0.)
 def test_invalid_target_shape_finiteness_and_quaternion(self):
  cases=[[],np.zeros(MODEL.nq),[math.nan]*MODEL.nq]
  q=REFERENCE(0.);q[3]=2.;cases.append(q)
  for value in cases:
   with self.assertRaises(ValueError):exp.make_target_sampler(ENGINE,np,MODEL,value)
 def test_quaternion_sign_preserved(self):
  q=np.array(REFERENCE(5.))
  for typ,adr in zip(MODEL.jnt_type,MODEL.jnt_qposadr):
   if typ in (0,1):a=adr+(3 if typ==0 else 0);q[a:a+4]*=-1
  np.testing.assert_array_equal(exp.make_target_sampler(ENGINE,np,MODEL,q)(5.),q)
 def test_invalid_sample_times(self):
  s=exp.make_target_sampler(ENGINE,np,MODEL,REFERENCE(0.))
  for t in (-1.,math.nan,math.inf):
   with self.assertRaises(ValueError):s(t)


def good():
 s={'completed':True,'duration_s':12.,'initial_pelvis_z_m':.971,'maximum_limit_excess_deg':.1,
    'minimum_contact_distance_m':-.001,'self_contact_observations':{'minimum_gap_capped_m':.006},
    'nonsole_support_samples':0,'foot_landmark_drift_after_half_second_m':.001,'weight_N':686.7,
    'tail':{'samples':1001,'com_speed_rms_m_s':.001,'mean_floor_force_N':686.7}}
 m={'peak_hold_reach_deg':{j:20. if j.endswith('shoulder') else 30. for j in ref.MOVING_JOINTS},
    'active_per_joint_rms_deg':{j:1. for j in ref.MOVING_JOINTS},
    'tail_per_joint_rms_deg':{j:1. for j in ref.MOVING_JOINTS},'maximum_joint_error_deg':2.,
    'maximum_root_tilt_deg':1.,'minimum_pelvis_z_m':.970,
    'samples_without_floor_contact_after_settling':0,'saturation_fraction':0.}
 return s,m,{'declared':{'within_experimental_5mm_contact_budget':True}}

class OutcomeTests(unittest.TestCase):
 def test_constructed_success_not_physics(self):
  s,m,i=good();self.assertTrue(metrics.moving_verdict(s,m,i)['passed'])
 def test_stationary_body_cannot_pass(self):
  s,m,i=good();m['peak_hold_reach_deg']={j:0. for j in ref.MOVING_JOINTS}
  self.assertIn('each_joint_moves',metrics.moving_verdict(s,m,i)['failed_checks'])
 def test_one_unmoving_arm_rejected(self):
  s,m,i=good();m['peak_hold_reach_deg']['left_elbow']=0.
  self.assertFalse(metrics.moving_verdict(s,m,i)['passed'])
 def test_all_trajectory_not_just_good_ending(self):
  for key,v in [('maximum_joint_error_deg',16.),('maximum_root_tilt_deg',11.),('minimum_pelvis_z_m',.8),
                ('samples_without_floor_contact_after_settling',1),('saturation_fraction',.06)]:
   s,m,i=good();m[key]=v;self.assertFalse(metrics.moving_verdict(s,m,i)['passed'],key)
 def test_contact_limits_and_drift_not_relaxed(self):
  for key,v in [('minimum_contact_distance_m',-.0051),('foot_landmark_drift_after_half_second_m',.021),
                ('maximum_limit_excess_deg',1.1),('nonsole_support_samples',1)]:
   s,m,i=good();s[key]=v;self.assertFalse(metrics.moving_verdict(s,m,i)['passed'],key)
  s,m,i=good();s['self_contact_observations']['minimum_gap_capped_m']=-.0051
  self.assertFalse(metrics.moving_verdict(s,m,i)['passed'])
 def test_fall_retained_not_exception(self):
  s,m,i=good();s['completed']=False;s['duration_s']=.7;s['tail']['samples']=0
  m['active_per_joint_rms_deg']={j:None for j in ref.MOVING_JOINTS}
  m['tail_per_joint_rms_deg']={j:None for j in ref.MOVING_JOINTS}
  self.assertEqual(metrics.moving_verdict(s,m,i)['status'],'ARM_MOTION_NOT_ESTABLISHED')
 def test_per_joint_error_not_diluted_by_stationary_legs(self):
  s,m,i=good();m['active_per_joint_rms_deg']['right_elbow']=6.
  self.assertFalse(metrics.moving_verdict(s,m,i)['passed'])
 def test_independent_geometry_can_fail_native_pass(self):
  s,m,i=good();i['declared']['within_experimental_5mm_contact_budget']=False
  self.assertFalse(metrics.moving_verdict(s,m,i)['passed'])
 def test_no_input_mutation_or_numeric_gate_changes(self):
  s,m,i=good();saved=copy.deepcopy((s,m,i));metrics.moving_verdict(s,m,i)
  self.assertEqual(saved,(s,m,i));self.assertEqual(metrics.criteria_record(control.CRITERIA)['full_trajectory_bounds']['maximum_contact_penetration_m'],.005)
 def test_return_to_rest_is_required(self):
  s,m,i=good();m['tail_per_joint_rms_deg']['left_shoulder']=6.
  self.assertFalse(metrics.moving_verdict(s,m,i)['passed'])

class EvidenceTests(unittest.TestCase):
 def test_plan_has_one_fixed_reference_no_search(self):
  plan=study.plan_record(control.CRITERIA);self.assertEqual(plan['maximum_integration_steps'],40000)
  self.assertFalse(plan['automatic_retuning']);self.assertEqual(len(plan['trial_plan']),3)
 def test_receipt_uses_selected_measured_model(self):
  manifest=json.loads((HERE/'runner_manifest.json').read_text())
  installed=study.digest((ROOT/'tools/mujoco_step36/experiment.py').read_bytes())==manifest['files']['tools/mujoco_step36/experiment.py']['after_sha256']
  report,selected,policy,xml,old,snap=study.load_selection(ROOT,installed=installed)
  self.assertTrue(selected['qualification']['passed']);self.assertEqual(study.digest(xml.encode()),selected['model_sha256'])
  self.assertEqual(len(policy['enabled_pairs']),609)
 def test_duplicate_nonfinite_json_rejected(self):
  for raw in ('{"a":1,"a":2}','{"a":NaN}'):
   with self.assertRaises(ValueError):study.strict_json(raw)
 def test_paths_and_names(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);(root/'real').mkdir();(root/'link').symlink_to(root/'real')
   for name in ('../escape','/tmp/a','link/x'):
    with self.assertRaises(ValueError):study.ordinary(root,name)
  for name in ('','.','..','a/b','hello world'):
   with self.assertRaises(ValueError):study.valid_name(name)
 def test_failed_complete_motion_is_replayable(self):
  with tempfile.TemporaryDirectory() as d:
   report={'status':'MOVING_TARGET_EXPERIMENT_COMPLETE','actuation_status':'MUJOCO_ACTUATION_VERIFIED',
           'motion_status':'ARM_MOTION_NOT_ESTABLISHED'}
   out=Path(d);(out/'report.json').write_text(json.dumps(report))
   self.assertEqual(replay.completed_report(out,BRIDGE),report)
 def test_no_duplicate_integrator_or_controller(self):
  tree=ast.parse((HERE/'moving_target_study.py').read_text())
  calls=[ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
  self.assertIn('exp.run_trial',calls);self.assertNotIn('mj.mj_step',calls)
  self.assertNotIn('control.apply_controller',calls)
 def test_reference_cannot_observe_engine(self):
  tree=ast.parse((HERE/'arm_reference.py').read_text())
  text=ast.unparse(tree);self.assertNotIn('MjData',text);self.assertNotIn('mj_step',text)
 def test_shared_loop_records_targets_without_state_assignment(self):
  tree=ast.parse(Path(exp.__file__).read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_trial')
  self.assertIn("'target_qpos'",ast.unparse(fn))
  for loop in [n for n in ast.walk(fn) if isinstance(n,(ast.For,ast.While))]:
   for n in ast.walk(loop):
    if isinstance(n,(ast.Assign,ast.AugAssign,ast.AnnAssign)):
     for target in (n.targets if isinstance(n,ast.Assign) else [n.target]):
      self.assertFalse(any(x in ast.unparse(target) for x in ('data.qpos','data.qvel','data.time','data.qfrc_applied','data.xfrc_applied')))
 def test_replay_no_integration_or_model_write(self):
  tree=ast.parse(Path(replay.__file__).read_text());calls=[ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n,ast.Call)]
  self.assertNotIn('mj.mj_step',calls);self.assertNotIn('write_bytes',calls)

if __name__=='__main__':
 result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
 BRIDGE.ensure_unchanged(SNAPSHOTS)
 print('STEP38_CONTRACT_TESTS_PASS' if result.wasSuccessful() else 'STEP38_CONTRACT_TESTS_FAILED',flush=True)
 print('Pure reference and artificial arrays; no native engine or successful motion claim.',flush=True)
 raise SystemExit(0 if result.wasSuccessful() else 1)
