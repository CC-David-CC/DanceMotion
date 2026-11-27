#!/usr/bin/env python3
"""Constructed algebra plus actual reference fixtures; NOT native balance evidence."""
import argparse,ast,copy,gzip,hashlib,json,math,subprocess,sys,tempfile,unittest
from pathlib import Path
sys.dont_write_bytecode=True
p=argparse.ArgumentParser();p.add_argument('--project',default='.');args,extra=p.parse_known_args();ROOT=Path(args.project).resolve()
HERE=Path(__file__).resolve().parent
import support_math as sm
import support_probe as study


def points():return {'left_heel':[-.12,-.045,0.],'left_forefoot':[-.12,.205,0.],'right_heel':[.12,-.045,0.],'right_forefoot':[.12,.205,0.]}

def request(com=(0.,.0184,1.0),force=(0.,0.,686.7),origin=(0.,0.,.94)):
    moment=sm.cross([a-b for a,b in zip(com,origin)],force)
    return sm.allocate(points(),list(force),moment,list(origin),.8)

class AllocationTests(unittest.TestCase):
    def test_static_weight_and_pitch_exact(self):
        a=request();self.assertTrue(a['passed']);self.assertAlmostEqual(sum(v[2] for v in a['forces_N'].values()),686.7)
        self.assertAlmostEqual(a['cop_world_m'][1],.0184);self.assertLess(a['moment_residual_Nm'],1e-10)
    def test_side_loads_independent_and_nonnegative(self):
        a=request(com=(.05,.10,1.));self.assertTrue(a['passed'])
        right=sum(a['forces_N'][n][2] for n in sm.POINT_NAMES if n.startswith('right'))
        self.assertGreater(right,686.7/2);self.assertTrue(all(x[2]>0 for x in a['forces_N'].values()))
    def test_torsion_not_silently_discarded(self):
        a=sm.allocate(points(),[0,0,686.7],[0,0,1],[0,0,1],.8)
        self.assertFalse(a['passed']);self.assertIn('full_moment_balance',a['failed_checks'])
    def test_outside_support_is_not_clipped(self):
        a=request(com=(0.,-.1,1.));self.assertFalse(a['passed']);self.assertLess(min(x[2] for x in a['forces_N'].values()),0)
        self.assertEqual(a['status'],'NO_WITNESS_WITH_DECLARED_ALLOCATION')
    def test_zero_or_negative_normal_not_fake_support(self):
        for f in ([0,0,0],[0,0,-1]):
            a=sm.allocate(points(),f,[0,0,0],[0,0,1],.8);self.assertFalse(a['passed']);self.assertIsNone(a['forces_N'])
    def test_friction_is_circular_not_componentwise_square(self):
        f=[60,60,100];cop=[0,.05,0];o=[0,0,1];m=sm.cross([a-b for a,b in zip(cop,o)],f)
        a=sm.allocate(points(),f,m,o,.8);self.assertFalse(a['checks']['coulomb_friction'])
    def test_shear_and_contact_height_moment(self):
        f=[10,20,700];o=[.02,.01,.94];cop=[.01,.1,0];m=sm.cross([a-b for a,b in zip(cop,o)],f)
        a=sm.allocate(points(),f,m,o,.8);self.assertTrue(a['passed']);self.assertLess(math.dist(a['cop_world_m'],cop),1e-12)
    def test_translation_covariance(self):
        shift=[5,-4,2];ps={n:[p[k]+shift[k] for k in range(3)] for n,p in points().items()}
        a=request();b=sm.allocate(ps,a['force_world_N'],a['moment_about_root_world_Nm'],shift[:2]+[shift[2]+.94],.8)
        self.assertEqual(a['passed'],b['passed'])
        for n in sm.POINT_NAMES:self.assertLess(math.dist(a['forces_N'][n],b['forces_N'][n]),1e-10)
    def test_mirror_covariance(self):
        a=request(com=(.03,.08,1.));b=request(com=(-.03,.08,1.))
        self.assertTrue(a['passed'] and b['passed'])
        self.assertAlmostEqual(a['forces_N']['left_heel'][2],b['forces_N']['right_heel'][2])
    def test_planar_rectangle_and_point_coverage_required(self):
        for mutation in ('remove','height','skew'):
            p=points()
            if mutation=='remove':p.pop('left_heel')
            elif mutation=='height':p['left_heel'][2]=.01
            else:p['right_forefoot'][0]+=.1
            with self.assertRaises(ValueError):sm.allocate(p,[0,0,700],[0,0,0],[0,0,1],.8)
    def test_nonfinite_boolean_and_bad_mu_rejected(self):
        for bad in (float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):sm.allocate(points(),[0,bad,700],[0,0,0],[0,0,1],.8)
        with self.assertRaises(ValueError):sm.allocate(points(),[0,0,700],[0,0,0],[0,0,1],0.)
    def test_no_input_mutation(self):
        p=points();old=copy.deepcopy(p);sm.allocate(p,[0,0,700],[0,0,0],[0,0,1],.8);self.assertEqual(p,old)

class AccountingTests(unittest.TestCase):
    def setUp(self):
        self.ch=[{'name':'joint_torque','joint':'j','axis':0,'dof_address':6,'kp_Nm_per_rad':500.,'kd_Nm_s_per_rad':35.,'limit_Nm':120.}]
    def test_root_residual_cannot_be_assigned_a_motor(self):
        a=sm.torque_accounting([1,0,0,0,0,0,10],[0.]*7,[0.]*7,[0.]*7,self.ch,list(range(6)))
        self.assertFalse(a['passed']);self.assertEqual(a['root_residual_max_N_or_Nm'],1.)
    def test_contact_load_subtracted_not_added(self):
        a=sm.torque_accounting([0,0,700,0,0,0,2],[0,0,700,0,0,0,20],[0,0,700,0,0,0,2],[0.]*7,self.ch,list(range(6)))
        self.assertTrue(a['passed']);self.assertEqual(a['channels'][0]['required_motor_torque_Nm'],-18.)
        self.assertEqual(a['channels'][0]['difference_Nm'],-20.)
    def test_torque_limit_is_measured_not_clipped(self):
        a=sm.torque_accounting([0]*6+[121.],[0.]*7,[0.]*7,[0.]*7,self.ch,list(range(6)))
        self.assertFalse(a['passed']);self.assertEqual(a['channels'][0]['required_motor_torque_Nm'],121.)
    def test_velocity_damping_in_old_law(self):
        a=sm.torque_accounting([0.]*7,[0.]*7,[0]*6+[2.],[0]*6+[.1],self.ch,list(range(6)))
        self.assertAlmostEqual(a['channels'][0]['existing_zero_error_motor_torque_Nm'],-1.5)
    def test_no_missing_or_duplicate_internal_dofs(self):
        for ch in ([],self.ch+self.ch,[dict(self.ch[0],dof_address=0)]):
            with self.assertRaises(ValueError):sm.torque_accounting([0.]*7,[0.]*7,[0.]*7,[0.]*7,ch,list(range(6)))
    def test_jacobian_transpose_and_virtual_work(self):
        j={'p':[[1,0,2],[0,1,-3],[0,0,4]]};f={'p':[5,6,7]};v=[.2,-.4,.1]
        tau=sm.generalized_contact(j,f,3)
        self.assertEqual(tau,[5,6,20])
        lhs=sum(a*b for a,b in zip(tau,v));rhs=sum(f['p'][r]*sum(j['p'][r][c]*v[c] for c in range(3)) for r in range(3))
        self.assertAlmostEqual(lhs,rhs)
    def test_bad_matrix_rejected(self):
        with self.assertRaises(ValueError):sm.generalized_contact({'p':[[0,1]]},{'p':[0,0,1]},2)

class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fall,(cls.lower,cls.lr,cls.lm,cls.shared)=study.bind_shared(ROOT)
        from test_support import context,ArtificialDifference
        cls.c=context(ROOT);cls.ref=cls.lr.bind(cls.c.rig,cls.c.profile,cls.c.mapping,cls.c.pp,cls.c.model.nq,cls.c.neutral)
        class Difference(ArtificialDifference):
            def mj_differentiatePos(self,model,out,dt,actual,expected):
                super().mj_differentiatePos(model,out,dt,actual,expected)
                # The original artificial fixture covers internal rotations only.
                # This test adds the free translation, independently of production MuJoCo.
                out[:3]=(expected[:3]-actual[:3])/dt
        cls.mj=Difference(cls.c)
    def test_original_recipe_and_bound_targets_retained(self):
        report=json.loads((ROOT/'data/mujoco_step46/report.json').read_text())
        self.assertEqual(self.lr.recipe(),report['plan']['references']['bend_rise'])
        trial=next(t for t in report['trials'] if t['label']=='bend_rise_1000hz')
        self.assertEqual(self.ref.specification(),trial['reference'])
    def test_material_support_points_are_on_real_proxy_vertices(self):
        for t in (0,2.5,5,7.5,12):
            person=self.ref.person_at(t);xyz,q=self.c.rig.forward(person['local_rotations'],person['root_position'])
            markers=self.lm.observed_pose(self.c.rig,person)['markers_world_m']
            for name,p in markers.items():
                vs=[v for g in self.c.geoms if g['name'].startswith('sole_'+name.split('_')[0]+'_') for v in self.c.pp.proxy_world_points(g,xyz,q)]
                self.assertLess(min(math.dist(v,p) for v in vs),1e-12)
    def test_all_1201_actual_reference_derivative_checks(self):
        import numpy as np
        vm=am=0.
        for i in range(1201):
            q,v,a=study.derivatives(self.mj,np,self.c.model,self.ref,i/100)
            q2,v2,a2=study.derivatives(self.mj,np,self.c.model,self.ref,i/100,.0005)
            self.assertTrue(np.array_equal(q,q2));vm=max(vm,float(np.max(np.abs(v-v2))));am=max(am,float(np.max(np.abs(a-a2))))
        self.assertLess(vm,1e-5);self.assertLess(am,.005)
        print('ACTUAL_REFERENCE_DERIVATIVE_CHECK',vm,am)
    def test_hold_derivatives_zero_and_rise_sign_reverses(self):
        import numpy as np
        q,v,a=study.derivatives(self.mj,np,self.c.model,self.ref,5.)
        self.assertLess(float(np.max(np.abs(v))),1e-10);self.assertLess(float(np.max(np.abs(a))),1e-8)
        first=study.derivatives(self.mj,np,self.c.model,self.ref,2.5)[1]
        last=study.derivatives(self.mj,np,self.c.model,self.ref,7.5)[1]
        self.assertLess(first[2],0);self.assertGreater(last[2],0)
    def test_nonmonotonic_query_no_state_or_clock_mutation(self):
        old=self.ref.specification();a=self.ref(5.);self.ref(12.);self.ref(1.);self.assertEqual(a,self.ref(5.));self.assertEqual(old,self.ref.specification())
    def test_static_witness_on_every_actual_target_using_supplied_mass_table(self):
        mass=json.loads((ROOT/'data/mujoco_step35/mass_properties.json').read_text())
        total=mass['total_mass_kg'];minimum=1.;maximum=0.
        from joint_timeline import multiply,inverse
        for i in range(1201):
            p=self.ref.person_at(i/100);xyz,q=self.c.rig.forward(p['local_rotations'],p['root_position'])
            com=[0.,0.,0.]
            for b in mass['bodies']:
                name=b['frame'];local=b['center_of_mass_local_m'];rot=multiply(multiply(q[name],(0.,*local)),inverse(q[name]))[1:]
                for k in range(3):com[k]+=b['mass_kg']*(xyz[name][k]+rot[k])/total
            points0=self.lm.observed_pose(self.c.rig,p)['markers_world_m'];origin=p['root_position'];f=[0.,0.,total*9.81]
            a=sm.allocate(points0,f,sm.cross([x-y for x,y in zip(com,origin)],f),origin,.8)
            self.assertTrue(a['passed']);minimum=min(minimum,a['minimum_rectangle_margin_m']);maximum=max(maximum,com[1])
        print('OFFLINE_STATIC_COM_WITNESSES',1201,'minimum_margin_m',minimum,'maximum_com_y_m',maximum,'not_native_torque_feasibility')

class FileAndArchitectureTests(unittest.TestCase):
    def test_incomplete_support_schedule_cannot_pass(self):
        with self.assertRaisesRegex(ValueError,'schedule'):study.summarize([])
    def test_sources_compile(self):
        for path in HERE.glob('*.py'):compile(path.read_bytes(),str(path),'exec')
    def test_no_integrator_installer_or_model_edits(self):
        tree=ast.parse((HERE/'support_probe.py').read_text())
        for n in ast.walk(tree):
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute):
                self.assertNotIn(n.func.attr,('mj_step','mj_step1','mj_step2','mj_resetData','mj_setState'))
        shell=(HERE/'run.sh').read_text();self.assertNotIn('pip install',shell);self.assertNotIn('blender',shell);self.assertNotIn('install.py',shell)
    def test_only_shared_loader_called_before_clients(self):
        text=(HERE/'support_probe.py').read_text();self.assertIn('fall.bind_shared(root)',text)
        self.assertNotIn("import_module('joint_timeline')",text)
    def test_report_does_not_claim_controller_or_balance_pass(self):
        text=(HERE/'support_probe.py').read_text();self.assertIn("'new_controller_tested':False",text);self.assertIn("'original_motion_status':'LOWER_BODY_MOTION_NOT_ESTABLISHED'",text)
    def test_json_duplicate_nonfinite_rejected(self):
        for b in ('{"x":1,"x":2}','{"x":NaN}'):
            with self.assertRaises(ValueError):study.strict_json(b)
    def test_publication_is_create_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'x.json';study.save_new(p,{'x':1});raw=p.read_bytes()
            with self.assertRaises(FileExistsError):study.save_new(p,{'x':2})
            self.assertEqual(raw,p.read_bytes())
    def test_paths_cannot_escape_or_use_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);(r/'link').symlink_to(r,target_is_directory=True)
            for name in ('../x','/tmp/x','link/x'):
                with self.assertRaises(ValueError):study.ordinary(r,name)
    def test_load_checkpoint_and_sources_without_native_engine(self):
        prior,old,xml,snap=study.load_inputs(ROOT)
        self.assertEqual(prior['observation_status'],'FALL_AFTERMATH_RECORDED');self.assertEqual(old['motion_status'],'LOWER_BODY_MOTION_NOT_ESTABLISHED')
        self.assertNotIn('mujoco',sys.modules)
    def test_corrupted_checkpoint_rejected_before_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            r=Path(tmp);p=r/'data/mujoco_step47';p.mkdir(parents=True);(p/'report.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'checkpoint'):study.load_inputs(r)
            self.assertFalse((r/'data/mujoco_step48').exists())
    def test_cold_binding_real_shared_graph(self):
        code="""import sys,importlib.abc
from pathlib import Path
class NoEngine(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname=='mujoco' or fullname.startswith('mujoco.'):raise AssertionError('native import in cold binding')
sys.meta_path.insert(0,NoEngine());sys.dont_write_bytecode=True
sys.path.insert(0,sys.argv[2]);import support_probe as p
f,(lower,ref,lm,shared)=p.bind_shared(Path(sys.argv[1]));assert ref.jt is shared[1];assert lm.jt is shared[1]
f2,again=p.bind_shared(Path(sys.argv[1]));assert again[1] is ref
print('STEP48_REAL_COLD_BINDING_VERIFIED')
"""
        run=subprocess.run([sys.executable,'-I','-B','-c',code,str(ROOT),str(HERE)],capture_output=True,text=True,timeout=90)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr);self.assertIn('VERIFIED',run.stdout)
    def test_foreign_shared_binder_rejected(self):
        from types import ModuleType
        old=sys.modules.get('fall_study');foreign=ModuleType('fall_study');foreign.__file__='/tmp/foreign/fall_study.py'
        try:
            sys.modules['fall_study']=foreign
            with self.assertRaisesRegex(ValueError,'Conflicting'):study.bind_shared(ROOT)
        finally:
            if old is None:sys.modules.pop('fall_study',None)
            else:sys.modules['fall_study']=old

if __name__=='__main__':
    print('Constructed algebra and supplied reference/source checks; NOT native torque or balance evidence.',flush=True)
    unittest.main(argv=[sys.argv[0],*extra],verbosity=2)
