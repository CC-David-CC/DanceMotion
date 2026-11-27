#!/usr/bin/env python3
"""Constructed contacts, events and artificial-engine flow. NOT native fall evidence."""
from __future__ import annotations
import argparse,ast,copy,gzip,hashlib,importlib,io,json,math,sys,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import redirect_stdout
import numpy as np
sys.dont_write_bytecode=True
p=argparse.ArgumentParser();p.add_argument('--project',default='.');a,_=p.parse_known_args();ROOT=Path(a.project).resolve()
import fall_metrics as fm, fall_observer as fo, fall_study as study
C={'root_tilt_max_deg':10.,'root_height_loss_max_m':.1,'fall_root_height_m':.55,'fall_tilt_deg':60.}

def contact(x=0.,y=0.,fz=100.,name='sole_left_x',active=True,torque=(0,0,0),fx=0.,z=0.):
    return {'geometry':name,'group':'left_foot' if name.startswith('sole_left') else 'right_foot' if name.startswith('sole_right') else 'other_body',
            'point_world_m':[x,y,z],'force_world_N':[fx,0.,fz],'torque_world_Nm':list(torque),
            'normal_force_N':fz,'active':active,'distance_m':0.}

def row(i,dt=.1,z=.97,tilt=0.,contacts=None,speed=1.,margin=.1):
    cs=[] if contacts is None else contacts
    return {'time_seconds':i*dt,'integration_index':i,'pelvis_z_m':z,'root_tilt_deg':tilt,
            'com_speed_m_s':speed,'root_linear_speed_m_s':speed,'maximum_angular_dof_speed_rad_s':speed,
            'floor_contacts':cs,'active_floor_contacts':sum(c['active'] for c in cs),
            'com_projection_margin_to_contact_hull_m':margin}


def prefix_rows(count=3):
    return [dict(time_seconds=i*.001,**{k:[float(i),0.] for k in fm.PREFIX_ABS_TOL}) for i in range(count)]

class HullTests(unittest.TestCase):
    def test_square_inside_edge_outside(self):
        h=fm.hull_xy([[-1,-1],[1,-1],[1,1],[-1,1],[0,0],[-1,-1]])
        self.assertEqual(len(h),4);self.assertEqual(fm.support_margin([0,0],h),1.)
        self.assertEqual(fm.support_margin([1,0],h),0.);self.assertAlmostEqual(fm.support_margin([2,0],h),-1.)
    def test_hull_order_independent(self):
        pts=[[-1,0],[0,-1],[1,0],[0,1]];self.assertEqual(fm.hull_xy(pts),fm.hull_xy(list(reversed(pts))))
    def test_degenerate_is_undefined_not_zero(self):
        for points in ([],[[0,0]],[[0,0],[1,0],[2,0]]):
            self.assertIsNone(fm.support_margin([0,0],fm.hull_xy(points)))
    def test_translation_covariance(self):
        pts=[[-1,-1],[1,-1],[1,1],[-1,1]]
        self.assertAlmostEqual(fm.support_margin([5,3],fm.hull_xy([[x+5,y+3] for x,y in pts])),1.)
    def test_nonfinite_hull_rejected(self):
        with self.assertRaises(ValueError):fm.hull_xy([[math.nan,0]])

class WrenchTests(unittest.TestCase):
    def test_force_grouping_excludes_no_contacts(self):
        cs=[contact(-1,fz=100),contact(1,fz=300,name='sole_right_x'),contact(2,fz=20,name='surface_head')]
        w=fm.ground_wrench(cs)
        self.assertEqual(w['force_world_N'],[0,0,420]);self.assertEqual(w['group_force_world_N']['other_body'][2],20)
        self.assertAlmostEqual(w['cop_world_xy_m'][0],240/420)
    def test_zero_force_cop_undefined(self):
        self.assertIsNone(fm.ground_wrench([])['cop_world_xy_m'])
    def test_free_torque_in_cop(self):
        w=fm.ground_wrench([contact(fz=100,torque=(2,-3,0))])
        self.assertEqual(w['cop_world_xy_m'],[.03,.02])
    def test_contact_height_and_shear_in_moment(self):
        w=fm.ground_wrench([contact(x=.5,z=-.01,fx=10,fz=100)])
        self.assertAlmostEqual(w['cop_world_xy_m'][0],.501)
    def test_tiny_forces_do_not_create_support_polygon(self):
        w=fm.ground_wrench([contact(0,0,.2),contact(1,0,.2),contact(0,1,.2)])
        self.assertIsNone(w['hull_dimension']);self.assertIsNone(w['cop_world_xy_m'])
    def test_invalid_force_or_group_rejected(self):
        for key,val in [('force_world_N',[0,0,math.nan]),('group','invented'),('normal_force_N',-10)]:
            c=contact();c[key]=val
            with self.assertRaises(ValueError):fm.ground_wrench([c])

class NativeArrayTests(unittest.TestCase):
    def fixture(self,reverse=False,self_pair=False):
        # Rows are normal/tangents. World +Z is the normal, not world X.
        frame=np.array([[0,0,1],[1,0,0],[0,1,0]],float)
        if reverse:frame=-frame
        a,b=(1,0) if reverse else (0,1)
        if self_pair:a,b=1,2
        c=NS(geom1=a,geom2=b,frame=frame.ravel(),pos=[.3,.1,-.001],dist=-.002,efc_address=0)
        data=NS(ncon=1,contact=[c]);model=NS()
        def force(m,d,i,out):out[:]=[100,2,3,4,5,6]
        mj=NS(mj_contactForce=force)
        return mj,model,data,['floor','sole_left_test','surface_pelvis']
    def test_floor_geom_order_changes_sign_not_result(self):
        a=self.fixture();b=self.fixture(reverse=True)
        first=fo.floor_contacts(a[0],np,a[1],a[2],0,a[3]);second=fo.floor_contacts(b[0],np,b[1],b[2],0,b[3])
        self.assertEqual(first,second);self.assertEqual(first[0]['force_world_N'],[2.,3.,100.])
        self.assertEqual(first[0]['torque_world_Nm'],[5.,6.,4.])
    def test_self_contact_never_enters_ground_wrench(self):
        mj,m,d,n=self.fixture(self_pair=True);self.assertEqual(fo.floor_contacts(mj,np,m,d,0,n),[])
    def test_nonsole_classification(self):
        mj,m,d,n=self.fixture();d.contact[0].geom2=2
        self.assertEqual(fo.floor_contacts(mj,np,m,d,0,n)[0]['group'],'other_body')
    def test_nonfinite_native_force_rejected(self):
        mj,m,d,n=self.fixture();mj.mj_contactForce=lambda m,d,i,out:out.fill(math.nan)
        with self.assertRaises(ValueError):fo.floor_contacts(mj,np,m,d,0,n)

class PrefixTests(unittest.TestCase):
    def test_all_original_states_and_endpoint_required(self):
        rows=prefix_rows();p=fm.PrefixCheck(rows,.001,.002)
        self.assertFalse(p.check(0,rows[0]));self.assertFalse(p.report()['passed'])
        p.check(1,rows[1]);self.assertTrue(p.check(2,rows[2]));self.assertTrue(p.report()['passed'])
        self.assertTrue(p.report()['all_compared_values_exactly_equal'])
    def test_midprefix_corruption_rejected(self):
        rows=prefix_rows();p=fm.PrefixCheck(rows,.001,.002);p.check(0,rows[0]);bad=copy.deepcopy(rows[1]);bad['qpos'][0]+=.001
        with self.assertRaisesRegex(ValueError,'prefix reproduction'):p.check(1,bad)
    def test_every_monitored_field_checked(self):
        for key in fm.PREFIX_ABS_TOL:
            rows=prefix_rows();p=fm.PrefixCheck(rows,.001,.002);bad=copy.deepcopy(rows[0]);bad[key][0]+=.01
            with self.assertRaises(ValueError):p.check(0,bad)
    def test_skipped_state_rejected(self):
        rows=prefix_rows();p=fm.PrefixCheck(rows,.001,.002)
        with self.assertRaises(ValueError):p.check(1,rows[1])
    def test_bad_clock_and_endpoint_rejected(self):
        rows=prefix_rows();rows[1]['time_seconds']+=.01
        with self.assertRaises(ValueError):fm.PrefixCheck(rows,.001,.002)
        with self.assertRaises(ValueError):fm.PrefixCheck(prefix_rows(),.001,.003)
    def test_nonfinite_shape_and_bad_time_rejected(self):
        for key,val in [('qpos',[math.nan,0]),('qvel',[0]),('time_seconds',.1)]:
            rows=prefix_rows();p=fm.PrefixCheck(rows,.001,.002);bad=copy.deepcopy(rows[0]);bad[key]=val
            with self.assertRaises(ValueError):p.check(0,bad)

class EventTests(unittest.TestCase):
    def test_fall_is_latched_even_after_recovery(self):
        e=fm.EventLog(C,.971,.1);e.observe(row(0));e.observe(row(1,z=.5));e.observe(row(2,z=.97))
        r=e.report(.2);self.assertTrue(r['fall_detected']);self.assertEqual(r['events']['first_original_fall_cutoff_crossing']['time_seconds'],.1)
    def test_tilt_and_height_events_separate_from_late_cutoff(self):
        e=fm.EventLog(C,.971,.1);e.observe(row(0));e.observe(row(1,tilt=11));e.observe(row(2,z=.8));e.observe(row(3,z=.54))
        ev=e.report(.3)['events'];self.assertEqual(ev['first_nominal_tilt_limit_exceeded']['integration_index'],1)
        self.assertEqual(ev['first_nominal_height_loss_limit_exceeded']['integration_index'],2)
        self.assertEqual(ev['first_original_fall_cutoff_crossing']['integration_index'],3)
    def test_landing_requires_actual_nonsole_load(self):
        e=fm.EventLog(C,.971,.1)
        e.observe(row(0,z=.5,contacts=[contact(fz=.2,name='surface_head')]))
        self.assertFalse(e.report(0)['nonsole_landing_observed'])
        e.observe(row(1,z=.5,contacts=[contact(fz=20,name='surface_pelvis')]))
        self.assertTrue(e.report(.1)['nonsole_landing_observed'])
    def test_quiet_dwell_not_claimed_from_single_slow_sample(self):
        e=fm.EventLog(C,.971,.1)
        for i in range(5):e.observe(row(i,z=.5,contacts=[contact(name='surface_pelvis')],speed=0))
        self.assertFalse(e.report(.4)['low_motion_dwell_observed'])
        e.observe(row(5,z=.5,contacts=[contact(name='surface_pelvis')],speed=0))
        self.assertTrue(e.report(.5)['low_motion_dwell_observed'])
    def test_quiet_dwell_resets_on_moving_joint(self):
        e=fm.EventLog(C,.971,.1)
        for i in range(9):
            r=row(i,z=.5,contacts=[contact(name='surface_pelvis')],speed=0)
            if i==4:r['maximum_angular_dof_speed_rad_s']=1.
            e.observe(r)
        self.assertFalse(e.report(.8)['low_motion_dwell_observed'])
    def test_com_margin_is_diagnostic_not_fall(self):
        e=fm.EventLog(C,.971,.1)
        for i in range(7):e.observe(row(i,margin=-.1))
        r=e.report(.6);self.assertIn('first_com_projection_outside_contact_hull',r['events']);self.assertFalse(r['fall_detected'])
    def test_no_contact_and_undefined_hull_retained(self):
        e=fm.EventLog(C,.971,.1)
        for i in range(7):e.observe(row(i,margin=None))
        self.assertIsNone(e.report(.6)['minimum_com_projection_margin_to_contact_hull_m'])
        self.assertIn('first_no_floor_contact_after_settling',e.report(.6)['events'])
    def test_event_clock_and_nonfinite_rejected(self):
        e=fm.EventLog(C,.971,.1)
        with self.assertRaises(ValueError):e.observe(row(1))
        bad=row(0);bad['root_tilt_deg']=math.nan
        with self.assertRaises(ValueError):e.observe(bad)
    def test_observation_success_does_not_make_failed_task_or_bad_proxy_pass(self):
        trial={'completed':True,'trace_samples':10,'minimum_contact_distance_m':-.03,'self_contact_observations':{'minimum_gap_capped_m':.006},
               'maximum_limit_excess_deg':0.,'pose_assignments_after_initialization':0,'external_forces_or_root_actuators':False,
               'motion_verdict':{'passed':False}}
        events={'events':{'first_original_fall_cutoff_crossing':{'time_seconds':1}},'states_observed':10,'post_fall_observation_s':3,'nonsole_landing_observed':True}
        got=fm.outcomes(trial,events,{'capsules':{'within_experimental_5mm_contact_budget':True}})
        self.assertTrue(got['aftermath_recorded']);self.assertFalse(got['recording_is_a_successful_bend'])
        self.assertFalse(got['within_prior_proxy_budgets']);self.assertFalse(got['approved_as_training_data'])

class PackageTests(unittest.TestCase):
    def test_one_existing_runner_no_simulation_loop_or_source_installer(self):
        source=(Path(__file__).parent/'fall_study.py').read_text();tree=ast.parse(source)
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
        self.assertEqual(sum(isinstance(n.func,ast.Attribute) and n.func.attr=='run_trial' for n in calls),1)
        self.assertFalse(any(isinstance(n.func,ast.Attribute) and n.func.attr in ('mj_step','mj_resetData','mj_integratePos') for n in calls))
        self.assertIn('check_fall=False',source);self.assertNotIn('pip install',source)
        self.assertFalse((Path(__file__).parent/'install.py').exists())
    def test_observer_only_assigns_separate_reference_data(self):
        tree=ast.parse((Path(__file__).parent/'fall_observer.py').read_text())
        for n in ast.walk(tree):
            if isinstance(n,ast.Assign):
                for target in n.targets:
                    text=ast.unparse(target)
                    self.assertNotIn('data.qvel[',text)
                    if 'qpos[' in text:self.assertIn('self.reference_data.qpos',text)
    def test_fixed_plan_preserves_actual_failed_recipe(self):
        report=json.loads((ROOT/'data/mujoco_step46/report.json').read_bytes());plan=study.plan_record(report,C)
        self.assertEqual(plan['maximum_integration_steps'],36000);self.assertEqual(plan['existing_files_replaced'],[])
        self.assertEqual(plan['reference'],report['plan']['references']['bend_rise']);self.assertFalse(plan['controller_changed'])
    def test_actual_uploaded_failed_report_binding(self):
        binding=json.loads((Path(__file__).parent/'checkpoint.json').read_bytes());raw=(ROOT/'data/mujoco_step46/report.json').read_bytes()
        self.assertEqual(study.digest(raw),binding['step46_report_sha256'])
        report=json.loads(raw);self.assertFalse(report['outcome']['passed'])
        self.assertTrue(report['baseline_reproduction']['passed'])
    def test_paths_names_and_symlink(self):
        for n in ('','..','/tmp/x','a/b','é'):
            with self.assertRaises(ValueError):study.valid_name(n)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);(p/'link').symlink_to('/tmp')
            for n in ('../x','/tmp/x','link/x'):
                with self.assertRaises(ValueError):study.ordinary(p,n)
    def test_strict_json(self):
        for text in ('{"a":1,"a":2}','{"a":NaN}'):
            with self.assertRaises(ValueError):study.strict_json(text)
    def test_compile_all_sources(self):
        for p in Path(__file__).parent.glob('*.py'):compile(p.read_bytes(),str(p),'exec')
    def test_return_packet_excludes_dense_trajectories(self):
        s=(Path(__file__).parent/'fall_study.py').read_text()
        self.assertIn("('report.json','events.json','plan.json','contact_measurement_probe.json')",s)
        self.assertIn("name=trial['diagnostic_trace']['file']",s)
        self.assertNotIn("z.write(out/trial['trace_file']",s)

# Exercise the actual installed integration runner with a clearly artificial
# engine. This is an orchestration regression, never a physical simulation claim.
class SharedRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0,str(ROOT/'tools/mujoco_step38'))
        cls.fixture_module=importlib.import_module('test_recorded_motion');cls.exp=cls.fixture_module.exp
    def test_fixed_horizon_records_beyond_cutoff_without_changing_prefix(self):
        f=self.fixture_module;exp=self.exp
        class Engine(f.DummyEngine):
            mjtGeom=NS(mjGEOM_PLANE=0)
            def mj_forward(self,m,d):
                super().mj_forward(m,d)
                d.xipos=np.zeros((6,3));d.xipos[1]=d.qpos[:3]
                d.ncon=1;d.contact=[NS(geom1=0,geom2=1,frame=np.array([[0,0,1],[1,0,0],[0,1,0]]).ravel(),
                                     pos=[0,0,0],dist=-.002,efc_address=0)]
            def mj_contactForce(self,m,d,i,out):out[:]=[686.7,0,0,0,0,0]
            def mj_kinematics(self,m,d):
                d.xipos=np.zeros((6,3));d.xipos[1]=d.qpos[:3]
        class Original(f.DummyObserver):
            floor_id=0;names=['floor','sole_left_probe']
        def setup():
            m,mp,rig,profile,pp,gr,b,bindings=f.RunnerFlowTests().fixtures()
            m.body_mass=np.array([0,70,0,0,0,0.]);m.jnt_dofadr=np.array([0,6]);m.ngeom=2
            m.geom_type=np.array([0,2]);m.geom_pos=np.zeros((2,3));m.geom_quat=np.array([[1.,0,0,0],[1.,0,0,0]])
            mp['pelvis']['joint_id']=0
            return m,mp,rig,profile,pp,gr,b,bindings
        target=np.array([0.,0.,.971,1.,0.,0.,0.,0.]);initial={'id':'toy'}
        with tempfile.TemporaryDirectory() as olddir,tempfile.TemporaryDirectory() as newdir,redirect_stdout(io.StringIO()):
            m,mp,rig,profile,pp,gr,b,bindings=setup();old=exp.run_trial(Engine(fall=True),np,m,mp,rig,profile,pp,gr,b,bindings,list(range(6)),initial,target,'old',.003,True,Path(olddir),contact_observer=Original(m))
            rows=[json.loads(x) for x in gzip.decompress((Path(olddir)/old['trace_file']).read_bytes()).splitlines()]
            self.assertFalse(old['completed']);self.assertEqual(len(rows),2)
            m,mp,rig,profile,pp,gr,b,bindings=setup();mj=Engine(fall=True);prefix=fm.PrefixCheck(rows,.001,.001);buf=io.BytesIO()
            observer=fo.FallObserver(Original(m),mj,np,mp,'pelvis',lambda t:target,prefix,exp.CRITERIA,.971,buf)
            new=exp.run_trial(mj,np,m,mp,rig,profile,pp,gr,b,bindings,list(range(6)),initial,target,'new',.003,True,Path(newdir),check_fall=False,contact_observer=observer)
            fresh=[json.loads(x) for x in gzip.decompress((Path(newdir)/new['trace_file']).read_bytes()).splitlines()]
            self.assertTrue(new['completed']);self.assertEqual(len(fresh),4);self.assertEqual(fresh[:2],rows)
            self.assertTrue(prefix.report()['passed']);self.assertTrue(observer.events.report(.003)['fall_detected'])
            self.assertEqual(observer.events.report(.003)['events']['first_original_fall_cutoff_crossing']['integration_index'],1)
            self.assertEqual(new['pose_assignments_after_initialization'],0)
    def test_shared_runner_still_rejects_external_force_and_mutation(self):
        f=self.fixture_module;t=f.RunnerFlowTests()
        for engine,pattern in ((f.DummyEngine(force=True),'External force'),(f.DummyEngine(mutate=True),'changed the physical state')):
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaisesRegex(ValueError,pattern):t.call(engine,td)
    def test_shared_runner_does_not_overwrite_old_trace(self):
        self.fixture_module.RunnerFlowTests().test_existing_trace_unchanged_on_conflict()

if __name__=='__main__':
    print('Constructed force/events and artificial-engine control flow; NOT native MuJoCo fall evidence.',flush=True)
    unittest.main(argv=[sys.argv[0]],verbosity=2)
