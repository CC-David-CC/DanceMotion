#!/usr/bin/env python3
"""Reference and deliberately constructed measurement tests. NOT native physics."""
from __future__ import annotations
import argparse,ast,copy,gzip,hashlib,importlib.util,json,math,sys,tempfile,unittest
from pathlib import Path
sys.dont_write_bytecode=True
p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--reference-dir');args,remaining=p.parse_known_args()
ROOT=Path(args.project).resolve();REFERENCE_DIR=Path(args.reference_dir or ROOT/'tools/mujoco_step44').resolve()
sys.path.insert(0,str(REFERENCE_DIR))
import joint_timeline as jt
import timeline_metrics as tm
from test_support import context,trace
import lower_reference as lower
import lower_metrics as measurements
import lower_study as study


def ref(c):return lower.bind(c.rig,c.profile,c.mapping,c.pp,c.model.nq,c.neutral)


def fixture(c,reference,out,modifier=None,end=None):
    s,ind,mj=trace(c,reference,out,modifier=modifier,end=end)
    # Native foot drift in this artificial trace is independently computed with
    # the same declared material markers; no actual MuJoCo invocation is implied.
    rows=[json.loads(x) for x in gzip.decompress((out/s['trace_file']).read_bytes()).splitlines()]
    origin=None;drift=0.
    for row in rows:
        if row['time_seconds']<.5-1e-9:continue
        person=c.pp.canonical_from_qpos(c.rig,row['qpos'],c.mapping,c.profile,c.neutral['id'])
        got=measurements.observed_pose(c.rig,person)
        if origin is None:origin=got
        drift=max(drift,*(math.dist(v[:2],origin['markers_world_m'][k][:2]) for k,v in got['markers_world_m'].items()))
    s['foot_landmark_drift_after_half_second_m']=drift
    return s,ind,mj


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=context(ROOT)
    def test_six_tracks_correct_mechanical_axes(self):
        r=ref(self.c);p=r.person_at(5)
        self.assertEqual(set(r.specification()['moving_joints']),{s+'_'+x for s in ('left','right') for x in ('hip','knee','ankle')})
        for side in ('left','right'):
            for part,axis,val in [('hip',[1,0,0],15),('knee',[-1,0,0],30),('ankle',[1,0,0],15)]:
                self.assertAlmostEqual(jt.rotation_component_deg(p['local_rotations'][side+'_'+part],axis),val)
    def test_every_foot_anchor_fixed_for_all_1201_targets(self):
        r=ref(self.c);initial=self.c.rig.forward(self.c.neutral['local_rotations'],self.c.neutral['root_position'])[0]
        for i in range(1201):
            p=r.person_at(i/100.);xyz,_=self.c.rig.forward(p['local_rotations'],p['root_position'])
            for j in lower.ANCHORS:self.assertLess(math.dist(xyz[j],initial[j]),1e-12)
    def test_all_sole_vertices_and_independent_height_formula(self):
        c=self.c;g=lower.geometry(ref(c),c.geoms,c.upper,c.surface,c.policy)
        self.assertEqual(g['samples'],1201);self.assertGreater(g['maximum_lower_joint_displacement_m'],.1)
        self.assertLess(g['sole_material_vertex_drift_max_m'],1e-12)
        self.assertLess(g['analytical_root_discrepancy_max_m'],1e-12)
        self.assertGreater(g['minimum_enabled_capsule_gap_m'],0)
        self.assertGreater(g['minimum_collision_surface_z_m'],0)
    def test_drop_derived_from_real_unequal_leg_lengths(self):
        d=lower.design_geometry(self.c.rig);self.assertEqual(d['leg_lengths_m']['left'],[.42,.43])
        self.assertAlmostEqual(d['ideal_pelvis_drop_m'],.85*(1-math.cos(math.radians(15))))
        self.assertAlmostEqual(d['ideal_pelvis_forward_shift_m'],.01*math.sin(math.radians(15)))
    def test_reference_root_moves_but_internal_curves_are_unchanged(self):
        c=self.c;r=ref(c);unanchored=jt.BoundTimeline(c.rig,c.profile,c.mapping,c.pp,c.model.nq,c.neutral,lower.recipe())
        for t in (0,1,2.4,4,5,7.8,12):
            a,b=r.person_at(t),unanchored.person_at(t)
            self.assertEqual(a['local_rotations'],b['local_rotations'])
        self.assertLess(r.person_at(5)['root_position'][2],c.neutral['root_position'][2])
        self.assertEqual(unanchored.person_at(5)['root_position'],c.neutral['root_position'])
    def test_no_upper_joint_targets_change(self):
        r=ref(self.c);moving=set(lower.recipe()['tracks'])
        for t in (0,2.5,5,7.5,12):
            p=r.person_at(t)
            for j,q in self.c.neutral['local_rotations'].items():
                if j not in moving:self.assertEqual(p['local_rotations'][j],q)
    def test_specification_explicit_immutable_placement(self):
        r=ref(self.c);s=r.specification();self.assertFalse(s['root_placement']['physical_root_actuated'])
        self.assertEqual(set(s['root_placement']['initial_frame_anchors_m']),set(lower.ANCHORS))
        s['root_placement']['initial_frame_anchors_m']['left_ankle'][2]=99
        self.assertNotEqual(r.specification()['root_placement']['initial_frame_anchors_m']['left_ankle'][2],99)
    def test_no_input_mutation_and_no_stateful_reference(self):
        c=self.c;old=copy.deepcopy(c.neutral);plan=lower.recipe();oldp=copy.deepcopy(plan)
        r=jt.BoundTimeline(c.rig,c.profile,c.mapping,c.pp,c.model.nq,c.neutral,plan,anchor_frames=lower.ANCHORS)
        once=r(5);r(1);r(12);self.assertEqual(once,r(5));self.assertEqual(c.neutral,old);self.assertEqual(plan,oldp)
    def test_wrong_ankle_curve_cannot_be_fixed_by_translation(self):
        c=self.c;p=lower.recipe();p['tracks']['left_ankle']['knots'][2][1]=10.;p['tracks']['left_ankle']['knots'][3][1]=10.;p['tracks']['left_ankle']['holds'][0]['angle_deg']=10.
        r=jt.BoundTimeline(c.rig,c.profile,c.mapping,c.pp,c.model.nq,c.neutral,p,anchor_frames=lower.ANCHORS)
        with self.assertRaisesRegex(ValueError,'one root translation'):r.person_at(5)
    def test_asymmetric_leg_targets_cannot_average_anchor_conflict(self):
        c=self.c;p=lower.recipe()
        for name,t in p['tracks'].items():
            if name.startswith('left_'):
                for k in t['knots']:k[1]*=.5
                for h in t['holds']:h['angle_deg']*=.5
        r=jt.BoundTimeline(c.rig,c.profile,c.mapping,c.pp,c.model.nq,c.neutral,p,anchor_frames=lower.ANCHORS)
        with self.assertRaises(ValueError):r.person_at(5)
    def test_duplicate_unknown_root_and_nonfinite_anchors_rejected(self):
        c=self.c
        for anchors in (['left_ankle','left_ankle'],['invented'],['pelvis'],[None],'left_ankle'):
            with self.assertRaises(ValueError):jt.BoundTimeline(c.rig,c.profile,c.mapping,c.pp,c.model.nq,c.neutral,lower.recipe(),anchor_frames=anchors)
        with self.assertRaises(ValueError):jt.place_reference_root(c.rig,c.neutral,{'left_ankle':[0,0,float('nan')]})
    def test_anchor_solution_covariant_under_translation(self):
        c=self.c;initial=copy.deepcopy(c.neutral);initial['root_position']=[a+b for a,b in zip(initial['root_position'],[3,-2,4])]
        r=jt.BoundTimeline(c.rig,c.profile,c.mapping,c.pp,c.model.nq,initial,lower.recipe(),anchor_frames=lower.ANCHORS)
        expected=ref(c).person_at(5)
        self.assertLess(math.dist(r.person_at(5)['root_position'],[a+b for a,b in zip(expected['root_position'],[3,-2,4])]),1e-12)
    def test_knee_wrong_hinge_axis_rejected(self):
        c=self.c;p=lower.recipe();p['tracks']['left_knee']['axis']=[1,0,0]
        with self.assertRaises(ValueError):jt.BoundTimeline(c.rig,c.profile,c.mapping,c.pp,c.model.nq,c.neutral,p,anchor_frames=lower.ANCHORS)
    def test_speed_bound_and_neutral_initial_final(self):
        r=ref(self.c);spec=r.specification()
        self.assertEqual(spec['maximum_command_speed_deg_s']['left_knee'],18.75)
        self.assertEqual(spec['maximum_command_speed_deg_s']['left_hip'],9.375)
        for t in (0,1,9,12):self.assertLess(math.dist(r.person_at(t)['root_position'],self.c.neutral['root_position']),1e-12)
    def test_scalar_c2_and_placement_smooth_at_joins(self):
        r=ref(self.c);h=1e-4
        for t in (1,4,6,9):
            z1,z,z2=(r.person_at(t+d)['root_position'][2] for d in (-h,0,h))
            self.assertLess(abs((z2-z1)/(2*h)),1e-5);self.assertLess(abs((z2-2*z+z1)/(h*h)),.001)
    def test_invalid_reference_time(self):
        r=ref(self.c)
        for t in (True,-1,float('inf'),float('nan'),'2'):
            with self.assertRaises(ValueError):r(t)
    def test_original_unanchored_targets_byte_for_byte(self):
        c=self.c;path=Path(__file__).parent/'fixtures/joint_timeline_before.py'
        manifest=json.loads((Path(__file__).parent/'placement_manifest.json').read_text())
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),manifest['files'][study.REPLACEMENT]['before_sha256'])
        spec=importlib.util.spec_from_file_location('accepted_named_timeline_oracle',path)
        before=importlib.util.module_from_spec(spec);spec.loader.exec_module(before)
        plans=[jt.arm_recipe(sides,offsets) for sides,offsets in [
            (('left','right'),{'left':0.,'right':0.}), (('left',),{'left':0.}), (('right',),{'right':0.}),
            (('left','right'),{'left':0.,'right':2.}), (('left','right'),{'left':2.,'right':0.})]]
        plans += [jt.torso_recipe(),json.loads((ROOT/'data/mujoco_step45/report.json').read_text())['plan']['references']['left_lead_turn']]
        for plan in plans:
            new=jt.BoundTimeline(c.rig,c.profile,c.mapping,c.pp,c.model.nq,c.neutral,plan)
            old=before.BoundTimeline(c.rig,c.profile,c.mapping,c.pp,c.model.nq,c.neutral,plan)
            for i in range(round(plan['duration_s']*100)+1):
                self.assertEqual(json.dumps(new.person_at(i/100.),sort_keys=True),json.dumps(old.person_at(i/100.),sort_keys=True))


class MeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.c=context(ROOT)
    def evaluate(self,modifier=None,end=None):
        c=self.c;r=ref(c)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);s,ind,mj=fixture(c,r,out,modifier,end)
            basic=tm.analyze(mj,__import__('numpy'),c.model,out,s,r,c.bindings,c.mapping,c.bridge)
            v=tm.verdict(s,basic,ind,r,c.old_metrics.NOMINAL_LIMITS)
            m=measurements.analyze(out,s,r,c.bridge);lv=measurements.verdict(s,m,r)
            return s,m,v,lv
    def test_ideal_constructed_bend_passes_both_scoring_layers(self):
        s,m,v,lv=self.evaluate();self.assertTrue(v['passed']);self.assertTrue(lv['passed'])
        self.assertAlmostEqual(m['measured_bend_descent_m'],lower.design_geometry(self.c.rig)['ideal_pelvis_drop_m'],places=11)
    def test_stationary_body_rejected(self):
        s,m,v,lv=self.evaluate(lambda t,p:copy.deepcopy(self.c.neutral))
        self.assertFalse(v['passed']);self.assertFalse(lv['checks']['pelvis_descends_relative_to_feet'])
    def test_lowering_whole_rigid_body_is_not_a_bend(self):
        def modify(t,p):
            n=copy.deepcopy(self.c.neutral);n['root_position']=p['root_position'];return n
        s,m,v,lv=self.evaluate(modify)
        self.assertFalse(lv['checks']['pelvis_descends_relative_to_feet']);self.assertFalse(lv['checks']['both_heel_and_forefoot_landmarks_near_floor']);self.assertFalse(v['passed'])
    def test_correct_joint_angles_but_floating_feet_rejected(self):
        def modify(t,p):p['root_position']=copy.deepcopy(self.c.neutral['root_position']);return p
        s,m,v,lv=self.evaluate(modify)
        self.assertTrue(v['checks']['every_signed_hold_reached']);self.assertFalse(lv['checks']['both_heel_and_forefoot_landmarks_near_floor'])
    def test_partial_early_fall_is_outcome_not_exception(self):
        s,m,v,lv=self.evaluate(end=.3);self.assertFalse(v['passed']);self.assertFalse(lv['passed']);self.assertIsNone(m['measured_bend_descent_m'])
    def test_return_to_standing_required(self):
        r=ref(self.c)
        s,m,v,lv=self.evaluate(lambda t,p:r.person_at(5) if t>=6 else p)
        self.assertFalse(v['passed']);self.assertFalse(lv['checks']['leg_height_returns'])
    def test_each_foot_heel_and_forefoot_required(self):
        s,m,_,_=self.evaluate();r=ref(self.c)
        for key in measurements.MARKERS:
            bad=copy.deepcopy(m);bad['sole_material_marker_max_z_m'][key]=.006
            self.assertFalse(measurements.verdict(s,bad,r)['checks']['both_heel_and_forefoot_landmarks_near_floor'])
    def test_each_foot_rotation_required(self):
        s,m,_,_=self.evaluate();r=ref(self.c)
        for side in ('left','right'):
            bad=copy.deepcopy(m);bad['maximum_foot_rotation_after_settling_deg'][side]=3.01
            self.assertFalse(measurements.verdict(s,bad,r)['passed'])
    def test_lower_phase_failure_cannot_be_averaged_away(self):
        s,m,_,_=self.evaluate();r=ref(self.c);m['phase_tracking'][1]['rms_error_m']=.011
        self.assertLess(m['leg_height_tracking_rms_m'],.010);self.assertFalse(measurements.verdict(s,m,r)['checks']['leg_height_tracks_every_phase'])
    def test_missing_sole_measurement_rejected(self):
        s,m,_,_=self.evaluate();m['sole_material_marker_max_z_m'].pop('left_heel')
        with self.assertRaises(ValueError):measurements.verdict(s,m,ref(self.c))
    def test_nan_and_negative_error_rejected(self):
        s,m,_,_=self.evaluate()
        for value in (float('nan'),-1):
            bad=copy.deepcopy(m);bad['leg_height_tracking_rms_m']=value
            with self.assertRaises(ValueError):measurements.verdict(s,bad,ref(self.c))
    def test_inconsistent_descent_summary_rejected(self):
        s,m,_,_=self.evaluate();m['measured_bend_descent_m']+=.01
        with self.assertRaises(ValueError):measurements.verdict(s,m,ref(self.c))
    def test_narrowed_or_missing_phase_rejected(self):
        s,m,_,_=self.evaluate()
        for change in ('missing','window','count'):
            bad=copy.deepcopy(m)
            if change=='missing':bad['phase_tracking'].pop()
            elif change=='window':bad['phase_tracking'][1]['window_s'][0]+=.1
            else:bad['phase_tracking'][1]['samples']-=1
            with self.assertRaises(ValueError):measurements.verdict(s,bad,ref(self.c))
    def test_verdict_does_not_change_metrics_summary_or_limits(self):
        s,m,_,_=self.evaluate();old=copy.deepcopy((s,m,measurements.LIMITS));measurements.verdict(s,m,ref(self.c))
        self.assertEqual((s,m,measurements.LIMITS),old)
    def test_trace_target_clock_hash_and_pelvis_corruptions(self):
        c=self.c;r=ref(c)
        for change in ('target','clock','pelvis','hash','missing','nonfinite'):
            with tempfile.TemporaryDirectory() as td:
                out=Path(td);s,_,_=fixture(c,r,out);path=out/s['trace_file'];original=path.read_bytes()
                rows=[json.loads(x) for x in gzip.decompress(original).splitlines()]
                if change=='target':rows[10]['target_qpos'][0]+=.01
                elif change=='clock':rows[10]['time_seconds']+=.003
                elif change=='pelvis':rows[10]['pelvis_z_m']+=.01
                elif change=='missing':rows.pop(10)
                elif change=='nonfinite':rows[10]['qpos'][0]=float('nan')
                raw=gzip.compress(('\n'.join(json.dumps(row) for row in rows)+'\n').encode(),mtime=0);path.write_bytes(raw)
                if change!='hash':s['trace_sha256']=hashlib.sha256(raw).hexdigest()
                else:s['trace_sha256']='0'*64
                with self.assertRaises(ValueError):measurements.analyze(out,s,r,c.bridge)
    def test_independent_foot_drift_crosschecks_existing_recorder(self):
        c=self.c;r=ref(c)
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);s,_,_=fixture(c,r,out);s['foot_landmark_drift_after_half_second_m']=.1
            with self.assertRaisesRegex(ValueError,'foot drift'):measurements.analyze(out,s,r,c.bridge)


class EvidenceTests(unittest.TestCase):
    def test_fixed_three_trial_plan_and_both_rates_required(self):
        self.assertEqual(len(study.TRIALS),3);self.assertEqual(sum(round(d/dt) for _,_,dt,d in study.TRIALS),50000)
        trials=[{'label':n,'timestep_s':dt,'completed':True,'motion_verdict':{'passed':True}} for n,_,dt,_ in study.TRIALS]
        self.assertTrue(study.overall_outcome(trials)['passed']);trials[-1]['motion_verdict']['passed']=False
        self.assertFalse(study.overall_outcome(trials)['passed'])
        with self.assertRaises(ValueError):study.overall_outcome(trials[:-1])
    def test_new_baseline_uses_actual_accepted_combined_plan(self):
        c=context(ROOT);accepted=json.loads((ROOT/'data/mujoco_step45/report.json').read_text());plan=study.plan_record(accepted,c.control,c.old_metrics)
        self.assertEqual(plan['references']['upper_reference'],accepted['plan']['references']['left_lead_turn'])
        self.assertEqual(plan['numeric_joint_posture_contact_limits'],c.old_metrics.NOMINAL_LIMITS)
        self.assertFalse(plan['reference_root_translation_actuated']);self.assertFalse(plan['controller_changed'])
    def test_no_second_integrator_or_live_pose_setter(self):
        tree=ast.parse((Path(__file__).parent/'lower_study.py').read_text());run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
        calls=[n.func.attr for n in ast.walk(run) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        self.assertEqual(calls.count('run_trial'),1)
        for name in ('mj_step','mj_step1','mj_step2','mj_resetData'):self.assertNotIn(name,calls)
    def test_measurements_and_targets_do_not_advance_engine(self):
        for name in ('lower_reference.py','lower_metrics.py','payload/joint_timeline.py'):
            s=(Path(__file__).parent/name).read_text()
            for text in ('mj_step(', 'mj_forward(', 'MjData(', '.qpos[:]','.qvel[:]'):self.assertNotIn(text,s)
    def test_native_probe_explicitly_separate_from_trial(self):
        tree=ast.parse((Path(__file__).parent/'lower_study.py').read_text());probe=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='native_support_probe')
        attrs=[n.func.attr for n in ast.walk(probe) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        self.assertIn('mj_kinematics',attrs);self.assertNotIn('mj_step',attrs)
    def test_existing_output_fails_before_missing_checkpoint_or_engine(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td)/'data/occupied').mkdir(parents=True)
            with self.assertRaisesRegex(ValueError,'Output exists'):study.run(argparse.Namespace(project=td,output_name='occupied'))
    def test_unsafe_names_paths_and_symlinks(self):
        for name in ('','..','a/b','../x'):
            with self.assertRaises(ValueError):study.valid_name(name)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);(root/'link').symlink_to('/tmp',target_is_directory=True)
            for rel in ('../x','/tmp/x','link/file'):
                with self.assertRaises(ValueError):study.ordinary(root,rel)
    def test_strict_duplicate_and_nonfinite_json(self):
        for s in ('{"x":1,"x":2}','{"x":NaN}','{"x":Infinity}'):
            with self.assertRaises(ValueError):study.strict_json(s)
    def test_sources_compile_and_no_dependency_installation(self):
        for f in Path(__file__).parent.rglob('*.py'):compile(f.read_bytes(),str(f),'exec')
        s=(Path(__file__).parent/'run.sh').read_text()
        for text in ('pip install','uv pip','blender','sudo','apt-get'):self.assertNotIn(text,s)

if __name__=='__main__':
    print('Pure reference and constructed traces only. No native lower-body dynamics or balance claim.',flush=True)
    unittest.main(argv=[sys.argv[0],*remaining],verbosity=2)
