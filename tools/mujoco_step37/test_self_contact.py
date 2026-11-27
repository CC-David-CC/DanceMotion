#!/usr/bin/env python3
"""Contract and artificial-array tests. No native MuJoCo stepping or standing."""
from __future__ import annotations
import argparse
import ast
import copy
import importlib
import itertools
import json
import math
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace as NS
import xml.etree.ElementTree as ET

sys.dont_write_bytecode=True
p=argparse.ArgumentParser();p.add_argument('--project',default='.');p.add_argument('--runner-dir')
a,other=p.parse_known_args();ROOT=Path(a.project).resolve()
RUNNER=Path(a.runner_dir).resolve() if a.runner_dir else ROOT/'tools/mujoco_step36'
sys.path.insert(0,str(RUNNER))
from bind_existing import bind,accepted_inputs
import posture_control as control
import contact_observations as observations
from collision_policy import (build_policy,add_contacts,verify_only_contacts_added,rigid_links,
    convex_distance,convex_hull_triangles,point_triangle,point_segment,PAIR_SETTINGS)
from qualify_self_contact import qualification_outcome
bridge,rig,pp,ground,validate,snapshots=bind(ROOT)
clip,receipt,base_xml,profile,geoms,mass=accepted_inputs(ROOT,bridge,rig,pp,ground,validate,snapshots)
from surface_geometry import body_capsules
from upper_phrase import arm_clearance_pairs
CAPS=body_capsules(rig)
POLICY=build_policy(rig,profile,geoms,CAPS,pp.proxy_world_points)
XML=control.make_actuated_xml(base_xml,control.channels_for(profile))


class HullDistanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cube=list(itertools.product((-1.,1.),repeat=3));cls.hull=convex_hull_triangles(cls.cube)
    def test_cube_inside_boundary_and_outside(self):
        for pos,want in [((0,0,0),0),((1,0,0),0),((2,0,0),1),((2,2,2),math.sqrt(3))]:
            self.assertAlmostEqual(convex_distance(pos,self.hull),want)
    def test_triangle_regions(self):
        abc=((0,0,0),(1,0,0),(0,1,0))
        for pos,want in [((.2,.2,2),2),((2,0,0),1),((-.3,0,0),.3),((1,1,0),math.sqrt(.5))]:
            self.assertAlmostEqual(point_triangle(pos,*abc),want)
    def test_segment_degenerate_and_endpoints(self):
        self.assertEqual(point_segment((1,0,0),(0,0,0),(0,0,0)),1)
        self.assertEqual(point_segment((.5,1,0),(0,0,0),(1,0,0)),1)
    def test_hull_translation(self):
        shift=(10,-4,7);v=[tuple(x+y for x,y in zip(p,shift)) for p in self.cube]
        self.assertAlmostEqual(convex_distance((12,-4,7),convex_hull_triangles(v)),1)
    def test_invalid_vertices(self):
        for v in [[],[(0,0,math.nan)]*4,[(0,0,0)]*4]:
            with self.assertRaises(ValueError):convex_hull_triangles(v)


class PolicyTests(unittest.TestCase):
    def test_every_pair_has_one_reason(self):
        enabled={tuple(p) for p in POLICY['enabled_pairs']};excluded={tuple(p['pair']) for p in POLICY['excluded_pairs']}
        self.assertFalse(enabled&excluded)
        allpairs=set(itertools.combinations(sorted(g['name'] for g in geoms),2))
        self.assertEqual(enabled|excluded,allpairs);self.assertEqual(len(allpairs),666)
    def test_original_95_not_sacrificed(self):
        enabled={tuple(p) for p in POLICY['enabled_pairs']}
        arm=arm_clearance_pairs(CAPS);self.assertEqual(len(arm),95)
        for x,y in arm:self.assertIn(tuple(sorted(('surface_'+x.name,'surface_'+y.name))),enabled)
    def test_recorded_overlap_pairs_are_enabled(self):
        path=ROOT/'data/step36_arm_clearance_audit.json'
        audit=bridge.strict_json(path.read_bytes())
        failed=next(t for t in audit['trials'] if t['trial']=='passive_1000hz')
        enabled={tuple(p) for p in POLICY['enabled_pairs']}
        for item in failed['overlap_pair_summaries']:
            self.assertIn(tuple(sorted('surface_'+n for n in item['pair'])),enabled)
    def test_separated_limb_pairs_including_feet(self):
        enabled={tuple(p) for p in POLICY['enabled_pairs']}
        for pair in [('surface_left_elbow_to_left_wrist','surface_pelvis_volume'),
                     ('surface_left_shoulder_to_left_elbow','surface_right_shoulder_to_right_elbow'),
                     ('surface_left_palm_pad','surface_right_hip_to_right_knee'),
                     ('sole_left_section_05','sole_right_section_05')]:self.assertIn(tuple(sorted(pair)),enabled)
    def test_junctions_not_repelling_themselves(self):
        excluded={tuple(p['pair']):p for p in POLICY['excluded_pairs']}
        self.assertEqual(excluded[tuple(sorted(('surface_chest_to_left_shoulder','surface_left_shoulder_to_left_elbow')))]['reason'],'shared_joint_attachment')
        self.assertEqual(excluded[tuple(sorted(('sole_left_section_00','sole_left_section_03')))]['reason'],'same_rigid_link')
    def test_do_not_exclude_whole_parent_links(self):
        enabled={tuple(p) for p in POLICY['enabled_pairs']}
        self.assertIn(tuple(sorted(('surface_left_shoulder_to_left_elbow','surface_chest_to_neck'))),enabled)
    def test_no_pose_data_used_for_policy(self):
        source=Path(__file__).with_name('collision_policy.py').read_text()
        self.assertNotIn('report.json',source);self.assertNotIn('passive_1000hz',source)
    def test_deterministic_no_shared_state(self):
        before=copy.deepcopy((profile,geoms))
        other=build_policy(rig,profile,geoms,CAPS,pp.proxy_world_points)
        self.assertEqual(POLICY,other);self.assertEqual((profile,geoms),before)
        other['enabled_pairs'][0][0]='bad';self.assertNotEqual(other,POLICY)
    def test_fixed_frames_share_rigid_link(self):
        links,_=rigid_links(rig,profile)
        self.assertEqual(links['chest'],links['thoracic']);self.assertEqual(links['left_palm'],links['left_wrist'])
        self.assertNotEqual(links['left_wrist'],links['left_elbow'])
    def test_xml_only_contact_table_added(self):
        new=add_contacts(XML,POLICY);verify_only_contacts_added(XML,new,POLICY)
        root=ET.fromstring(new);self.assertEqual(len(root.find('contact')),609)
        self.assertEqual(root.find('actuator').attrib,ET.fromstring(XML).find('actuator').attrib)
    def test_mechanics_gain_and_mask_mutations_rejected(self):
        original=add_contacts(XML,POLICY)
        for path,attr,value in [('compiler','settotalmass','71'),('default/geom','conaffinity','3'),
                    ('option','timestep','.0001'),('actuator/general','gainprm','2')]:
            tree=ET.fromstring(original);tree.find(path).set(attr,value)
            with self.assertRaises(ValueError):verify_only_contacts_added(XML,ET.tostring(tree,encoding='unicode'),POLICY)
    def test_graph_corruption_rejected(self):
        for kind in ('remove','setting','unknown'):
            tree=ET.fromstring(add_contacts(XML,POLICY));contact=tree.find('contact')
            if kind=='remove':contact.remove(contact[0])
            else:contact[0].set('geom1' if kind=='unknown' else 'margin','unknown' if kind=='unknown' else '.1')
            with self.assertRaises(ValueError):verify_only_contacts_added(XML,ET.tostring(tree,encoding='unicode'),POLICY)
    def test_duplicate_and_floor_pairs_rejected(self):
        for pair in [POLICY['enabled_pairs'][0],['floor',POLICY['enabled_pairs'][0][0]]]:
            bad=copy.deepcopy(POLICY);bad['enabled_pairs'].append(pair)
            with self.assertRaises(ValueError):add_contacts(XML,bad)
    def test_preexisting_graph_rejected(self):
        with self.assertRaises(ValueError):add_contacts(add_contacts(XML,POLICY),POLICY)


class ObserverTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        self.np=np
        self.names=['floor','sole_left_section_00','surface_left_elbow_to_left_wrist','surface_pelvis_volume']
        self.mj=NS(mjtObj=NS(mjOBJ_GEOM=1),mjtGeom=NS(mjGEOM_SPHERE=2,mjGEOM_CAPSULE=3,mjGEOM_MESH=4),
            mj_id2name=lambda m,t,i:self.names[i],
            mj_contactForce=lambda m,d,i,f:f.__setitem__(slice(None),d.forces[i]),
            mj_geomDistance=lambda m,d,a,b,c,w:d.gap)
        self.model=NS(ngeom=4,npair=1,geom_bodyid=np.array([0,1,2,3]),
            pair_geom1=np.array([2]),pair_geom2=np.array([3]),geom_type=np.array([0,2,2,2]),
            geom_rbound=np.array([0,.1,.1,.1]),geom_size=np.array([[0,0,0],[.1,0,0],[.1,0,0],[.1,0,0]]))
        self.data=NS(ncon=0,contact=[],forces=[],time=.2,gap=-.001,
            geom_xpos=np.array([[0,0,0],[0,0,.1],[0,0,.3],[.19,0,.3]],dtype=float))
    def observer(self):return observations.ContactObserver(self.mj,self.np,self.model,0)
    def add_contact(self,a,b,force,dist=-.001):
        self.data.contact.append(NS(geom1=a,geom2=b,dist=dist,efc_address=0,frame=self.np.eye(3).ravel()))
        self.data.forces.append(self.np.array(force,dtype=float));self.data.ncon+=1
    def test_self_force_is_not_floor_support(self):
        self.add_contact(2,3,[123,0,0,0,0,0]);result=self.observer().measure(self.data,1)
        self.assertTrue(self.np.all(result['floor_force_world_N']==0));self.assertFalse(result['nonsole_floor_support'])
        self.assertEqual(len(result['self_contacts']),1)
    def test_floor_and_internal_force_are_separate(self):
        self.add_contact(0,1,[700,0,0,0,0,0]);self.add_contact(2,3,[123,0,0,0,0,0])
        result=self.observer().measure(self.data,1)
        self.assertEqual(result['floor_force_world_N'].tolist(),[700.,0.,0.]);self.assertEqual(result['active_floor_contacts'],1)
        self.assertFalse(result['nonsole_floor_support'])
    def test_floor_force_sign_uses_geom_order(self):
        self.add_contact(1,0,[700,0,0,0,0,0]);self.assertEqual(self.observer().measure(self.data,1)['floor_force_world_N'][0],-700.)
    def test_nonsole_only_for_external_contacts(self):
        self.add_contact(0,2,[10,0,0,0,0,0]);self.assertTrue(self.observer().measure(self.data,1)['nonsole_floor_support'])
    def test_unknown_contact_pair_rejected(self):
        self.add_contact(1,2,[10,0,0,0,0,0])
        with self.assertRaisesRegex(ValueError,'Undeclared'):self.observer().measure(self.data,1)
    def test_nonfinite_contact_rejected(self):
        self.add_contact(2,3,[math.nan,0,0,0,0,0])
        with self.assertRaises(ValueError):self.observer().measure(self.data,1)
    def test_geometric_penetration_measured_when_collisions_off(self):
        self.model.npair=0;self.model.pair_geom1=self.np.array([]);self.model.pair_geom2=self.np.array([])
        obs=observations.ContactObserver(self.mj,self.np,self.model,0,[[self.names[2],self.names[3]]])
        result=obs.measure(self.data,1);self.assertEqual(result['self_gap_capped_m'],-.001)
        self.assertEqual(obs.summary()['active_self_contact_samples'],0)
    def test_invalid_bounding_sphere_rejected(self):
        self.model.geom_rbound[2]=.05
        with self.assertRaises(ValueError):self.observer()
    def test_observer_does_not_mutate_data(self):
        self.add_contact(2,3,[1,0,0,0,0,0]);before=self.data.geom_xpos.copy()
        self.observer().measure(self.data,1)
        self.assertTrue(self.np.array_equal(before,self.data.geom_xpos));self.assertEqual(self.data.time,.2)
    def test_cap_means_separation_not_exact_large_distance(self):
        self.data.geom_xpos[3,0]=10
        result=self.observer().measure(self.data,1)
        self.assertEqual(result['self_gap_capped_m'],observations.CUTOFF_M);self.assertIsNone(result['self_gap_pair'])


class OutcomeTests(unittest.TestCase):
    def good(self):
        out=[]
        for label in ('no_selfcontact_1000hz','passive_1000hz','passive_2000hz','hold_1000hz','hold_2000hz','tilt_forward_1000hz'):
            out.append({'label':label,'completed':True,'duration_s':.68 if 'hold' not in label and 'tilt' not in label else 4.,
                'self_contact_observations':{'minimum_gap_capped_m':-.12 if label.startswith('no_') else -.001,
                    'minimum_self_contact_distance_m':-.001,'active_self_contact_samples':10},
                'independent_clearance':{'scope':{'within_experimental_5mm_contact_budget':True}},
                'posture_hold':{'passed':True}})
        return out
    def test_success_requires_contact_and_holds(self):self.assertTrue(qualification_outcome(self.good())['passed'])
    def test_deep_overlap_is_recorded_failure(self):
        t=self.good();t[1]['self_contact_observations']['minimum_gap_capped_m']=-.12
        self.assertFalse(qualification_outcome(t)['passed'])
    def test_no_reaction_not_a_pass(self):
        t=self.good();t[1]['self_contact_observations']['active_self_contact_samples']=0
        self.assertFalse(qualification_outcome(t)['passed'])
    def test_standing_failure_not_hidden(self):
        t=self.good();t[3]['posture_hold']['passed']=False
        r=qualification_outcome(t);self.assertTrue(r['self_contact_response_qualified']);self.assertFalse(r['passed'])
    def test_independent_geometry_overrides_contact_list(self):
        t=self.good();t[1]['independent_clearance']['scope']['within_experimental_5mm_contact_budget']=False
        self.assertFalse(qualification_outcome(t)['passed'])
    def test_no_integration_loop_in_new_orchestrator(self):
        source=Path(__file__).with_name('qualify_self_contact.py').read_text()
        self.assertNotIn('mj.mj_step(',source);self.assertIn('exp.run_trial(',source)
    def test_controller_and_criteria_unchanged(self):
        import hashlib
        self.assertEqual(hashlib.sha256((RUNNER/'posture_control.py').read_bytes()).hexdigest(),
            '442812e6115d7ed472ead6a58d31016858e6d725fc81eef1915997a8de5e9d10')
    def test_every_modified_integration_state_measured(self):
        source=(RUNNER/'experiment.py').read_text()
        self.assertIn('observer.measure(data,',source);self.assertNotIn('ground.contact_measurements(',source)
        self.assertNotIn('nonsole_support(',source)
    def test_no_hardcoded_gain_retuning_or_model_installs(self):
        source=Path(__file__).with_name('qualify_self_contact.py').read_text()
        self.assertNotIn('pip install',source);self.assertNotIn('GAINS[',source)

if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result=unittest.TextTestRunner(verbosity=2).run(suite);bridge.ensure_unchanged(snapshots)
    print('SELF_CONTACT_CONTRACT_TESTS_PASS' if result.wasSuccessful() else 'SELF_CONTACT_CONTRACT_TESTS_FAILED')
    print('Contract tests and artificial arrays only; no native self-contact response established.')
    raise SystemExit(0 if result.wasSuccessful() else 1)
