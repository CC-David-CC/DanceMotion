#!/usr/bin/env python3
"""Standard-library contract tests. Does not import or execute MuJoCo."""
import argparse
import ast
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
from bootstrap import load_bridge
parser = argparse.ArgumentParser()
parser.add_argument('--project', default='.')
args, rest = parser.parse_known_args()
ROOT = Path(args.project).resolve()
bridge, _ = load_bridge(ROOT)
rig, shoe, validate, _ = bridge.bind_project(ROOT)
import physical_profile as pp
from qualify import require_freefall, validate_receipts
PROFILE = pp.joint_profile(rig)
GEOMS = pp.proxy_geometries(rig)
CLIP = bridge.strict_json((ROOT/'data/phrase_step33.json').read_bytes())


def layout(reverse=False):
    names = list(rig.order)
    if reverse:
        names.reverse()
    mapping = {}
    address = 0
    for name in names:
        n = {'free':7,'ball':4,'hinge':1,'fixed':0}[PROFILE[name]['type']]
        mapping[name] = {'qpos_address': address if n else None}
        address += n
    return mapping, address


def pose():
    return {'id':'test','root_position':[.3,-.2,1.3],'local_rotations':{}}


def qaxis(axis, degrees):
    length = math.hypot(*axis)
    a = math.radians(degrees)/2
    return [math.cos(a), *(math.sin(a)*x/length for x in axis)]


class MappingTests(unittest.TestCase):
    def roundtrip(self, state, reverse=False):
        mapping, nq = layout(reverse)
        encoded = pp.encode_qpos(rig,state,mapping,PROFILE,nq)
        decoded = pp.canonical_from_qpos(rig,encoded,mapping,PROFILE,state['id'])
        return bridge.compare_world(rig.forward(state['local_rotations'],state['root_position']),
            rig.forward(decoded['local_rotations'],decoded['root_position']),'pure_roundtrip')

    def test_full_source_all_1920_states(self):
        count = 0
        for frame in CLIP['frames']:
            for person in frame['people']:
                self.roundtrip(person)
                count += 1
        self.assertEqual(count,1920)

    def test_addresses_are_named_not_ordered(self):
        self.roundtrip(CLIP['frames'][110]['people'][5], reverse=True)

    def test_root_rotation_translation_preserved(self):
        p = pose();p['local_rotations']['pelvis'] = qaxis((1,2,3),140)
        self.roundtrip(p)

    def test_fixed_frame_rotation_rejected(self):
        p = pose();p['local_rotations']['left_midfoot'] = qaxis((1,0,0),1)
        with self.assertRaisesRegex(ValueError,'fixes the frame'):
            self.roundtrip(p)

    def test_fixed_frame_negative_identity_accepted(self):
        p = pose();p['local_rotations']['left_midfoot'] = [-1,0,0,0]
        self.roundtrip(p)

    def test_wrong_hinge_axis_rejected(self):
        p = pose();p['local_rotations']['left_ankle'] = qaxis((0,1,0),10)
        with self.assertRaisesRegex(ValueError,'hinge axis'):
            self.roundtrip(p)

    def test_hinge_limits_rejected(self):
        p = pose();p['local_rotations']['left_knee'] = qaxis((-1,0,0),160)
        with self.assertRaisesRegex(ValueError,'hinge range'):
            self.roundtrip(p)

    def test_ball_limits_rejected(self):
        p = pose();p['local_rotations']['lumbar'] = qaxis((0,0,1),40)
        with self.assertRaisesRegex(ValueError,'ball range'):
            self.roundtrip(p)

    def test_opposite_and_scaled_quaternion(self):
        p = pose();p['local_rotations']['left_ankle'] = [-2*x for x in qaxis((1,0,0),-35)]
        self.roundtrip(p)

    def test_nonfinite_zero_unknown_quaternions(self):
        for name,value in [('lumbar',[float('nan'),0,0,0]),('lumbar',[0,0,0,0]),('unknown',[1,0,0,0])]:
            p=pose();p['local_rotations'][name]=value
            with self.assertRaises(ValueError): self.roundtrip(p)

    def test_sparse_pose_resets_every_slot(self):
        m,n = layout()
        pp.encode_qpos(rig,CLIP['frames'][100]['people'][0],m,PROFILE,n)
        decoded=pp.canonical_from_qpos(rig,pp.encode_qpos(rig,pose(),m,PROFILE,n),m,PROFILE,'test')
        self.assertTrue(all(q==[1.,0.,0.,0.] for q in decoded['local_rotations'].values()))

    def test_decode_does_not_clamp_dynamic_limit_violation(self):
        m,n=layout();q=pp.encode_qpos(rig,pose(),m,PROFILE,n)
        q[m['left_knee']['qpos_address']]=math.radians(151)
        p=pp.canonical_from_qpos(rig,q,m,PROFILE,'test')
        self.assertAlmostEqual(pp.angle_about_axis(p['local_rotations']['left_knee'],PROFILE['left_knee']['axis'],'knee'),math.radians(151))

    def test_overlap_or_missing_slots_rejected(self):
        m,n=layout();m['left_knee']['qpos_address']=0
        with self.assertRaisesRegex(ValueError,'Overlapping'): pp.encode_qpos(rig,pose(),m,PROFILE,n)
        m,n=layout()
        with self.assertRaisesRegex(ValueError,'Incomplete'): pp.encode_qpos(rig,pose(),m,PROFILE,n+1)

    def test_no_input_mutation(self):
        p=copy.deepcopy(CLIP['frames'][100]['people'][0]);before=copy.deepcopy(p)
        self.roundtrip(p);self.assertEqual(p,before)


class GeometryTests(unittest.TestCase):
    def test_exact_capsule_authority(self):
        from surface_geometry import body_capsules
        caps=body_capsules(rig)
        rigid=[g for g in GEOMS if g['type']!='mesh']
        self.assertEqual(len(caps),25);self.assertEqual(len(rigid),25)
        for c,g in zip(caps,rigid):
            self.assertEqual((g['owner'],g['radius'],g['reference_capsule']),(c.start,c.radius,c.name))

    def test_foot_sections_not_whole_foot_hull(self):
        feet=[g for g in GEOMS if g['type']=='mesh']
        self.assertEqual(len(feet),12)
        for g in feet:
            i=g['section'];self.assertEqual(g['reference_vertex_indices'],list(range(12*i,12*(i+2))))
            self.assertEqual(g['owner'],g['side']+('_ankle' if i<4 else '_mtp'))
            self.assertEqual(len(g['vertices']),24)

    def test_all_source_support_and_declared_vertex_mismatch(self):
        support=displacement=0.
        for frame in CLIP['frames']:
            for person in frame['people']:
                a,b=pp.source_proxy_audit(rig,person,GEOMS)
                support=max(support,a);displacement=max(displacement,b)
        self.assertLess(support,1e-12)
        self.assertGreater(displacement,.02)
        self.assertLess(displacement,.025)
        print(f'Foot source audit: support_error={support:.12g} m; corresponding_vertex_displacement={displacement:.12g} m',flush=True)

    def test_deliberately_shifted_sole_detected(self):
        gs=copy.deepcopy(GEOMS)
        for g in gs:
            if g['type']=='mesh':
                for p in g['vertices']: p[2]-=.001
        error,_=pp.source_proxy_audit(rig,CLIP['frames'][0]['people'][0],gs)
        self.assertGreater(error,.00099)

    def test_frame_binding_is_rigid_under_root_rotation(self):
        p=pose();p['local_rotations']['pelvis']=qaxis((1,1,1),90)
        pos,ori=rig.forward(p['local_rotations'],p['root_position'])
        for g in GEOMS:
            before=math.dist(g.get('vertices',[g.get('start'),g.get('end')])[0],g.get('vertices',[g.get('start'),g.get('end')])[-1])
            points=pp.proxy_world_points(g,pos,ori)
            self.assertAlmostEqual(math.dist(points[0],points[-1]),before,places=12)

    def test_profile_factories_do_not_share_state(self):
        p=pp.joint_profile(rig);p['lumbar']['range_rad'][1]=0
        self.assertGreater(pp.joint_profile(rig)['lumbar']['range_rad'][1],0)
        gs=pp.proxy_geometries(rig);gs[-1]['vertices'][0][0]=99
        self.assertNotEqual(pp.proxy_geometries(rig)[-1]['vertices'][0][0],99)


class XmlTests(unittest.TestCase):
    def setUp(self): self.xml=ET.fromstring(pp.make_xml(rig,PROFILE,GEOMS))

    def test_one_model_same_canonical_parent_tree(self):
        bodies=self.xml.findall('.//body')
        self.assertEqual(len(bodies),32)
        lookup={b.get('name'):b for b in bodies}
        for n in rig.order:
            parent=rig.joints[n].parent
            if parent:
                self.assertIn(lookup['body_'+n],list(lookup['body_'+parent]))

    def test_no_dummy_inertials_no_actuators_supports(self):
        self.assertFalse(self.xml.findall('.//inertial'))
        self.assertIsNone(self.xml.find('actuator'))
        self.assertIsNone(self.xml.find('equality'))
        self.assertEqual(self.xml.find('compiler').get('inertiafromgeom'),'true')
        self.assertEqual(float(self.xml.find('compiler').get('settotalmass')),70.)

    def test_joint_domain_and_dofs(self):
        p=pp.profile_record(rig,PROFILE,GEOMS)
        self.assertEqual(p['joint_kinds'],{'free':1,'ball':9,'hinge':8,'fixed':14})
        self.assertEqual(len(self.xml.findall('.//joint')),17)
        self.assertEqual(len(self.xml.findall('.//freejoint')),1)

    def test_collision_scope_and_engine_settings(self):
        floor=self.xml.find(".//geom[@name='floor']")
        actor=self.xml.find('default/geom')
        self.assertEqual((floor.get('contype'),floor.get('conaffinity')),('1','2'))
        self.assertEqual((actor.get('contype'),actor.get('conaffinity')),('2','1'))
        self.assertEqual(self.xml.find('option').get('gravity'),'0 0 -9.81')
        self.assertEqual(self.xml.find('option/flag').get('autoreset'),'disable')

    def test_every_mesh_is_explicit_convex_section(self):
        self.assertEqual(len(self.xml.findall('asset/mesh')),12)
        for mesh in self.xml.findall('asset/mesh'):
            self.assertEqual(mesh.get('inertia'),'convex')
            self.assertEqual(len(mesh.get('vertex').split()),72)

    def test_deterministic_and_invalid_timestep(self):
        self.assertEqual(pp.make_xml(rig,PROFILE,GEOMS),pp.make_xml(rig,PROFILE,GEOMS))
        for h in (0,-1,.003,float('nan'),True):
            with self.assertRaises(ValueError): pp.make_xml(rig,PROFILE,GEOMS,h)


class EvidenceTests(unittest.TestCase):
    def test_prior_receipt_chain(self):
        report,_=validate_receipts(ROOT,bridge,CLIP,{})
        self.assertEqual(report['status'],'MUJOCO_POSE_BRIDGE_VERIFIED')

    def test_analytical_freefall_and_corruption(self):
        h=.001;n=100;g=[0.,0.,-9.81];initial=[.2,-.1,1.2]
        r={'timestep_seconds':h,'simulation_steps':n,'initial_com_m':initial,
           'final_com_m':[initial[i]+.5*g[i]*h*h*n*(n+1) for i in range(3)],
           'final_com_velocity_m_s':[x*h*n for x in g],
           'active_contact_samples':0,'maximum_floor_vertical_force_N':0}
        require_freefall(r,g,bridge.require)
        r['final_com_m'][2]+=.001
        with self.assertRaisesRegex(ValueError,'Freefall mismatch'): require_freefall(r,g,bridge.require)

    def test_freefall_false_contact_rejected(self):
        r={'timestep_seconds':.001,'simulation_steps':100,'initial_com_m':[0,0,1],
           'final_com_m':[0,0,1],'final_com_velocity_m_s':[0,0,0],
           'active_contact_samples':1,'maximum_floor_vertical_force_N':0}
        with self.assertRaisesRegex(ValueError,'floor forces'): require_freefall(r,[0,0,0],bridge.require)

    def test_no_state_assignment_in_integration_loop(self):
        tree=ast.parse((Path(__file__).parent/'qualify.py').read_text())
        fun=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_trial')
        loop=next(n for n in ast.walk(fun) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='step')
        for node in ast.walk(loop):
            if isinstance(node,(ast.Assign,ast.AugAssign,ast.AnnAssign)):
                targets=node.targets if isinstance(node,ast.Assign) else [node.target]
                for target in targets:
                    self.assertFalse(any(isinstance(a,ast.Attribute) and a.attr in {'qpos','qvel','time'} for a in ast.walk(target)))
        calls=[n.func.attr for n in ast.walk(loop) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)]
        self.assertIn('mj_step',calls);self.assertNotIn('mj_resetData',calls)

    def test_no_package_install_or_blender_call(self):
        script=(Path(__file__).parent/'run.sh').read_text()
        self.assertNotIn('pip install',script);self.assertNotIn('uv ',script)
        self.assertNotIn('blender --',script)

    def test_outputs_create_only(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'report.json';bridge.save_json_new(p,{'status':'example'})
            with self.assertRaises(FileExistsError): bridge.save_json_new(p,{})
            self.assertEqual(json.loads(p.read_text()),{'status':'example'})

    def test_nonfinite_duplicate_json_and_path_escape(self):
        for raw in ('{"a":1,"a":2}','{"a":NaN}'):
            with self.assertRaises(ValueError): bridge.strict_json(raw)
        for name in ('../outside','/tmp/outside'):
            with self.assertRaises(ValueError): bridge.project_path(ROOT,name)


if __name__=='__main__':
    unittest.main(argv=[sys.argv[0],*rest],verbosity=2)
