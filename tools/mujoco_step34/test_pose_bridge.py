#!/usr/bin/env python3
"""Standard-library contract tests. These deliberately do not emulate MuJoCo."""
import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
import pose_bridge as p

ROOT = Path.cwd().resolve()
RIG, SHOE, VALIDATE, SOURCES = p.bind_project(ROOT)


def mapping_reversed():
    mapping = {}
    address = 0
    for name in reversed(RIG.order):
        width = 7 if name == RIG.root else 4
        mapping[name] = {"qpos_address": address, "qpos_width": width}
        address += width
    return mapping, address


def person():
    return {"id": "dancer_001", "root_position": [1.2, -0.3, 1.0],
            "local_rotations": {"pelvis": p.axis_angle((0, 0, 1), .7),
                                "left_shoulder": p.axis_angle((1, 2, 3), -.4)}}


class XmlTests(unittest.TestCase):
    def setUp(self):
        self.xml = p.make_xml(RIG)
        self.tree = ET.fromstring(self.xml)

    def test_exact_parent_tree_and_offsets(self):
        seen = {}
        def visit(node, expected_parent):
            name = node.attrib['name'].removeprefix('body_')
            joint = RIG.joints[name]
            self.assertEqual(joint.parent, expected_parent)
            expected = (0., 0., 0.) if expected_parent is None else joint.offset
            self.assertEqual(tuple(map(float, node.attrib['pos'].split())), expected)
            self.assertEqual(node.attrib['quat'], '1 0 0 0')
            self.assertNotIn(name, seen)
            seen[name] = True
            for child in node.findall('body'):
                visit(child, name)
        for node in self.tree.find('worldbody').findall('body'):
            visit(node, None)
        self.assertEqual(set(seen), set(RIG.joints))

    def test_free_root_and_ball_children(self):
        self.assertEqual(len(self.tree.findall('.//freejoint')), 1)
        self.assertEqual(self.tree.find('.//freejoint').attrib['name'], 'joint_pelvis')
        self.assertEqual(self.tree.find('.//freejoint').attrib['align'], 'false')
        self.assertEqual(len(self.tree.findall('.//joint')), 31)
        for j in self.tree.findall('.//joint'):
            self.assertEqual(j.attrib['type'], 'ball')
            self.assertEqual(j.attrib['pos'], '0 0 0')

    def test_dynamics_scope_is_explicit(self):
        self.assertIn('KINEMATIC PARITY ONLY', self.xml)
        self.assertIn('Dummy inertials', self.xml)
        self.assertEqual(self.tree.find('option').attrib['gravity'], '0 0 0')
        self.assertEqual(self.tree.find('option/flag').attrib['contact'], 'disable')
        self.assertFalse(self.tree.findall('.//geom'))
        self.assertIsNone(self.tree.find('actuator'))
        self.assertEqual(len(self.tree.findall('.//inertial')), 32)

    def test_deterministic_and_source_rig_not_mutated(self):
        before = copy.deepcopy(RIG.joints)
        self.assertEqual(self.xml, p.make_xml(RIG))
        self.assertEqual(before, RIG.joints)

    def test_root_offset_is_not_accidentally_added(self):
        from kinematics import Joint, Rig
        rig = Rig([Joint('root', None, (9., 9., 9.)), Joint('child', 'root', (0., 0., 1.))])
        tree = ET.fromstring(p.make_xml(rig))
        self.assertEqual(tree.find('worldbody/body').attrib['pos'], '0 0 0')


class MappingTests(unittest.TestCase):
    def setUp(self):
        self.mapping, self.nq = mapping_reversed()

    def test_named_addresses_not_canonical_iteration_offsets(self):
        state = person()
        q = p.to_qpos(RIG, state, self.mapping, self.nq)
        returned = p.from_qpos(RIG, q, self.mapping, state['id'])
        p.compare_world(RIG.forward(state['local_rotations'], state['root_position']),
                        RIG.forward(returned['local_rotations'], returned['root_position']), 'roundtrip')
        self.assertEqual(returned['id'], state['id'])
        self.assertEqual(len(q), 131)

    def test_sparse_rotation_resets_not_previous_state(self):
        full = p.control_states(RIG)[-3][1]
        p.to_qpos(RIG, full, self.mapping, self.nq)
        blank = {'root_position': [0., 0., 1.], 'local_rotations': {}}
        recovered = p.from_qpos(RIG, p.to_qpos(RIG, blank, self.mapping, self.nq), self.mapping, 'blank')
        self.assertTrue(all(tuple(q) == p.IDENTITY for q in recovered['local_rotations'].values()))

    def test_opposite_and_nonunit_quaternions_normalized(self):
        original = person()
        other = copy.deepcopy(original)
        other['local_rotations'] = {name: [-3*x for x in q] for name, q in original['local_rotations'].items()}
        recovered = p.from_qpos(RIG, p.to_qpos(RIG, other, self.mapping, self.nq), self.mapping, 'same')
        p.compare_world(RIG.forward(original['local_rotations'], original['root_position']),
                        RIG.forward(recovered['local_rotations'], recovered['root_position']), 'signs')

    def test_unknown_joint_rejected(self):
        state = person(); state['local_rotations']['typo'] = [1, 0, 0, 0]
        with self.assertRaisesRegex(ValueError, 'Unknown'):
            p.to_qpos(RIG, state, self.mapping, self.nq)

    def test_invalid_root_rejected(self):
        for bad in ([0., 0., math.inf], [0., False, 1.], [0., 1.]):
            state = person(); state['root_position'] = bad
            with self.assertRaises(ValueError):
                p.to_qpos(RIG, state, self.mapping, self.nq)

    def test_invalid_quaternion_rejected(self):
        for bad in ([0, 0, 0, 0], [math.nan, 0, 0, 0], [True, 0, 0, 0], [1, 0, 0]):
            state = person(); state['local_rotations']['head'] = bad
            with self.assertRaises(ValueError):
                p.to_qpos(RIG, state, self.mapping, self.nq)

    def test_input_not_mutated(self):
        state = person(); before = copy.deepcopy(state)
        p.to_qpos(RIG, state, self.mapping, self.nq)
        self.assertEqual(before, state)

    def test_controls_reproducible_and_full_rotation_scope(self):
        cases = p.control_states(RIG)
        self.assertEqual(cases, p.control_states(RIG))
        self.assertEqual(len(cases), 17)
        for name, state in cases:
            p.validate_person(RIG, state)
        self.assertEqual(set(cases[7][1]['local_rotations']), set(RIG.joints))
        self.assertEqual(cases[-1][1]['local_rotations'], {})


class AuditTests(unittest.TestCase):
    def setUp(self):
        state = person()
        self.world = RIG.forward(state['local_rotations'], state['root_position'])

    def test_identity_and_quaternion_sign(self):
        positions, orientations = self.world
        flipped = {name: tuple(-x for x in q) for name, q in orientations.items()}
        self.assertEqual(p.compare_world(self.world, (positions, flipped), 'same'), (0., 0.))

    def test_one_millimetre_rejected(self):
        actual = copy.deepcopy(self.world)
        actual[0]['head'] = tuple(x + (.001 if i == 0 else 0.) for i, x in enumerate(actual[0]['head']))
        with self.assertRaisesRegex(ValueError, 'position error'):
            p.compare_world(self.world, actual, 'changed')

    def test_hidden_axial_orientation_error_rejected(self):
        actual = copy.deepcopy(self.world)
        actual[1]['head'] = p.axis_angle((0, 0, 1), .4)
        with self.assertRaisesRegex(ValueError, 'quaternion'):
            p.compare_world(self.world, actual, 'rotation')

    def test_missing_joint_and_nonfinite_rejected(self):
        actual = copy.deepcopy(self.world); del actual[0]['head']
        with self.assertRaises(ValueError): p.compare_world(self.world, actual, 'missing')
        actual = copy.deepcopy(self.world); actual[0]['head'] = (math.nan, 0., 0.)
        with self.assertRaises(ValueError): p.compare_world(self.world, actual, 'nan')


class FileTests(unittest.TestCase):
    def test_duplicate_keys_and_nonfinite_constants_rejected(self):
        for raw in ('{"a": 1, "a": 2}', '{"a": NaN}', '{"a": Infinity}'):
            with self.assertRaises(ValueError): p.strict_json(raw)

    def test_paths_reject_escape_and_symlinks(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for path in ('../escape', '/tmp/escape', ''):
                with self.assertRaises(ValueError): p.project_path(root, path)
            (root / 'link').symlink_to(root / 'destination')
            with self.assertRaises(ValueError): p.project_path(root, 'link/file')

    def test_existing_output_not_overwritten(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'report.json'
            p.save_json_new(path, {'value': 1})
            before = path.read_bytes()
            with self.assertRaises(FileExistsError): p.save_json_new(path, {'value': 2})
            self.assertEqual(path.read_bytes(), before)

    def test_changed_input_detected(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'source.json'; path.write_bytes(b'original')
            p.ensure_unchanged({str(path): b'original'})
            path.write_bytes(b'edited')
            with self.assertRaises(ValueError): p.ensure_unchanged({str(path): b'original'})

    def test_accepted_local_source_matches_report(self):
        clip, evidence, ids = p.validate_evidence(ROOT, 'data/phrase_step33.json',
                         'data/phrase_step33_inspection_rechecked_report.json', VALIDATE)
        self.assertEqual(len(clip['frames']), 192)
        self.assertEqual(len(ids), 10)
        p.ensure_unchanged(evidence)

    def test_modified_source_or_unsuccessful_report_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d); (root / 'data').mkdir()
            clip = {'schema': 'dancemotion.scene.v1', 'fps': 24, 'frames': [
                {'frame': 1, 'people': [person()]}]}
            raw = json.dumps(clip).encode()
            (root / 'data/source.json').write_bytes(raw)
            report = {'status': 'INSPECTION_SCENE_VERIFIED', 'source_manifest': 'data/source.json',
                      'source_sha256': p.digest(raw), 'source_samples': 1, 'fps': 24,
                      'person_states_checked': 1, 'person_count': 1}
            report_path = root / 'data/report.json'
            report_path.write_text(json.dumps(report))
            p.validate_evidence(root, 'data/source.json', 'data/report.json', VALIDATE)
            (root / 'data/source.json').write_bytes(raw + b' ')
            with self.assertRaisesRegex(ValueError, 'digest'):
                p.validate_evidence(root, 'data/source.json', 'data/report.json', VALIDATE)
            (root / 'data/source.json').write_bytes(raw)
            report['status'] = 'FAILED'; report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'not successful'):
                p.validate_evidence(root, 'data/source.json', 'data/report.json', VALIDATE)

    def test_no_native_physics_or_rendering_call_in_bridge(self):
        import ast
        tree = ast.parse(Path(p.__file__).read_text())
        attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.assertNotIn('mj_step', attributes)
        self.assertNotIn('mj_forward', attributes)
        self.assertNotIn('launch_passive', attributes)
        self.assertIn('mj_kinematics', attributes)


if __name__ == '__main__':
    unittest.main(verbosity=2)
