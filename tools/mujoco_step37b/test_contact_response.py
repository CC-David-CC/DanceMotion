#!/usr/bin/env python3
"""Contract, actual-input and artificial-array checks; NO MuJoCo execution."""
from __future__ import annotations
import argparse
import ast
import copy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
import xml.etree.ElementTree as ET
sys.dont_write_bytecode = True
import contact_response_study as study
p = argparse.ArgumentParser(); p.add_argument('--project', default='.')
args, rest = p.parse_known_args(); ROOT = Path(args.project).resolve()
PRIOR, POLICY, XML, SNAPSHOTS = study.load_receipt(ROOT)
sys.path.insert(0, str(ROOT/'tools/mujoco_step37'))
q37 = importlib.import_module('qualify_self_contact')


class RecipeTests(unittest.TestCase):
    def test_fixed_plan_budget_and_step_count(self):
        plan = study.plan_record('mujoco_step37b')
        self.assertEqual(plan['maximum_planned_integration_steps'], 54120)
        self.assertEqual(plan['self_penetration_budget_m'], .005)
        self.assertEqual([r['normal_solref'][0] for r in plan['recipes']], [.01, .005, .0025])
        self.assertFalse(plan['automatic_promotion'])
    def test_all_609_pairs_changed_uniformly(self):
        for _, tau in study.RECIPES:
            out = study.response_xml(XML, POLICY, tau)
            pairs = ET.fromstring(out).find('contact')
            self.assertEqual(len(pairs), 609)
            self.assertTrue(all(study.numbers(n.get('solref'), 2) == [tau, 1.] for n in pairs))
    def test_original_effective_tangential_response_preserved(self):
        for _, tau in study.RECIPES:
            out = study.response_xml(XML, POLICY, tau)
            self.assertTrue(all(n.get('solreffriction') == '0.01 1' for n in ET.fromstring(out).find('contact')))
    def test_all_nonresponse_xml_identical(self):
        for _, tau in study.RECIPES:
            study.verify_xml_delta(XML, study.response_xml(XML, POLICY, tau), POLICY, tau)
    def test_reject_changed_geometry_mass_solver_floor_and_controller(self):
        selectors = [('.//geom[@name="floor"]', 'size', '9 6 0.1'),
                     ('.//compiler', 'settotalmass', '71'),
                     ('.//option', 'iterations', '99'),
                     ('.//default/geom', 'solref', '.005 1'),
                     ('.//actuator/general', 'gear', '0 1 0 0 0 0')]
        for selector, key, value in selectors:
            node = ET.fromstring(study.response_xml(XML, POLICY, .005))
            target = node.find(selector); self.assertIsNotNone(target, selector)
            target.set(key, value)
            with self.assertRaises(ValueError):
                study.verify_xml_delta(XML, ET.tostring(node, encoding='unicode'), POLICY, .005)
    def test_reject_one_pair_exception_and_changed_exclusions(self):
        for kind in ('time', 'participant', 'removed', 'added', 'margin'):
            root = ET.fromstring(study.response_xml(XML, POLICY, .005)); contact = root.find('contact')
            if kind == 'time': contact[0].set('solref', '.006 1')
            elif kind == 'participant': contact[0].set('geom2', 'floor')
            elif kind == 'removed': contact.remove(contact[0])
            elif kind == 'added': ET.SubElement(contact, 'exclude', body1='body_left_shoulder', body2='body_right_shoulder')
            else: contact[0].set('margin', '.01')
            with self.assertRaises(ValueError): study.verify_xml_delta(XML, ET.tostring(root, encoding='unicode'), POLICY, .005)
    def test_no_input_mutation_deterministic_and_no_aliases(self):
        before = copy.deepcopy(POLICY)
        self.assertEqual(study.response_xml(XML, POLICY, .005), study.response_xml(XML, POLICY, .005))
        self.assertEqual(POLICY, before)
        a = study.plan_record('a'); a['recipes'][0]['normal_solref'][0] = 999
        self.assertEqual(study.plan_record('a')['recipes'][0]['normal_solref'][0], .01)
    def test_bad_tau_rejected(self):
        for value in (float('nan'), float('inf'), 0, -.01, True, .003, '.005'):
            with self.assertRaises(ValueError): study.response_xml(XML, POLICY, value)
    def test_elliptic_boundary_explicit(self):
        root = ET.fromstring(XML); root.find('option').set('cone', 'pyramidal')
        with self.assertRaises(ValueError): study.response_xml(ET.tostring(root, encoding='unicode'), POLICY, .005)
    def test_timestep_guard_for_all_recipes(self):
        for _, tau in study.RECIPES:
            for _, dt, _, _, _ in study.TRIALS: self.assertGreaterEqual(tau, 2*dt)


class ReceiptTests(unittest.TestCase):
    def test_uploaded_run_source_and_model_match(self):
        r, policy, xml, snap = study.load_receipt(ROOT)
        self.assertEqual(r['self_contact_status'], 'SELF_CONTACT_NOT_QUALIFIED')
        self.assertEqual(study.digest(xml.encode()), r['model_sha256'])
        self.assertEqual(len(policy['excluded_pairs']), 57)
    def test_mutated_file_rejected_without_touching_original(self):
        for rel in ('tools/mujoco_step36/experiment.py', 'data/mujoco_step37/actuated_model.xml',
                    'data/mujoco_step36_fixed/report.json'):
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                for full, data in SNAPSHOTS.items():
                    dst = root/Path(full).relative_to(ROOT); dst.parent.mkdir(parents=True, exist_ok=True); dst.write_bytes(data)
                target = root/rel; target.write_bytes(target.read_bytes()+b'\nchanged')
                with self.assertRaises(ValueError): study.load_receipt(root)
    def test_duplicate_and_nonfinite_json_rejected(self):
        for raw in ('{"a":1,"a":2}', '{"a":NaN}', '{"a":Infinity}'):
            with self.assertRaises(ValueError): study.strict_json(raw)
    def test_unsafe_output_names_rejected(self):
        for name in ('', '.', '..', '/tmp/a', '../a', 'a/b', 'spaces here', 'ü'):
            with self.assertRaises(ValueError): study.plan_record(name)
    def test_output_collision_and_symlink_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); (root/'data').mkdir()
            paths = study.study_destinations(root, 'demo'); self.assertEqual(len(paths), 4)
            paths[2].mkdir(); sentinel = paths[2]/'keep'; sentinel.write_text('original')
            with self.assertRaises(ValueError): study.study_destinations(root, 'demo')
            self.assertEqual(sentinel.read_text(), 'original')
            (root/'data/link').symlink_to(paths[2], target_is_directory=True)
            with self.assertRaises(ValueError): study.ordinary(root, 'data/link/report.json')
            with self.assertRaises(ValueError): study.ordinary(root, '../elsewhere')
    def test_existing_outputs_digest_check_and_corruption(self):
        bridge = NS(digest=study.digest)
        with tempfile.TemporaryDirectory() as td:
            out = Path(td); (out/'a').write_bytes(b'1'); (out/'b').write_bytes(b'2')
            trial = {'trace_file':'a','trace_sha256':study.digest(b'1'),
                     'canonical_file':'b','canonical_sha256':study.digest(b'2')}
            study.verify_recorded_outputs(bridge, out, [trial])
            (out/'a').write_bytes(b'3')
            with self.assertRaises(ValueError): study.verify_recorded_outputs(bridge, out, [trial])


class OutcomeTests(unittest.TestCase):
    def trials(self):
        labels = {n for n, *_ in study.TRIALS}
        return copy.deepcopy([t for t in PRIOR['trials'] if t['label'] in labels])
    def synthetic_pass(self):
        rows = self.trials()
        for t in rows:
            t['self_contact_observations']['minimum_gap_capped_m'] = -.004
            t['self_contact_observations']['minimum_self_contact_distance_m'] = -.004
            for v in t['independent_clearance'].values():
                v['minimum_gap_m'] = -.004; v['within_experimental_5mm_contact_budget'] = True
        return rows
    def test_returned_failure_not_relabelled_pass(self):
        result = study.bounded_outcome(q37, PRIOR, self.trials())
        self.assertFalse(result['passed']); self.assertEqual(len(result['failed_checks']), 6)
        self.assertFalse(result['negative_control']['rerun_in_this_study'])
    def test_constructed_pass_is_not_claimed_as_physics(self):
        self.assertTrue(study.bounded_outcome(q37, PRIOR, self.synthetic_pass())['passed'])
    def test_reaction_hold_and_geometry_each_required(self):
        for kind in ('reaction', 'hold', 'native_gap', 'independent'):
            rows = self.synthetic_pass()
            if kind == 'reaction': rows[0]['self_contact_observations']['active_self_contact_samples'] = 0
            elif kind == 'hold': next(t for t in rows if t['powered'])['posture_hold']['passed'] = False
            elif kind == 'native_gap': rows[0]['self_contact_observations']['minimum_gap_capped_m'] = -.0051
            else: rows[0]['independent_clearance']['all_enabled_capsule_pairs']['within_experimental_5mm_contact_budget'] = False
            self.assertFalse(study.bounded_outcome(q37, PRIOR, rows)['passed'], kind)
    def test_verdict_preserves_criteria_and_inputs(self):
        before = copy.deepcopy(PRIOR); rows = self.trials(); old = copy.deepcopy(rows)
        study.bounded_outcome(q37, PRIOR, rows)
        self.assertEqual(PRIOR, before); self.assertEqual(rows, old)
    def test_baseline_reproduction_and_perturbation(self):
        rows = self.trials(); self.assertTrue(study.baseline_reproduction(PRIOR, rows)['passed'])
        rows[0]['self_contact_observations']['minimum_gap_capped_m'] += .001
        self.assertFalse(study.baseline_reproduction(PRIOR, rows)['passed'])
    def test_missing_baseline_duration_not_silently_accepted(self):
        self.assertFalse(study.baseline_reproduction(PRIOR, self.trials()[:-1])['passed'])


class ArchitectureTests(unittest.TestCase):
    def test_one_existing_integration_loop_no_state_assignment(self):
        source = Path(study.__file__).read_text(); tree = ast.parse(source)
        calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        self.assertFalse(any(n.func.attr in ('mj_step', 'mj_step1', 'mj_step2') for n in calls))
        self.assertEqual(sum(n.func.attr == 'run_trial' for n in calls), 1)
        self.assertFalse(any(isinstance(n, ast.Attribute) and n.attr in ('qpos', 'qvel', 'xfrc_applied', 'qfrc_applied')
                             for n in ast.walk(tree)))
    def test_no_installer_package_manager_or_blender(self):
        tree = ast.parse(Path(study.__file__).read_text())
        self.assertFalse(any(isinstance(n, ast.Import) and any(x.name in ('subprocess','bpy') for x in n.names) for n in ast.walk(tree)))
    def test_main_guard_no_native_import_on_contract_path(self):
        tree = ast.parse(Path(study.__file__).read_text())
        self.assertFalse(any(isinstance(n, ast.Import) and any(x.name == 'mujoco' for x in n.names) for n in tree.body))


class CompiledArrayTests(unittest.TestCase):
    """Artificial model arrays; these are NOT native MuJoCo checks."""
    def models(self):
        import numpy as np
        attrs = {k: np.zeros((609,)) for k in ('pair_geom1','pair_geom2','pair_dim','pair_margin','pair_gap')}
        attrs.update({k: np.zeros((609, 5)) for k in ('pair_friction','pair_solimp')})
        attrs.update({k: np.zeros((38, 3)) for k in ('geom_solref','geom_solimp','geom_friction','geom_contype','geom_conaffinity')})
        attrs.update(npair=609, pair_solref=np.tile([.01,1.],(609,1)),
                     pair_solreffriction=np.zeros((609,2)), opt=NS(disableflags=0,enableflags=0))
        ref = NS(**attrs); candidate = copy.deepcopy(ref)
        candidate.pair_solref[:] = [.005,1.]; candidate.pair_solreffriction[:] = [.01,1.]
        mj = NS(mjtDisableBit=NS(mjDSBL_REFSAFE=32),mjtEnableBit=NS(mjENBL_OVERRIDE=1))
        return mj,np,candidate,ref
    def test_effective_friction_and_native_config_arrays(self):
        mj,np,c,r = self.models()
        self.assertEqual(study.verify_native(mj,np,c,r,.005)['pairs_checked'],609)
    def test_wrong_tangential_and_normal_recipe_rejected(self):
        for key in ('pair_solref','pair_solreffriction','pair_friction','geom_contype'):
            mj,np,c,r = self.models(); getattr(c,key)[0,0] += .1
            with self.assertRaises(ValueError): study.verify_native(mj,np,c,r,.005)
    def test_override_or_disabled_refsafety_rejected(self):
        for k,v in [('disableflags',32),('enableflags',1)]:
            mj,np,c,r = self.models(); setattr(c.opt,k,v)
            with self.assertRaises(ValueError): study.verify_native(mj,np,c,r,.005)


if __name__ == '__main__': unittest.main(argv=[sys.argv[0]]+rest, verbosity=2)
