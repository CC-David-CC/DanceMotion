#!/usr/bin/env python3
"""Independent Step66 plan, aggregation and lineage contract tests.

Receipt fixtures are deliberately constructed test data. They clone historical
receipt shapes and change labels/reference plans; they are not native Step66
recordings, scientific results, or evidence that either candidate succeeds.
No MuJoCo import, native integration, trajectory fabrication or package install
is performed. Only checkpoint metadata is mocked for pure plan construction.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import unittest
from unittest import mock


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
PARSER = argparse.ArgumentParser(description=__doc__)
PARSER.add_argument("--project", type=Path, required=True,
                    help="Existing DanceMotion project containing the accepted Step50 report")
PARSER.add_argument("--results", type=Path,
                    help="Create-only JSON result outside this package; omit to print JSON to stdout")
ARGS = PARSER.parse_args()
if ARGS.results is not None:
    ARGS.results = ARGS.results.resolve()
    if ARGS.results.is_relative_to(PACKAGE_ROOT):
        PARSER.error("--results must be outside the package")
    if ARGS.results.exists():
        PARSER.error("--results already exists; preserve it and choose a new path")
sys.dont_write_bytecode = True
sys.path.insert(0, str(PACKAGE_ROOT))

import dm66_common as common
import dm66_reference as reference
import dm66_results as results


EXPECTED_ROWS = (
    ("regression_left_1000hz", "regression_left", "regression", .001, "whole_left_1000hz"),
    ("regression_left_2000hz", "regression_left", "regression", .0005, "whole_left_2000hz"),
    ("synchronous_arms_1000hz", "synchronous_arms", "candidate", .001, None),
    ("synchronous_arms_2000hz", "synchronous_arms", "candidate", .0005, None),
    ("cross_phase_arms_1000hz", "cross_phase_arms", "candidate", .001, None),
    ("cross_phase_arms_2000hz", "cross_phase_arms", "candidate", .0005, None),
)
PRIOR_PATH = common.safe(ARGS.project.resolve(), common.PRIOR_REPORT)
PRIOR_RAW = PRIOR_PATH.read_bytes()
PRIOR_HASH = hashlib.sha256(PRIOR_RAW).hexdigest()
common.require(PRIOR_HASH == "70eb372f6cd85dd814775eee3bdd7b6f92827b76006a122414aeb5c38c155bd9",
               "Accepted Step50 report changed")
PRIOR = common.strict(PRIOR_RAW)


def mark_failed(trial, check="every_signed_hold_reached"):
    trial["motion_verdict"]["checks"][check] = False
    trial["motion_verdict"]["passed"] = False
    trial["motion_verdict"]["failed_checks"] = [
        key for key, passed in trial["motion_verdict"]["checks"].items() if not passed
    ]


class Fixture(unittest.TestCase):
    def setUp(self):
        self.prior = copy.deepcopy(PRIOR)
        # This isolated metadata stub binds the pure plan to the real prior
        # report bytes. It does not stand in for any native/scientific check.
        self.checkpoint_patch = mock.patch.object(
            common, "checkpoint",
            return_value={"files": {common.PRIOR_REPORT: PRIOR_HASH}},
        )
        self.checkpoint_patch.start()
        self.addCleanup(self.checkpoint_patch.stop)
        self.plan = common.experiment_plan(self.prior)
        self.trials = self.constructed_receipts()

    def constructed_receipts(self):
        accepted = {row["label"]: row for row in self.prior["trials"]}
        trials = []
        for label, key, role, dt, baseline_label in EXPECTED_ROWS:
            old_label = "whole_left_1000hz" if dt == .001 else "whole_left_2000hz"
            trial = copy.deepcopy(accepted[old_label])
            trial["label"] = label
            trial["group"] = role
            trial["reference"]["timeline"] = copy.deepcopy(self.plan["references"][key])
            trial["constructed_unit_test_receipt"] = True
            trial["fixture_scope"] = "Historical receipt shape only; no Step66 native run occurred."
            if baseline_label is not None:
                # Controlled receipt for the aggregator boundary. The actual
                # accepted comparator is exercised by the native runner.
                trial["prefix_reproduction"] = {
                    "passed": True,
                    "states_checked": trial["trace_samples"],
                    "required_states": trial["trace_samples"],
                    "last_original_time_s": 14.0,
                    "all_compared_values_exactly_equal": True,
                    "scope": "CONSTRUCTED UNIT TEST RECEIPT; no native comparison occurred.",
                }
            else:
                trial["trace_sha256"] = common.digest(("CONSTRUCTED dense " + label).encode())
                trial["canonical_sha256"] = common.digest(("CONSTRUCTED canonical " + label).encode())
            trials.append(trial)
        return trials

    def evaluate(self):
        return results.qualification(self.trials, self.plan, self.prior)

    def assert_rejected(self):
        with self.assertRaises(ValueError):
            self.evaluate()


class PlanTests(Fixture):
    def test_literal_trial_inventory_and_native_budget(self):
        observed = [
            (row["label"], row["reference"], row["group"], row["timestep_s"], row["baseline_label"])
            for row in self.plan["trial_plan"]
        ]
        self.assertEqual(observed, list(EXPECTED_ROWS))
        self.assertEqual(len(set(row[0] for row in observed)), 6)
        self.assertTrue(all(row["duration_s"] == 14.0 for row in self.plan["trial_plan"]))
        self.assertEqual(self.plan["maximum_integration_steps"], 126000)
        self.assertEqual(self.plan["parent_report_sha256"], PRIOR_HASH)

    def test_both_rates_share_each_reference_group_and_remain_unassigned(self):
        for key in ("regression_left", "synchronous_arms", "cross_phase_arms"):
            rows = [row for row in self.plan["trial_plan"] if row["reference"] == key]
            self.assertEqual(len(rows), 2)
            self.assertEqual({row["timestep_s"] for row in rows}, {.001, .0005})
            self.assertEqual({row["reference_group"] for row in rows}, {key})
            self.assertEqual({row["split_assignment"] for row in rows}, {"unassigned"})
        self.assertEqual(self.plan["split_assignment"], "unassigned")

    def test_accepted_scientific_configuration_is_value_identical(self):
        for key in ("controller", "numerical_solver", "original_joint_contact_limits",
                    "lower_body_limits", "com_reference_ground_alignment_z_m"):
            self.assertEqual(self.plan[key], self.prior["plan"][key])

    def test_plan_construction_never_changes_prior(self):
        self.assertEqual(self.prior, PRIOR)
        another = common.experiment_plan(self.prior)
        self.assertEqual(another, self.plan)
        self.assertEqual(self.prior, PRIOR)

    def test_plan_nested_specs_do_not_alias_prior(self):
        before = copy.deepcopy(self.prior)
        for key in ("controller", "numerical_solver", "original_joint_contact_limits", "lower_body_limits"):
            with self.subTest(key=key):
                self.plan[key]["constructed_test_change"] = True
                self.assertEqual(self.prior, before)
        self.plan["references"]["regression_left"]["tracks"]["left_knee"]["knots"][2][1] = 99.0
        self.assertEqual(self.prior, before)

    def test_plan_has_no_human_data_training_or_retuning_promotion(self):
        self.assertIs(self.plan["human_recordings_or_pretrained_human_pose_weights"], False)
        self.assertIs(self.plan["automatic_retuning"], False)
        self.assertIs(self.plan["automatic_promotion"], False)
        self.assertEqual(self.plan["related_source_group"], common.PARENT_GROUP)


class QualificationTests(Fixture):
    def test_complete_passing_receipts_require_every_reference_at_both_rates(self):
        outcome = self.evaluate()
        self.assertIs(outcome["passed"], True)
        self.assertIs(outcome["execution_completed"], True)
        self.assertEqual(outcome["failed_trials"], [])
        self.assertEqual(set(outcome["conditions"]), {row[1] for row in EXPECTED_ROWS})
        for key, condition in outcome["conditions"].items():
            expected = [row[0] for row in EXPECTED_ROWS if row[1] == key]
            self.assertEqual(condition["trials"], expected)
            self.assertIs(condition["passed_at_both_rates"], True)

    def test_completed_candidate_can_fail_physically_without_hiding_execution(self):
        mark_failed(self.trials[2])
        outcome = self.evaluate()
        self.assertIs(outcome["execution_completed"], True)
        self.assertIs(outcome["passed"], False)
        self.assertEqual(outcome["failed_trials"], ["synchronous_arms_1000hz"])
        self.assertIs(outcome["conditions"]["synchronous_arms"]["passed_at_both_rates"], False)
        self.assertIs(outcome["conditions"]["cross_phase_arms"]["passed_at_both_rates"], True)

    def test_failure_of_either_rate_blocks_that_candidate(self):
        for index in range(2, 6):
            with self.subTest(index=index):
                self.trials = self.constructed_receipts()
                mark_failed(self.trials[index])
                outcome = self.evaluate()
                key = EXPECTED_ROWS[index][1]
                self.assertIs(outcome["passed"], False)
                self.assertIs(outcome["conditions"][key]["passed_at_both_rates"], False)

    def test_every_existing_motion_requirement_is_conjunctive(self):
        for name in self.trials[2]["motion_verdict"]["checks"]:
            with self.subTest(requirement=name):
                self.trials = self.constructed_receipts()
                mark_failed(self.trials[2], name)
                self.assertIs(self.evaluate()["passed"], False)

    def test_early_stop_is_retained_as_an_unqualified_trial(self):
        trial = self.trials[4]
        trial["completed"] = False
        trial["integration_steps"] = 7000
        trial["trace_samples"] = 7001
        trial["duration_s"] = 7.0
        mark_failed(trial, "complete_duration")
        outcome = self.evaluate()
        self.assertIs(outcome["execution_completed"], True)
        self.assertIs(outcome["passed"], False)
        self.assertEqual(outcome["failed_trials"], [trial["label"]])

    def test_completion_is_required_even_if_a_supplied_motion_verdict_says_pass(self):
        self.trials[2]["completed"] = False
        outcome = self.evaluate()
        self.assertIs(outcome["passed"], False)
        self.assertIs(outcome["trial_passes"]["synchronous_arms_1000hz"], False)

    def test_any_missing_receipt_is_rejected(self):
        for index in range(6):
            with self.subTest(index=index):
                self.trials = self.constructed_receipts()
                del self.trials[index]
                self.assert_rejected()

    def test_duplicate_extra_and_reordered_receipts_are_rejected(self):
        original = self.constructed_receipts()
        bad_sets = [
            original[:3] + [copy.deepcopy(original[2])] + original[4:],
            original + [copy.deepcopy(original[-1])],
            [original[1], original[0]] + original[2:],
        ]
        for rows in bad_sets:
            with self.subTest(labels=[row["label"] for row in rows]):
                self.trials = rows
                self.assert_rejected()

    def test_changed_reference_role_and_timestep_are_rejected(self):
        for field, value in (("group", "regression"), ("timestep_s", .002)):
            with self.subTest(field=field):
                self.trials = self.constructed_receipts()
                self.trials[2][field] = value
                self.assert_rejected()
        self.trials = self.constructed_receipts()
        self.trials[2]["reference"]["timeline"]["tracks"]["left_knee"]["knots"][2][1] = 99.0
        self.assert_rejected()

    def test_incomplete_horizon_cannot_be_marked_completed(self):
        for field, value in (("integration_steps", 13999), ("trace_samples", 14000),
                             ("duration_s", 13.999), ("duration_s", float("nan")),
                             ("integration_steps", True), ("completed", 1)):
            with self.subTest(field=field, value=value):
                self.trials = self.constructed_receipts()
                self.trials[2][field] = value
                self.assert_rejected()

    def test_missing_added_or_nonboolean_measurement_requirement_is_rejected(self):
        for change in ("missing", "added", "nonboolean"):
            with self.subTest(change=change):
                self.trials = self.constructed_receipts()
                checks = self.trials[2]["motion_verdict"]["checks"]
                if change == "missing":
                    checks.pop("every_phase_tracks")
                elif change == "added":
                    checks["constructed_extra_gate"] = True
                else:
                    checks["every_phase_tracks"] = 1
                self.assert_rejected()

    def test_inconsistent_verdict_or_failed_check_list_is_rejected(self):
        for change in ("passed_lie", "missing_failure", "invented_failure", "nonboolean_pass"):
            with self.subTest(change=change):
                self.trials = self.constructed_receipts()
                verdict = self.trials[2]["motion_verdict"]
                if change == "passed_lie":
                    verdict["checks"]["every_phase_tracks"] = False
                elif change == "missing_failure":
                    mark_failed(self.trials[2])
                    verdict["failed_checks"] = []
                elif change == "invented_failure":
                    verdict["failed_checks"] = ["every_phase_tracks"]
                else:
                    verdict["passed"] = 1
                self.assert_rejected()

    def test_each_regression_needs_reproduction_and_exact_prior_receipt_fields(self):
        for index in (0, 1):
            for change in ("prefix", "canonical", "reference", "verdict"):
                with self.subTest(index=index, change=change):
                    self.trials = self.constructed_receipts()
                    trial = self.trials[index]
                    if change == "prefix":
                        trial["prefix_reproduction"]["passed"] = False
                    elif change == "canonical":
                        trial["canonical_sha256"] = "0" * 64
                    elif change == "reference":
                        trial["reference"]["root_placement"]["physical_root_actuated"] = True
                    else:
                        mark_failed(trial)
                    self.assert_rejected()

    def test_frozen_plan_rejects_changed_limits_source_and_split_declarations(self):
        original = copy.deepcopy(self.plan)
        changes = (
            ("original_joint_contact_limits", {"constructed_relaxed_limits": True}),
            ("controller", {"constructed_new_controller": True}),
            ("numerical_solver", {"constructed_new_solver": True}),
            ("lower_body_limits", {"constructed_relaxed_limits": True}),
            ("split_assignment", "train"),
            ("human_recordings_or_pretrained_human_pose_weights", True),
            ("automatic_retuning", True),
            ("automatic_promotion", True),
            ("parent_report_sha256", "0" * 64),
        )
        for field, value in changes:
            with self.subTest(field=field):
                self.plan = copy.deepcopy(original)
                self.plan[field] = value
                self.assert_rejected()

    def test_passing_aggregation_does_not_promote_training_or_impact_claims(self):
        outcome = self.evaluate()
        for key in ("automatic_promotion", "approved_as_training_data", "impact_model_qualified"):
            self.assertIs(outcome[key], False)
        self.assertEqual(outcome["split_assignment"], "unassigned")

    def test_aggregation_does_not_modify_any_input(self):
        before = copy.deepcopy((self.trials, self.plan, self.prior))
        self.evaluate()
        self.assertEqual((self.trials, self.plan, self.prior), before)


class LineageTests(Fixture):
    def test_one_related_source_family_with_three_paired_reference_groups(self):
        lineage = results.lineage(self.trials, self.plan, self.prior)
        self.assertEqual(lineage["related_source_group"], common.PARENT_GROUP)
        self.assertEqual(lineage["split_assignment"], "unassigned")
        self.assertIs(lineage["existing_catalog_modified"], False)
        records = lineage["records"]
        self.assertEqual([row["label"] for row in records], [row[0] for row in EXPECTED_ROWS])
        self.assertEqual({row["related_source_group"] for row in records}, {common.PARENT_GROUP})
        self.assertEqual({row["split_assignment"] for row in records}, {"unassigned"})
        for key in ("regression_left", "synchronous_arms", "cross_phase_arms"):
            witnesses = [row for row in records if row["reference_group"] == key]
            self.assertEqual(len(witnesses), 2)
            self.assertEqual({row["timestep_s"] for row in witnesses}, {.001, .0005})

    def test_lineage_records_native_source_kind_hash_chain_and_no_training_promotion(self):
        lineage = results.lineage(self.trials, self.plan, self.prior)
        for row, trial, expected in zip(lineage["records"], self.trials, EXPECTED_ROWS):
            with self.subTest(label=row["label"]):
                self.assertEqual(row["source_kind"], "fresh_native_simulation")
                self.assertEqual(row["role"], expected[2])
                self.assertEqual(row["parent_report_sha256"], PRIOR_HASH)
                self.assertEqual(row["reference_sha256"], reference.value_digest(trial["reference"]))
                self.assertEqual(row["dense_recording_sha256"], trial["trace_sha256"])
                self.assertEqual(row["canonical_recording_sha256"], trial["canonical_sha256"])
                self.assertIs(row["approved_as_training_data"], False)

    def test_failed_complete_candidate_is_retained_and_not_qualified(self):
        mark_failed(self.trials[3])
        records = results.lineage(self.trials, self.plan, self.prior)["records"]
        self.assertEqual(len(records), 6)
        self.assertIs(records[3]["native_recording_complete"], True)
        self.assertIs(records[3]["motion_qualified"], False)
        self.assertIs(records[2]["motion_qualified"], True)
        self.assertEqual(records[2]["reference_group"], records[3]["reference_group"])
        self.assertEqual(records[3]["split_assignment"], "unassigned")

    def test_incomplete_candidate_is_retained_and_not_qualified(self):
        self.trials[5]["completed"] = False
        mark_failed(self.trials[5], "complete_duration")
        row = results.lineage(self.trials, self.plan, self.prior)["records"][5]
        self.assertIs(row["native_recording_complete"], False)
        self.assertIs(row["motion_qualified"], False)
        self.assertIs(row["approved_as_training_data"], False)

    def test_lineage_cannot_publish_a_partial_or_invalid_trial_inventory(self):
        self.trials.pop()
        with self.assertRaises(ValueError):
            results.lineage(self.trials, self.plan, self.prior)

    def test_lineage_preserves_prior_plan_and_receipts(self):
        before = copy.deepcopy((self.trials, self.plan, self.prior))
        lineage = results.lineage(self.trials, self.plan, self.prior)
        lineage["records"][0]["label"] = "constructed_result_mutation"
        self.assertEqual((self.trials, self.plan, self.prior), before)


def main():
    start = time.perf_counter()
    module_paths = [Path(module.__file__).resolve() for module in (common, reference, results)] + [Path(__file__).resolve()]
    source_before = {str(path): path.read_bytes() for path in module_paths}
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    unchanged = all(path.read_bytes() == source_before[str(path)] for path in module_paths)
    prior_unchanged = PRIOR_PATH.read_bytes() == PRIOR_RAW
    report = {
        "scope": __doc__,
        "fixture_provenance": "Constructed receipts cloned from the real accepted Step50 report for schema/contract tests only.",
        "prior_report_sha256": PRIOR_HASH,
        "source_sha256": {path.name: hashlib.sha256(source_before[str(path)]).hexdigest() for path in module_paths},
        "sources_unchanged_during_tests": unchanged,
        "prior_file_unchanged_during_tests": prior_unchanged,
        "tests_run": outcome.testsRun,
        "failures": [{"test": str(test), "traceback": detail} for test, detail in outcome.failures],
        "errors": [{"test": str(test), "traceback": detail} for test, detail in outcome.errors],
        "native_steps": 0,
        "native_module_imported": "mujoco" in sys.modules,
        "elapsed_seconds": time.perf_counter() - start,
        "passed": outcome.wasSuccessful() and unchanged and prior_unchanged and "mujoco" not in sys.modules,
    }
    raw = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if ARGS.results is None:
        print(raw, end="")
    else:
        with ARGS.results.open("x") as stream:
            stream.write(raw)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
