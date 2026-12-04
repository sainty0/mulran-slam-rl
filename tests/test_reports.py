import json
from pathlib import Path
import tempfile
import unittest

from slam_rl.reports import ReportError, compare_runs
from slam_rl.scoring import METRIC_DEFINITION


class ReportTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def make_run(self, name, *, fixed_leaf=0.4, **changes):
        run = {
            "schema_version": 1,
            "run_id": name,
            "status": "ok",
            "parameter": "mappingSurfLeafSize",
            "mode": "fixed",
            "fixed_leaf_m": fixed_leaf,
            "parameters": {"mappingSurfLeafSize": fixed_leaf, "odometrySurfLeafSize": 0.3},
            "dataset_fingerprint": "test-dataset",
            "sequence_id": "KAIST01",
            "start_ns": 12_000_000_000,
            "end_ns": 22_000_000_000,
            "replay_start_ns": 6_000_000_000,
            "rate": 1.0,
            "metric_definition": METRIC_DEFINITION,
            "max_gap_ns": 50_000_000,
            "hardware": {"runtime_arch": "arm64", "container_cpu_count": 4},
            "experiment": {"warmup_leaf_m": 0.4, "minimum_coverage": 0.8},
            "score": {"ape_rmse_m": 0.5, "metric_definition": METRIC_DEFINITION},
        }
        run.update(changes)
        path = self.root / name / "run.json"
        path.parent.mkdir()
        path.write_text(json.dumps(run))
        return path

    def test_groups_actual_parameter_and_keeps_failure(self):
        default = self.make_run("default")
        smaller = self.make_run("smaller", fixed_leaf=0.01)
        failed = self.make_run("failed", fixed_leaf=0.01, status="failed", failure="no poses", score=None)
        report = compare_runs([default, smaller, failed])
        small = report["groups"][0]
        self.assertEqual(small["leaf_m"], 0.01)
        self.assertEqual(small["run_ids"], ["smaller", "failed"])
        self.assertEqual(small["failed_runs"], 1)
        self.assertEqual(small["ape_rmse_m"], [0.5])
        self.assertEqual(len(report["runs"]), 3)

    def test_reject_incompatible_conditions(self):
        default = self.make_run("default")
        different_hardware = self.make_run("hardware", hardware={"runtime_arch": "amd64"})
        changed_control = self.make_run("control", parameters={"mappingSurfLeafSize": 0.4, "odometrySurfLeafSize": 0.25})
        different_window = self.make_run("window", end_ns=23_000_000_000)
        for path, field in (
            (different_hardware, "hardware"),
            (changed_control, "parameters"),
            (different_window, "end_ns"),
        ):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ReportError, field):
                    compare_runs([default, path])

    def test_reject_mislabeled_fixed_leaf(self):
        mislabeled = self.make_run("wrong", fixed_leaf=0.01, parameters={"mappingSurfLeafSize": 0.4})
        with self.assertRaisesRegex(ReportError, "fixed leaf"):
            compare_runs([mislabeled])

    def test_policy_group_derives_values_from_run_records(self):
        default = self.make_run("default")
        policy = self.make_run(
            "policy", mode="policy", fixed_leaf_m=None, checkpoint="/models/test-agent",
            score={"ape_rmse_m": 0.23, "metric_definition": METRIC_DEFINITION},
        )
        report = compare_runs([default, policy])
        self.assertEqual(report["groups"][1]["ape_rmse_m"], [0.23])
        self.assertEqual(report["groups"][1]["checkpoint"], "/models/test-agent")
