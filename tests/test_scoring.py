from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from slam_rl.scoring import TrajectoryError, read_evo_stats, read_tum, score_trajectory


class ScoringTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def make_tum(self, name, records):
        path = self.root / name
        path.write_text("".join(f"{t} {x} {y} {z} 0 0 0 1\n" for t, x, y, z in records))
        return path

    def test_strict_timestamp_validation(self):
        path = self.make_tum("poses.tum", [("1561000452.778252602", 1, 2, 3), ("1561000452.778252603", 1, 2, 3)])
        self.assertEqual(read_tum(path)[1].timestamp_ns, 1561000452778252603)
        path.write_text("1 0 0 0 0 0 0 1\n1 0 0 0 0 0 0 1\n")
        with self.assertRaisesRegex(TrajectoryError, "strictly increasing"):
            read_tum(path)
        path.write_text("1 0 0 0 0 0 0 0\n")
        with self.assertRaisesRegex(TrajectoryError, "quaternion"):
            read_tum(path)

    def test_evo_stats_read_uses_member_and_not_zip_order(self):
        path = self.root / "ape.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("info.json", '{"title": "sample"}')
            archive.writestr("stats.json", '{"rmse": 3.05, "sse": 12.4}')
        self.assertEqual(read_evo_stats(path)["rmse"], 3.05)

    def test_rigid_alignment_rejects_extrapolation(self):
        gt = self.make_tum("gt.tum", [(1, 0, 0, 0), (2, 1, 0, 0), (3, 0, 1, 0), (4, 0, 0, 1)])
        est = self.make_tum("est.tum", [(1, 2, 3, 4), (2, 2, 4, 4), (3, 1, 3, 4), (4, 2, 3, 5), (5, 2, 3, 6)])
        result = score_trajectory(est, gt, start_ns=1_000_000_000, end_ns=5_000_000_000)
        self.assertAlmostEqual(result.ape_rmse_m, 0, places=10)
        self.assertEqual(result.matched_samples, 4)
        self.assertEqual(result.estimated_samples, 5)
        self.assertAlmostEqual(result.interval_coverage, 0.75)

    def test_degenerate_and_non_overlapping_results_fail(self):
        gt = self.make_tum("gt.tum", [(10, 0, 0, 0), (11, 1, 0, 0), (12, 2, 0, 0)])
        est = self.make_tum("est.tum", [(1, 0, 0, 0), (2, 1, 0, 0), (3, 2, 0, 0)])
        with self.assertRaisesRegex(TrajectoryError, "matched"):
            score_trajectory(est, gt)
        with self.assertRaisesRegex(TrajectoryError, "degenerate"):
            score_trajectory(gt, gt)

    def test_online_score_can_opt_in_to_degenerate_geometry(self):
        line = self.make_tum("line.tum", [(1, 0, 0, 0), (2, 1, 0, 0), (3, 2, 0, 0)])
        self.assertAlmostEqual(score_trajectory(line, line, allow_degenerate=True).ape_rmse_m, 0.0)

    def test_score_discards_samples_across_ground_truth_gaps(self):
        gt = self.make_tum("gt.tum", [(1, 0, 0, 0), (2, 1, 0, 0), (4, 0, 1, 0), (5, 0, 0, 1)])
        est = self.make_tum("est.tum", [(1, 0, 0, 0), (2, 1, 0, 0), (3, 0, 0, 0), (4, 0, 1, 0), (5, 0, 0, 1)])
        result = score_trajectory(est, gt, max_gap_ns=1_500_000_000)
        self.assertAlmostEqual(result.ape_rmse_m, 0.0)
        self.assertAlmostEqual(result.sample_coverage, 0.8)
        self.assertAlmostEqual(result.interval_coverage, 1.0)

    def test_metric_does_not_remove_scale_error(self):
        gt = self.make_tum("gt.tum", [(1, 0, 0, 0), (2, 1, 0, 0), (3, 0, 1, 0), (4, 0, 0, 1)])
        est = self.make_tum("est.tum", [(1, 0, 0, 0), (2, 2, 0, 0), (3, 0, 2, 0), (4, 0, 0, 2)])
        self.assertGreater(score_trajectory(est, gt).ape_rmse_m, 0.5)
