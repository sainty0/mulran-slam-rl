import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from slam_rl.data import (
    SCAN_BYTES, DataError, load_sequence_manifest, prepare_sequence, read_slam_parameters,
    reuse_sequence_manifest,
)


class DataTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="data fixture ")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.dataset = self.root / "raw dataset"
        self.sequence = self.dataset / "KAIST01"
        self.sensors = self.sequence / "sensor_data"
        (self.sensors / "Ouster").mkdir(parents=True)
        self.index = self.sensors / "ouster_front_stamp.csv"
        self.index.write_text("1000000000\n1750000000\n2000000000\n")
        for stamp in (1_000_000_000, 1_750_000_000, 2_000_000_000):
            with (self.sensors / "Ouster" / f"{stamp}.bin").open("wb") as scan:
                scan.truncate(SCAN_BYTES)
        (self.sensors / "gps.csv").write_text("1500000000," + ",".join(["1"] * 12) + "\n")
        (self.sensors / "xsens_imu.csv").write_text("1500000000," + ",".join(["1"] * 16) + "\n")
        self.gt = self.sequence / "KAIST01_gt.tum"
        self.gt.write_text("1.000000000 0 0 0 0 0 0 1\n2.000000000 1 2 3 0 0 0 1\n")
        self.cache = self.root / "prepared data"

    def prepare(self, **kwargs):
        return prepare_sequence("KAIST01", self.dataset, self.cache, **kwargs)

    def test_manifest_resolves_paths_relative_to_its_location(self):
        actual = self.prepare()
        path = self.cache / "KAIST01.json"
        self.assertEqual(load_sequence_manifest(path), actual)
        self.assertEqual(actual.start_ns, 1_000_000_000)
        self.assertEqual(actual.end_ns, 2_000_000_000)
        self.assertEqual(actual.event_index, self.index)
        self.assertFalse(Path(json.loads(path.read_text())["event_index"]).is_absolute())

    def test_reuse_validates_metadata_without_scanning_every_frame(self):
        expected = self.prepare()
        path = self.cache / "KAIST01.json"
        options = {"ground_truth": "KAIST01_gt.tum", "allow_missing_scans": False}
        with patch("slam_rl.data._scan_index", side_effect=AssertionError("unexpected inventory scan")):
            self.assertEqual(reuse_sequence_manifest(path, self.dataset, "KAIST01", **options), expected)
        with self.index.open("a") as index:
            index.write("2100000000\n")
        with self.assertRaisesRegex(DataError, "changed since preparation"):
            reuse_sequence_manifest(path, self.dataset, "KAIST01", **options)

    def test_reuse_rejects_a_manifest_for_a_different_mount_or_disallowed_missing_scans(self):
        (self.sensors / "Ouster" / "2000000000.bin").unlink()
        self.prepare(allow_missing_scans=True)
        path = self.cache / "KAIST01.json"
        with self.assertRaisesRegex(DataError, "dataset mount"):
            reuse_sequence_manifest(path, self.root / "other mount", "KAIST01",
                                    ground_truth=None, allow_missing_scans=True)
        with self.assertRaisesRegex(DataError, "explicitly allow"):
            reuse_sequence_manifest(path, self.dataset, "KAIST01",
                                    ground_truth=None, allow_missing_scans=False)

    def test_rejects_cache_inside_raw_dataset(self):
        with self.assertRaisesRegex(DataError, "outside the raw dataset"):
            prepare_sequence("KAIST01", self.dataset, self.dataset / "raw-cache")

    def test_missing_scan_requires_explicit_permission_and_is_recorded(self):
        (self.sensors / "Ouster" / "2000000000.bin").unlink()
        with self.assertRaisesRegex(DataError, "2000000000.bin"):
            self.prepare()
        self.assertEqual(self.prepare(allow_missing_scans=True).missing_scan_stamps, (2_000_000_000,))

    def test_truncated_binary_is_never_accepted(self):
        (self.sensors / "Ouster" / "2000000000.bin").write_bytes(bytes(16))
        with self.assertRaisesRegex(DataError, "OS1-64 scan"):
            self.prepare(allow_missing_scans=True)

    def test_duplicate_lidar_stamp_rejected_but_gps_and_imu_can_share_timestamp(self):
        self.prepare()
        with self.index.open("a") as f:
            f.write("2000000000\n")
        with self.assertRaisesRegex(DataError, "strictly increasing"):
            self.prepare()

    def test_rejects_truncated_imu_rows(self):
        (self.sensors / "xsens_imu.csv").write_text("1500000000,1,1,1,1,1,1,1\n")
        with self.assertRaisesRegex(DataError, "expected 17 fields"):
            self.prepare()

    def test_previous_merged_index_manifest_requires_preparing_again(self):
        self.prepare()
        path = self.cache / "KAIST01.json"
        record = json.loads(path.read_text())
        record["schema_version"] = 1
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(DataError, "run slam-rl prepare again"):
            load_sequence_manifest(path)

    def test_missing_temporal_overlap_is_rejected(self):
        self.gt.write_text("3 0 0 0 0 0 0 1\n4 1 2 3 0 0 0 1\n")
        with self.assertRaisesRegex(DataError, "overlap"):
            self.prepare()

    def test_raw_ground_truth_conversion_preserves_integer_nanoseconds(self):
        self.gt.unlink()
        (self.sequence / "global_pose.csv").write_text(
            "1000000001,1,0,0,3,0,1,0,4,0,0,1,5\n"
            "2000000002,1,0,0,6,0,1,0,7,0,0,1,8\n"
        )
        manifest = self.prepare()
        self.assertEqual(manifest.ground_truth.parent, self.cache)
        self.assertTrue(manifest.ground_truth.read_text().startswith("1.000000001 3.000000000"))
        self.assertFalse(self.gt.exists())

    def test_overrides_nested_ros_parameters_and_rejects_unknown_parameters(self):
        params = self.root / "params.yaml"
        params.write_text("lio_sam:\n  mappingSurfLeafSize: 0.4\n  odometrySurfLeafSize: 0.2\n")
        updated = read_slam_parameters(params, overrides={"mappingSurfLeafSize": 0.01})
        self.assertEqual(updated, {"lio_sam": {"mappingSurfLeafSize": 0.01, "odometrySurfLeafSize": 0.2}})
        with self.assertRaisesRegex(DataError, "unknown"):
            read_slam_parameters(params, overrides={"mappingSurf": 0.1})
