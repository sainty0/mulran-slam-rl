"""Prepare MulRan inputs once and resolve them through a versioned manifest."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .scoring import TrajectoryError, read_tum


class DataError(ValueError):
    """Invalid dataset or configuration."""


@dataclass(frozen=True)
class SequenceManifest:
    sequence_id: str
    raw_root: Path
    event_index: Path
    ground_truth: Path
    start_ns: int
    end_ns: int
    fingerprint: str
    timestamp_unit: str = "ns"
    ground_truth_frame: str = "MulRan global pose"
    missing_scan_stamps: tuple[int, ...] = ()
    schema_version: int = 1
    scan_inventory_sha256: str | None = None


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sequence_directory(raw_root: str | Path, sequence_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", sequence_id):
        raise DataError(f"invalid sequence identifier: {sequence_id!r}")
    raw = Path(raw_root).expanduser().resolve()
    return raw if (raw / "sensor_data").is_dir() else (raw / sequence_id).resolve()


def _sequence_fingerprint(event_index: Path, ground_truth: Path, scan_digest: str) -> str:
    sensors = event_index.parent
    hashes = [_sha256(path) for path in (event_index, sensors / "gps.csv", sensors / "xsens_imu.csv", ground_truth)]
    return hashlib.sha256("\n".join([*hashes, scan_digest]).encode()).hexdigest()


def _scan_index(path: Path, lidar: Path, allow_missing: bool) -> tuple[list[int], tuple[int, ...], str]:
    indexed: list[int] = []
    missing: list[int] = []
    previous = -1
    kinds_at_stamp: set[str] = set()
    digest = hashlib.sha256()
    with path.open(encoding="utf-8", newline="") as file:
        for row_number, row in enumerate(csv.reader(file), 1):
            if len(row) != 2 or not row[0].strip().isdigit() or not row[1].strip():
                raise DataError(f"{path}:{row_number}: expected nanosecond timestamp and sensor name")
            stamp, kind = int(row[0]), row[1].strip()
            if stamp > 2**63 - 1 or stamp < previous:
                raise DataError(f"{path}:{row_number}: timestamp is too large or out of order")
            if stamp != previous:
                kinds_at_stamp.clear()
            if kind in kinds_at_stamp:
                raise DataError(f"{path}:{row_number}: duplicate timestamp/sensor event for {kind}")
            kinds_at_stamp.add(kind)
            previous = stamp
            if kind != "ouster":
                continue
            scan = lidar / f"{stamp}.bin"
            try:
                size = scan.stat().st_size
            except FileNotFoundError:
                if not allow_missing:
                    raise DataError(
                        f"missing LiDAR scan {scan}. Use --allow-missing-scans only for a known dataset gap"
                    ) from None
                missing.append(stamp)
                digest.update(f"{stamp}:missing\n".encode())
                continue
            if not scan.is_file() or size == 0 or size % 16:
                raise DataError(f"{scan}: expected nonempty 16-byte XYZI records, found {size} bytes")
            indexed.append(stamp)
            digest.update(f"{stamp}:{size}\n".encode())
    if not indexed:
        raise DataError(f"{path}: no readable Ouster scans found")
    return indexed, tuple(missing), digest.hexdigest()


def _check_sensor_csv(path: Path, widths: tuple[int, ...]) -> None:
    previous = -1
    with path.open(encoding="utf-8", newline="") as file:
        for number, row in enumerate(csv.reader(file), 1):
            if len(row) not in widths or not row[0].strip().isdigit():
                raise DataError(f"{path}:{number}: malformed sensor row")
            stamp = int(row[0])
            if stamp <= previous or stamp > 2**63 - 1:
                raise DataError(f"{path}:{number}: sensor timestamps must be increasing")
            try:
                finite = all(math.isfinite(float(value)) for value in row[1:])
            except ValueError as exc:
                raise DataError(f"{path}:{number}: invalid sensor value") from exc
            if not finite:
                raise DataError(f"{path}:{number}: non-finite sensor value")
            previous = stamp
    if previous < 0:
        raise DataError(f"{path}: empty sensor file")


def _quat_from_rows(r0, r1, r2) -> tuple[float, float, float, float]:
    # Select the largest quaternion component to avoid cancellation near 180 degrees.
    a, b, c = r0
    d, e, f = r1
    g, h, i = r2
    candidates = (1 + a - e - i, 1 - a + e - i, 1 - a - e + i, 1 + a + e + i)
    index = max(range(4), key=candidates.__getitem__)
    components = (
        (candidates[0], b + d, c + g, h - f),
        (b + d, candidates[1], f + h, c - g),
        (c + g, f + h, candidates[2], d - b),
        (h - f, c - g, d - b, candidates[3]),
    )[index]
    norm = math.hypot(*components)
    return tuple(value / norm for value in components)


def _convert_mulran_gt(source: Path, target: Path) -> None:
    previous = -1
    with source.open(encoding="utf-8", newline="") as input_file:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as output:
            temporary_path = Path(output.name)
            try:
                for number, row in enumerate(csv.reader(input_file), 1):
                    if len(row) != 13 or not row[0].strip().isdigit():
                        raise DataError(f"{source}:{number}: expected nanoseconds and a 3x4 transform")
                    stamp = int(row[0])
                    if stamp <= previous or stamp > 2**63 - 1:
                        raise DataError(f"{source}:{number}: ground truth timestamps must increase")
                    try:
                        a, b, c, x, d, e, f, y, g, h, i, z = map(float, row[1:])
                    except ValueError as exc:
                        raise DataError(f"{source}:{number}: invalid transform value") from exc
                    if not all(map(math.isfinite, (a, b, c, x, d, e, f, y, g, h, i, z))):
                        raise DataError(f"{source}:{number}: non-finite transform value")
                    rot = ((a, b, c), (d, e, f), (g, h, i))
                    determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
                    orthonormal = all(
                        math.isclose(sum(u * v for u, v in zip(row1, row2)), float(first == second), abs_tol=0.005)
                        for first, row1 in enumerate(rot)
                        for second, row2 in enumerate(rot)
                    )
                    if not orthonormal or not math.isclose(determinant, 1.0, abs_tol=0.005):
                        raise DataError(f"{source}:{number}: rotation must be a proper orthonormal matrix")
                    seconds, ns = divmod(stamp, 1_000_000_000)
                    values = (x, y, z, *_quat_from_rows(*rot))
                    output.write(f"{seconds}.{ns:09} " + " ".join(f"{value:.9f}" for value in values) + "\n")
                    previous = stamp
                if previous < 0:
                    raise DataError(f"{source}: empty ground truth")
                output.close()
                temporary_path.replace(target)
            finally:
                temporary_path.unlink(missing_ok=True)


def _atomic_text(path: Path, body: str) -> None:
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary_path = Path(file.name)
        try:
            file.write(body)
            file.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def prepare_sequence(
    sequence_id: str,
    raw_root: str | Path,
    cache_root: str | Path,
    *,
    ground_truth: str | Path | None = None,
    allow_missing_scans: bool = False,
) -> SequenceManifest:
    """Validate a MulRan sequence, optionally convert GT, and write a manifest."""
    raw = Path(raw_root).expanduser().resolve()
    sequence = sequence_directory(raw, sequence_id)
    sensors = sequence / "sensor_data"
    event_index = sensors / "data_stamp.csv"
    gps = sensors / "gps.csv"
    imu = sensors / "xsens_imu.csv"
    lidar = sensors / "Ouster"
    cache = Path(cache_root).expanduser().resolve()
    if cache in (raw, sequence) or raw in cache.parents or sequence in cache.parents:
        raise DataError("cache must be outside the raw dataset")
    for required in (event_index, gps, imu):
        if not required.is_file():
            raise DataError(f"required MulRan input is missing: {required}")
    if not lidar.is_dir():
        raise DataError(f"required MulRan LiDAR directory is missing: {lidar}")
    try:
        stamps, missing, scan_digest = _scan_index(event_index, lidar, allow_missing_scans)
        _check_sensor_csv(gps, (13,))
        _check_sensor_csv(imu, (8, 17))
        cache.mkdir(parents=True, exist_ok=True)
        if ground_truth is None:
            gt = sequence / f"{sequence_id}_gt.tum"
            if not gt.is_file():
                source_gt = sequence / "global_pose.csv"
                if not source_gt.is_file():
                    raise DataError(f"ground truth missing: provide --ground-truth or supply {source_gt}")
                gt_digest = _sha256(source_gt)
                gt = cache / f"{sequence_id}-{gt_digest[:16]}_gt.tum"
                if not gt.is_file():
                    _convert_mulran_gt(source_gt, gt)
        else:
            gt = (sequence / Path(ground_truth).expanduser()).resolve()
        trajectory = read_tum(gt)
        first, last = stamps[0], stamps[-1]
        if max(first, trajectory[0].timestamp_ns) >= min(last, trajectory[-1].timestamp_ns):
            raise DataError(f"{gt}: no positive-duration overlap with valid LiDAR timestamps")
        # Hash sensor indexes and GT plus the LiDAR stamp and frame-size inventory.
        # Repeated preparation does not read the multi-gigabyte point clouds.
        fingerprint = _sequence_fingerprint(event_index, gt, scan_digest)
        manifest = SequenceManifest(
            sequence_id, sequence, event_index, gt, first, last, fingerprint,
            missing_scan_stamps=missing, scan_inventory_sha256=scan_digest,
        )
        record = asdict(manifest)
        for key in ("raw_root", "event_index", "ground_truth"):
            record[key] = os.path.relpath(record[key], cache)
        _atomic_text(cache / f"{sequence_id}.json", json.dumps(record, indent=2) + "\n")
        return manifest
    except (OSError, UnicodeError, TrajectoryError) as exc:
        raise DataError(str(exc)) from exc


def load_sequence_manifest(path: str | Path, *, cache_root: str | Path | None = None) -> SequenceManifest:
    path = Path(path).expanduser()
    if cache_root is not None and not path.is_absolute():
        path = Path(cache_root).expanduser() / path
    path = path.resolve()
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("schema_version") != 1:
            raise DataError(f"{path}: unsupported manifest schema version")
        for key in ("raw_root", "event_index", "ground_truth"):
            record[key] = (path.parent / record[key]).resolve()
        record["missing_scan_stamps"] = tuple(record.get("missing_scan_stamps", ()))
        manifest = SequenceManifest(**record)
    except (OSError, UnicodeError, TypeError, KeyError, ValueError) as exc:
        raise DataError(f"invalid sequence manifest {path}: {exc}") from exc
    if (
        manifest.timestamp_unit != "ns"
        or type(manifest.start_ns) is not int
        or type(manifest.end_ns) is not int
        or manifest.start_ns >= manifest.end_ns
    ):
        raise DataError(f"{path}: expected an increasing interval in integer nanoseconds")
    if not manifest.raw_root.is_dir():
        raise DataError(f"{path}: sequence directory does not exist: {manifest.raw_root}")
    for required in (manifest.event_index, manifest.ground_truth):
        if not required.is_file():
            raise DataError(f"{path}: manifest input does not exist: {required}")
    return manifest


def reuse_sequence_manifest(path: Path, raw_root: Path, sequence_id: str, *,
                            ground_truth: str | Path | None, allow_missing_scans: bool) -> SequenceManifest:
    """Verify a prepared sequence's paths and small inputs before reusing its scan inventory."""
    manifest = load_sequence_manifest(path)
    sequence = sequence_directory(raw_root, sequence_id)
    if (manifest.sequence_id != sequence_id or manifest.raw_root != sequence
            or manifest.event_index != (sequence / "sensor_data" / "data_stamp.csv").resolve()):
        raise DataError(f"{path}: manifest does not match the configured sequence and dataset mount")
    if ground_truth is not None and manifest.ground_truth != (sequence / Path(ground_truth).expanduser()).resolve():
        raise DataError(f"{path}: manifest ground truth differs from the experiment")
    if manifest.missing_scan_stamps and not allow_missing_scans:
        raise DataError(f"{path}: experiment must explicitly allow the missing scans recorded in this manifest")
    digest = manifest.scan_inventory_sha256
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise DataError(f"{path}: run prepare again to add the scan inventory digest")
    if not (sequence / "sensor_data" / "Ouster").is_dir():
        raise DataError(f"{path}: dataset mount has no Ouster scan directory")
    if _sequence_fingerprint(manifest.event_index, manifest.ground_truth, digest) != manifest.fingerprint:
        raise DataError(f"{path}: sensor CSV or ground truth changed since preparation; run prepare again")
    return manifest


def read_slam_parameters(path: str | Path, *, overrides: dict | None = None) -> dict:
    """Read ROS configuration and apply checked overrides under lio_sam."""
    import yaml

    path = Path(path)
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise DataError(f"cannot load ROS parameters {path}: {exc}") from exc
    if not isinstance(document, dict) or not isinstance(document.get("lio_sam"), dict):
        raise DataError(f"{path}: expected a nested lio_sam parameter mapping")
    settings = document["lio_sam"]
    for key, value in (overrides or {}).items():
        if key not in settings:
            raise DataError(f"{path}: unknown lio_sam parameter {key!r}")
        original = settings[key]
        if type(original) is float:
            valid = type(value) in (int, float) and math.isfinite(value)
            value = float(value) if valid else value
        else:
            valid = type(value) is type(original)
        if not valid:
            raise DataError(f"{path}: incompatible value type for lio_sam.{key}: {value!r}")
        settings[key] = value
    return document


def write_slam_parameters(path: str | Path, parameters: dict) -> None:
    import yaml

    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_text(path, yaml.safe_dump(parameters, sort_keys=False))
    except (OSError, yaml.YAMLError) as exc:
        raise DataError(f"cannot write ROS parameters {path}: {exc}") from exc
