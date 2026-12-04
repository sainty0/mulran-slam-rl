from collections import deque
from io import StringIO
from types import SimpleNamespace
import json

import pytest

from slam_rl import runtime
from slam_rl.scoring import Pose


def test_step_accepts_fresh_metrics_and_records_applied_action(monkeypatch):
    backend = fake_backend()
    monkeypatch.setattr(runtime, "score_poses", lambda *a, **k: SimpleNamespace(ape_rmse_m=0.3))
    result = backend.step(0.4, episode_id="ep", step=1)
    assert result.step == 1
    assert result.applied_leaf_m == 0.4
    assert result.processing_s == 0.02
    assert result.fresh_samples == 1
    assert json.loads(backend.actions.getvalue())["source_end_ns"] == 2 * runtime.SECOND


def test_stale_metrics_are_not_a_transition():
    backend = fake_backend()
    backend.snapshot_sequence = 1
    with pytest.raises(runtime.ReplayError, match="stale"):
        backend.step(0.4, episode_id="ep", step=1)
    assert not backend.actions.getvalue()


def fake_backend():
    backend = runtime.LiveBackend.__new__(runtime.LiveBackend)
    backend.spec = SimpleNamespace(
        end_ns=3 * runtime.SECOND, step_ns=runtime.SECOND, rate=1.0,
        max_lag_ns=runtime.SECOND, max_gt_gap_ns=runtime.SECOND,
    )
    backend.boundary = runtime.SECOND
    backend.step_number = 0
    backend.episode_id = "ep"
    backend.snapshot_sequence = 0
    backend.actions = StringIO()
    backend.events = {}
    backend.processing = []
    backend.poses = deque()
    backend.gt_stamps = backend.ground_truth = ()
    backend._apply = lambda leaf: leaf

    class FakeBridge:
        def send(self, op, *, topic, msg):
            assert op == "publish" and topic == runtime.ADVANCE
            stamp = msg["data"] - 20_000_000
            backend.events[runtime.COMPLETE] = (1, stamp)
            backend.poses.append(Pose(stamp, (1, 2, 3), (0, 0, 0, 1)))
            backend.processing.append((stamp, 0.02))

        def wait(self, condition, _timeout, _description):
            assert condition()

        def trigger(self, service):
            if service == "/rl_metrics/reset":
                return ""
            assert service == "/rl_metrics/snapshot"
            return json.dumps({
                **dict.fromkeys(runtime.FIELDS, 0.0), "schema_version": 1,
                "snapshot_sequence": 1, "last_odometry_seconds": 1.98,
                "variable_tokens": [[1, 2, 3]], "critique_tail": [0, 0, 0, 0],
            })

    backend.bridge = FakeBridge()
    return backend
