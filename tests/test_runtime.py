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
    with pytest.raises(runtime.ReplayError, match="stale") as error:
        backend.step(0.4, episode_id="ep", step=1)
    assert error.value.kind == "invalid_measurement"
    assert not backend.actions.getvalue()


@pytest.mark.parametrize("loss_seconds", [1, 2])
def test_reported_tracking_loss_has_no_fabricated_fresh_samples(monkeypatch, loss_seconds):
    backend = fake_backend()
    monkeypatch.setattr(runtime, "score_poses", lambda *a, **k: SimpleNamespace(ape_rmse_m=0.3))
    previous = backend.step(0.4, episode_id="ep", step=1)
    backend._message(runtime.TRACKING_LOST, {"data": {"secs": loss_seconds, "nsecs": 10}})
    result = backend.step(0.4, episode_id="ep", step=2)
    assert result.status == "tracking_lost"
    assert result.stamp_ns > previous.stamp_ns
    assert result.fresh_samples == 0
    assert result.ape_m == result.processing_s == 0
    step = json.loads(backend.actions.getvalue().splitlines()[-1])
    assert step["status"] == "tracking_lost"
    assert step["tracking_loss_ns"] == loss_seconds * runtime.SECOND + 10
    with pytest.raises(runtime.ReplayError, match="episode has ended"):
        backend.step(0.4, episode_id="ep", step=3)


def test_missing_message_and_player_exit_have_distinct_failure_kinds(tmp_path):
    bridge = runtime.Bridge.__new__(runtime.Bridge)
    bridge._check = lambda: None
    with pytest.raises(runtime.ReplayTimeout) as timeout:
        bridge.wait(lambda: False, 0, "new odometry", kind="odometry_timeout")
    assert timeout.value.kind == "odometry_timeout"

    processes = runtime.OwnedProcesses()
    processes.children.append((SimpleNamespace(poll=lambda: 1, args=["rosrun"], returncode=1),
                               tmp_path / "player.log"))
    with pytest.raises(runtime.ReplayError, match="exited") as error:
        processes.check()
    assert error.value.kind == "player_exit"


def fake_backend():
    backend = runtime.LiveBackend.__new__(runtime.LiveBackend)
    backend.spec = SimpleNamespace(
        start_ns=0, end_ns=3 * runtime.SECOND, step_ns=runtime.SECOND, rate=1.0,
        max_lag_ns=runtime.SECOND, max_gt_gap_ns=runtime.SECOND,
    )
    backend.boundary = runtime.SECOND
    backend.step_number = 0
    backend.episode_id = "ep"
    backend.snapshot_sequence = 0
    backend.actions = StringIO()
    backend.events = {}
    backend.processing = []
    backend.tracking_losses = []
    backend.last_snapshot = None
    backend.poses = deque()
    backend.gt_stamps = backend.ground_truth = ()
    backend._apply = lambda leaf: leaf

    class FakeBridge:
        def send(self, op, *, topic, msg):
            assert op == "publish" and topic == runtime.ADVANCE
            stamp = msg["data"] - 20_000_000
            previous = backend.events.get(runtime.COMPLETE, (0, None))[0]
            backend.events[runtime.COMPLETE] = (previous + 1, stamp)
            backend.poses.append(Pose(stamp, (1, 2, 3), (0, 0, 0, 1)))
            backend.processing.append((stamp, 0.02))

        def wait(self, condition, _timeout, _description, **_kwargs):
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
