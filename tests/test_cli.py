
from slam_rl.cli import main


def test_doctor_resolves_from_configuration_and_reports_missing_paths(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("MULRAN_ROOT", raising=False)
    monkeypatch.delenv("SLAM_RUNS_ROOT", raising=False)
    config_dir = tmp_path / "config with spaces"
    config_dir.mkdir()
    config = config_dir / "local.yaml"
    config.write_text("dataset_root: ../recordings\nruns_root: ../output\nslam_parameters: params.yaml\n")
    (config_dir / "params.yaml").write_text("lio_sam:\n  mappingSurfLeafSize: 0.4\n")
    monkeypatch.chdir(config_dir)
    assert main(["doctor", "--config", str(config)]) == 1
    assert str(tmp_path / "recordings") in capsys.readouterr().err
    (tmp_path / "recordings").mkdir()
    assert main(["doctor", "--config", str(config)]) == 0
    result = capsys.readouterr()
    assert str(tmp_path / "recordings") in result.out
    assert (tmp_path / "output").is_dir()


def test_help_does_not_load_optional_runtime(tmp_path, monkeypatch, capsys):
    import builtins
    import pytest

    original_import = builtins.__import__

    def import_without_runtime(name, *args, **kwargs):
        if name.split(".")[0] in {"torch", "rospy", "websocket"}:
            raise AssertionError(f"--help imported {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_runtime)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as end:
        main(["--help"])
    assert end.value.code == 0
    assert "validate and index a MulRan sequence" in capsys.readouterr().out
