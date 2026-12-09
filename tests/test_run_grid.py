from pathlib import Path
from threading import Barrier, Lock

import pytest

from acausal.lineage import run_grid

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "e1"


def test_grid_cli_limits_config_concurrency(monkeypatch, capsys):
    paths = sorted(CONFIG_DIR.glob("*.yaml"))[:4]
    assert len(paths) == 4
    ready = Barrier(2, timeout=5)
    lock = Lock()
    running = set()
    completed = set()

    def run(config, *, stop):
        assert not stop.is_set()
        with lock:
            running.add(config.experiment)
            assert len(running) <= 2
        ready.wait()
        with lock:
            completed.add(config.experiment)
            running.remove(config.experiment)

    monkeypatch.setattr(run_grid, "run_lineages", run)
    monkeypatch.chdir(CONFIG_DIR)
    assert run_grid.main([*(path.name for path in paths), "--jobs", "2"]) == 0
    assert completed == {f"e1/{path.stem}" for path in paths}
    assert set(capsys.readouterr().out.splitlines()) == {
        str(CONFIG_DIR.parents[1] / "results" / cell / "lineages.jsonl") for cell in completed
    }


def test_grid_cli_checks_outputs_before_starting_any_cell(monkeypatch, capsys):
    path = CONFIG_DIR / "neutral-selfish.yaml"

    def run(*args, **kwargs):
        pytest.fail("the grid should reject duplicate output paths before running")

    monkeypatch.setattr(run_grid, "run_lineages", run)
    with pytest.raises(SystemExit) as failure:
        run_grid.main([str(path), str(path)])
    assert failure.value.code == 1
    assert "same output directory" in capsys.readouterr().err


def test_grid_cli_stops_queued_cells_after_failure(monkeypatch, capsys):
    paths = sorted(CONFIG_DIR.glob("*.yaml"))[:2]
    started = []

    def run(config, *, stop):
        started.append(config.experiment)
        raise ValueError("recorded cell failure")

    monkeypatch.setattr(run_grid, "run_lineages", run)
    with pytest.raises(SystemExit) as failure:
        run_grid.main([str(path) for path in paths])
    assert failure.value.code == 1
    assert started == [f"e1/{paths[0].stem}"]
    assert f"{started[0]}: recorded cell failure" in capsys.readouterr().err
