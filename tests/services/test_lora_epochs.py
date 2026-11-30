from pathlib import Path

import pytest
from src.services.loras.epochs import build_epoch_report
from src.trainer.metric_logger import MetricLogger

ALL_FILES = ["x_epoch1.safetensors", "x_epoch2.safetensors", "x_epoch3.safetensors", "x.safetensors"]


def _write_log(path: Path, losses: list[float], *, log_every: int = 1) -> None:
    logger = MetricLogger(path)
    for step, loss in enumerate(losses, start=1):
        if step % log_every == 0:
            logger.log({"loss/loss": loss})
        logger.commit(step=step)
    logger.finish()


def _report(tmp_path: Path, losses: list[float], *, files: list[str], log_every: int = 1, **overrides):
    for name in files:
        (tmp_path / name).touch()
    _write_log(tmp_path / "loss_log.db", losses, log_every=log_every)
    params = {
        "work_dir": tmp_path,
        "log_path": tmp_path / "loss_log.db",
        "lora_name": "x",
        "extension": "safetensors",
        "total_steps": 8,
        "epoch_total": 4,
        "progress_step": len(losses),
        "log_every": log_every,
    }
    return build_epoch_report(**{**params, **overrides})


def test_epoch_bounds_means_and_both_recommendations(tmp_path: Path) -> None:
    report = _report(tmp_path, [0.5, 0.3, 0.2, 0.2, 0.101, 0.101, 0.1, 0.1], files=ALL_FILES)

    assert report.steps_per_epoch == 2
    assert [(e.start_step, e.end_step) for e in report.epochs] == [(1, 2), (3, 4), (5, 6), (7, 8)]
    assert [e.mean_loss for e in report.epochs] == pytest.approx([0.4, 0.2, 0.101, 0.1])
    assert report.epochs[-1].weights_file == "x.safetensors"
    assert report.best_epoch == report.best_saved_epoch == 4
    assert report.tolerant_epoch == 3


def test_unfinished_epoch_has_no_mean(tmp_path: Path) -> None:
    report = _report(tmp_path, [0.4, 0.4, 0.1], files=ALL_FILES)

    assert [e.mean_loss is not None for e in report.epochs] == [True, False, False, False]
    assert report.best_epoch == report.best_saved_epoch == report.tolerant_epoch == 1


def test_unsaved_epoch_can_only_be_the_overall_minimum(tmp_path: Path) -> None:
    report = _report(tmp_path, [0.4, 0.4, 0.3, 0.3, 0.1, 0.1, 0.2, 0.2], files=["x_epoch2.safetensors"])

    assert report.best_epoch == 3
    assert report.epochs[2].weights_file is None
    assert report.best_saved_epoch == report.tolerant_epoch == 2


def test_no_weights_leaves_only_the_overall_minimum(tmp_path: Path) -> None:
    report = _report(tmp_path, [0.4] * 8, files=[])

    assert report.best_epoch == 1
    assert report.best_saved_epoch is None
    assert report.tolerant_epoch is None


def test_sparse_logging_still_completes_epochs(tmp_path: Path) -> None:
    report = _report(tmp_path, [0.5, 0.4, 0.3, 0.2, 0.1, 0.1], files=ALL_FILES, log_every=3)

    assert [e.mean_loss for e in report.epochs] == [None, pytest.approx(0.3), pytest.approx(0.1), None]


def test_lagging_log_keeps_epoch_unfinished(tmp_path: Path) -> None:
    report = _report(tmp_path, [0.4, 0.4, 0.3], files=ALL_FILES, progress_step=4)

    assert report.epochs[1].mean_loss is None


def test_missing_progress_gives_empty_report(tmp_path: Path) -> None:
    report = _report(tmp_path, [0.4], files=[], total_steps=None)

    assert report.steps_per_epoch is None
    assert report.epochs == []
