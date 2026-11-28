"""LR schedule is counted in optimizer steps, independent of gradient accumulation."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from src.trainer.base_trainer import (
    BaseLoRATrainer,
    TrainContext,
    TrainingCancelledAfterSave,
)
from src.trainer.config import LRScheduler, TrainConfig, WeightDtype
from src.trainer.optimizer_config import Optimizer, OptimizerConfig
from src.trainer.sdxl.checkpoint_state import state_path_for_checkpoint
from torch.utils.data import DataLoader

BASE_LR = 1e-3
ACCUMULATION = 4
# 16 batches / 4 = 4 optimizer steps per epoch, 2 epochs = 8 steps, 2 of them warmup.
# LR multiplier in effect for each optimizer step of a linear schedule.
EXPECTED_LINEAR = [0.0, 0.5, 1.0, 5 / 6, 4 / 6, 3 / 6, 2 / 6, 1 / 6]


class _FakeTrainer(BaseLoRATrainer):
    """Runs the real training loop on a single CPU parameter."""

    def __init__(self, *args, num_batches: int = 16, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.num_batches = num_batches
        self.micro_batch_lrs: list[float] = []

    def _validate_config(self, config: TrainConfig) -> None:
        pass

    def _build_dataset(self, config: TrainConfig, cache_mode: bool = False):
        return list(range(self.num_batches))

    def _build_dataloader(self, config: TrainConfig, train_dataset) -> DataLoader:
        return DataLoader(train_dataset, batch_size=1)

    def _setup_model(self, ctx: TrainContext) -> list[dict]:
        self._param = torch.nn.Parameter(torch.ones(1))
        return [{"params": [self._param], "lr": BASE_LR}]

    def _set_train_mode(self) -> None:
        pass

    def _build_caches(self, ctx, all_paths, all_pairs, on_progress) -> None:
        pass

    def _compute_loss(self, batch, ctx: TrainContext) -> torch.Tensor:
        self.micro_batch_lrs.append(self._optimizer.param_groups[0]["lr"])
        return self._param.sum()

    def _export_weights(self, path: Path) -> None:
        path.write_bytes(b"x")

    def _collect_lora_state(self) -> dict[str, torch.Tensor]:
        return {}

    @property
    def step_multipliers(self) -> list[float]:
        return [lr / BASE_LR for lr in self.micro_batch_lrs[::ACCUMULATION]]


@pytest.fixture(autouse=True)
def _pretend_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)


def _config(**overrides) -> TrainConfig:
    values = {
        "lora_name": "demo",
        "epochs": 2,
        "gradient_accumulation_steps": ACCUMULATION,
        "lr_scheduler": LRScheduler.LINEAR,
        "lr_warmup_steps": 2,
        "optimizer": OptimizerConfig(type=Optimizer.ADAMW),
        "mixed_precision": WeightDtype.FLOAT_32,
        "tf32": False,
        "cache_latents": False,
        "cache_text_encoder_outputs": False,
        "checkpointing_enabled": False,
    }
    values.update(overrides)
    return TrainConfig(**values)


def test_schedule_follows_optimizer_steps_with_accumulation(tmp_path: Path) -> None:
    next_lrs: list[float] = []
    trainer = _FakeTrainer(
        _config(),
        progress_callback=lambda *args: next_lrs.append(args[-1]),
        work_dir=tmp_path,
    )

    trainer.train()

    assert trainer.step_multipliers == pytest.approx(EXPECTED_LINEAR)
    assert next_lrs[-1] == pytest.approx(0.0)


@pytest.mark.parametrize("stale_lr", [None, BASE_LR * 3 / 8])
def test_resume_continues_schedule(tmp_path: Path, stale_lr: float | None) -> None:
    """``stale_lr`` mimics a checkpoint written while the schedule was stretched."""
    saved: list[Path] = []
    steps_done: list[int] = []
    interrupted = _FakeTrainer(
        _config(),
        progress_callback=lambda *args: steps_done.append(args[0]),
        checkpoint_callback=lambda path, epoch, step: saved.append(Path(path)),
        save_checkpoint_requested_callback=lambda: steps_done[-1] == 3,
        work_dir=tmp_path,
    )
    with pytest.raises(TrainingCancelledAfterSave):
        interrupted.train()

    if stale_lr is not None:
        state_path = state_path_for_checkpoint(saved[0])
        payload = torch.load(state_path, map_location="cpu")
        payload["optimizer_state_dict"]["param_groups"][0]["lr"] = stale_lr
        payload["lr_scheduler_state_dict"]["_last_lr"] = [stale_lr]
        torch.save(payload, state_path)

    resumed = _FakeTrainer(_config(resume_from_checkpoint=str(saved[0])), work_dir=tmp_path)
    resumed.train()

    assert interrupted.step_multipliers == pytest.approx(EXPECTED_LINEAR[:3])
    assert resumed.step_multipliers == pytest.approx(EXPECTED_LINEAR[3:])


class _UnitLossTrainer(_FakeTrainer):
    """Every micro batch has loss 1, so a correctly averaged step also reports 1."""

    def _compute_loss(self, batch, ctx: TrainContext) -> torch.Tensor:
        super()._compute_loss(batch, ctx)
        return self._param.sum() * 0.0 + 1.0


@pytest.mark.parametrize(
    ("num_batches", "group_sizes"),
    [(14, [4, 4, 4, 2]), (3, [3])],
)
def test_leftover_batches_get_an_optimizer_step(
    tmp_path: Path, num_batches: int, group_sizes: list[int]
) -> None:
    steps: list[int] = []
    losses: list[float] = []
    next_lrs: list[float] = []

    def _record(step, total, loss, avr_loss, epoch, epochs, lr) -> None:
        steps.append(step)
        losses.append(loss)
        next_lrs.append(lr)

    trainer = _UnitLossTrainer(
        _config(lr_warmup_steps=0),
        num_batches=num_batches,
        progress_callback=_record,
        work_dir=tmp_path,
    )

    trainer.train()

    total_steps = 2 * len(group_sizes)
    assert steps[-1] == total_steps
    assert losses[1:] == pytest.approx([1.0] * total_steps)  # [0] is the pre-loop report
    assert next_lrs[-1] == pytest.approx(0.0)


def test_resume_after_partial_group_starts_next_epoch(tmp_path: Path) -> None:
    config = _config(lr_warmup_steps=0)
    saved: list[Path] = []
    steps_done: list[int] = []
    interrupted = _FakeTrainer(
        config,
        num_batches=14,
        progress_callback=lambda *args: steps_done.append(args[0]),
        checkpoint_callback=lambda path, epoch, step: saved.append(Path(path)),
        save_checkpoint_requested_callback=lambda: steps_done[-1] == 4,
        work_dir=tmp_path,
    )
    with pytest.raises(TrainingCancelledAfterSave):
        interrupted.train()

    resumed = _FakeTrainer(
        _config(lr_warmup_steps=0, resume_from_checkpoint=str(saved[0])),
        num_batches=14,
        work_dir=tmp_path,
    )
    resumed.train()

    expected = [
        (8 - step) / 8
        for step, size in enumerate([4, 4, 4, 2], start=4)
        for _ in range(size)
    ]
    assert [lr / BASE_LR for lr in resumed.micro_batch_lrs] == pytest.approx(expected)


def test_second_mid_epoch_resume_does_not_repeat_batches(tmp_path: Path) -> None:
    saved: list[Path] = []

    def _run_until(stop_step: int | None, resume_from: Path | None) -> _FakeTrainer:
        steps_done: list[int] = []
        overrides = {"resume_from_checkpoint": str(resume_from)} if resume_from else {}
        trainer = _FakeTrainer(
            _config(**overrides),
            progress_callback=lambda *args: steps_done.append(args[0]),
            checkpoint_callback=lambda path, epoch, step: saved.append(Path(path)),
            save_checkpoint_requested_callback=lambda: steps_done[-1] == stop_step,
            work_dir=tmp_path,
        )
        if stop_step is None:
            trainer.train()
        else:
            with pytest.raises(TrainingCancelledAfterSave):
                trainer.train()
        return trainer

    # Both stops fall inside the first epoch.
    _run_until(1, None)
    _run_until(2, saved[-1])
    final = _run_until(None, saved[-1])

    assert final.step_multipliers == pytest.approx(EXPECTED_LINEAR[2:])
    assert len(final.micro_batch_lrs) == len(EXPECTED_LINEAR[2:]) * ACCUMULATION
