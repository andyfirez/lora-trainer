"""Per-epoch mean loss of a training run and the epochs recommended by it."""

from pathlib import Path

from src.api.schemas.job_loss import EpochLoss, LoraEpochsResponse
from src.services.runnable.loss_log_reader import read_epoch_loss_means

TOLERANCE = 0.02


def _weights_file(work_dir: Path, lora_name: str, extension: str, epoch: int, epoch_total: int) -> str | None:
    names = [f"{lora_name}_epoch{epoch}.{extension}"]
    if epoch == epoch_total:
        names.insert(0, f"{lora_name}.{extension}")
    return next((name for name in names if (work_dir / name).is_file()), None)


def build_epoch_report(
    *,
    work_dir: Path,
    log_path: Path,
    lora_name: str,
    extension: str,
    total_steps: int | None,
    epoch_total: int | None,
    progress_step: int | None,
    log_every: int = 1,
) -> LoraEpochsResponse:
    """Describe every epoch of the run.

    ``mean_loss`` is set only for fully trained epochs. ``best_epoch`` is the lowest
    of them all; ``best_saved_epoch`` and ``tolerant_epoch`` are picked among those
    that also have a weights file on disk.
    """
    if not total_steps or not epoch_total or total_steps < epoch_total:
        return LoraEpochsResponse(tolerance=TOLERANCE)

    steps_per_epoch = total_steps // epoch_total
    means, last_logged_step = read_epoch_loss_means(log_path, steps_per_epoch)

    epochs: list[EpochLoss] = []
    for epoch in range(1, epoch_total + 1):
        end_step = epoch * steps_per_epoch
        # The metric logger flushes lazily, so the log can lag behind the progress.
        complete = (progress_step or 0) >= end_step and last_logged_step >= end_step - end_step % log_every
        epochs.append(
            EpochLoss(
                epoch=epoch,
                start_step=end_step - steps_per_epoch + 1,
                end_step=end_step,
                mean_loss=means.get(epoch) if complete else None,
                weights_file=_weights_file(work_dir, lora_name, extension, epoch, epoch_total) if complete else None,
            )
        )

    trained = [item for item in epochs if item.mean_loss is not None]
    saved = [item for item in trained if item.weights_file is not None]
    best = min(trained, key=lambda item: item.mean_loss, default=None)
    best_saved = min(saved, key=lambda item: item.mean_loss, default=None)
    tolerant = None
    if best_saved is not None:
        threshold = best_saved.mean_loss * (1 + TOLERANCE)
        tolerant = next(item for item in saved if item.mean_loss <= threshold)

    return LoraEpochsResponse(
        steps_per_epoch=steps_per_epoch,
        tolerance=TOLERANCE,
        epochs=epochs,
        best_epoch=best.epoch if best else None,
        best_saved_epoch=best_saved.epoch if best_saved else None,
        tolerant_epoch=tolerant.epoch if tolerant else None,
    )
