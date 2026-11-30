"""Read training loss metrics from SQLite loss_log.db."""

import sqlite3
from pathlib import Path

from src.api.schemas.job_loss import JobLossResponse, LossPoint

MAX_POINTS = 1_000_000


def read_loss_log(
    log_path: Path,
    *,
    key: str = "loss/loss",
    limit: int = 2000,
    since_step: int | None = None,
    stride: int = 1,
) -> JobLossResponse:
    if not log_path.is_file():
        return JobLossResponse(key=key, keys=[], points=[])

    limit = min(limit, MAX_POINTS)
    stride = max(1, stride)

    con = sqlite3.connect(str(log_path), timeout=30.0)
    con.execute("PRAGMA busy_timeout=30000;")
    try:
        keys_rows = con.execute("SELECT key FROM metric_keys ORDER BY key ASC").fetchall()
        keys = [row[0] for row in keys_rows]

        rows = con.execute(
            """
            SELECT
                m.step AS step,
                s.wall_time AS wall_time,
                m.value_real AS value,
                m.value_text AS value_text
            FROM metrics m
            JOIN steps s ON s.step = m.step
            WHERE m.key = ?
                AND (? IS NULL OR m.step > ?)
                AND (m.step % ?) = 0
            ORDER BY m.step ASC
            LIMIT ?
            """,
            (key, since_step, since_step, stride, limit),
        ).fetchall()

        points = [
            LossPoint(
                step=row[0],
                wall_time=row[1],
                value=row[2] if row[2] is not None else (float(row[3]) if row[3] is not None else None),
            )
            for row in rows
        ]
        return JobLossResponse(key=key, keys=keys, points=points)
    finally:
        con.close()


def read_epoch_loss_means(log_path: Path, steps_per_epoch: int) -> tuple[dict[int, float], int]:
    """Mean ``loss/loss`` per 1-based epoch, and the last step that has a logged loss."""
    if not log_path.is_file():
        return {}, 0

    con = sqlite3.connect(str(log_path), timeout=30.0)
    con.execute("PRAGMA busy_timeout=30000;")
    try:
        rows = con.execute(
            """
            SELECT (step - 1) / ? + 1 AS epoch, AVG(value_real), MAX(step)
            FROM metrics
            WHERE key = 'loss/loss' AND step > 0
            GROUP BY epoch
            """,
            (steps_per_epoch,),
        ).fetchall()
    finally:
        con.close()
    means = {row[0]: row[1] for row in rows if row[1] is not None}
    return means, max((row[2] for row in rows), default=0)
