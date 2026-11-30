"""Pydantic schemas for job loss metrics API."""

from typing import Optional

from pydantic import BaseModel


class LossPoint(BaseModel):
    step: int
    wall_time: Optional[float] = None
    value: Optional[float] = None


class JobLossResponse(BaseModel):
    key: str
    keys: list[str]
    points: list[LossPoint]


class EpochLoss(BaseModel):
    epoch: int
    start_step: int
    end_step: int
    mean_loss: Optional[float] = None
    weights_file: Optional[str] = None


class LoraEpochsResponse(BaseModel):
    steps_per_epoch: Optional[int] = None
    tolerance: float
    epochs: list[EpochLoss] = []
    best_epoch: Optional[int] = None
    best_saved_epoch: Optional[int] = None
    tolerant_epoch: Optional[int] = None
