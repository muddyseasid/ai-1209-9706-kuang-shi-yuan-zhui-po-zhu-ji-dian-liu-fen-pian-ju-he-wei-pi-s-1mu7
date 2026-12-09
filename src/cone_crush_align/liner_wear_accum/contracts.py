from __future__ import annotations

from dataclasses import dataclass

from cone_crush_align.crusher_canonical_red.contracts import DoubleDouble


@dataclass(frozen=True)
class EpochAccumState:
    policy_version: str
    scale_version: int
    base_revision: int
    active_count: int
    total_weight_dd: DoubleDouble
    grad_w_dds: tuple[DoubleDouble, ...]
    grad_b_dd: DoubleDouble
    loss_sum_dd: DoubleDouble
    raw_mean_dds: tuple[DoubleDouble, ...]
    raw_m2_dds: tuple[DoubleDouble, ...]


@dataclass(frozen=True)
class MicroBatchAccumResult:
    slice_index: int
    active_count: int
    slice_weight: float
    mean_loss: float
    state: EpochAccumState


@dataclass(frozen=True)
class ModelUpdateProposal:
    policy_version: str
    scale_version: int
    base_revision: int
    has_update: bool
    active_count: int
    applied_weight: float
    mean_loss: float
    grad_norm: float
    clipped: bool
    new_weights: tuple[float, ...]
    new_bias: float
    new_means: tuple[float, ...]
    new_variances: tuple[float, ...]
    next_lr: float
