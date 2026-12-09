from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GateThresholds:
    spike_z_threshold: float = 3.5
    min_downweight: float = 0.2
    max_corrupt_ratio: float = 0.35
    parity_tol: float = 1e-9
    quarantine_parity_tol: float = 1e-5


@dataclass(frozen=True)
class ShardHealthAssessment:
    shard_id: str
    total_non_pad: int
    active_slots: int
    corrupt_slots: int
    corrupt_ratio: float
    peak_amps_z: float
    peak_hydro_z: float
    weight_multiplier: float
    disposition: str
    reason: str = ""


@dataclass(frozen=True)
class ParityCheckOutcome:
    passed: bool
    quarantined: bool
    max_weight_delta: float
    max_scale_delta: float
    reason: str = ""


@dataclass(frozen=True)
class GateDecision:
    batch_id: str
    status: str
    allow_commit: bool
    parity_max_delta: float
    quarantined_shards: tuple[str, ...]
    downweighted_shards: tuple[str, ...]
    shard_multipliers: dict[str, float]
    reason: str = ""
