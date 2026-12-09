from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FiveWayParityReport:
    sample_count: int
    micro_batch_size: int
    max_weight_delta: float
    max_bias_delta: float
    max_mean_delta: float
    max_variance_delta: float
    overall_max_delta: float
    passed: bool
    mode_weights: dict[str, tuple[float, ...]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "micro_batch_size": self.micro_batch_size,
            "max_weight_delta": self.max_weight_delta,
            "max_bias_delta": self.max_bias_delta,
            "max_mean_delta": self.max_mean_delta,
            "max_variance_delta": self.max_variance_delta,
            "overall_max_delta": self.overall_max_delta,
            "passed": self.passed,
            "mode_weights": {k: list(v) for k, v in self.mode_weights.items()},
        }


@dataclass(frozen=True)
class BenchmarkMetrics:
    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_sec: float
    slice_p95_ms: float
    peak_memory_kb: float
    scale_small_items: int
    scale_small_ms: float
    scale_small_mem_kb: float
    time_growth_ratio: float
    memory_growth_ratio: float
    linear_budget_ok: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": self.items,
            "batch_size": self.batch_size,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "throughput_items_per_sec": round(self.throughput_items_per_sec, 2),
            "slice_p95_ms": round(self.slice_p95_ms, 4),
            "peak_memory_kb": round(self.peak_memory_kb, 2),
            "scale_small_items": self.scale_small_items,
            "scale_small_ms": round(self.scale_small_ms, 3),
            "scale_small_mem_kb": round(self.scale_small_mem_kb, 2),
            "time_growth_ratio": round(self.time_growth_ratio, 3),
            "memory_growth_ratio": round(self.memory_growth_ratio, 3),
            "linear_budget_ok": self.linear_budget_ok,
        }


@dataclass(frozen=True)
class FaultReplayOutcome:
    all_passed: bool
    scenarios: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "all_passed": self.all_passed,
            "scenarios": self.scenarios,
        }
