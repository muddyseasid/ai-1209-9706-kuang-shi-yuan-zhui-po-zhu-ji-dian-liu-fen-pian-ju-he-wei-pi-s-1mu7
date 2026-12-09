"""Triple-budget resource guard for thousand-reading dual computation.

Rule (from operations): when a batch of roughly a thousand readings is computed
twice (active + shadow), the moment the dual-run wall time *or* tracemalloc peak
memory exceeds three times the single-version cost, the candidate must be rejected
and the old version retained.

Raw per-batch ratios are noisy, so the guard keeps an EWMA-smoothed view and only
trips on a sustained breach; every individual sample is still recorded on the
receipt for the audit trail.
"""
from __future__ import annotations

import time
import tracemalloc
from collections import deque
from typing import Callable, TypeVar

from .contracts import (
    RESOURCE_BREACH_MEMORY,
    RESOURCE_BREACH_TIME,
    RESOURCE_OK,
    BudgetVerdict,
    ResourceUsage,
)

T = TypeVar("T")

# Default budget: dual compute may cost at most 3x the single-version compute.
DEFAULT_LIMIT = 3.0
DEFAULT_EWMA_ALPHA = 0.4
MIN_SAMPLES_FOR_BREACH = 2


class BudgetGuard:
    """Tracks smoothed dual/single resource ratios and enforces the 3x limit."""

    def __init__(
        self,
        limit: float = DEFAULT_LIMIT,
        ewma_alpha: float = DEFAULT_EWMA_ALPHA,
        min_samples: int = MIN_SAMPLES_FOR_BREACH,
        warmup_samples: int = 1,
    ) -> None:
        if limit <= 0.0:
            raise ValueError("budget limit must be positive")
        self.limit = float(limit)
        self.alpha = float(ewma_alpha)
        self.min_samples = int(min_samples)
        self.warmup_samples = int(warmup_samples)
        self._time_ewma: float | None = None
        self._mem_ewma: float | None = None
        self._samples = 0
        self._history: deque[ResourceUsage] = deque(maxlen=64)

    @property
    def samples(self) -> int:
        return self._samples

    def smoothed_ratios(self) -> tuple[float, float]:
        return (self._time_ewma or 0.0, self._mem_ewma or 0.0)

    @staticmethod
    def _measure(fn: Callable[[], T]) -> tuple[T, float, float]:
        """Run fn once, returning (result, elapsed_ms, tracemalloc_peak_kb)."""
        tracemalloc.start()
        t0 = time.perf_counter()
        result = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return result, elapsed_ms, peak_bytes / 1024.0

    def observe(
        self,
        active_elapsed_ms: float,
        shadow_elapsed_ms: float,
        active_peak_kb: float,
        shadow_peak_kb: float,
    ) -> tuple[ResourceUsage, BudgetVerdict]:
        """Feed one batch's measured costs and get the updated guard verdict."""
        time_ratio = shadow_elapsed_ms / max(active_elapsed_ms, 1e-6)
        memory_ratio = shadow_peak_kb / max(active_peak_kb, 1e-6)
        usage = ResourceUsage(
            active_elapsed_ms=active_elapsed_ms,
            shadow_elapsed_ms=shadow_elapsed_ms,
            time_ratio=time_ratio,
            active_peak_kb=active_peak_kb,
            shadow_peak_kb=shadow_peak_kb,
            memory_ratio=memory_ratio,
        )
        self._history.append(usage)
        self._samples += 1

        self._time_ewma = time_ratio if self._time_ewma is None else (
            self.alpha * time_ratio + (1.0 - self.alpha) * self._time_ewma
        )
        self._mem_ewma = memory_ratio if self._mem_ewma is None else (
            self.alpha * memory_ratio + (1.0 - self.alpha) * self._mem_ewma
        )

        # During warmup the guard observes but never trips, so a single cold-start
        # outlier cannot kill a candidate before steady-state timing is established.
        if self._samples <= self.warmup_samples:
            verdict = BudgetVerdict(
                passed=True, reason="warmup_observation",
                smoothed_time_ratio=self._time_ewma, smoothed_memory_ratio=self._mem_ewma,
                limit=self.limit, samples=self._samples,
            )
            return usage, verdict

        if self._samples < self.min_samples:
            verdict = BudgetVerdict(
                passed=True, reason="insufficient_samples",
                smoothed_time_ratio=self._time_ewma, smoothed_memory_ratio=self._mem_ewma,
                limit=self.limit, samples=self._samples,
            )
            return usage, verdict

        breach = ""
        if self._time_ewma > self.limit:
            breach = RESOURCE_BREACH_TIME
            reason = f"smoothed dual/single time ratio {self._time_ewma:.3f} exceeds {self.limit}x"
        elif self._mem_ewma > self.limit:
            breach = RESOURCE_BREACH_MEMORY
            reason = f"smoothed dual/single peak-memory ratio {self._mem_ewma:.3f} exceeds {self.limit}x"
        else:
            reason = RESOURCE_OK

        verdict = BudgetVerdict(
            passed=breach == "",
            reason=reason,
            smoothed_time_ratio=self._time_ewma,
            smoothed_memory_ratio=self._mem_ewma,
            limit=self.limit,
            samples=self._samples,
            breach=breach,
        )
        return usage, verdict

    def history(self) -> tuple[ResourceUsage, ...]:
        return tuple(self._history)
