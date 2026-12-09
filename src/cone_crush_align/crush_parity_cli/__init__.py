"""Five-way numerical parity verifier, fault replay suite, and O(N) tracemalloc bench."""

from .contracts import (
    BenchmarkMetrics,
    FaultReplayOutcome,
    FiveWayParityReport,
)
from .service import (
    generate_synthetic_crusher_readings,
    run_fault_replay,
    run_linear_benchmark,
    verify_five_way_parity,
)

__all__ = [
    "BenchmarkMetrics",
    "FaultReplayOutcome",
    "FiveWayParityReport",
    "generate_synthetic_crusher_readings",
    "run_fault_replay",
    "run_linear_benchmark",
    "verify_five_way_parity",
]
