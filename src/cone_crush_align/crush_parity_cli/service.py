from __future__ import annotations

import math
import random
import time
import tracemalloc
from typing import Any, Sequence

from cone_crush_align.crusher_wal_repo.contracts import BatchCommitRequest, PolicyState
from cone_crush_align.crusher_wal_repo.service import CrusherWalRepository
from cone_crush_align.liner_wear_accum.contracts import ModelUpdateProposal
from cone_crush_align.liner_wear_accum.service import (
    accumulate_micro_batch,
    create_epoch_accumulator,
    finalize_epoch_update,
    merge_epoch_accumulators,
)
from cone_crush_align.ore_pad_filter.contracts import ProbeFilterConfig
from cone_crush_align.ore_pad_filter.service import (
    build_scale_lock,
    compute_shifted_feature_stats,
    filter_and_scale_readings,
)
from cone_crush_align.quarry_batch_split.contracts import CrusherReading, TimeWindowSpec
from cone_crush_align.quarry_batch_split.service import ingest_and_slice, partition_by_shard
from cone_crush_align.tramp_iron_gate.service import (
    evaluate_commit_gate,
    evaluate_shard_health,
    verify_cross_batch_parity,
)

from .contracts import BenchmarkMetrics, FaultReplayOutcome, FiveWayParityReport


def generate_synthetic_crusher_readings(
    count: int,
    seed: int = 42,
    window_start_ms: int = 1_700_000_000_000,
    window_end_ms: int = 1_700_000_060_000,
    shard_count: int = 4,
) -> list[CrusherReading]:
    """Generate deterministic quarry cone crusher telemetry across multiple shards."""
    rng = random.Random(seed)
    span = max(1, window_end_ms - window_start_ms)
    readings: list[CrusherReading] = []
    for idx in range(count):
        css = 22.0 + 4.0 * math.sin(idx * 0.13) + rng.uniform(-1.2, 1.2)
        amps = 410.0 + 45.0 * math.cos(idx * 0.09) + (26.0 - css) * 7.5 + rng.uniform(-8.0, 8.0)
        hydro = 8.4 + 0.015 * (amps - 400.0) + rng.uniform(-0.35, 0.35)
        feed = 940.0 + 110.0 * math.sin(idx * 0.05) + rng.uniform(-25.0, 25.0)
        raw_score = 0.012 * (amps - 410.0) + 0.08 * (24.0 - css) + 0.15 * (hydro - 8.4)
        label = max(0.0, min(1.0, 0.45 + 0.35 * math.tanh(raw_score)))
        readings.append(
            CrusherReading(
                crusher_id=f"CRUSHER-{(idx % 3) + 1:02d}",
                shard_id=f"PIT-SHARD-{idx % max(1, shard_count):02d}",
                sample_key=f"K{idx:06d}",
                event_ts_ms=window_start_ms + ((idx * 97) % span),
                css_mm=round(css, 4),
                motor_amps=round(amps, 4),
                hydro_mpa=round(hydro, 4),
                feed_tph=round(feed, 4),
                overload_label=round(label, 5),
                sample_weight=1.0 + (idx % 3) * 0.25,
            )
        )
    return readings


def _run_sliced_epoch(
    readings: Sequence[CrusherReading],
    policy: PolicyState,
    batch_size: int,
    pad_to_multiple: bool,
    batch_id: str = "parity",
) -> ModelUpdateProposal:
    win_start = min((r.event_ts_ms for r in readings if not r.is_padded), default=0)
    win_end = max((r.event_ts_ms for r in readings if not r.is_padded), default=0)
    spec = TimeWindowSpec(batch_id, win_start, win_end, late_grace_ms=0, batch_size=max(1, batch_size), pad_to_multiple=pad_to_multiple)
    sliced = ingest_and_slice(readings, spec)
    scale_lock = build_scale_lock(policy)
    acc = create_epoch_accumulator(policy)
    for sl in sliced.slices:
        filtered = filter_and_scale_readings(sl.readings, scale_lock)
        acc = accumulate_micro_batch(acc, filtered.scaled_readings, policy, slice_index=sl.slice_index).state
    return finalize_epoch_update(acc, policy)


def verify_five_way_parity(
    readings: Sequence[CrusherReading],
    policy: PolicyState,
    micro_batch_size: int = 17,
    pad_to_multiple: bool = True,
    tol: float = 1e-12,
) -> FiveWayParityReport:
    """Verify exact numerical parity across single, micro, full, shuffled, and sharded paths."""
    n = len(readings)
    full_prop = _run_sliced_epoch(readings, policy, max(1, n), False, "full")
    single_prop = _run_sliced_epoch(readings, policy, 1, False, "single")
    micro_prop = _run_sliced_epoch(readings, policy, micro_batch_size, pad_to_multiple, "micro")
    shuffled_list = list(readings)
    random.Random(9706).shuffle(shuffled_list)
    shuffled_prop = _run_sliced_epoch(shuffled_list, policy, micro_batch_size, True, "shuffled")

    scale_lock = build_scale_lock(policy)
    shard_states = []
    for shard_rows in partition_by_shard(readings).values():
        filtered = filter_and_scale_readings(shard_rows, scale_lock)
        shard_states.append(accumulate_micro_batch(create_epoch_accumulator(policy), filtered.scaled_readings, policy).state)
    sharded_prop = finalize_epoch_update(merge_epoch_accumulators(shard_states, policy), policy)

    modes = {"full_batch": full_prop, "single_item": single_prop, "micro_batch": micro_prop, "shuffled": shuffled_prop, "sharded": sharded_prop}
    max_w = max(abs(a - b) for p in modes.values() for a, b in zip(full_prop.new_weights, p.new_weights))
    max_b = max(abs(full_prop.new_bias - p.new_bias) for p in modes.values())
    max_m = max(abs(a - b) for p in modes.values() for a, b in zip(full_prop.new_means, p.new_means))
    max_v = max(abs(a - b) for p in modes.values() for a, b in zip(full_prop.new_variances, p.new_variances))
    overall = max(max_w, max_b, max_m, max_v)
    return FiveWayParityReport(n, micro_batch_size, max_w, max_b, max_m, max_v, overall, overall <= tol, {k: p.new_weights for k, p in modes.items()})


def _measure_single_run(items: int, batch_size: int, seed: int) -> tuple[float, float, float]:
    readings = generate_synthetic_crusher_readings(items, seed=seed)
    repo = CrusherWalRepository(":memory:")
    policy = repo.get_policy_state()
    scale_lock = build_scale_lock(policy)
    spec = TimeWindowSpec(f"bench-{items}", 1_700_000_000_000, 1_700_000_060_000, 5000, max(1, batch_size), True)

    tracemalloc.start()
    t0 = time.perf_counter()
    sliced = ingest_and_slice(readings, spec)
    acc = create_epoch_accumulator(policy)
    slice_durations: list[float] = []
    for sl in sliced.slices:
        s0 = time.perf_counter()
        filtered = filter_and_scale_readings(sl.readings, scale_lock)
        acc = accumulate_micro_batch(acc, filtered.scaled_readings, policy, slice_index=sl.slice_index).state
        slice_durations.append((time.perf_counter() - s0) * 1000.0)
    finalize_epoch_update(acc, policy)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    repo.close()

    slice_durations.sort()
    p95_idx = min(len(slice_durations) - 1, int(0.95 * len(slice_durations))) if slice_durations else 0
    return elapsed_ms, (slice_durations[p95_idx] if slice_durations else 0.0), peak_bytes / 1024.0


def run_linear_benchmark(items: int = 1500, batch_size: int = 50, seed: int = 42) -> BenchmarkMetrics:
    """Measure O(N) runtime, slice P95 latency, and tracemalloc peak memory scaling."""
    small_items = max(50, items // 4)
    small_ms, _, small_mem_kb = _measure_single_run(small_items, batch_size, seed)
    full_ms, p95_ms, full_mem_kb = _measure_single_run(items, batch_size, seed)
    scale_factor = items / max(1, small_items)
    time_ratio = full_ms / max(small_ms, 1e-6)
    mem_ratio = full_mem_kb / max(small_mem_kb, 1e-6)
    linear_ok = time_ratio <= (scale_factor * 2.5 + 1.5) and mem_ratio <= (scale_factor * 2.0 + 1.5)
    throughput = (items / (full_ms / 1000.0)) if full_ms > 0.0 else 0.0
    return BenchmarkMetrics(items, batch_size, full_ms, throughput, p95_ms, full_mem_kb, small_items, small_ms, small_mem_kb, time_ratio, mem_ratio, linear_ok)


def run_fault_replay() -> FaultReplayOutcome:
    """Replay numerical, probe-fault, parity, and version-rollback failure scenarios."""
    repo = CrusherWalRepository(":memory:")
    policy = repo.get_policy_state()
    scale_lock = build_scale_lock(policy)
    scenarios: dict[str, dict[str, Any]] = {}

    offset_rows = [CrusherReading("CR-1", "S1", f"OFF-{i}", 1000 + i, 1e10 + dx, 400.0 + dx, 8.0 + dx, 900.0 + dx) for i, dx in enumerate((1.0, 2.0, 3.0, 4.0))]
    var_err = abs(compute_shifted_feature_stats(offset_rows).variances[0] - 1.25)
    scenarios["large_offset_variance"] = {"passed": var_err < 1e-9, "variance_error": var_err}

    const_rows = [CrusherReading("CR-1", "S1", f"Z-{i}", 1000 + i, 24.0, 420.0, 8.5, 950.0) for i in range(4)]
    st_const = compute_shifted_feature_stats(const_rows, min_scale_floor=1e-6)
    scenarios["zero_variance_floor"] = {"passed": all(math.isfinite(s) and s >= 1e-6 for s in st_const.scales), "scales": list(st_const.scales)}

    base_rows = generate_synthetic_crusher_readings(12, seed=7)
    padded_mix = list(base_rows) + [
        CrusherReading("PAD", "S1", "PAD-1", 1_700_000_000_500, -999.0, -999.0, -999.0, -999.0, 1.0, 1.0, True),
        CrusherReading("CR-1", "S1", "BAD-NAN", 1_700_000_000_600, float("nan"), 410.0, 8.2, 920.0),
        CrusherReading("CR-1", "S1", "BAD-SENT", 1_700_000_000_700, 24.0, -9999.0, 8.2, 920.0),
    ]
    clean_filt = filter_and_scale_readings(base_rows, scale_lock)
    dirty_filt = filter_and_scale_readings(padded_mix, scale_lock)
    pad_delta = abs(clean_filt.shifted_stats.means[1] - dirty_filt.shifted_stats.means[1])
    scenarios["padding_and_sentinel_isolation"] = {"passed": pad_delta == 0.0 and dirty_filt.active_count == len(base_rows), "mean_delta": pad_delta}

    win_rows = [
        CrusherReading("CR-1", "S1", "IN", 1500, 24.0, 420.0, 8.5, 950.0),
        CrusherReading("CR-1", "S1", "FUTURE", 2001, 24.0, 420.0, 8.5, 950.0),
        CrusherReading("CR-1", "S1", "EXPIRED", 799, 24.0, 420.0, 8.5, 950.0),
    ]
    win_res = ingest_and_slice(win_rows, TimeWindowSpec("win-test", 1000, 2000, late_grace_ms=200, batch_size=4))
    scenarios["time_window_guard"] = {"passed": len(win_res.accepted_readings) == 1 and len(win_res.rejected_future) == 1 and len(win_res.rejected_expired) == 1, "accepted": len(win_res.accepted_readings)}

    parity = verify_five_way_parity(generate_synthetic_crusher_readings(45, seed=11), policy, micro_batch_size=8)
    scenarios["five_way_parity"] = {"passed": parity.passed, "overall_max_delta": parity.overall_max_delta}

    surge_rows = [
        CrusherReading("CR-1", "S-NORM", "N-1", 1000, 24.0, 420.0, 8.5, 950.0),
        CrusherReading("CR-1", "S-SURGE", "T-1", 1001, 24.0, 920.0, 14.0, 950.0),
        CrusherReading("CR-1", "S-CORRUPT", "C-1", 1002, -999.0, 420.0, 8.5, 950.0),
        CrusherReading("CR-1", "S-CORRUPT", "C-2", 1003, 24.0, float("nan"), 8.5, 950.0),
    ]
    health = evaluate_shard_health(filter_and_scale_readings(surge_rows, scale_lock, ProbeFilterConfig(enforce_upper_bounds=True)).scaled_readings)
    scenarios["tramp_iron_and_quarantine"] = {
        "passed": health["S-NORM"].disposition == "ACCEPTED" and health["S-SURGE"].disposition == "DOWNWEIGHTED" and health["S-CORRUPT"].disposition == "QUARANTINED",
        "dispositions": {k: v.disposition for k, v in health.items()},
    }

    prop = _run_sliced_epoch(base_rows, policy, 6, True, "b-1")
    c1 = repo.commit_batch(BatchCommitRequest("b-1", "idem-b1", "dig-b1", policy.policy_version, policy.scale_version, policy.revision, prop.new_weights, prop.new_bias, prop.new_means, prop.new_variances, prop.next_lr, "ACCEPTED", prop.active_count, 0))
    rb = repo.rollback_policy(target_checkpoint_revision=1, reason="replay_rollback")
    stale_gate = evaluate_commit_gate("b-1", prop, {}, verify_cross_batch_parity(prop, prop), rb.policy_state, is_batch_frozen=repo.is_batch_frozen("b-1"))
    scenarios["rollback_and_freeze"] = {"passed": c1.committed and rb.committed and stale_gate.status == "FROZEN_STALE" and not stale_gate.allow_commit, "gate_status": stale_gate.status}

    repo.close()
    return FaultReplayOutcome(all_passed=all(item["passed"] for item in scenarios.values()), scenarios=scenarios)
