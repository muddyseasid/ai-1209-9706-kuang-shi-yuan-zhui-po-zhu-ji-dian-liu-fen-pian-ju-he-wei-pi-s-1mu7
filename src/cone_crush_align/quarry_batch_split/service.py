from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping, Sequence

from .contracts import (
    BatchSliceResult,
    CrusherReading,
    MicroBatchSlice,
    RejectedReading,
    TimeWindowSpec,
)


def parse_readings(raw_items: Sequence[CrusherReading | Mapping[str, Any]]) -> list[CrusherReading]:
    """Convert raw dictionary telemetry rows into typed CrusherReading records."""
    parsed: list[CrusherReading] = []
    for idx, item in enumerate(raw_items):
        if isinstance(item, CrusherReading):
            parsed.append(item)
            continue
        if not isinstance(item, Mapping):
            raise ValueError(f"reading at index {idx} must be a mapping or CrusherReading")
        crusher_id = str(item.get("crusher_id", "")).strip()
        shard_id = str(item.get("shard_id", "")).strip()
        sample_key = str(item.get("sample_key", "")).strip()
        if not crusher_id or not shard_id or not sample_key:
            raise ValueError(f"reading at index {idx} missing crusher_id/shard_id/sample_key")
        try:
            event_ts_ms = int(item["event_ts_ms"])
            css_mm = float(item["css_mm"])
            motor_amps = float(item["motor_amps"])
            hydro_mpa = float(item["hydro_mpa"])
            feed_tph = float(item["feed_tph"])
            overload_label = float(item.get("overload_label", 0.0))
            sample_weight = float(item.get("sample_weight", 1.0))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"reading at index {idx} has malformed numeric field: {exc}") from exc
        is_padded = bool(item.get("is_padded", False))
        parsed.append(
            CrusherReading(
                crusher_id=crusher_id,
                shard_id=shard_id,
                sample_key=sample_key,
                event_ts_ms=event_ts_ms,
                css_mm=css_mm,
                motor_amps=motor_amps,
                hydro_mpa=hydro_mpa,
                feed_tph=feed_tph,
                overload_label=overload_label,
                sample_weight=sample_weight,
                is_padded=is_padded,
            )
        )
    return parsed


def compute_batch_digest(
    batch_id: str,
    window_start_ms: int,
    window_end_ms: int,
    readings: Sequence[CrusherReading],
) -> str:
    """Compute a canonical SHA-256 digest independent of arrival permutation."""
    ordered = sorted(readings, key=lambda r: r.canonical_order_key())
    payload = {
        "batch_id": batch_id,
        "window_start_ms": window_start_ms,
        "window_end_ms": window_end_ms,
        "readings": [r.to_dict() for r in ordered if not r.is_padded],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _make_pad_slot(spec: TimeWindowSpec, slice_index: int, slot_index: int) -> CrusherReading:
    return CrusherReading(
        crusher_id="__pad__",
        shard_id="__pad__",
        sample_key=f"__pad_{slice_index:04d}_{slot_index:04d}__",
        event_ts_ms=spec.window_start_ms,
        css_mm=-999.0,
        motor_amps=-999.0,
        hydro_mpa=-999.0,
        feed_tph=-999.0,
        overload_label=-999.0,
        sample_weight=0.0,
        is_padded=True,
    )


def ingest_and_slice(
    raw_items: Sequence[CrusherReading | Mapping[str, Any]],
    spec: TimeWindowSpec,
) -> BatchSliceResult:
    """Enforce time-window bounds, deduplicate keys, and slice into micro-batches."""
    if spec.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if spec.window_end_ms < spec.window_start_ms:
        raise ValueError("window_end_ms must be >= window_start_ms")
    if spec.late_grace_ms < 0:
        raise ValueError("late_grace_ms must be non-negative")

    parsed = parse_readings(raw_items)
    min_allowed_ts = spec.window_start_ms - spec.late_grace_ms

    accepted: list[CrusherReading] = []
    rejected_future: list[RejectedReading] = []
    rejected_expired: list[RejectedReading] = []
    rejected_duplicate: list[RejectedReading] = []
    seen_keys: set[tuple[str, str]] = set()

    for r in parsed:
        if r.is_padded:
            accepted.append(r)
            continue
        if r.event_ts_ms > spec.window_end_ms:
            rejected_future.append(
                RejectedReading(
                    sample_key=r.sample_key,
                    shard_id=r.shard_id,
                    event_ts_ms=r.event_ts_ms,
                    reason="future_window_leakage",
                )
            )
            continue
        if r.event_ts_ms < min_allowed_ts:
            rejected_expired.append(
                RejectedReading(
                    sample_key=r.sample_key,
                    shard_id=r.shard_id,
                    event_ts_ms=r.event_ts_ms,
                    reason="expired_late_sample",
                )
            )
            continue
        dedup_key = (r.shard_id, r.sample_key)
        if dedup_key in seen_keys:
            rejected_duplicate.append(
                RejectedReading(
                    sample_key=r.sample_key,
                    shard_id=r.shard_id,
                    event_ts_ms=r.event_ts_ms,
                    reason="duplicate_shard_sample_key",
                )
            )
            continue
        seen_keys.add(dedup_key)
        accepted.append(r)

    slices: list[MicroBatchSlice] = []
    total_padded = 0
    step = spec.batch_size
    for idx in range(0, len(accepted), step):
        chunk = list(accepted[idx : idx + step])
        slice_idx = len(slices)
        active_slots = sum(1 for item in chunk if not item.is_padded)
        pad_needed = 0
        if spec.pad_to_multiple and len(chunk) < step:
            pad_needed = step - len(chunk)
            for p_idx in range(pad_needed):
                chunk.append(_make_pad_slot(spec, slice_idx, p_idx))
        padded_in_chunk = sum(1 for item in chunk if item.is_padded)
        total_padded += padded_in_chunk
        slices.append(
            MicroBatchSlice(
                batch_id=spec.batch_id,
                slice_index=slice_idx,
                readings=tuple(chunk),
                active_slots=active_slots,
                padded_slots=padded_in_chunk,
            )
        )

    digest = compute_batch_digest(
        spec.batch_id,
        spec.window_start_ms,
        spec.window_end_ms,
        accepted,
    )
    return BatchSliceResult(
        batch_id=spec.batch_id,
        slices=tuple(slices),
        accepted_readings=tuple(accepted),
        rejected_future=tuple(rejected_future),
        rejected_expired=tuple(rejected_expired),
        rejected_duplicate=tuple(rejected_duplicate),
        total_raw=len(parsed),
        padded_slots=total_padded,
        payload_digest=digest,
    )


def partition_by_shard(readings: Sequence[CrusherReading]) -> dict[str, tuple[CrusherReading, ...]]:
    """Group non-padded readings deterministically by shard_id."""
    grouped: dict[str, list[CrusherReading]] = {}
    for r in readings:
        if r.is_padded:
            continue
        grouped.setdefault(r.shard_id, []).append(r)
    return {
        shard_id: tuple(sorted(items, key=lambda x: x.canonical_order_key()))
        for shard_id, items in sorted(grouped.items())
    }
