from __future__ import annotations

import hashlib
import json
import math
from typing import Mapping, Sequence

from cone_crush_align.ore_pad_filter.contracts import ScaledReading

from .contracts import CanonicalShardSummary, DoubleDouble

HI_LO_SPLIT = 134217729.0  # 2^27 + 1


def two_sum(a: float, b: float) -> tuple[float, float]:
    """Error-free transformation returning (s, err) such that a + b = s + err."""
    s = a + b
    v = s - a
    err = (a - (s - v)) + (b - v)
    return s, err


def quick_two_sum(a: float, b: float) -> tuple[float, float]:
    """Error-free transformation assuming |a| >= |b|."""
    s = a + b
    err = b - (s - a)
    return s, err


def two_prod(a: float, b: float) -> tuple[float, float]:
    """Error-free product via 27-bit mantissa splitting, returning (p, err)."""
    p = a * b
    if not math.isfinite(p) or abs(a) > 1e150 or abs(b) > 1e150:
        return p, 0.0
    ca = HI_LO_SPLIT * a
    ah = ca - (ca - a)
    al = a - ah
    cb = HI_LO_SPLIT * b
    bh = cb - (cb - b)
    bl = b - bh
    err = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, err


def dd_add(x: DoubleDouble, y: DoubleDouble) -> DoubleDouble:
    sh, sl = two_sum(x.hi, y.hi)
    th, tl = two_sum(x.lo, y.lo)
    sl += th
    sh, sl = quick_two_sum(sh, sl)
    sl += tl
    sh, sl = quick_two_sum(sh, sl)
    return DoubleDouble(sh, sl)


def dd_sub(x: DoubleDouble, y: DoubleDouble) -> DoubleDouble:
    return dd_add(x, DoubleDouble(-y.hi, -y.lo))


def dd_mul(x: DoubleDouble, y: DoubleDouble) -> DoubleDouble:
    ph, pl = two_prod(x.hi, y.hi)
    pl += x.hi * y.lo + x.lo * y.hi
    sh, sl = quick_two_sum(ph, pl)
    return DoubleDouble(sh, sl)


def dd_div(x: DoubleDouble, y: DoubleDouble) -> DoubleDouble:
    if y.hi == 0.0 and y.lo == 0.0:
        return DoubleDouble(0.0, 0.0)
    q1 = x.hi / y.hi
    prod = dd_mul(y, DoubleDouble(q1, 0.0))
    rem = dd_sub(x, prod)
    q2 = rem.hi / y.hi
    sh, sl = quick_two_sum(q1, q2)
    return DoubleDouble(sh, sl)


class DoubleDoubleAccumulator:
    """Mutable high-precision (hi, lo) compensated scalar accumulator."""

    def __init__(self, initial: DoubleDouble | None = None) -> None:
        self._val = initial or DoubleDouble(0.0, 0.0)

    def add(self, scalar: float) -> None:
        if scalar == 0.0:
            return
        self._val = dd_add(self._val, DoubleDouble(scalar, 0.0))

    def add_dd(self, pair: DoubleDouble) -> None:
        self._val = dd_add(self._val, pair)

    def add_product(self, a: float, b: float) -> None:
        ph, pl = two_prod(a, b)
        self._val = dd_add(self._val, DoubleDouble(ph, pl))

    @property
    def value(self) -> DoubleDouble:
        return self._val

    def to_float(self) -> float:
        return self._val.to_float()


class DoubleDoubleVectorAccumulator:
    """Fixed-width vector of double-double accumulators supporting deterministic merging."""

    def __init__(self, width: int) -> None:
        if width <= 0:
            raise ValueError("width must be positive")
        self._width = width
        self._slots = [DoubleDouble(0.0, 0.0) for _ in range(width)]

    def add_vector(self, values: Sequence[float], weight: float = 1.0) -> None:
        if len(values) != self._width:
            raise ValueError(f"expected vector length {self._width}, got {len(values)}")
        if weight == 0.0:
            return
        for idx, val in enumerate(values):
            ph, pl = two_prod(weight, val)
            self._slots[idx] = dd_add(self._slots[idx], DoubleDouble(ph, pl))

    def add_dd_vector(self, pairs: Sequence[DoubleDouble]) -> None:
        if len(pairs) != self._width:
            raise ValueError(f"expected vector length {self._width}, got {len(pairs)}")
        for idx, pair in enumerate(pairs):
            self._slots[idx] = dd_add(self._slots[idx], pair)

    def merge(self, other: "DoubleDoubleVectorAccumulator") -> None:
        self.add_dd_vector(other._slots)

    def as_tuple(self) -> tuple[DoubleDouble, ...]:
        return tuple(self._slots)

    def to_floats(self) -> tuple[float, ...]:
        return tuple(item.to_float() for item in self._slots)


def _digest_summary(
    shard_id: str,
    policy_version: str,
    scale_version: int,
    active_count: int,
    weight_dd: DoubleDouble,
    scaled_dds: Sequence[DoubleDouble],
) -> str:
    payload = {
        "shard_id": shard_id,
        "policy_version": policy_version,
        "scale_version": scale_version,
        "active_count": active_count,
        "weight": round(weight_dd.to_float(), 12),
        "scaled_sums": [round(item.to_float(), 12) for item in scaled_dds],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def reduce_canonical_readings(
    scaled_readings: Sequence[ScaledReading],
    policy_version: str,
    scale_version: int,
    shard_id: str = "__all__",
    shard_weight_multipliers: Mapping[str, float] | None = None,
) -> CanonicalShardSummary:
    """Sort active readings by canonical key and fold into double-double shard sums."""
    active = [
        r
        for r in scaled_readings
        if r.is_active and r.effective_weight > 0.0 and not r.raw.is_padded
    ]
    active.sort(key=lambda r: r.raw.canonical_order_key())

    weight_acc = DoubleDoubleAccumulator()
    scaled_acc = DoubleDoubleVectorAccumulator(4)
    raw_acc = DoubleDoubleVectorAccumulator(4)
    label_acc = DoubleDoubleAccumulator()

    for r in active:
        mult = 1.0
        if shard_weight_multipliers is not None:
            mult = float(shard_weight_multipliers.get(r.raw.shard_id, 1.0))
        if mult <= 0.0:
            continue
        wh, wl = two_prod(r.effective_weight, mult)
        w_eff = wh + wl
        weight_acc.add_dd(DoubleDouble(wh, wl))
        scaled_acc.add_vector(r.scaled_features, w_eff)
        raw_acc.add_vector(
            (r.raw.css_mm, r.raw.motor_amps, r.raw.hydro_mpa, r.raw.feed_tph),
            w_eff,
        )
        label_acc.add_product(w_eff, r.overload_label)

    w_dd = weight_acc.value
    s_dds = scaled_acc.as_tuple()
    return CanonicalShardSummary(
        shard_id=shard_id,
        policy_version=policy_version,
        scale_version=scale_version,
        active_count=len(active),
        weight_dd=w_dd,
        scaled_sum_dds=s_dds,
        raw_sum_dds=raw_acc.as_tuple(),
        label_sum_dd=label_acc.value,
        reduction_digest=_digest_summary(
            shard_id, policy_version, scale_version, len(active), w_dd, s_dds
        ),
    )


def merge_shard_summaries(
    summaries: Sequence[CanonicalShardSummary],
    policy_version: str,
    scale_version: int,
) -> CanonicalShardSummary:
    """Deterministically merge shard summaries bound to the same policy/scale version."""
    ordered = sorted(summaries, key=lambda s: s.shard_id)
    weight_acc = DoubleDoubleAccumulator()
    scaled_acc = DoubleDoubleVectorAccumulator(4)
    raw_acc = DoubleDoubleVectorAccumulator(4)
    label_acc = DoubleDoubleAccumulator()
    total_active = 0

    for item in ordered:
        if item.policy_version != policy_version or item.scale_version != scale_version:
            raise ValueError(
                f"shard {item.shard_id} version ({item.policy_version}, {item.scale_version}) "
                f"does not match active ({policy_version}, {scale_version})"
            )
        total_active += item.active_count
        weight_acc.add_dd(item.weight_dd)
        scaled_acc.add_dd_vector(item.scaled_sum_dds)
        raw_acc.add_dd_vector(item.raw_sum_dds)
        label_acc.add_dd(item.label_sum_dd)

    w_dd = weight_acc.value
    s_dds = scaled_acc.as_tuple()
    return CanonicalShardSummary(
        shard_id="__merged__",
        policy_version=policy_version,
        scale_version=scale_version,
        active_count=total_active,
        weight_dd=w_dd,
        scaled_sum_dds=s_dds,
        raw_sum_dds=raw_acc.as_tuple(),
        label_sum_dd=label_acc.value,
        reduction_digest=_digest_summary(
            "__merged__", policy_version, scale_version, total_active, w_dd, s_dds
        ),
    )
