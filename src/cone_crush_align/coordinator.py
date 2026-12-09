from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from cone_crush_align.crusher_canonical_red.service import reduce_canonical_readings
from cone_crush_align.crusher_wal_repo.contracts import BatchCommitRequest, PolicyState
from cone_crush_align.crusher_wal_repo.service import CrusherWalRepository
from cone_crush_align.liner_wear_accum.service import (
    accumulate_micro_batch,
    create_epoch_accumulator,
    finalize_epoch_update,
)
from cone_crush_align.ore_pad_filter.contracts import ProbeFilterConfig, ScaledReading
from cone_crush_align.ore_pad_filter.service import build_scale_lock, filter_and_scale_readings
from cone_crush_align.quarry_batch_split.contracts import TimeWindowSpec
from cone_crush_align.quarry_batch_split.service import ingest_and_slice
from cone_crush_align.tramp_iron_gate.contracts import GateThresholds
from cone_crush_align.tramp_iron_gate.service import (
    evaluate_commit_gate,
    evaluate_shard_health,
    verify_cross_batch_parity,
)
from cone_crush_align.shadow_trial.contracts import CandidateSpec
from cone_crush_align.shadow_trial.service import ShadowTrialError, ShadowTrialService, readings_from_dicts


def load_defaults_config(config_path: str | Path | None = None) -> dict[str, Any]:
    candidate = Path(config_path) if config_path is not None else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    return json.loads(candidate.read_text(encoding="utf-8")) if candidate.is_file() else {}


def initial_policy_from_config(cfg: Mapping[str, Any]) -> PolicyState | None:
    acc = cfg.get("accumulation")
    if not isinstance(acc, Mapping):
        return None
    filt = cfg.get("filtering", {})
    floor = float(filt.get("min_scale_floor", 1e-6)) if isinstance(filt, Mapping) else 1e-6
    return PolicyState(
        policy_version="css-overload-v1", scale_version=1, revision=1,
        ewma_alpha=float(acc.get("ewma_alpha", 0.25)),
        learning_rate=float(acc.get("learning_rate", 0.08)),
        lr_decay=float(acc.get("lr_decay", 0.985)),
        l2_penalty=float(acc.get("l2_penalty", 0.005)),
        max_grad_norm=float(acc.get("max_grad_norm", 2.5)),
        min_scale_floor=floor,
        weights=tuple(float(v) for v in acc.get("initial_weights", (0.35, 0.45, 0.15, 0.05))),
        bias=float(acc.get("initial_bias", -0.2)),
        feature_means=tuple(float(v) for v in acc.get("initial_means", (24.0, 420.0, 8.5, 950.0))),
        feature_variances=tuple(float(v) for v in acc.get("initial_variances", (16.0, 6400.0, 4.0, 22500.0))),
    )


class CrusherPipelineCoordinator:
    """Orchestrates versioned cone-crusher batch ingestion, alignment, gating, and commits."""

    def __init__(self, db_path: str | None = None, config_path: str | Path | None = None) -> None:
        self._cfg = load_defaults_config(config_path)
        resolved_db = db_path or os.environ.get("CRUSHER_DB_PATH") or ":memory:"
        self.repo = CrusherWalRepository(db_path=resolved_db, initial_policy=initial_policy_from_config(self._cfg))
        g = self._cfg.get("gate", {})
        self._gate_thresholds = GateThresholds(
            spike_z_threshold=float(g.get("spike_z_threshold", 3.5)),
            min_downweight=float(g.get("min_downweight", 0.2)),
            max_corrupt_ratio=float(g.get("max_corrupt_ratio", 0.35)),
            parity_tol=float(g.get("parity_tol", 1e-9)),
            quarantine_parity_tol=float(g.get("quarantine_parity_tol", 1e-5)),
        )
        f = self._cfg.get("filtering", {})
        self._filter_cfg = ProbeFilterConfig(
            missing_sentinels=tuple(float(x) for x in f.get("missing_sentinels", (-999.0, -9999.0, -32768.0))),
            min_scale_floor=float(f.get("min_scale_floor", 1e-6)),
        )
        # Multi-crusher shadow-trial / canary-cutover service. It shares the
        # filter configuration but keeps its own isolated candidate state chains
        # and never writes through the in-service WAL ledger.
        self.shadow = ShadowTrialService(filter_cfg=self._filter_cfg)

    def close(self) -> None:
        self.repo.close()

    def get_state(self) -> dict[str, Any]:
        policy = self.repo.get_policy_state()
        audit = self.repo.get_audit_trail(limit=10)
        return {"policy_state": policy.to_dict(), "frozen_batches": self.repo.list_frozen_batches(), "recent_commit_count": len(audit["commits"])}

    def get_audit(self, limit: int = 50) -> dict[str, Any]:
        return self.repo.get_audit_trail(limit=limit)

    def submit_batch(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = str(payload.get("batch_id", "")).strip()
        readings_raw = payload.get("readings")
        if not batch_id or not isinstance(readings_raw, Sequence) or isinstance(readings_raw, (str, bytes)):
            return 400, {"error": "validation_error", "message": "batch_id and list readings are required"}

        active = self.repo.get_policy_state()
        req_policy_ver = str(payload.get("policy_version") or active.policy_version)
        req_scale_ver = int(payload["scale_version"] if payload.get("scale_version") is not None else active.scale_version)
        expected_rev = int(payload["expected_revision"] if payload.get("expected_revision") is not None else active.revision)
        idempotency_key = str(payload.get("idempotency_key") or f"idem:{batch_id}")

        win_cfg = self._cfg.get("window", {})
        ts_vals = [int(r["event_ts_ms"]) for r in readings_raw if isinstance(r, Mapping) and "event_ts_ms" in r]
        win_start = int(payload["window_start_ms"]) if payload.get("window_start_ms") is not None else min(ts_vals, default=0)
        win_end = int(payload["window_end_ms"]) if payload.get("window_end_ms") is not None else max(ts_vals, default=0)
        try:
            spec = TimeWindowSpec(
                batch_id=batch_id, window_start_ms=win_start, window_end_ms=win_end,
                late_grace_ms=int(payload.get("late_grace_ms", win_cfg.get("late_grace_ms", 5000))),
                batch_size=int(payload.get("batch_size") or win_cfg.get("default_batch_size", 32)),
                pad_to_multiple=bool(payload.get("pad_to_multiple", win_cfg.get("pad_to_multiple", False))),
            )
            sliced = ingest_and_slice(readings_raw, spec)
        except ValueError as exc:
            return 400, {"error": "validation_error", "message": str(exc)}

        scale_lock = build_scale_lock(active)
        slice_scaled: list[tuple[int, tuple[ScaledReading, ...]]] = []
        all_scaled: list[ScaledReading] = []
        isolated_total = 0
        for sl in sliced.slices:
            filt = filter_and_scale_readings(sl.readings, scale_lock, self._filter_cfg)
            slice_scaled.append((sl.slice_index, filt.scaled_readings))
            all_scaled.extend(filt.scaled_readings)
            isolated_total += filt.isolated_sentinel_count + filt.isolated_non_finite_count + filt.isolated_bounds_count

        shard_health = evaluate_shard_health(all_scaled, self._gate_thresholds)
        multipliers = {sid: item.weight_multiplier for sid, item in shard_health.items()}

        micro_acc = create_epoch_accumulator(active)
        for sl_idx, rows in slice_scaled:
            micro_acc = accumulate_micro_batch(micro_acc, rows, active, sl_idx, multipliers).state
        micro_prop = finalize_epoch_update(micro_acc, active)
        full_prop = finalize_epoch_update(accumulate_micro_batch(create_epoch_accumulator(active), all_scaled, active, 0, multipliers).state, active)

        red_summary = reduce_canonical_readings(all_scaled, active.policy_version, active.scale_version, "__batch__", multipliers)
        parity = verify_cross_batch_parity(micro_prop, full_prop, self._gate_thresholds)
        pinned = type(micro_prop)(**{**micro_prop.__dict__, "policy_version": req_policy_ver, "scale_version": req_scale_ver})
        decision = evaluate_commit_gate(batch_id, pinned, shard_health, parity, active, self.repo.is_batch_frozen(batch_id), expected_rev)

        outcome = self.repo.commit_batch(BatchCommitRequest(
            batch_id=batch_id, idempotency_key=idempotency_key, payload_digest=sliced.payload_digest,
            policy_version=req_policy_ver, scale_version=req_scale_ver, expected_revision=expected_rev,
            new_weights=micro_prop.new_weights, new_bias=micro_prop.new_bias, new_means=micro_prop.new_means,
            new_variances=micro_prop.new_variances, next_lr=micro_prop.next_lr, gate_status=decision.status,
            active_samples=micro_prop.active_count, padded_slots=sliced.padded_slots, quarantined_shards=decision.quarantined_shards,
            diagnostics={"reduction_digest": red_summary.reduction_digest, "parity_max_delta": decision.parity_max_delta, "isolated_probes": isolated_total},
        ))

        http_status = 409 if (outcome.conflict or outcome.frozen) else 200
        return http_status, {
            "status": outcome.status, "committed": outcome.committed, "deduplicated": outcome.deduplicated,
            "conflict": outcome.conflict, "frozen": outcome.frozen, "batch_id": outcome.batch_id,
            "revision": outcome.revision, "reason": outcome.reason or decision.reason,
            "gate": {"status": decision.status, "allow_commit": decision.allow_commit, "parity_max_delta": decision.parity_max_delta,
                     "quarantined_shards": list(decision.quarantined_shards), "downweighted_shards": list(decision.downweighted_shards)},
            "window": {"accepted": len(sliced.accepted_readings), "padded_slots": sliced.padded_slots,
                       "rejected_future": len(sliced.rejected_future), "rejected_expired": len(sliced.rejected_expired),
                       "rejected_duplicate": len(sliced.rejected_duplicate)},
            "reduction_digest": red_summary.reduction_digest, "policy_state": outcome.policy_state.to_dict(),
        }

    def rollback_policy(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        retract_ids = payload.get("retract_batch_ids") or ()
        if not isinstance(retract_ids, Sequence) or isinstance(retract_ids, (str, bytes)):
            return 400, {"error": "validation_error", "message": "retract_batch_ids must be a list"}
        outcome = self.repo.rollback_policy(
            target_policy_version=str(payload["target_policy_version"]) if payload.get("target_policy_version") is not None else None,
            expected_revision=int(payload["expected_revision"]) if payload.get("expected_revision") is not None else None,
            target_checkpoint_revision=int(payload["target_checkpoint_revision"]) if payload.get("target_checkpoint_revision") is not None else None,
            retract_batch_ids=[str(b) for b in retract_ids],
            reason=str(payload.get("reason") or "operator_rollback"),
        )
        return (409 if outcome.conflict else 200), {
            "status": outcome.status, "committed": outcome.committed, "conflict": outcome.conflict,
            "revision": outcome.revision, "frozen_batch_ids": list(outcome.frozen_batch_ids),
            "reason": outcome.reason, "policy_state": outcome.policy_state.to_dict(),
        }

    # ------------------------------------------------------------------
    # Shadow-trial / canary-cutover endpoints
    # ------------------------------------------------------------------
    def shadow_register(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        crusher_id = str(payload.get("crusher_id", "")).strip()
        if not crusher_id:
            return 400, {"error": "validation_error", "message": "crusher_id is required"}
        try:
            active = self.repo.get_policy_state()
            self.shadow.register_crusher(crusher_id, active)
            return 200, {"crusher_id": crusher_id, "active_version": active.policy_version}
        except Exception as exc:  # pragma: no cover - defensive envelope
            return 400, {"error": "shadow_register_failed", "message": str(exc)}

    def shadow_start(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            spec = _candidate_from_payload(payload)
            crusher_id = str(payload["crusher_id"]).strip()
            if not self._crusher_known(crusher_id):
                return 404, {"error": "not_found", "message": f"crusher {crusher_id!r} not registered"}
            return 200, self.shadow.start_trial(crusher_id, spec)
        except ShadowTrialError as exc:
            return exc.status_code, {"error": "shadow_trial_error", "message": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return 400, {"error": "validation_error", "message": str(exc)}

    def shadow_batch(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            crusher_id = str(payload["crusher_id"]).strip()
            candidate_version = str(payload["candidate_version"]).strip()
            batch_id = str(payload["batch_id"]).strip()
            if not batch_id:
                return 400, {"error": "validation_error", "message": "batch_id is required"}
            readings = readings_from_dicts(payload.get("readings") or ())
            auto_schedule = bool(payload.get("auto_schedule", True))
            result = self.shadow.submit_trial_batch(
                crusher_id, candidate_version, batch_id, readings, auto_schedule=auto_schedule
            )
            return 200, result
        except ShadowTrialError as exc:
            # Malformed telemetry payloads are client validation errors, not trial
            # state conflicts; keep the 4xx status but label them consistently.
            label = "validation_error" if exc.status_code == 400 else "shadow_trial_error"
            return exc.status_code, {"error": label, "message": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return 400, {"error": "validation_error", "message": str(exc)}

    def shadow_status(self, crusher_id: str | None, candidate_version: str | None) -> tuple[int, dict[str, Any]]:
        try:
            if candidate_version:
                if not crusher_id:
                    return 400, {"error": "validation_error", "message": "crusher_id is required with candidate_version"}
                return 200, self.shadow.get_trial(crusher_id, candidate_version)
            return 200, self.shadow.list_trials(crusher_id)
        except ShadowTrialError as exc:
            return exc.status_code, {"error": "shadow_trial_error", "message": str(exc)}

    def shadow_promote(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            status = self.shadow.manual_promote(
                str(payload["crusher_id"]), str(payload["candidate_version"]),
                reason=str(payload.get("reason", "operator_promotion")),
            )
            return 200, status
        except ShadowTrialError as exc:
            return exc.status_code, {"error": "shadow_trial_error", "message": str(exc)}
        except KeyError as exc:
            return 400, {"error": "validation_error", "message": f"missing field {exc.args[0]}"}

    def shadow_abort(self, payload: Mapping[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            status = self.shadow.abort_trial(
                str(payload["crusher_id"]), str(payload["candidate_version"]),
                reason=str(payload.get("reason", "operator_abort")),
            )
            return 200, status
        except ShadowTrialError as exc:
            return exc.status_code, {"error": "shadow_trial_error", "message": str(exc)}
        except KeyError as exc:
            return 400, {"error": "validation_error", "message": f"missing field {exc.args[0]}"}

    def shadow_audit(self, crusher_id: str | None, limit: int) -> tuple[int, dict[str, Any]]:
        return 200, self.shadow.audit_trail(crusher_id=crusher_id, limit=limit)

    def _crusher_known(self, crusher_id: str) -> bool:
        try:
            self.shadow.store.get_active_policy(crusher_id)
            return True
        except KeyError:
            return False


def _candidate_from_payload(payload: Mapping[str, Any]) -> CandidateSpec:
    multipliers = payload.get("scale_multipliers") or (1.0, 1.0, 1.0, 1.0)
    return CandidateSpec(
        candidate_version=str(payload["candidate_version"]),
        base_version=str(payload["base_version"]),
        learning_rate=float(payload["learning_rate"]),
        lr_decay=float(payload.get("lr_decay", 0.985)),
        ewma_alpha=float(payload.get("ewma_alpha", 0.25)),
        l2_penalty=float(payload.get("l2_penalty", 0.005)),
        max_grad_norm=float(payload.get("max_grad_norm", 2.5)),
        min_scale_floor=float(payload.get("min_scale_floor", 1e-6)),
        scale_multipliers=tuple(float(x) for x in multipliers),
        description=str(payload.get("description", "")),
    )
