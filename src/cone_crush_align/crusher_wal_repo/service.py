from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from .contracts import BatchCommitRequest, CommitOutcome, PolicyState

DEFAULT_POLICY = PolicyState(
    policy_version="css-overload-v1", scale_version=1, revision=1,
    ewma_alpha=0.25, learning_rate=0.08, lr_decay=0.985, l2_penalty=0.005,
    max_grad_norm=2.5, min_scale_floor=1e-6,
    weights=(0.35, 0.45, 0.15, 0.05), bias=-0.2,
    feature_means=(24.0, 420.0, 8.5, 950.0), feature_variances=(16.0, 6400.0, 4.0, 22500.0),
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS policy_state (
    id INTEGER PRIMARY KEY CHECK (id = 1), policy_version TEXT NOT NULL, scale_version INTEGER NOT NULL,
    revision INTEGER NOT NULL, ewma_alpha REAL NOT NULL, learning_rate REAL NOT NULL, lr_decay REAL NOT NULL,
    l2_penalty REAL NOT NULL, max_grad_norm REAL NOT NULL, min_scale_floor REAL NOT NULL,
    weights_json TEXT NOT NULL, bias REAL NOT NULL, means_json TEXT NOT NULL, variances_json TEXT NOT NULL, updated_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_commits (
    batch_id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL, payload_digest TEXT NOT NULL,
    policy_version TEXT NOT NULL, scale_version INTEGER NOT NULL, revision INTEGER NOT NULL,
    gate_status TEXT NOT NULL, frozen INTEGER NOT NULL DEFAULT 0, active_samples INTEGER NOT NULL,
    padded_slots INTEGER NOT NULL, diagnostics_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, revision INTEGER NOT NULL, policy_version TEXT NOT NULL,
    scale_version INTEGER NOT NULL, batch_id TEXT NOT NULL, state_json TEXT NOT NULL, frozen INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS frozen_batches (
    batch_id TEXT PRIMARY KEY, reason TEXT NOT NULL, frozen_at_revision INTEGER NOT NULL, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT, event_type TEXT NOT NULL, batch_id TEXT NOT NULL,
    policy_version TEXT NOT NULL, revision INTEGER NOT NULL, detail_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL
);
"""


class CrusherWalRepository:
    """SQLite WAL ledger enforcing optimistic locking, idempotency, and freeze isolation."""

    def __init__(self, db_path: str = ":memory:", initial_policy: PolicyState | None = None) -> None:
        self._db_path = str(db_path)
        self._is_memory = self._db_path == ":memory:"
        self._lock = threading.RLock()
        if not self._is_memory:
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._mem_conn = self._open_conn() if self._is_memory else None
        self._initial_policy = initial_policy or DEFAULT_POLICY
        self._init_schema()

    def _open_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=5.0, isolation_level=None, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _with_conn(self, fn):
        with self._lock:
            conn = self._mem_conn if self._mem_conn is not None else self._open_conn()
            try:
                return fn(conn)
            finally:
                if self._mem_conn is None:
                    conn.close()

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None:
                self._mem_conn.close()
                self._mem_conn = None

    def _init_schema(self) -> None:
        def _setup(conn: sqlite3.Connection) -> None:
            conn.executescript(SCHEMA_SQL)
            if conn.execute("SELECT id FROM policy_state WHERE id = 1").fetchone() is None:
                now_ms = self._initial_policy.updated_at_ms or int(time.time() * 1000)
                seeded = PolicyState(**{**self._initial_policy.__dict__, "updated_at_ms": now_ms})
                self._write_policy(conn, seeded)
                self._insert_checkpoint(conn, seeded, "__bootstrap__", now_ms)

        self._with_conn(_setup)

    @staticmethod
    def _row_to_policy(row: sqlite3.Row | dict[str, Any]) -> PolicyState:
        w = row["weights_json"] if "weights_json" in row.keys() else row["weights"]
        m = row["means_json"] if "means_json" in row.keys() else row["feature_means"]
        v = row["variances_json"] if "variances_json" in row.keys() else row["feature_variances"]
        return PolicyState(
            policy_version=str(row["policy_version"]), scale_version=int(row["scale_version"]),
            revision=int(row["revision"]), ewma_alpha=float(row["ewma_alpha"]),
            learning_rate=float(row["learning_rate"]), lr_decay=float(row["lr_decay"]),
            l2_penalty=float(row["l2_penalty"]), max_grad_norm=float(row["max_grad_norm"]),
            min_scale_floor=float(row["min_scale_floor"]),
            weights=tuple(float(x) for x in (json.loads(w) if isinstance(w, str) else w)),
            bias=float(row["bias"]),
            feature_means=tuple(float(x) for x in (json.loads(m) if isinstance(m, str) else m)),
            feature_variances=tuple(float(x) for x in (json.loads(v) if isinstance(v, str) else v)),
            updated_at_ms=int(row["updated_at_ms"]),
        )

    @staticmethod
    def _write_policy(conn: sqlite3.Connection, st: PolicyState) -> None:
        conn.execute(
            "INSERT INTO policy_state (id,policy_version,scale_version,revision,ewma_alpha,learning_rate,"
            "lr_decay,l2_penalty,max_grad_norm,min_scale_floor,weights_json,bias,means_json,variances_json,updated_at_ms) "
            "VALUES (1,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
            "policy_version=excluded.policy_version,scale_version=excluded.scale_version,revision=excluded.revision,"
            "ewma_alpha=excluded.ewma_alpha,learning_rate=excluded.learning_rate,lr_decay=excluded.lr_decay,"
            "l2_penalty=excluded.l2_penalty,max_grad_norm=excluded.max_grad_norm,min_scale_floor=excluded.min_scale_floor,"
            "weights_json=excluded.weights_json,bias=excluded.bias,means_json=excluded.means_json,"
            "variances_json=excluded.variances_json,updated_at_ms=excluded.updated_at_ms",
            (st.policy_version, st.scale_version, st.revision, st.ewma_alpha, st.learning_rate,
             st.lr_decay, st.l2_penalty, st.max_grad_norm, st.min_scale_floor,
             json.dumps(list(st.weights)), st.bias, json.dumps(list(st.feature_means)),
             json.dumps(list(st.feature_variances)), st.updated_at_ms),
        )

    @staticmethod
    def _insert_checkpoint(conn: sqlite3.Connection, st: PolicyState, batch_id: str, ts_ms: int) -> None:
        conn.execute(
            "INSERT INTO checkpoints (revision,policy_version,scale_version,batch_id,state_json,frozen,created_at_ms) VALUES (?,?,?,?,?,0,?)",
            (st.revision, st.policy_version, st.scale_version, batch_id, json.dumps(st.to_dict(), sort_keys=True), ts_ms),
        )

    @staticmethod
    def _audit(conn: sqlite3.Connection, etype: str, bid: str, st: PolicyState, detail: dict[str, Any], ts_ms: int) -> None:
        conn.execute(
            "INSERT INTO audit_events (event_type,batch_id,policy_version,revision,detail_json,created_at_ms) VALUES (?,?,?,?,?,?)",
            (etype, bid, st.policy_version, st.revision, json.dumps(detail, sort_keys=True), ts_ms),
        )

    def get_policy_state(self) -> PolicyState:
        return self._with_conn(lambda c: self._row_to_policy(c.execute("SELECT * FROM policy_state WHERE id = 1").fetchone()))

    def is_batch_frozen(self, batch_id: str) -> bool:
        return self._with_conn(lambda c: c.execute("SELECT 1 FROM frozen_batches WHERE batch_id = ?", (batch_id,)).fetchone() is not None)

    def list_frozen_batches(self) -> list[str]:
        return self._with_conn(lambda c: [str(r["batch_id"]) for r in c.execute("SELECT batch_id FROM frozen_batches ORDER BY batch_id").fetchall()])

    def commit_batch(self, req: BatchCommitRequest) -> CommitOutcome:
        ts_ms = req.committed_at_ms or int(time.time() * 1000)

        def _tx(conn: sqlite3.Connection) -> CommitOutcome:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = self._row_to_policy(conn.execute("SELECT * FROM policy_state WHERE id = 1").fetchone())
                frozen_row = conn.execute("SELECT reason FROM frozen_batches WHERE batch_id = ?", (req.batch_id,)).fetchone()
                if frozen_row is not None:
                    self._audit(conn, "REJECT_FROZEN_BATCH", req.batch_id, cur, {"reason": frozen_row["reason"]}, ts_ms)
                    conn.execute("COMMIT;")
                    return CommitOutcome(False, False, False, True, "FROZEN_BATCH", req.batch_id, cur.revision, cur, f"batch frozen: {frozen_row['reason']}")

                dup = conn.execute("SELECT * FROM batch_commits WHERE idempotency_key = ? OR batch_id = ?", (req.idempotency_key, req.batch_id)).fetchone()
                if dup is not None:
                    if str(dup["payload_digest"]) != req.payload_digest:
                        self._audit(conn, "IDEMPOTENCY_CONFLICT", req.batch_id, cur, {"expected": dup["payload_digest"], "got": req.payload_digest}, ts_ms)
                        conn.execute("COMMIT;")
                        return CommitOutcome(False, False, True, bool(dup["frozen"]), "IDEMPOTENCY_DIGEST_MISMATCH", req.batch_id, cur.revision, cur, "idempotency digest mismatch")
                    conn.execute("COMMIT;")
                    return CommitOutcome(False, True, False, bool(dup["frozen"]), "DEDUPLICATED", req.batch_id, int(dup["revision"]), cur, "idempotent replay")

                if req.expected_revision != cur.revision or req.policy_version != cur.policy_version or req.scale_version != cur.scale_version:
                    self._audit(conn, "OPTIMISTIC_LOCK_CONFLICT", req.batch_id, cur, {"expected_rev": req.expected_revision, "active_rev": cur.revision}, ts_ms)
                    conn.execute("COMMIT;")
                    return CommitOutcome(False, False, True, False, "OPTIMISTIC_LOCK_CONFLICT", req.batch_id, cur.revision, cur, "stale revision or version mismatch")

                blocked = req.gate_status in {"QUARANTINED", "FROZEN_STALE"}
                next_rev = cur.revision if blocked else cur.revision + 1
                updated = cur if blocked else PolicyState(
                    policy_version=cur.policy_version, scale_version=cur.scale_version + 1, revision=next_rev,
                    ewma_alpha=cur.ewma_alpha, learning_rate=req.next_lr, lr_decay=cur.lr_decay,
                    l2_penalty=cur.l2_penalty, max_grad_norm=cur.max_grad_norm, min_scale_floor=cur.min_scale_floor,
                    weights=tuple(float(v) for v in req.new_weights), bias=float(req.new_bias),
                    feature_means=tuple(float(v) for v in req.new_means), feature_variances=tuple(float(v) for v in req.new_variances),
                    updated_at_ms=ts_ms,
                )
                conn.execute(
                    "INSERT INTO batch_commits (batch_id,idempotency_key,payload_digest,policy_version,scale_version,"
                    "revision,gate_status,frozen,active_samples,padded_slots,diagnostics_json,created_at_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                    (req.batch_id, req.idempotency_key, req.payload_digest, updated.policy_version, updated.scale_version,
                     next_rev, req.gate_status, 1 if req.gate_status == "FROZEN_STALE" else 0, req.active_samples,
                     req.padded_slots, json.dumps(req.diagnostics, sort_keys=True), ts_ms),
                )
                if blocked:
                    self._audit(conn, "BATCH_BLOCKED", req.batch_id, cur, {"gate_status": req.gate_status}, ts_ms)
                    conn.execute("COMMIT;")
                    return CommitOutcome(False, False, False, req.gate_status == "FROZEN_STALE", req.gate_status, req.batch_id, cur.revision, cur, f"gate blocked: {req.gate_status}")

                self._write_policy(conn, updated)
                self._insert_checkpoint(conn, updated, req.batch_id, ts_ms)
                self._audit(conn, "BATCH_COMMITTED", req.batch_id, updated, {"gate_status": req.gate_status, "scale_version": updated.scale_version}, ts_ms)
                conn.execute("COMMIT;")
                return CommitOutcome(True, False, False, False, "COMMITTED", req.batch_id, next_rev, updated)
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        return self._with_conn(_tx)

    def rollback_policy(
        self, target_policy_version: str | None = None, expected_revision: int | None = None,
        target_checkpoint_revision: int | None = None, retract_batch_ids: Sequence[str] = (), reason: str = "operator_rollback",
    ) -> CommitOutcome:
        ts_ms = int(time.time() * 1000)

        def _tx(conn: sqlite3.Connection) -> CommitOutcome:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = self._row_to_policy(conn.execute("SELECT * FROM policy_state WHERE id = 1").fetchone())
                if expected_revision is not None and expected_revision != cur.revision:
                    conn.execute("COMMIT;")
                    return CommitOutcome(False, False, True, False, "OPTIMISTIC_LOCK_CONFLICT", "__rollback__", cur.revision, cur, "rollback expected_revision mismatch")

                ckpt = None
                if target_checkpoint_revision is not None:
                    ckpt = conn.execute("SELECT * FROM checkpoints WHERE revision = ? AND frozen = 0 ORDER BY checkpoint_id DESC LIMIT 1", (target_checkpoint_revision,)).fetchone()
                elif target_policy_version is not None:
                    ckpt = conn.execute("SELECT * FROM checkpoints WHERE policy_version = ? AND frozen = 0 ORDER BY checkpoint_id DESC LIMIT 1", (target_policy_version,)).fetchone()
                if ckpt is None:
                    ckpt = conn.execute("SELECT * FROM checkpoints WHERE frozen = 0 ORDER BY checkpoint_id ASC LIMIT 1").fetchone()

                restored = self._row_to_policy(json.loads(ckpt["state_json"])) if ckpt is not None else self._initial_policy
                anchor_rev = int(ckpt["revision"]) if ckpt is not None else 1
                superseded = conn.execute("SELECT batch_id FROM batch_commits WHERE revision > ? AND batch_id != '__bootstrap__'", (anchor_rev,)).fetchall()
                to_freeze = sorted({str(r["batch_id"]) for r in superseded} | {str(b) for b in retract_batch_ids if b})
                next_rev = cur.revision + 1
                for bid in to_freeze:
                    conn.execute("INSERT INTO frozen_batches (batch_id,reason,frozen_at_revision,created_at_ms) VALUES (?,?,?,?) ON CONFLICT(batch_id) DO UPDATE SET reason=excluded.reason", (bid, reason, next_rev, ts_ms))
                    conn.execute("UPDATE batch_commits SET frozen = 1 WHERE batch_id = ?", (bid,))
                conn.execute("UPDATE checkpoints SET frozen = 1 WHERE revision > ?", (anchor_rev,))

                next_state = PolicyState(**{**restored.__dict__, "policy_version": target_policy_version or restored.policy_version, "revision": next_rev, "updated_at_ms": ts_ms})
                self._write_policy(conn, next_state)
                self._insert_checkpoint(conn, next_state, "__rollback__", ts_ms)
                self._audit(conn, "ROLLBACK_POLICY", "__rollback__", next_state, {"anchor_rev": anchor_rev, "frozen_batches": to_freeze, "reason": reason}, ts_ms)
                conn.execute("COMMIT;")
                return CommitOutcome(True, False, False, bool(to_freeze), "ROLLED_BACK", "__rollback__", next_rev, next_state, reason, tuple(to_freeze))
            except Exception:
                conn.execute("ROLLBACK;")
                raise

        return self._with_conn(_tx)

    def retract_batch(self, batch_id: str, expected_revision: int | None = None, reason: str = "late_shard_retraction") -> CommitOutcome:
        def _find_prev(conn: sqlite3.Connection) -> int | None:
            row = conn.execute("SELECT revision FROM batch_commits WHERE batch_id = ?", (batch_id,)).fetchone()
            if row is None:
                return None
            prev = conn.execute("SELECT revision FROM checkpoints WHERE revision < ? AND frozen = 0 ORDER BY checkpoint_id DESC LIMIT 1", (int(row["revision"]),)).fetchone()
            return int(prev["revision"]) if prev is not None else None

        prior_rev = self._with_conn(_find_prev)
        return self.rollback_policy(expected_revision=expected_revision, target_checkpoint_revision=prior_rev, retract_batch_ids=(batch_id,), reason=reason)

    def get_audit_trail(self, limit: int = 50) -> dict[str, Any]:
        def _read(conn: sqlite3.Connection) -> dict[str, Any]:
            state = self._row_to_policy(conn.execute("SELECT * FROM policy_state WHERE id = 1").fetchone())
            commits = [dict(r) for r in conn.execute("SELECT batch_id,policy_version,scale_version,revision,gate_status,frozen,active_samples,padded_slots,created_at_ms FROM batch_commits ORDER BY created_at_ms DESC, revision DESC LIMIT ?", (limit,)).fetchall()]
            frozen = [dict(r) for r in conn.execute("SELECT batch_id,reason,frozen_at_revision,created_at_ms FROM frozen_batches ORDER BY created_at_ms DESC LIMIT ?", (limit,)).fetchall()]
            events = [
                {"event_id": int(r["event_id"]), "event_type": str(r["event_type"]), "batch_id": str(r["batch_id"]), "policy_version": str(r["policy_version"]), "revision": int(r["revision"]), "detail": json.loads(r["detail_json"]), "created_at_ms": int(r["created_at_ms"])}
                for r in conn.execute("SELECT event_id,event_type,batch_id,policy_version,revision,detail_json,created_at_ms FROM audit_events ORDER BY event_id DESC LIMIT ?", (limit,)).fetchall()
            ]
            return {"active_state": state.to_dict(), "commits": commits, "frozen_batches": frozen, "events": events}

        return self._with_conn(_read)
