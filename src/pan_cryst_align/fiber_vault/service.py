from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Mapping, Sequence

from pan_cryst_align.steam_norm.contracts import NormRuleSpec
from pan_cryst_align.stretch_accum.contracts import CalibrationWeights

from .contracts import (
    BatchState,
    CheckpointRecord,
    CommitReceipt,
    IdempotencyConflictError,
    OptimisticLockError,
    RetractReceipt,
    RetractionNotFoundError,
    RuleVersionRecord,
    ShardReportRecord,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS rule_versions (
    rule_version TEXT PRIMARY KEY, spec_json TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS tow_checkpoints (
    checkpoint_id TEXT PRIMARY KEY, line_id TEXT NOT NULL, rule_version TEXT NOT NULL,
    lock_version INTEGER NOT NULL, intercept REAL NOT NULL, coefficients_json TEXT NOT NULL,
    moments_digest TEXT NOT NULL, active_count INTEGER NOT NULL, status TEXT NOT NULL,
    parent_checkpoint_id TEXT, created_at_ms INTEGER NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_ckpt_line_lock ON tow_checkpoints(line_id, lock_version);
CREATE TABLE IF NOT EXISTS commit_receipts (
    batch_key TEXT PRIMARY KEY, checkpoint_id TEXT NOT NULL, line_id TEXT NOT NULL,
    lock_version INTEGER NOT NULL, rule_version TEXT NOT NULL, payload_hash TEXT NOT NULL,
    shard_ids_json TEXT NOT NULL, committed_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS shard_ledger (
    shard_id TEXT PRIMARY KEY, line_id TEXT NOT NULL, checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT, retracted INTEGER NOT NULL DEFAULT 0, created_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS retract_receipts (
    retract_key TEXT PRIMARY KEY, shard_id TEXT NOT NULL, line_id TEXT NOT NULL,
    previous_checkpoint_id TEXT NOT NULL, restored_checkpoint_id TEXT NOT NULL,
    new_lock_version INTEGER NOT NULL, retracted_at_ms INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS batch_states (
    batch_id TEXT PRIMARY KEY, line_id TEXT NOT NULL, rule_version TEXT NOT NULL,
    pre_checkpoint_id TEXT, pre_rule_version TEXT, pre_intercept REAL,
    pre_coefficients_json TEXT, expected_total_samples INTEGER,
    expected_shard_count INTEGER, last_checkpoint_id TEXT,
    last_checkpoint_lock_version INTEGER NOT NULL DEFAULT 0,
    committed_samples INTEGER NOT NULL DEFAULT 0, committed_intercept REAL,
    committed_coefficients_json TEXT, last_committed_at_ms INTEGER NOT NULL,
    created_at_ms INTEGER NOT NULL, updated_at_ms INTEGER NOT NULL,
    total_samples INTEGER NOT NULL DEFAULT 0, shard_count INTEGER NOT NULL DEFAULT 0,
    computed_samples INTEGER NOT NULL DEFAULT 0, computed_intercept REAL,
    computed_coefficients_json TEXT, computed_residual_json TEXT
);
CREATE TABLE IF NOT EXISTS batch_samples (
    batch_id TEXT NOT NULL, report_key TEXT NOT NULL, sample_id TEXT NOT NULL,
    sample_json TEXT NOT NULL, content_hash TEXT NOT NULL, sample_index INTEGER NOT NULL,
    PRIMARY KEY (batch_id, sample_id)
);
CREATE INDEX IF NOT EXISTS idx_batch_samples_report ON batch_samples(batch_id, report_key);
CREATE TABLE IF NOT EXISTS shard_reports (
    report_key TEXT PRIMARY KEY, batch_key TEXT NOT NULL, batch_id TEXT NOT NULL,
    line_id TEXT NOT NULL, rule_version TEXT NOT NULL, payload_hash TEXT NOT NULL,
    response_json TEXT NOT NULL, shard_ids_json TEXT NOT NULL DEFAULT '[]',
    checkpoint_id TEXT, lock_version INTEGER NOT NULL DEFAULT 0,
    committed INTEGER NOT NULL DEFAULT 0, replay_count INTEGER NOT NULL DEFAULT 0,
    retracted INTEGER NOT NULL DEFAULT 0, received_at_ms INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_shard_reports_batch ON shard_reports(batch_id);
CREATE TABLE IF NOT EXISTS shard_owners (
    shard_id TEXT PRIMARY KEY, report_key TEXT NOT NULL, batch_id TEXT NOT NULL
);
"""


def _now_ms() -> int:
    return int(time.time() * 1000)


def _canonical_json(data: Any) -> str:
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _content_hash(sample: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(dict(sample)).encode("utf-8")).hexdigest()[:32]


def _payload_hash(line_id: str, weights: CalibrationWeights, shard_ids: Sequence[str]) -> str:
    raw = json.dumps(
        {"line_id": line_id, "rv": weights.rule_version, "d": weights.moments_digest, "s": sorted(shard_ids)},
        sort_keys=True,
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _receipt_from_payload(payload: Mapping[str, Any]) -> CommitReceipt:
    """Rebuild a commit receipt from a cached report response body."""
    raw = payload.get("commit_receipt") or {}
    return CommitReceipt(
        str(raw.get("batch_key", "")), str(raw.get("checkpoint_id", "")), str(raw.get("line_id", "")),
        int(raw.get("lock_version", 0)), str(raw.get("rule_version", "")), str(raw.get("payload_hash", "")),
        bool(raw.get("replayed", True)), tuple(raw.get("shard_ids", ())), int(raw.get("committed_at_ms", 0)),
        checkpoint_written=bool(raw.get("checkpoint_written", True)),
        pending_samples=int(raw.get("pending_samples", 0)),
    )


class FiberVaultService:
    """SQLite WAL transactional store for rules, checkpoints, receipts, and rollbacks.

    In addition to the legacy single-shot checkpoint API, the vault persists a
    *logical batch* (``batch_id``) made of one or more reports. Every accepted
    report is cached with its original response, its raw samples are appended to
    durable batch state, and a checkpoint is written only when the checkpoint
    policy says the snapshot is worth persisting. This keeps split reporting
    equal to a whole-batch run (the cumulative sample set is replayed) and makes
    retries and restarts non-duplicating.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        if db_path != ":memory:":
            cur.execute("PRAGMA journal_mode=WAL;")
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.execute("PRAGMA busy_timeout=5000;")
        cur.executescript(SCHEMA_SQL)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode;").fetchone()
        return str(row[0]).lower() if row else ""

    # ------------------------------------------------------------------ rules
    def register_rule(self, spec: NormRuleSpec, activate: bool = True) -> RuleVersionRecord:
        now, spec_json = _now_ms(), json.dumps(spec.to_dict(), sort_keys=True)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                if activate:
                    cur.execute("UPDATE rule_versions SET is_active = 0;")
                cur.execute(
                    "INSERT INTO rule_versions(rule_version, spec_json, is_active, created_at_ms) "
                    "VALUES (?, ?, ?, ?) ON CONFLICT(rule_version) DO UPDATE SET spec_json=excluded.spec_json, "
                    "is_active=CASE WHEN excluded.is_active=1 THEN 1 ELSE rule_versions.is_active END",
                    (spec.rule_version, spec_json, int(activate), now),
                )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise
        return RuleVersionRecord(spec.rule_version, spec_json, activate, now)

    def list_rules(self) -> list[RuleVersionRecord]:
        rows = self._conn.execute(
            "SELECT rule_version, spec_json, is_active, created_at_ms FROM rule_versions ORDER BY created_at_ms ASC, rule_version ASC"
        ).fetchall()
        return [RuleVersionRecord(str(r[0]), str(r[1]), bool(r[2]), int(r[3])) for r in rows]

    def get_active_rule(self) -> RuleVersionRecord | None:
        r = self._conn.execute(
            "SELECT rule_version, spec_json, is_active, created_at_ms FROM rule_versions WHERE is_active = 1 LIMIT 1"
        ).fetchone()
        return None if r is None else RuleVersionRecord(str(r[0]), str(r[1]), True, int(r[3]))

    # ------------------------------------------------------------ checkpoints
    def _to_ckpt(self, r: sqlite3.Row) -> CheckpointRecord:
        return CheckpointRecord(
            str(r["checkpoint_id"]), str(r["line_id"]), str(r["rule_version"]), int(r["lock_version"]),
            float(r["intercept"]), tuple(float(v) for v in json.loads(str(r["coefficients_json"]))),
            str(r["moments_digest"]), int(r["active_count"]), str(r["status"]),
            None if r["parent_checkpoint_id"] is None else str(r["parent_checkpoint_id"]),
            int(r["created_at_ms"]),
        )

    def get_active_checkpoint(self, line_id: str) -> CheckpointRecord | None:
        row = self._conn.execute(
            "SELECT * FROM tow_checkpoints WHERE line_id = ? AND status = 'active' ORDER BY lock_version DESC LIMIT 1",
            (line_id,),
        ).fetchone()
        return None if row is None else self._to_ckpt(row)

    def list_checkpoints(self, line_id: str | None = None, limit: int = 50) -> list[CheckpointRecord]:
        sql = (
            "SELECT * FROM tow_checkpoints WHERE line_id = ? ORDER BY lock_version DESC LIMIT ?"
            if line_id
            else "SELECT * FROM tow_checkpoints ORDER BY created_at_ms DESC, lock_version DESC LIMIT ?"
        )
        args = (line_id, limit) if line_id else (limit,)
        return [self._to_ckpt(r) for r in self._conn.execute(sql, args).fetchall()]

    def _write_checkpoint_locked(
        self, cur: sqlite3.Cursor, batch_key: str, line_id: str, weights: CalibrationWeights,
        active_count: int, shard_ids: Sequence[str], expected_lock_version: int | None,
        p_hash: str | None, now: int,
    ) -> CommitReceipt:
        p_hash = p_hash or _payload_hash(line_id, weights, shard_ids)
        old = cur.execute("SELECT * FROM commit_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
        if old is not None:
            if str(old["payload_hash"]) != p_hash:
                raise IdempotencyConflictError(f"batch_key '{batch_key}' already committed with different payload")
            return CommitReceipt(
                str(old["batch_key"]), str(old["checkpoint_id"]), str(old["line_id"]),
                int(old["lock_version"]), str(old["rule_version"]), str(old["payload_hash"]),
                True, tuple(json.loads(str(old["shard_ids_json"]))), int(old["committed_at_ms"]),
            )

        latest = cur.execute(
            "SELECT checkpoint_id, lock_version FROM tow_checkpoints WHERE line_id = ? ORDER BY lock_version DESC LIMIT 1",
            (line_id,),
        ).fetchone()
        cur_lock = int(latest["lock_version"]) if latest else 0
        parent_id = str(latest["checkpoint_id"]) if latest else None
        if expected_lock_version is not None and cur_lock != expected_lock_version:
            raise OptimisticLockError(f"Optimistic lock mismatch on '{line_id}': expected {expected_lock_version}, actual {cur_lock}")

        new_lock = cur_lock + 1
        ckpt_id = f"ckpt-{line_id}-v{new_lock:05d}"
        cur.execute("UPDATE tow_checkpoints SET status = 'superseded' WHERE line_id = ? AND status = 'active'", (line_id,))
        cur.execute(
            "INSERT INTO tow_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)",
            (ckpt_id, line_id, weights.rule_version, new_lock, float(weights.intercept),
             json.dumps(list(weights.coefficients)), weights.moments_digest, int(active_count), parent_id, now),
        )
        uniq_shards = tuple(dict.fromkeys(shard_ids))
        for sid in uniq_shards:
            cur.execute(
                "INSERT INTO shard_ledger VALUES (?, ?, ?, ?, 0, ?) ON CONFLICT(shard_id) DO UPDATE SET "
                "checkpoint_id=excluded.checkpoint_id, parent_checkpoint_id=excluded.parent_checkpoint_id, retracted=0",
                (sid, line_id, ckpt_id, parent_id, now),
            )
        cur.execute(
            "INSERT INTO commit_receipts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (batch_key, ckpt_id, line_id, new_lock, weights.rule_version, p_hash, json.dumps(list(uniq_shards)), now),
        )
        return CommitReceipt(batch_key, ckpt_id, line_id, new_lock, weights.rule_version, p_hash, False, uniq_shards, now)

    def commit_checkpoint(
        self, batch_key: str, line_id: str, weights: CalibrationWeights, active_count: int,
        shard_ids: Sequence[str], expected_lock_version: int | None = None, payload_hash: str | None = None,
    ) -> CommitReceipt:
        now = _now_ms()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                receipt = self._write_checkpoint_locked(
                    cur, batch_key, line_id, weights, active_count, shard_ids,
                    expected_lock_version, payload_hash, now,
                )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise
        return receipt

    # ----------------------------------------------------------- batch state
    def _to_batch_state(self, r: sqlite3.Row) -> BatchState:
        return BatchState(
            batch_id=str(r["batch_id"]), line_id=str(r["line_id"]), rule_version=str(r["rule_version"]),
            pre_checkpoint_id=None if r["pre_checkpoint_id"] is None else str(r["pre_checkpoint_id"]),
            pre_rule_version=None if r["pre_rule_version"] is None else str(r["pre_rule_version"]),
            pre_intercept=None if r["pre_intercept"] is None else float(r["pre_intercept"]),
            pre_coefficients=(
                None if r["pre_coefficients_json"] is None
                else tuple(float(v) for v in json.loads(str(r["pre_coefficients_json"])))
            ),
            expected_total_samples=(
                None if r["expected_total_samples"] is None else int(r["expected_total_samples"])
            ),
            expected_shard_count=None if r["expected_shard_count"] is None else int(r["expected_shard_count"]),
            last_checkpoint_id=None if r["last_checkpoint_id"] is None else str(r["last_checkpoint_id"]),
            last_checkpoint_lock_version=int(r["last_checkpoint_lock_version"]),
            committed_samples=int(r["committed_samples"]),
            committed_intercept=None if r["committed_intercept"] is None else float(r["committed_intercept"]),
            committed_coefficients=(
                None if r["committed_coefficients_json"] is None
                else tuple(float(v) for v in json.loads(str(r["committed_coefficients_json"])))
            ),
            last_committed_at_ms=int(r["last_committed_at_ms"]),
            created_at_ms=int(r["created_at_ms"]), updated_at_ms=int(r["updated_at_ms"]),
            total_samples=int(r["total_samples"]),
            shard_count=int(r["shard_count"]),
            computed_samples=int(r["computed_samples"]),
            computed_intercept=(
                None if r["computed_intercept"] is None else float(r["computed_intercept"])
            ),
            computed_coefficients=(
                None if r["computed_coefficients_json"] is None
                else tuple(float(v) for v in json.loads(str(r["computed_coefficients_json"])))
            ),
            computed_residual=(
                None if r["computed_residual_json"] is None
                else json.loads(str(r["computed_residual_json"]))
            ),
        )

    def get_batch_state(self, batch_id: str) -> BatchState | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM batch_states WHERE batch_id = ?", (batch_id,)).fetchone()
        return None if r is None else self._to_batch_state(r)

    def _ensure_batch_locked(
        self, cur: sqlite3.Cursor, batch_id: str, line_id: str, rule_version: str,
        expected_total_samples: int | None, expected_shard_count: int | None, now: int,
    ) -> sqlite3.Row:
        row = cur.execute("SELECT * FROM batch_states WHERE batch_id = ?", (batch_id,)).fetchone()
        if row is not None:
            if expected_total_samples is not None:
                cur.execute("UPDATE batch_states SET expected_total_samples = ? WHERE batch_id = ?",
                            (int(expected_total_samples), batch_id))
            if expected_shard_count is not None:
                cur.execute("UPDATE batch_states SET expected_shard_count = ? WHERE batch_id = ?",
                            (int(expected_shard_count), batch_id))
            return row

        pre = cur.execute(
            "SELECT * FROM tow_checkpoints WHERE line_id = ? AND status = 'active' ORDER BY lock_version DESC LIMIT 1",
            (line_id,),
        ).fetchone()
        pre_id = None if pre is None else str(pre["checkpoint_id"])
        pre_rv = None if pre is None else str(pre["rule_version"])
        pre_intercept = None if pre is None else float(pre["intercept"])
        pre_coefs = None if pre is None else str(pre["coefficients_json"])
        cur.execute(
            "INSERT INTO batch_states(batch_id, line_id, rule_version, pre_checkpoint_id, pre_rule_version, "
            "pre_intercept, pre_coefficients_json, expected_total_samples, expected_shard_count, "
            "last_checkpoint_id, last_checkpoint_lock_version, committed_samples, committed_intercept, "
            "committed_coefficients_json, last_committed_at_ms, created_at_ms, updated_at_ms) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, 0, 0, NULL, NULL, ?, ?, ?)",
            (batch_id, line_id, rule_version, pre_id, pre_rv, pre_intercept, pre_coefs,
             expected_total_samples, expected_shard_count, now, now, now),
        )
        return cur.execute("SELECT * FROM batch_states WHERE batch_id = ?", (batch_id,)).fetchone()

    def load_batch_samples(self, batch_id: str) -> list[tuple[dict[str, Any], str]]:
        """Return the durable ``(sample_payload, content_hash)`` set for a batch.

        Samples are stored rule-agnostically: when a calibration rule is swapped
        mid-batch the raw samples are kept and re-normalized under the new rule,
        so a batch never loses already-received tow data.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT sample_json, content_hash FROM batch_samples WHERE batch_id = ? ORDER BY sample_index ASC",
                (batch_id,),
            ).fetchall()
        return [(json.loads(str(r["sample_json"])), str(r["content_hash"])) for r in rows]

    def batch_sample_count(self, batch_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM batch_samples WHERE batch_id = ?", (batch_id,)
            ).fetchone()
        return 0 if row is None else int(row["n"])

    def get_shard_report(self, report_key: str) -> ShardReportRecord | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM shard_reports WHERE report_key = ?", (report_key,)).fetchone()
        if r is None:
            return None
        return ShardReportRecord(
            str(r["report_key"]), str(r["batch_key"]), json.loads(str(r["shard_ids_json"]))[0]
            if json.loads(str(r["shard_ids_json"])) else "", str(r["batch_id"]), str(r["line_id"]),
            str(r["payload_hash"]), str(r["response_json"]),
            None if r["checkpoint_id"] is None else str(r["checkpoint_id"]),
            int(r["lock_version"]), bool(r["committed"]), int(r["replay_count"]), int(r["received_at_ms"]),
        )

    def replay_report(self, report_key: str, payload_hash: str) -> ShardReportRecord:
        """Return the cached original report response, or raise on payload mismatch."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                r = cur.execute("SELECT * FROM shard_reports WHERE report_key = ?", (report_key,)).fetchone()
                if r is None:
                    raise RetractionNotFoundError(f"Report '{report_key}' not found")
                if str(r["payload_hash"]) != payload_hash:
                    raise IdempotencyConflictError(
                        f"report_key '{report_key}' already accepted with a different payload"
                    )
                if bool(r["retracted"]):
                    raise IdempotencyConflictError(
                        f"report_key '{report_key}' was retracted; resubmit with a new report key"
                    )
                cur.execute(
                    "UPDATE shard_reports SET replay_count = replay_count + 1 WHERE report_key = ?",
                    (report_key,),
                )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise
        shard_ids = json.loads(str(r["shard_ids_json"]))
        return ShardReportRecord(
            str(r["report_key"]), str(r["batch_key"]), shard_ids[0] if shard_ids else "",
            str(r["batch_id"]), str(r["line_id"]), str(r["payload_hash"]), str(r["response_json"]),
            None if r["checkpoint_id"] is None else str(r["checkpoint_id"]),
            int(r["lock_version"]), bool(r["committed"]), int(r["replay_count"]) + 1, int(r["received_at_ms"]),
        )

    def apply_report(
        self,
        *,
        batch_id: str,
        report_key: str,
        batch_key: str,
        line_id: str,
        rule_version: str,
        payload_hash: str,
        samples: Sequence[Mapping[str, Any]],
        shard_ids: Sequence[str],
        weights: CalibrationWeights,
        active_count: int,
        commit: bool,
        response_payload: dict[str, Any],
        expected_total_samples: int | None = None,
        expected_shard_count: int | None = None,
        expected_lock_version: int | None = None,
        residual_audit: Mapping[str, Any] | None = None,
        now: int | None = None,
    ) -> tuple[dict[str, Any], CommitReceipt, bool]:
        """Atomically persist one accepted report and (optionally) its checkpoint.

        New samples are appended once (``sample_id`` primary key), the report
        response is cached verbatim for idempotent retries, and the checkpoint
        write shares the same transaction, so a crash never leaves partial
        accumulation state.
        """
        now = _now_ms() if now is None else now
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                existing = cur.execute(
                    "SELECT payload_hash, response_json, retracted FROM shard_reports WHERE report_key = ?",
                    (report_key,),
                ).fetchone()
                if existing is not None:
                    if str(existing["payload_hash"]) != payload_hash:
                        raise IdempotencyConflictError(
                            f"report_key '{report_key}' already accepted with a different payload"
                        )
                    if bool(existing["retracted"]):
                        raise IdempotencyConflictError(
                            f"report_key '{report_key}' was retracted; resubmit with a new report key"
                        )
                    cur.execute(
                        "UPDATE shard_reports SET replay_count = replay_count + 1 WHERE report_key = ?",
                        (report_key,),
                    )
                    cur.execute("COMMIT;")
                    cached = json.loads(str(existing["response_json"]))
                    return cached, _receipt_from_payload(cached), True

                row = self._ensure_batch_locked(
                    cur, batch_id, line_id, rule_version, expected_total_samples, expected_shard_count, now
                )
                if str(row["rule_version"]) != rule_version:
                    # New normalization rule: old samples stay archived but the
                    # committed baseline and expectation counters restart.
                    cur.execute(
                        "UPDATE batch_states SET rule_version = ?, committed_samples = 0, "
                        "committed_intercept = NULL, committed_coefficients_json = NULL, "
                        "computed_samples = 0, computed_intercept = NULL, computed_coefficients_json = NULL, "
                        "computed_residual_json = NULL, updated_at_ms = ? WHERE batch_id = ?",
                        (rule_version, now, batch_id),
                    )
                if str(row["line_id"]) != line_id:
                    raise IdempotencyConflictError(
                        f"batch_id '{batch_id}' belongs to line '{row['line_id']}', not '{line_id}'"
                    )

                next_index = int(cur.execute(
                    "SELECT COALESCE(MAX(sample_index) + 1, 0) AS idx FROM batch_samples WHERE batch_id = ?",
                    (batch_id,),
                ).fetchone()["idx"])
                for sample in samples:
                    sid = str(sample.get("sample_id", f"smp-{next_index:05d}"))
                    cur.execute(
                        "INSERT OR IGNORE INTO batch_samples(batch_id, report_key, sample_id, sample_json, "
                        "content_hash, sample_index) VALUES (?, ?, ?, ?, ?, ?)",
                        (batch_id, report_key, sid, _canonical_json(dict(sample)), _content_hash(sample), next_index),
                    )
                    next_index += 1

                uniq_shards = tuple(dict.fromkeys(shard_ids))
                cur.execute(
                    "INSERT INTO shard_reports(report_key, batch_key, batch_id, line_id, rule_version, payload_hash, "
                    "response_json, shard_ids_json, checkpoint_id, lock_version, committed, replay_count, retracted, "
                    "received_at_ms) VALUES (?, ?, ?, ?, ?, ?, '{}', ?, NULL, 0, 0, 0, 0, ?)",
                    (report_key, batch_key, batch_id, line_id, rule_version, payload_hash,
                     json.dumps(list(uniq_shards)), now),
                )
                for sid in uniq_shards:
                    cur.execute(
                        "INSERT INTO shard_owners(shard_id, report_key, batch_id) VALUES (?, ?, ?) "
                        "ON CONFLICT(shard_id) DO UPDATE SET report_key=excluded.report_key, batch_id=excluded.batch_id",
                        (sid, report_key, batch_id),
                    )

                total_samples = int(cur.execute(
                    "SELECT COUNT(*) AS n FROM batch_samples WHERE batch_id = ?",
                    (batch_id,),
                ).fetchone()["n"])
                shard_count = int(cur.execute(
                    "SELECT COUNT(*) AS n FROM shard_reports WHERE batch_id = ? AND retracted = 0",
                    (batch_id,),
                ).fetchone()["n"])

                receipt: CommitReceipt | None = None
                if commit:
                    cumulative = [
                        sid for r in cur.execute(
                            "SELECT shard_ids_json FROM shard_reports WHERE batch_id = ? "
                            "AND retracted = 0 ORDER BY received_at_ms ASC, report_key ASC",
                            (batch_id,),
                        ).fetchall()
                        for sid in json.loads(str(r["shard_ids_json"]))
                    ]
                    receipt = self._write_checkpoint_locked(
                        cur, f"{batch_id}@commit@{report_key}", line_id, weights, active_count,
                        cumulative or uniq_shards, expected_lock_version, None, now,
                    )
                    for sid in cumulative:
                        owner = cur.execute(
                            "SELECT report_key FROM shard_owners WHERE shard_id = ?", (sid,)
                        ).fetchone()
                        if owner is not None:
                            cur.execute(
                                "UPDATE shard_reports SET checkpoint_id = ?, lock_version = ?, committed = 1 "
                                "WHERE report_key = ? AND retracted = 0",
                                (receipt.checkpoint_id, receipt.lock_version, str(owner["report_key"])),
                            )
                    cur.execute(
                        "UPDATE batch_states SET committed_samples = ?, committed_intercept = ?, "
                        "committed_coefficients_json = ?, last_checkpoint_id = ?, last_checkpoint_lock_version = ?, "
                        "last_committed_at_ms = ?, updated_at_ms = ? WHERE batch_id = ?",
                        (total_samples, float(weights.intercept), json.dumps(list(weights.coefficients)),
                         receipt.checkpoint_id, receipt.lock_version, now, now, batch_id),
                    )
                    response_payload["commit_receipt"] = receipt.to_dict()
                else:
                    receipt = CommitReceipt(
                        batch_key, "" if row["last_checkpoint_id"] is None else str(row["last_checkpoint_id"]),
                        line_id, int(row["last_checkpoint_lock_version"]), rule_version,
                        "", False, uniq_shards, int(row["last_committed_at_ms"]),
                        checkpoint_written=False, pending_samples=max(0, total_samples - int(row["committed_samples"])),
                    )
                    response_payload["commit_receipt"] = receipt.to_dict()

                if "batch" in response_payload and isinstance(response_payload["batch"], dict):
                    response_payload["batch"].update({
                        "batch_id": batch_id, "total_samples": total_samples,
                        "shard_count": shard_count,
                        "committed_samples": total_samples if commit else int(row["committed_samples"]),
                        "pending_samples": 0 if commit else max(0, total_samples - int(row["committed_samples"])),
                    })
                computed_csv = json.dumps([float(v) for v in weights.coefficients])
                cur.execute(
                    "UPDATE batch_states SET total_samples = ?, shard_count = ?, computed_samples = ?, "
                    "computed_intercept = ?, computed_coefficients_json = ?, computed_residual_json = ?, "
                    "updated_at_ms = ? WHERE batch_id = ?",
                    (total_samples, shard_count, active_count, float(weights.intercept), computed_csv,
                     None if residual_audit is None else json.dumps(dict(residual_audit), sort_keys=True),
                     now, batch_id),
                )
                response_json = json.dumps(response_payload, ensure_ascii=False)
                cur.execute(
                    "UPDATE shard_reports SET response_json = ?, checkpoint_id = ?, lock_version = ?, "
                    "committed = ? WHERE report_key = ?",
                    (response_json, receipt.checkpoint_id or None, receipt.lock_version,
                     int(commit), report_key),
                )
                cur.execute("UPDATE batch_states SET updated_at_ms = ? WHERE batch_id = ?", (now, batch_id))
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise
        return response_payload, receipt, False

    # ------------------------------------------------------------- retraction
    def retract_shard(
        self, retract_key: str, shard_id: str, expected_lock_version: int | None = None,
    ) -> RetractReceipt:
        now = _now_ms()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                old = cur.execute("SELECT * FROM retract_receipts WHERE retract_key = ?", (retract_key,)).fetchone()
                if old is not None:
                    cur.execute("COMMIT;")
                    return RetractReceipt(
                        str(old["retract_key"]), str(old["shard_id"]), str(old["line_id"]),
                        str(old["previous_checkpoint_id"]), str(old["restored_checkpoint_id"]),
                        int(old["new_lock_version"]), True, int(old["retracted_at_ms"]),
                    )

                ledger = cur.execute("SELECT * FROM shard_ledger WHERE shard_id = ? AND retracted = 0", (shard_id,)).fetchone()
                if ledger is None:
                    raise RetractionNotFoundError(f"Shard '{shard_id}' not found or already retracted")
                line_id, aff_ckpt, parent_id = str(ledger["line_id"]), str(ledger["checkpoint_id"]), ledger["parent_checkpoint_id"]

                latest = cur.execute(
                    "SELECT * FROM tow_checkpoints WHERE line_id = ? ORDER BY lock_version DESC LIMIT 1", (line_id,)
                ).fetchone()
                if latest is None:
                    raise RetractionNotFoundError(f"No checkpoints found for line '{line_id}'")
                cur_lock = int(latest["lock_version"])
                if expected_lock_version is not None and cur_lock != expected_lock_version:
                    raise OptimisticLockError(f"Optimistic lock mismatch on retract '{line_id}': expected {expected_lock_version}, actual {cur_lock}")

                parent = (
                    cur.execute("SELECT * FROM tow_checkpoints WHERE checkpoint_id = ?", (str(parent_id),)).fetchone()
                    if parent_id is not None else None
                )
                new_lock = cur_lock + 1
                restored_id = f"ckpt-{line_id}-v{new_lock:05d}"
                cur.execute("UPDATE shard_ledger SET retracted = 1 WHERE shard_id = ?", (shard_id,))
                cur.execute(
                    "UPDATE tow_checkpoints SET status = 'rolled_back' WHERE checkpoint_id = ? OR (line_id = ? AND status = 'active')",
                    (aff_ckpt, line_id),
                )
                if parent is not None:
                    vals = (
                        restored_id, line_id, str(parent["rule_version"]), new_lock, float(parent["intercept"]),
                        str(parent["coefficients_json"]), str(parent["moments_digest"]), int(parent["active_count"]),
                        str(parent["checkpoint_id"]), now,
                    )
                else:
                    dim = len(json.loads(str(latest["coefficients_json"])))
                    vals = (restored_id, line_id, str(latest["rule_version"]), new_lock, 0.0, json.dumps([0.0] * dim), "0" * 20, 0, None, now)
                cur.execute("INSERT INTO tow_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)", vals)
                cur.execute(
                    "INSERT INTO retract_receipts VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (retract_key, shard_id, line_id, str(latest["checkpoint_id"]), restored_id, new_lock, now),
                )

                # Drop the retracted report's samples and remember the rollback.
                owner = cur.execute("SELECT * FROM shard_owners WHERE shard_id = ?", (shard_id,)).fetchone()
                if owner is not None:
                    report_key, batch_id = str(owner["report_key"]), str(owner["batch_id"])
                    cur.execute("UPDATE shard_reports SET retracted = 1 WHERE report_key = ?", (report_key,))
                    cur.execute(
                        "DELETE FROM batch_samples WHERE batch_id = ? AND report_key = ?",
                        (batch_id, report_key),
                    )
                    remaining = int(cur.execute(
                        "SELECT COUNT(*) AS n FROM batch_samples WHERE batch_id = ?",
                        (batch_id,),
                    ).fetchone()["n"])
                    restored_samples = int(parent["active_count"]) if parent is not None else 0
                    restored_intercept = float(vals[4]) if parent is not None else 0.0
                    restored_coefs = (
                        str(vals[5]) if parent is not None
                        else json.dumps([0.0] * len(json.loads(str(latest["coefficients_json"]))))
                    )
                    cur.execute(
                        "UPDATE batch_states SET last_checkpoint_id = ?, last_checkpoint_lock_version = ?, "
                        "committed_samples = ?, committed_intercept = ?, committed_coefficients_json = ?, "
                        "last_committed_at_ms = ?, updated_at_ms = ? WHERE batch_id = ?",
                        (restored_id, new_lock, min(remaining, restored_samples), restored_intercept,
                         restored_coefs, now, now, batch_id),
                    )
                cur.execute("COMMIT;")
            except Exception:
                cur.execute("ROLLBACK;")
                raise
        return RetractReceipt(retract_key, shard_id, line_id, str(latest["checkpoint_id"]), restored_id, new_lock, False, now)
