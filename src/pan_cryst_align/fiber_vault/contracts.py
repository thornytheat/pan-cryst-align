from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint write or retraction sees a stale lock_version."""


class IdempotencyConflictError(ValueError):
    """Raised when an existing batch_key is reused with a mismatched payload digest."""


class RetractionNotFoundError(KeyError):
    """Raised when attempting to retract an unknown or already retracted shard."""


@dataclass(frozen=True)
class RuleVersionRecord:
    """Persisted steam normalization rule version entry."""

    rule_version: str
    spec_json: str
    is_active: bool
    created_at_ms: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointRecord:
    """Versioned tow calibration checkpoint snapshot in SQLite WAL storage."""

    checkpoint_id: str
    line_id: str
    rule_version: str
    lock_version: int
    intercept: float
    coefficients: tuple[float, ...]
    moments_digest: str
    active_count: int
    status: str
    parent_checkpoint_id: str | None
    created_at_ms: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["coefficients"] = list(self.coefficients)
        return data


@dataclass(frozen=True)
class CommitReceipt:
    """Idempotent commit receipt returned after persisting a calibration batch."""

    batch_key: str
    checkpoint_id: str
    line_id: str
    lock_version: int
    rule_version: str
    payload_hash: str
    replayed: bool
    shard_ids: tuple[str, ...]
    committed_at_ms: int
    checkpoint_written: bool = True
    pending_samples: int = 0

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["shard_ids"] = list(self.shard_ids)
        return data


@dataclass(frozen=True)
class CheckpointPolicy:
    """System-side policy deciding when an accumulated batch snapshot is persisted.

    ``mode`` values:
    - ``always``: persist a checkpoint for every accepted report (legacy behaviour).
    - ``adaptive``: persist on the first report, when the configured sample /
      interval / drift thresholds are crossed, or when the batch is declared
      complete. Intermediate reports still return whole-batch weights, they
      simply do not rewrite the checkpoint.
    - ``on_complete``: persist only the first report and the completion report.
    """

    mode: str = "adaptive"
    max_pending_samples: int = 256
    max_interval_ms: int = 60_000
    min_pending_samples: int = 64
    drift_tolerance: float = 1e-4

    @classmethod
    def from_mapping(cls, cfg: Mapping[str, object] | None) -> "CheckpointPolicy":
        if not cfg:
            return cls()
        return cls(
            mode=str(cfg.get("mode", "adaptive")),
            max_pending_samples=int(cfg.get("max_pending_samples", 256)),
            max_interval_ms=int(cfg.get("max_interval_ms", 60_000)),
            min_pending_samples=int(cfg.get("min_pending_samples", 64)),
            drift_tolerance=float(cfg.get("drift_tolerance", 1e-4)),
        )

    def should_commit(
        self,
        *,
        pending_samples: int,
        elapsed_ms: int,
        drift: float,
        is_first: bool,
        is_complete: bool,
        forced: bool = False,
    ) -> bool:
        if forced or is_first or is_complete:
            return True
        if self.mode == "always":
            return True
        if self.mode == "on_complete":
            return False
        if pending_samples <= 0:
            return False
        # Never rewrite a checkpoint for a trivially small increment; this is
        # what keeps a 1000-tow stream from thrashing the WAL under refitting.
        if self.min_pending_samples > 0 and pending_samples < self.min_pending_samples:
            return False
        if self.max_pending_samples > 0 and pending_samples >= self.max_pending_samples:
            return True
        if self.max_interval_ms > 0 and elapsed_ms >= self.max_interval_ms:
            return True
        if self.drift_tolerance > 0.0 and drift > self.drift_tolerance:
            return True
        return False


@dataclass(frozen=True)
class BatchState:
    """Durable accumulation state for one logical reporting batch (``batch_id``)."""

    batch_id: str
    line_id: str
    rule_version: str
    pre_checkpoint_id: str | None
    pre_rule_version: str | None
    pre_intercept: float | None
    pre_coefficients: tuple[float, ...] | None
    expected_total_samples: int | None
    expected_shard_count: int | None
    last_checkpoint_id: str | None
    last_checkpoint_lock_version: int
    committed_samples: int
    committed_intercept: float | None
    committed_coefficients: tuple[float, ...] | None
    last_committed_at_ms: int
    created_at_ms: int
    updated_at_ms: int
    total_samples: int = 0
    shard_count: int = 0
    computed_samples: int = 0
    computed_intercept: float | None = None
    computed_coefficients: tuple[float, ...] | None = None
    computed_residual: Mapping[str, object] | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_id": self.batch_id,
            "line_id": self.line_id,
            "rule_version": self.rule_version,
            "expected_total_samples": self.expected_total_samples,
            "expected_shard_count": self.expected_shard_count,
            "total_samples": self.total_samples,
            "shard_count": self.shard_count,
            "committed_samples": self.committed_samples,
            "pending_samples": max(0, self.total_samples - self.committed_samples),
            "computed_samples": self.computed_samples,
            "computed_intercept": self.computed_intercept,
            "computed_coefficients": (
                None if self.computed_coefficients is None else list(self.computed_coefficients)
            ),
            "computed_residual": dict(self.computed_residual) if self.computed_residual else None,
            "pre_checkpoint_id": self.pre_checkpoint_id,
            "pre_rule_version": self.pre_rule_version,
            "last_checkpoint_id": self.last_checkpoint_id,
            "last_checkpoint_lock_version": self.last_checkpoint_lock_version,
            "last_committed_at_ms": self.last_committed_at_ms,
            "updated_at_ms": self.updated_at_ms,
        }


@dataclass(frozen=True)
class ShardReportRecord:
    """Durably cached response for one accepted report (shard) of a batch."""

    report_key: str
    batch_key: str
    shard_id: str
    batch_id: str
    line_id: str
    payload_hash: str
    response_json: str
    checkpoint_id: str | None
    lock_version: int
    committed: bool
    replay_count: int
    received_at_ms: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RetractReceipt:
    """Receipt describing atomic rollback after retracting a late shard."""

    retract_key: str
    shard_id: str
    line_id: str
    previous_checkpoint_id: str
    restored_checkpoint_id: str
    new_lock_version: int
    replayed: bool
    retracted_at_ms: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
