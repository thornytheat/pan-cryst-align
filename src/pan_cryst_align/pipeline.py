from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import threading
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .cryst_parity.service import CrystParityService, generate_synthetic_tow_samples
from .cyclize_reduce.service import CyclizeReduceService
from .fiber_vault.contracts import (
    BatchState,
    CheckpointPolicy,
    CheckpointRecord,
    CommitReceipt,
    RetractReceipt,
    RuleVersionRecord,
)
from .fiber_vault.service import FiberVaultService, _canonical_json, _receipt_from_payload
from .spinneret_gate.contracts import GatePolicy
from .spinneret_gate.service import SpinneretGateService
from .steam_norm.contracts import NormRuleSpec
from .steam_norm.service import SteamNormService
from .stretch_accum.contracts import AccumConfig, CalibrationWeights
from .stretch_accum.service import StretchAccumService
from .tow_intake.contracts import FEATURE_ORDER, IntakeWindow, TowSample
from .tow_intake.service import TowIntakeService


def _find_config_dir() -> Path | None:
    here = Path(__file__).resolve()
    for parent in (here.parents[2], here.parents[1], Path.cwd()):
        cfg_dir = parent / "config"
        if cfg_dir.is_dir():
            return cfg_dir
    return None


def load_default_configs() -> tuple[dict[str, Any], dict[str, Any]]:
    defaults: dict[str, Any] = {
        "rule_version": "steam-v2026.1", "feature_names": list(FEATURE_ORDER),
        "sentinel_values": [-999.0, -9999.0, 99999.0], "ridge_alpha": 0.05,
        "default_micro_batch_size": 16, "parity_tolerance": 1e-9,
    }
    limits: dict[str, Any] = {}
    cfg_dir = _find_config_dir()
    if cfg_dir is not None:
        for fname, dst in (("tow_defaults.json", defaults), ("zone_limits.json", limits)):
            fpath = cfg_dir / fname
            if fpath.is_file():
                dst.update(json.loads(fpath.read_text(encoding="utf-8")))
    return defaults, limits


def _spec_from_json(spec_json: str) -> NormRuleSpec:
    d = json.loads(spec_json)
    return NormRuleSpec(
        rule_version=str(d["rule_version"]),
        feature_names=tuple(d.get("feature_names", FEATURE_ORDER)),
        sentinel_values=tuple(float(v) for v in d.get("sentinel_values", (-999.0, -9999.0))),
        variance_floor=float(d.get("variance_floor", 1e-18)),
        extreme_exp_threshold=int(d.get("extreme_exp_threshold", 80)),
        clip_z_abs=d.get("clip_z_abs"),
    )


@dataclass(frozen=True)
class AlignmentOutcome:
    """Complete end-to-end result of aligning and persisting a tow micro-batch."""

    batch_key: str
    line_id: str
    rule_version: str
    intake_summary: dict[str, object]
    norm_summary: dict[str, object]
    gate_summary: dict[str, object]
    stats_summary: dict[str, object]
    weights: CalibrationWeights
    residual_audit: dict[str, object]
    commit_receipt: CommitReceipt
    batch_summary: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key, "line_id": self.line_id, "rule_version": self.rule_version,
            "batch": dict(self.batch_summary),
            "intake": self.intake_summary, "normalization": self.norm_summary,
            "spinneret_gate": self.gate_summary, "reduction": self.stats_summary,
            "weights": self.weights.to_dict(), "residual_audit": self.residual_audit,
            "commit_receipt": self.commit_receipt.to_dict(),
        }


@dataclass
class _Computation:
    """Pure (non-persisting) result of replaying a sample set through the pipeline."""

    spec: NormRuleSpec
    intake: Any
    norm: Any
    gate: Any
    stats: Any
    weights: CalibrationWeights
    residual: Any


class PanCrystPipeline:
    """End-to-end orchestrator across intake, norm, gate, reduction, accum, vault, and parity."""

    def __init__(self, db_path: str = ":memory:", checkpoint_policy: CheckpointPolicy | None = None) -> None:
        self._defaults, self._limits = load_default_configs()
        feat_names = tuple(self._defaults.get("feature_names", FEATURE_ORDER))
        sentinels = tuple(float(v) for v in self._defaults.get("sentinel_values", (-999.0, -9999.0)))
        self._default_spec = NormRuleSpec(str(self._defaults.get("rule_version", "steam-v2026.1")), feat_names, sentinels)
        self._gate_policy = GatePolicy.from_config_dict(self._limits) if self._limits else GatePolicy()
        self._ridge_alpha = float(self._defaults.get("ridge_alpha", 0.05))
        self._default_batch_size = int(self._defaults.get("default_micro_batch_size", 16))
        self._checkpoint_policy = checkpoint_policy or CheckpointPolicy.from_mapping(
            self._defaults.get("checkpoint_policy") if isinstance(self._defaults.get("checkpoint_policy"), Mapping) else None
        )
        self._line_locks: dict[str, threading.RLock] = {}
        self._line_locks_guard = threading.Lock()

        self.intake = TowIntakeService(feature_order=feat_names)
        self.norm = SteamNormService()
        self.gate = SpinneretGateService()
        self.reduce = CyclizeReduceService()
        self.accum = StretchAccumService()
        self.vault = FiberVaultService(db_path=db_path)
        self.parity = CrystParityService()
        if self.vault.get_active_rule() is None:
            self.vault.register_rule(self._default_spec, activate=True)

    def _line_lock(self, line_id: str) -> threading.RLock:
        with self._line_locks_guard:
            lock = self._line_locks.get(line_id)
            if lock is None:
                lock = threading.RLock()
                self._line_locks[line_id] = lock
            return lock

    @property
    def checkpoint_policy(self) -> CheckpointPolicy:
        return self._checkpoint_policy

    def close(self) -> None:
        self.vault.close()

    def active_rule_spec(self, override_version: str | None = None) -> NormRuleSpec:
        if override_version:
            for rec in self.vault.list_rules():
                if rec.rule_version == override_version:
                    return _spec_from_json(rec.spec_json)
            return NormRuleSpec(override_version, self._default_spec.feature_names, self._default_spec.sentinel_values)
        active = self.vault.get_active_rule()
        return self._default_spec if active is None else _spec_from_json(active.spec_json)

    def register_rule(self, spec: NormRuleSpec, activate: bool = True) -> RuleVersionRecord:
        return self.vault.register_rule(spec, activate=activate)

    def list_checkpoints(self, line_id: str | None = None, limit: int = 20) -> list[CheckpointRecord]:
        return self.vault.list_checkpoints(line_id=line_id, limit=limit)

    def get_batch_state(self, batch_id: str) -> BatchState | None:
        return self.vault.get_batch_state(batch_id)

    def retract_late_shard(
        self, retract_key: str, shard_id: str, expected_lock_version: int | None = None,
    ) -> RetractReceipt:
        return self.vault.retract_shard(retract_key, shard_id, expected_lock_version=expected_lock_version)

    def _compute(
        self,
        samples: Sequence[TowSample],
        spec: NormRuleSpec,
        batch_size: int,
        ridge_alpha: float,
        window: IntakeWindow | None,
        shard_prefix: str,
        pre_weights: CalibrationWeights | None,
    ) -> _Computation:
        """Deterministically replay one cumulative sample set end-to-end (no persistence).

        Everything here is a pure function of ``(samples, spec, batch_size, ridge_alpha)``
        and the canonical total order, which is exactly why a replayed cumulative
        batch reproduces a whole-batch run bit for bit.
        """
        intake_res = self.intake.ingest(samples, window=window, batch_size=batch_size, shard_prefix=shard_prefix)
        norm_rep = self.norm.fit_transform(intake_res.all_records(), spec)
        gate_res = self.gate.evaluate(norm_rep.records, self._gate_policy)
        by_id = {r.sample_id: r for r in norm_rep.records}
        sh_moms = [
            self.reduce.reduce_shard(
                f"{shard_prefix}-{i:04d}",
                [by_id[m.sample.sample_id] for m in sh.records if m.sample.sample_id in by_id],
                spec.rule_version, len(spec.feature_names), weight_overrides=gate_res.weight_map,
            )
            for i, sh in enumerate(intake_res.shards)
        ]
        merged = (
            self.reduce.merge_moments(sh_moms, f"{shard_prefix}-merged")
            if sh_moms else self.reduce.empty_moments(f"{shard_prefix}-empty", spec.rule_version, len(spec.feature_names))
        )
        fin = self.reduce.finalize_stats(merged)
        weights = self.accum.fit_closed_form(fin, ridge_alpha=ridge_alpha)
        residual = self.parity.reconcile_residuals(
            norm_rep.records, weights, pre_weights=pre_weights,
            weight_overrides=gate_res.weight_map, expected_total_weight=fin.total_weight,
        )
        return _Computation(spec, intake_res, norm_rep, gate_res, fin, weights, residual)

    def align_samples(
        self, samples: Sequence[TowSample], batch_key: str, line_id: str = "line-A",
        rule_version: str | None = None, window: IntakeWindow | None = None,
        batch_size: int | None = None, expected_lock_version: int | None = None,
        ridge_alpha: float | None = None, batch_id: str | None = None,
        expected_total_samples: int | None = None, expected_shard_count: int | None = None,
        is_final: bool = False, force_checkpoint: bool = False,
    ) -> AlignmentOutcome:
        """Align one report and fold it into its logical batch.

        A report is identified by ``batch_key`` (idempotency key). All reports
        sharing ``batch_id`` form one logical batch. Each accepted report is
        appended to durable batch state and the *cumulative* sample set is
        replayed, so weights and residual always carry whole-batch scope — even
        when the report arrives after a restart or is only the 2nd of 60 shards.
        The checkpoint is only persisted when :class:`CheckpointPolicy` says so.
        """
        spec = self.active_rule_spec(override_version=rule_version)
        eff_batch = self._default_batch_size if batch_size is None else batch_size
        eff_alpha = self._ridge_alpha if ridge_alpha is None else ridge_alpha
        eff_batch_id = batch_id or batch_key
        report_payloads = [s.to_dict() for s in samples]
        report_hash = hashlib.sha256(
            _canonical_json({
                "line_id": line_id,
                "samples": sorted(report_payloads, key=lambda d: (str(d["sample_id"]), _canonical_json(d))),
            }).encode("utf-8")
        ).hexdigest()[:32]

        with self._line_lock(line_id):
            cached = self.vault.get_shard_report(batch_key)
            if cached is not None:
                # Retry: do not re-count samples, hand back the original result.
                record = self.vault.replay_report(batch_key, report_hash)
                payload = json.loads(record.response_json)
                payload["commit_receipt"]["replayed"] = True
                return self._outcome_from_payload(batch_key, line_id, payload)

            state = self.vault.get_batch_state(eff_batch_id)
            same_rule = state is not None and state.rule_version == spec.rule_version
            # All raw samples ever accepted for this batch are retained. On a rule
            # switch they are re-normalized under the new rule, so the crew always
            # receives whole-batch weights and residuals on one consistent basis.
            stored = self.vault.load_batch_samples(eff_batch_id)
            cumulative_payloads = [p for p, _ in stored]
            for p in report_payloads:
                cumulative_payloads.append(p)

            cumulative = self.intake.parse_samples(cumulative_payloads)
            shard_prefix = f"{batch_key}-sh"
            incoming = self.intake.ingest(samples, window=window, batch_size=eff_batch, shard_prefix=shard_prefix)
            shard_ids = tuple(sh.shard_id for sh in incoming.shards) or (f"{shard_prefix}-0000",)

            pre_weights = None
            if state is not None and state.pre_intercept is not None and state.pre_coefficients is not None \
                    and state.pre_rule_version == spec.rule_version:
                pre_weights = CalibrationWeights(
                    spec.rule_version, state.pre_intercept, state.pre_coefficients,
                    eff_alpha, state.last_checkpoint_lock_version, state.pre_checkpoint_id or "",
                )
            comp = self._compute(cumulative, spec, eff_batch, eff_alpha, window, "batch", pre_weights)
            total_known = len(cumulative_payloads)
            prior_shards = int(state.shard_count) if same_rule and state is not None else 0
            prior_committed = int(state.committed_samples) if same_rule and state is not None else 0
            prior_expected_total = state.expected_total_samples if state is not None else None
            prior_expected_shards = state.expected_shard_count if state is not None else None
            eff_expected_total = expected_total_samples if expected_total_samples is not None else prior_expected_total
            eff_expected_shards = expected_shard_count if expected_shard_count is not None else prior_expected_shards
            is_complete = bool(
                is_final
                or (eff_expected_total is not None and total_known >= eff_expected_total)
                or (eff_expected_shards is not None and prior_shards + 1 >= eff_expected_shards)
            )

            pending = max(0, total_known - prior_committed)
            since_ms = (
                0 if state is None or state.last_committed_at_ms <= 0
                else max(0, int(time.time() * 1000) - state.last_committed_at_ms)
            )
            drift = 0.0
            if same_rule and state is not None:
                ref_intercept = state.committed_intercept
                ref_coefs = state.committed_coefficients
                if ref_intercept is None or ref_coefs is None:
                    ref_intercept, ref_coefs = state.computed_intercept, state.computed_coefficients
                if ref_coefs is not None and ref_intercept is not None:
                    drift = max(
                        abs(comp.weights.intercept - ref_intercept),
                        *(abs(a - b) for a, b in zip(comp.weights.coefficients, ref_coefs)),
                    )
            commit = self._checkpoint_policy.should_commit(
                pending_samples=pending, elapsed_ms=since_ms, drift=drift,
                is_first=(
                    state is None
                    or not same_rule
                    or (prior_committed == 0 and state.last_checkpoint_id is None)
                ),
                is_complete=is_complete, forced=force_checkpoint,
            )

            outcome_dict: dict[str, Any] = {
                "batch_key": batch_key, "line_id": line_id, "rule_version": spec.rule_version,
                "batch": {
                    "batch_id": eff_batch_id, "is_final": is_complete,
                    "expected_total_samples": eff_expected_total,
                    "expected_shard_count": eff_expected_shards,
                    "checkpoint_policy": self._checkpoint_policy.mode,
                    "checkpoint_committed": commit,
                    "rule_version_reset": state is not None and not same_rule,
                },
                "intake": comp.intake.to_summary_dict(), "normalization": comp.norm.to_summary_dict(),
                "spinneret_gate": comp.gate.to_summary_dict(), "reduction": comp.stats.to_summary_dict(),
                "weights": comp.weights.to_dict(), "residual_audit": comp.residual.to_dict(),
                "commit_receipt": {},
            }
            payload, receipt, _ = self.vault.apply_report(
                batch_id=eff_batch_id, report_key=batch_key, batch_key=batch_key, line_id=line_id,
                rule_version=spec.rule_version, payload_hash=report_hash, samples=report_payloads,
                shard_ids=shard_ids, weights=comp.weights, active_count=comp.stats.active_count,
                commit=commit, response_payload=outcome_dict,
                expected_total_samples=eff_expected_total,
                expected_shard_count=eff_expected_shards,
                expected_lock_version=expected_lock_version if commit else None,
                residual_audit=comp.residual.to_dict(),
            )
            return self._outcome_from_payload(batch_key, line_id, payload)

    def _outcome_from_payload(self, batch_key: str, line_id: str, payload: Mapping[str, Any]) -> AlignmentOutcome:
        w = payload.get("weights") or {}
        weights = CalibrationWeights(
            str(w.get("rule_version", "")), float(w.get("intercept", 0.0)),
            tuple(float(v) for v in w.get("coefficients", ())), float(w.get("ridge_alpha", 0.0)),
            int(w.get("step_count", 0)), str(w.get("moments_digest", "")),
        )
        return AlignmentOutcome(
            batch_key, line_id, str(payload.get("rule_version", "")),
            dict(payload.get("intake") or {}), dict(payload.get("normalization") or {}),
            dict(payload.get("spinneret_gate") or {}), dict(payload.get("reduction") or {}),
            weights, dict(payload.get("residual_audit") or {}),
            _receipt_from_payload(payload), dict(payload.get("batch") or {}),
        )

    def align_payload(self, payload: Mapping[str, object]) -> AlignmentOutcome:
        raw_samples = payload.get("samples")
        if not isinstance(raw_samples, list):
            raise ValueError("Request payload must include a 'samples' list")
        samples = self.intake.parse_samples(raw_samples)
        w_cfg = payload.get("window")
        window = None
        if isinstance(w_cfg, Mapping):
            allowed = w_cfg.get("allowed_zones")
            window = IntakeWindow(
                int(w_cfg.get("start_ms", 0)), int(w_cfg.get("end_ms", 9_999_999_999_999)),
                tuple(str(z) for z in allowed) if isinstance(allowed, list) else (),
            )
        rv, bs, elv = payload.get("rule_version"), payload.get("batch_size"), payload.get("expected_lock_version")
        batch_id = payload.get("batch_id")
        ets, esc = payload.get("expected_total_samples"), payload.get("expected_shard_count")
        return self.align_samples(
            samples, str(payload.get("batch_key", "batch-default")), str(payload.get("line_id", "line-A")),
            None if rv is None else str(rv), window, None if bs is None else int(bs),
            None if elv is None else int(elv),
            batch_id=None if batch_id is None else str(batch_id),
            expected_total_samples=None if ets is None else int(ets),
            expected_shard_count=None if esc is None else int(esc),
            is_final=bool(payload.get("final", False)),
        )

    def run_fault_replay(self) -> dict[str, object]:
        """Replay six key numerical, gating, versioning, and transactional fault scenarios."""
        base = generate_synthetic_tow_samples(count=48, seed=202611)
        spec = self.active_rule_spec()
        five = self.parity.verify_five_mode_parity(base, spec, self._gate_policy, self._ridge_alpha, 8, 4, 1e-9)

        off = self.reduce.reduce_scalar_offset_series([1_000_000_000.0 + d * 1e-4 for d in (1, 2, 3, 4, 5)])
        off_ok = abs(off.variance - 2.0e-8) <= 1e-18

        ext_samples = [
            TowSample(
                f"ext-{i}", "line-ext", "zone-steam-hp", "spn-01", 1000 + i,
                {"steam_temp_c": (1.0 + i) * 1e120, "steam_pressure_kpa": (1.0 + i) * 1e-120,
                 "draw_ratio": 5.0, "residence_sec": -999.0 if i == 0 else 20.0 + i,
                 "tow_denier": 1.5 + 0.1 * i, "moisture_pct": 8.0 + 0.2 * i},
                crystallinity_pct=50.0 + i,
            )
            for i in range(6)
        ]
        ext_norm = self.norm.fit_transform(self.intake.ingest(ext_samples, batch_size=6).all_records(), spec)
        ext_ok = (
            "steam_temp_c" in ext_norm.extreme_scaled_channels
            and "steam_pressure_kpa" in ext_norm.extreme_scaled_channels
            and "draw_ratio" in ext_norm.zero_variance_channels
            and ext_norm.total_sentinels_isolated == 1
        )

        padded = list(base) + [
            TowSample("PAD_SLOT_001", "line-A", "zone-preheat", "spn-01", 1_760_000_000_000, {"steam_temp_c": 9999.0}, 99.0, is_padding=True),
            TowSample("empty-zone-001", "line-A", "", "spn-01", 1_760_000_000_000, {}, None),
        ]
        clean_res = self.align_samples(base, "replay-clean", "line-replay")
        pad_res = self.align_samples(padded, "replay-padded", "line-replay")
        pad_ok = (
            clean_res.weights.moments_digest == pad_res.weights.moments_digest
            and pad_res.intake_summary["padding_masked"] == 1
            and pad_res.intake_summary["empty_zone_masked"] == 1
        )

        cfg = AccumConfig(dim=len(spec.feature_names), accum_steps=3, max_grad_norm=2.0)
        in_v1 = self.intake.ingest(base[:12], batch_size=12).all_records()
        m_v1 = self.reduce.finalize_stats(self.reduce.reduce_shard("s1", self.norm.fit_transform(in_v1, NormRuleSpec("steam-v1")).records, "steam-v1", cfg.dim))
        m_v2 = self.reduce.finalize_stats(self.reduce.reduce_shard("s2", self.norm.fit_transform(in_v1, NormRuleSpec("steam-v2")).records, "steam-v2", cfg.dim))
        step1 = self.accum.accumulate_step(self.accum.initial_state("steam-v1", cfg.dim), self.accum.initial_weights("steam-v1", cfg.dim), m_v1, cfg)
        step2 = self.accum.accumulate_step(step1.state, step1.weights, m_v2, cfg, force_step=True)
        ver_ok = step1.state.pending_steps == 1 and step2.version_reset_triggered and step2.rule_version == "steam-v2"

        ret_target = pad_res.commit_receipt.shard_ids[0]
        ret_rcpt = self.retract_late_shard("retract-replay-001", ret_target)
        restored = self.vault.get_active_checkpoint("line-replay")
        ret_ok = restored is not None and restored.moments_digest == clean_res.weights.moments_digest and ret_rcpt.new_lock_version == pad_res.commit_receipt.lock_version + 1

        # Split-report parity: three reports must reproduce the whole-batch result
        # exactly, and a retry must hand back the original receipt unchanged.
        split_samples = generate_synthetic_tow_samples(count=36, seed=7771, line_id="line-split-replay")
        whole = self.align_samples(split_samples, "split-whole", "line-split-ref", batch_id="split-whole")
        reports = [split_samples[:12], split_samples[12:24], split_samples[24:]]
        split_res = None
        first_res = None
        for idx, chunk in enumerate(reports):
            out = self.align_samples(
                chunk, f"split-rep-{idx}", "line-split-replay", batch_id="split-batch",
                expected_total_samples=36, expected_shard_count=3,
            )
            if idx == 0:
                first_res = out
            split_res = out
        assert split_res is not None and first_res is not None
        replay = self.align_samples(
            reports[0], "split-rep-0", "line-split-replay", batch_id="split-batch",
            expected_total_samples=36, expected_shard_count=3,
        )
        split_ok = (
            split_res.weights.intercept == whole.weights.intercept
            and split_res.weights.coefficients == whole.weights.coefficients
            and split_res.residual_audit == whole.residual_audit
            and replay.commit_receipt.replayed
            and replay.weights.intercept == first_res.weights.intercept
            and self.vault.get_batch_state("split-batch").total_samples == 36
        )

        return {
            "all_passed": all((five.all_equivalent, off_ok, ext_ok, pad_ok, ver_ok, ret_ok, split_ok)),
            "five_mode_parity": {"passed": five.all_equivalent, "max_weight_diff": five.max_weight_diff, "max_moment_diff": five.max_moment_diff, "digests_identical": five.digests_identical},
            "large_offset_cancellation": {"passed": off_ok, "variance": off.variance, "expected_variance": 2.0e-8},
            "extreme_scale_and_sentinel": {"passed": ext_ok, "extreme_channels": list(ext_norm.extreme_scaled_channels), "zero_variance_channels": list(ext_norm.zero_variance_channels), "sentinels_isolated": ext_norm.total_sentinels_isolated},
            "padding_empty_masking": {"passed": pad_ok, "clean_digest": clean_res.weights.moments_digest, "padded_digest": pad_res.weights.moments_digest},
            "version_upgrade_isolation": {"passed": ver_ok, "previous_rule_version": step2.previous_rule_version, "active_rule_version": step2.rule_version, "version_reset_count": step2.state.version_reset_count},
            "late_shard_retraction": {"passed": ret_ok, "retracted_shard": ret_target, "restored_checkpoint": ret_rcpt.restored_checkpoint_id, "new_lock_version": ret_rcpt.new_lock_version},
            "split_report_parity": {
                "passed": split_ok,
                "max_weight_diff": max(abs(a - b) for a, b in zip(split_res.weights.coefficients, whole.weights.coefficients)),
                "residual_equal": split_res.residual_audit == whole.residual_audit,
                "retry_replayed": replay.commit_receipt.replayed,
                "checkpoint_policy": self._checkpoint_policy.mode,
            },
        }
