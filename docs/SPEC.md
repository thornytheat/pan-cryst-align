# 接口与数据契约规范 (`pan_cryst_align`)

## 1. 丝束采样数据契约 (`TowSample`)

标准特征顺序固定为 6 维：
1. `steam_temp_c`：蒸汽牵伸区温度（°C），物理合理区间 `[95.0, 260.0]`
2. `steam_pressure_kpa`：饱和蒸汽表压（kPa），物理合理区间 `[110.0, 950.0]`
3. `draw_ratio`：多区累计牵伸比，物理合理区间 `[1.05, 18.0]`
4. `residence_sec`：丝束驻留时间（s），物理合理区间 `[0.5, 180.0]`
5. `tow_denier`：原丝线密度（dtex/denier），物理合理区间 `[0.4, 6.0]`
6. `moisture_pct`：原丝含水率（%），物理合理区间 `[0.1, 35.0]`

目标字段：
- `crystallinity_pct`：XRD/DSC 测得结晶度百分比，物理合理区间 `[15.0, 92.0]`

元数据字段：
- `sample_id`（字符串，批次内唯一标识；以 `PAD_`、`DUMMY_`、`EMPTY_` 开头视为填充槽）
- `line_id`（产线标识，如 `line-A`）
- `zone_id`（牵伸温区标识，如 `zone-preheat`、`zone-steam-hp`、`zone-relax`；空串或 `IDLE` 视为空区）
- `spinneret_id`（喷丝头编号，如 `spn-01`）
- `timestamp_ms`（采样毫秒时间戳）
- `sample_weight`（正实数，默认 `1.0`；`<= 0` 或非有限数视为填充掩码）
- `is_padding`（布尔值，默认 `false`）
- `regime_tag`（工艺工况标记：`standard` 或 `high_orientation`）

## 2. 数值与事务不变量

1. **五态批不变性**：同一有效样本集在单条（`batch_size=1`）、微批、全量合批、随机乱序、多区硬分片五种拓扑下，最终中心矩摘要 `moments_digest` 必须完全一致，且回归截距与系数最大绝对偏差 `<= 1e-9`。
2. **分批上报批不变性**：同一逻辑批次（相同 `batch_id`）拆成多次上报（任意分片数、任意到达顺序、跨进程重启、跨规则换版）后，其最终 `weights`（截距/系数/`moments_digest`）与 `residual_audit` 必须与一次性整批上报逐位一致（float 相等）。中间上报返回的是**截至当前累计样本集**的整批口径结果，而非仅本次分片结果。
3. **大偏置抗抵消**：对 `1e9 + delta` 级偏移序列，方差误差严格受控，避免双精度平方差失真。
4. **极端量级与零方差安全**：`1e120` 与 `1e-120` 通道归一化后无 `NaN`/`Inf` 且无量纲分布与原尺度等价；恒定通道输出 `0.0`。
5. **规则版本隔离**：不同 `rule_version` 的分片禁止直接合并；梯度累积器检测到规则换版时必须立即清零挂起梯度并重置基线权重。分批上报中途换版时，**已收样本不丢弃**，在新规则下重新归一化后统一计算，保证班组拿到的权重/残差仍为同口径整批结果。
6. **幂等与并发锁**：
   - 相同 `batch_key` + 相同负载哈希重复提交返回 `replayed=true` 与原回执（原报告响应逐字返回，不重算、不重复计入样本），不递增 `lock_version`。
   - 相同 `batch_key` + 不同负载哈希返回 `409 Conflict`（`idempotency_conflict`）。
   - `expected_lock_version` 与库内当前版本号不匹配返回 `409 Conflict`（`optimistic_lock_conflict`）。
7. **检查点自决策**：由 `CheckpointPolicy` 决定何时落检查点（首报、样本阈值、时间阈值、权重漂移、批次完成）；未到阈值时仍返回整批口径权重与残差，但 `commit_receipt.checkpoint_written=false` 且 `pending_samples>0`。

## 3. HTTP API 规范

### `GET /healthz`
- `200 OK`：`{"status": "ok", "service": "pan_cryst_align", "journal_mode": "wal", "active_rule_version": "steam-v2026.1"}`

### `GET /routes`
- `200 OK`：返回所有已注册端点的 `method`、`path`、`summary` 列表。

### `POST /api/v1/tow/align`
请求体示例：
```json
{
  "batch_key": "lineA-20261210-001-r0003",
  "batch_id": "lineA-20261210-001",
  "line_id": "line-A",
  "rule_version": "steam-v2026.1",
  "batch_size": 16,
  "expected_lock_version": 0,
  "expected_total_samples": 1000,
  "expected_shard_count": 20,
  "final": false,
  "samples": [ ... ]
}
```
- `batch_key`：本次上报的幂等键（一次重试必须复用同键）。
- `batch_id`（可选，默认等于 `batch_key`）：逻辑批次标识；同一批次的所有上报共享此 ID，系统据此累积样本并给出整批口径结果。
- `expected_total_samples` / `expected_shard_count`（可选）：用于判定批次是否完成，从而触发最终检查点。
- `final`（可选）：显式声明这是该批最后一次上报。
- `expected_lock_version` 仅在本次需要写检查点时才校验；未落盘的上报不会因版本号变化失败。

响应 `200 OK`：包含 `intake`、`normalization`、`spinneret_gate`、`reduction`、`weights`、`residual_audit`、`commit_receipt` 与 `batch`。`weights`/`residual_audit` 始终为截至当前累计样本集的整批口径；`batch` 给出 `total_samples`、`shard_count`、`pending_samples`、`is_final`、`checkpoint_committed`。

### `GET /api/v1/tow/batches?batch_id=lineA-20261210-001`
- `200 OK`：返回批次累计状态（样本数、已落盘样本数、待落盘数、当前检查点、预批检查点、最近计算权重与残差）。
- `404 Not Found`：批次不存在。

### `GET /api/v1/tow/checkpoints?line_id=line-A&limit=20`
- `200 OK`：按 `lock_version` 倒序返回检查点数组与总数。

### `POST /api/v1/tow/retract`
请求体：`{"retract_key": "ret-001", "shard_id": "lineA-20261210-001-sh-0000", "expected_lock_version": 1}`
- `200 OK`：返回原子回滚后的 `restored_checkpoint_id` 与递增后的 `new_lock_version`。
- `404 Not Found`：目标分片不存在或已撤回。
- `409 Conflict`：乐观锁版本冲突。

### `POST /api/v1/tow/rules`
请求体：`{"rule_version": "steam-v2026.2", "activate": true, "sentinel_values": [-999.0, -9999.0]}`
- `201 Created`：返回持久化后的规则记录。

## 4. CLI 接口规范

- `python3 -m pan_cryst_align demo [--db PATH] [--count N]`
- `python3 -m pan_cryst_align bench [--items N] [--batches B] [--seed S]`
- `python3 -m pan_cryst_align fault-replay [--db PATH]`
- `python3 -m pan_cryst_align serve [--host HOST] [--port PORT] [--db PATH]`

## 5. 检查点策略与吞吐约束

`config/tow_defaults.json` 的 `checkpoint_policy` 控制何时落盘：

| 字段 | 含义 |
| --- | --- |
| `mode` | `adaptive`（默认）/ `always`（每报必落）/ `on_complete`（仅首报与完成） |
| `max_pending_samples` | 未落盘样本达到该数即落盘 |
| `min_pending_samples` | 未落盘样本低于该数时不因漂移落盘，避免小增量抖动 |
| `max_interval_ms` | 距上次落盘超过该时长即落盘 |
| `drift_tolerance` | 本次整批权重相对已落盘权重的最大绝对漂移超阈即落盘 |

设计目标：1000 条丝束、每 50 条一次上报时，单次上报 P95 延迟与峰值内存仍受控，检查点写次数不再随上报次数线性放大。

## 6. 二期契约预留说明

- `POST /api/v1/tow/align` 后续可平滑新增可选字段 `shadow_rule_version` 用于旁路残差对比而不影响现有返回结构。
- `POST /api/v1/tow/retract` 后续可支持可选 `mode: "rollback" | "incremental_subtract"` 参数，默认保持当前原子回滚语义。
- 检查点策略后续可支持按产线自适应调节 `max_pending_samples`，当前由部署配置统一给定。
