# 接口与数据规格说明书 (`SPEC.md`)

## 1. 核心数据契约

### 1.1 坩埚出镁取样 (`CrucibleTapRecord`)

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `tap_id` | `str` | 全局唯一出镁取样编号 |
| `hearth_id` | `str` | 保温炉膛编号（如 `H01`–`H04`） |
| `sample_ts_ms` | `int` | 采样时间戳（毫秒） |
| `flux_ratio_ppm` | `float` | 精炼剂投料比例读数（可能含高基线偏移） |
| `oxide_ppm` | `float` | 氧化夹杂含量（ppm） |
| `bath_temp_c` | `float` | 熔体基准温度（可能含高基线热值偏移） |
| `target_dross_delta` | `float` | 实测除渣残余偏差目标值 |
| `is_purge_pad` | `bool` | 是否为清炉/空坩埚/填充占空记录 |
| `alloy_grade` | `str` | 镁合金牌号（默认 `AZ91D`，用于二期多牌号打包扩展） |

### 1.2 精炼规则代际 (`SmeltEpochRule`)

| 字段 | 类型 | 说明 |
| :--- | :--- | :--- |
| `epoch_version` | `int` | 单调递增规则代际号（起始为 1） |
| `flux_clip_norm` | `float` | 精炼剂梯度 L2 范数限幅上限 |
| `oxide_alert_ceiling` | `float` | 氧化夹杂突增隔离阈值（ppm） |
| `decay_factor` | `float` | 历史微批梯度衰减系数 `[0.0, 1.0]` |
| `step_rate` | `float` | 精炼剂配比参数更新步长 |
| `weight_temp` | `float` | 风险分归一温度缩放因子（`> 0`） |
| `status` | `str` | 状态：`ACTIVE` / `SUPERSEDED` / `ROLLED_BACK` |

## 2. 关键业务不变量

1. **因果水位线不变量**：任何 `sample_ts_ms > watermark_ms` 的记录必须进入 `future_quarantined`，严禁参与当期缩放、权重、炉膛归约与梯度步进。
2. **掩码零贡献不变量**：`is_purge_pad=True` 或任一核心数值为 `NaN` / `Inf` 的记录必须被标记为掩码记录，添加任意数量掩码记录不得改变有效样本数、标准化输出、炉膛归约摘要或梯度向量。
3. **五态等价不变量**：同一有效样本集在（a）逐条流式、（b）微批、（c）全量合批、（d）乱序排列、（e）按炉膛分片并行归约五种路径下，最终梯度向量与统计摘要的逐元素最大绝对差必须 `< 1e-12`。
4. **高精度可逆撤回不变量**：对已合并分片执行撤回后，剩余炉膛聚合状态与从未合入该分片的状态差值必须 `< 1e-12`；对同一分片重复撤回保持幂等。
5. **换版与回滚隔离不变量**：当 `epoch_version` 切换或执行回滚时，梯度累积器自动隔离旧代际状态并清零旧累积量，同时拒绝将旧代际分片混入新代际归约。
6. **幂等提交与乐观锁不变量**：相同 `commit_key` 重复提交必须返回首次提交快照而不重复更新状态；规则更新或回滚若 `expected_version` 与库内当前版本不符，必须抛出版本冲突异常。
7. **分级撤回一致性不变量**：撤回按批龄分级生效——
   - 当班窗口（默认最近 128 批）内的批次撤回**立即生效**：返回时汇总、精炼剂配比参数与炉膛快照即与"剔除该批后的整批重算"逐位一致；
   - 窗口外旧批（隔班）撤回**登记即时持久、数值延后生效**：`tap_commits` 立即标记 `RETRACTED`（审计可见、重试幂等、崩溃不丢），数值修正延后至下一班次边界（有待压实撤回时的首个新批提交）或服务重启恢复时，通过 `commit_shards` 归档整批重算生效；
   - 服务中断重启后必须从归档恢复炉况，且与中断前状态一致；任何时点上重试撤回不得重复扣减。

## 3. HTTP API 规范

### `GET /healthz`
返回 `200 OK`：
```json
{
  "status": "ok",
  "service": "magnesium_flux_accum",
  "active_epoch": 1
}
```

### `GET /routes`
返回 `200 OK`，包含所有已注册方法与路径列表。

### `POST /api/v1/smelting/taps`
请求体：
```json
{
  "commit_key": "batch-2026-001",
  "watermark_ms": 1700005000000,
  "records": [
    {
      "tap_id": "T-001",
      "hearth_id": "H01",
      "sample_ts_ms": 1700004000000,
      "flux_ratio_ppm": 100000000.25,
      "oxide_ppm": 18.5,
      "bath_temp_c": 685.2,
      "target_dross_delta": -0.42,
      "is_purge_pad": false
    }
  ]
}
```
返回 `200 OK`，包含 `idempotent_replay`、`epoch_version`、`active_count`、`masked_count`、`future_quarantined`、`isolated_hearths`、`grad_vector`、`flux_weights`、`digest`。

### `POST /api/v1/smelting/retract`
请求体：
```json
{
  "commit_key": "batch-2026-001",
  "reason": "assay_abnormal"
}
```
返回 `200 OK`（若 `commit_key` 未提交过返回 `404 Not Found`），包含：
- `effective`：`"immediate"`（当班窗口内，撤回返回即生效）、`"deferred"`（隔班旧批，登记即时持久、数值延后至下一班次边界压实或服务恢复时生效）、`"none"`（批次不存在或属于已隔离的旧代际）；
- `retracted` / `already_retracted`：本次调用是否完成 `RETRACTED` 状态迁移、此前是否已撤回（重试幂等，不重复扣减）；
- `retracted_samples` / `pending_samples`：本次立即扣减的样本数 / 延后待压实扣减的样本数；
- `pending_compaction`、`remaining_samples`、`merged_digest`。

### `GET /api/v1/smelting/state`
返回当前激活规则代际、最新水位线、有效累计样本数、精炼剂配比参数向量、炉膛归约摘要与最近检查点哈希；`retraction` 字段给出撤回窗口大小与待压实标志（`pending_compaction`）。

### `GET /api/v1/smelting/audit`
返回规则代际历史、提交与撤回审计记录以及离群炉膛隔离事件。

### `POST /api/v1/smelting/rollback`
请求体：
```json
{
  "target_epoch": 1,
  "expected_version": 2,
  "reason": "oxide_spike_recovery"
}
```
返回 `200 OK`（若版本冲突返回 `409 Conflict`），包含新激活规则及累积器隔离确认标志。

## 4. 命令行工具 (`magnesium_flux_accum.cli`)

- `demo`：运行合成镁合金精炼取样端到端对齐演示并输出结构化 JSON 诊断。
- `bench --items N --batches B`：执行吞吐、P95 延迟与 `tracemalloc` 峰值内存基线测试。
- `fault-replay`（别名 `fuzz`）：执行五态等价对拍、迟到炉膛撤回可逆性、高基线缩放与版本回滚故障回放。
- `serve --host H --port P`：启动内置 HTTP 服务。
