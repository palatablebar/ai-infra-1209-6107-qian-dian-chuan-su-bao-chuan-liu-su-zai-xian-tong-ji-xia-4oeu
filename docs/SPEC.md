# 数据契约、CLI 与 HTTP API 规范

## 1. 核心数据契约

### 1.1 潜水员偏好请求与规则（`diver_pref_parser`）

| 字段 | 类型 | 说明 |
|---|---|---|
| `request_id` | `str` | 检索请求唯一编号 |
| `diver_id` | `str` | 潜水员编号 |
| `cert_level` | `str` | 证照等级：`OW` / `AOW` / `NITROX` / `TECH` |
| `party_size` | `int` | 同行人数（默认 `1`，最小 `1`） |
| `rules` | `list[PrefRule]` | 多源偏好规则集合，含 `rule_id`、`field_name`、`priority`、`operator`、`value`、`source` |

### 1.2 候选船宿条目（`CharterCandidate`）

| 字段 | 类型 | 说明 |
|---|---|---|
| `charter_id` | `str` | 船宿班期唯一编号 |
| `vessel_name` | `str` | 船宿船名 |
| `operator_id` | `str` | 船东/运营方编号（用于连屏控制） |
| `zone_id` | `str` | 海域/潜点片区编号（用于封海期拦截） |
| `reef_style` | `str` | 潜域流派：`coral_wall` / `wreck` / `drift` / `macro` |
| `min_cert_level` | `str` | 班期最低证照门槛 |
| `max_depth_m` | `float` | 行程最大潜深（米） |
| `vessel_age_years` | `float` | 船龄（年） |
| `nitrox_blend_pct` | `float` | 氮氧混合气氧浓度百分比（如 `32.0`） |
| `visibility_meters` | `float` | 历史水下能见度（米） |
| `price_per_dive_cny` | `float` | 单潜均价（人民币） |
| `guide_ratio` | `float` | 潜导配比（如 `0.25` 表示 1:4） |
| `total_berths` / `booked_berths` / `min_berths_to_sail` | `int` | 总床位、已订床位与最低成行人数 |
| `departure_iso` | `str` | 发船时间（UTC ISO-8601） |
| `tide_window_start_iso` / `tide_window_end_iso` | `str` | 最佳平潮窗口（半开区间 `[start, end)`） |
| `current_knots` | `float` | 预报流速（节） |
| `raw_logits` | `list[float]` | 精排多头原始 logits（兼容 `±500` 极值） |

### 1.3 拦截与降级原因码

| 原因码 | 来源模块 | 含义 |
|---|---|---|
| `CERT_BELOW_MINIMUM` | `dive_fine_scorer` | 潜水员证照低于班期最低要求 |
| `OOD_ENERGY_REJECTED` | `dive_fine_scorer` | 自由能超阈，候选特征分布异常 |
| `SEASON_CLOSURE_BLOCKED` | `tide_urgency_guard` | 行程落入海域封海期半开窗口 |
| `SOLD_OUT_BLOCKED` | `tide_urgency_guard` | 剩余床位不足同行人数 |
| `DEPARTURE_EXPIRED` | `tide_urgency_guard` | 发船时间早于当前评估时刻 |
| `REEF_STREAK_DEFERRED` | `reef_diversity_mmr` | 因潜域连续出现上限触发顺延 |
| `OPERATOR_STREAK_DEFERRED` | `reef_diversity_mmr` | 因船东连续出现上限触发顺延 |
| `QUOTA_SPILLOVER_FILLED` | `reef_diversity_mmr` | 某潜域候选不足，由剩余合规候选补位 |
| `ERR_POLICY_STALE_VERSION` | `season_policy_store` | 乐观锁检测到策略基线版本过期 |
| `CURRENT_SURGE_WARNING` | `buoy_current_guard` | 可信度加权证据达到阈值，判定暗流/流速突增预警 |
| `CURRENT_CRITICAL_WARNING` | `buoy_current_guard` | 高可信读数达到危急流速阈值，单次即可预警 |
| `PROBE_FAULT` | `buoy_current_guard` | 探头连续坏值/显式故障标记，已隔离且修正回到中性 |
| `PROBE_STUCK_READINGS` | `buoy_current_guard` | 探头长时间输出完全相同读数，判定卡死并隔离 |
| `BUOY_NO_DATA` | `buoy_current_guard` | 潜点无可用浮标读数，修正系数为中性 1.0 |
| `ERR_INVALID_BUOY_PAYLOAD` | `server` | `/api/buoy/replay` 缺少观测列表 |

### 1.4 浮标观测与修正契约（`buoy_current_guard`）

浮标观测为 JSON 对象列表（也接受 `{"observations": [...]}` 等集合包裹）。字段名容忍常见别名：

| 字段 | 接受的键名（按优先级） | 说明 |
|---|---|---|
| 探头编号 | `probe_id` / `buoy_id` / `sensor_id` / `device_id` | 一只探头对应一个潜点；同礁区多探头互不共享状态 |
| 潜点编号 | `site_id` / `dive_site_id` / `spot_id` | 修正与隔离的主键；缺省时回退到探头编号 |
| 礁区编号 | `reef_zone` / `reef_area_id` / `zone_id` | 与候选 `zone_id` 连接；多潜点时生成只读置信加权礁区汇总 |
| 观测时间 | `timestamp` / `observed_at` / `ts` / `time` | 仅用于依据展示，回放顺序以输入顺序为准 |
| 流速 | `current_speed_knots` / `speed_knots` / `current_knots`；`current_speed_mps` / `speed_mps`；通用 `speed` / `current` / `velocity`（配合 `speed_unit`） | 内部统一换算为节（1 m/s = 1.943844 kn）；负值钳为 0，非有限值计坏值 |
| 可信度 | `confidence` / `confidence_score` / `quality` / `trust` / `reliability` | `[0,1]`；`0..100` 自动除以 100；故障状态强制为 0 |
| 状态/有效位 | `status` / `probe_status` / `state`；`valid` / `is_valid` / `ok` | 含 `fault/broken/stuck/offline/error/bad/invalid` 等 token 或 `valid=false` 视为故障标记 |

核心输出 `BuoyReplayResult.to_dict()`：

```json
{
  "observation_count": 10000,
  "site_count": 6,
  "warning": true,
  "warning_triggered": true,
  "alert_level": "warning",
  "warning_code": "CURRENT_SURGE_WARNING",
  "warnings": [{"site_id": "...", "probe_id": "...", "reef_zone": "...", "evidence_score": 0.81,
                "first_warning_ordinal": 9, "basis": "..."}],
  "probe_faults": [{"site_id": "...", "fault_codes": ["PROBE_FAULT"], "basis": "..."}],
  "basis": ["总览行", "[CURRENT_SURGE_WARNING] ... 依据行", "[PROBE_FAULT] ..."],
  "sites": [
    {
      "site_id": "site-raja-blue-corner", "probe_id": "PROBE-RAJA-01", "reef_zone": "raja-ampat-central",
      "status": "ok", "observation_count": 36, "accepted_count": 36, "invalid_count": 0,
      "mean_speed_knots": 1.42, "std_speed_knots": 0.51,
      "robust_speed_knots": 1.9, "baseline_speed_knots": 1.05,
      "confidence": 0.96, "alert_level": "warning", "warning": true,
      "warning_code": "CURRENT_SURGE_WARNING", "evidence_score": 1.0,
      "confident_confirmations": 12.4, "first_warning_ordinal": 27,
      "correction_factor": 0.8522,
      "basis": ["统计与系数行", "WARNING BASIS [CURRENT_SURGE_WARNING]: Reading #27 ..."],
      "evidence": [{"seq": 27, "code": "CURRENT_SURGE_WARNING", "basis": "..."}]
    }
  ],
  "chunk_consistent": true,
  "chunk_check": {"chunk_size": 48, "chunks": 8}
}
```

不变量（由 `tests/test_buoy_current_guard.py` 与 `cli fault-replay` 守护）：

1. **有限性**：所有统计、证据分与修正系数均为有限数且落在 `[0.80, 1.06]`（配置可收紧）；常值/近零流的方差分母有地板，绝不除零或产生 `NaN/Inf`，修正后分数重新钳制到 `[0, 1.5]`。
2. **整批/分批一致**：整批 `replay_observations(log)` 与把同一有序日志按任意 `chunk_size` 经同一引擎分批 `replay_in_chunks(log, chunk_size)` 的序列化结果逐字段相等；分块只改变 `feed` 分组，不改变逐记录更新序列。
3. **探头隔离**：状态按 `site_id`（回退 `probe_id`）独立维护；一只探头坏了（坏值连串、显式故障或长时间卡死）只把自身评估置为 `probe_fault`、系数回到 `1.0`，同礁区其他潜点的评估字典与修正分数保持逐位不变。
4. **可信度决定预警时机**：每条读数按 `confidence × ( onset 强度 - 死区 )` 累积序贯证据，并要求可信度加权确认质量 ≥ 阈值；高可信强上升可在 2–3 条读数内预警，低可信流需要数倍确认；高可信单条 ≥ `critical_speed_knots`（默认 2.8kt）直接 `CURRENT_CRITICAL_WARNING`，低可信尖峰不触发。

终排回执在 `VoyageRankReceipt` 上新增：

- 顶层 `buoy_current`：上述 `BuoyReplayResult.to_dict()`（无浮标输入时为 `null`），即回执明确写出“是否预警 + 依据”。
- 每个 `ranked_voyages[]` 新增 `buoy_site_id`、`buoy_probe_id`、`buoy_measured_knots`、`buoy_confidence`、`buoy_factor`、`buoy_corrected_score`、`buoy_warning`、`buoy_warning_code`（无浮标匹配时为 `null`/`false`）。
- 回执缓存键纳入浮标报告摘要，不同浮标输入不会复用同一终排凭证。

## 2. CLI 子命令契约

所有子命令输出结构化 JSON 到标准输出：

- `demo`：加载内置样例执行精排、潜域打散、潮汐时效重排与凭证落盘。
- `degraded`：使用脏数据样本（缺失值、极值 logits、异常 OOD 候选、只读路径回退）验证优雅降级与原因码输出。
- `rank-charters --candidates <path> [--top-k 6] [--now-iso ...] [--buoy-file <buoy.json>] [--buoy-config <config.json>]`：对指定候选文件执行终排；`--buoy-file` 载入浮标观测（列表或 `{observations:[...]}` 包裹），用实测流速修正评分并在回执输出预警与依据。
- `buoy-replay --observations <path> [--config <path>] [--chunk-size 64] [--count N]`：回放浮标日志并输出 `BuoyReplayResult` JSON；`--chunk-size > 0` 时附带整批/分批一致性校验（`chunk_verification.consistent`），`--chunk-size 0` 关闭；不给 `--observations` 时用 `--count` 生成确定性合成日志。别名：`replay-buoy`、`buoy`。
- `bench [--count 10000]`：在同进程内对比 1 万条观测回放与现版同批 `rank_charters`（样例候选批）的中位/最佳耗时、`time_ratio_replay_over_rank`（预算 `<= 0.70`）与 `tracemalloc` 峰值内存比，输出 `passes_time_budget` / `passes_memory_budget`。
- `fault-replay [--with-perf] [--fuzz-iterations N]`（别名 `fuzz`）：运行常值/近零有限性、整批分批一致、可信度预警时序、单探头故障隔离四类对抗场景并输出 `all_passed`；`--with-perf` 追加万条性能预算场景；`--fuzz-iterations N` 追加随机模糊测试。
- `publish-season --policy-file <path> --expected-version <int>`：按乐观锁发布新封海与打散策略。
- `rollback-season --target-version <int> --expected-version <int>`：回滚到历史策略版本。
- `inspect-receipts [--limit 10]`：查看数据库台账中的终排凭证摘要。

## 3. HTTP JSON API 契约

- `GET /healthz` → `200 OK`：`{"status": "ok", "active_version": 1, "policy_hash": "...", "degraded_storage": false}`
- `GET /routes` → `200 OK`：`{"routes": [...]}`
- `POST /api/charters/rank` → `200 OK`：返回完整 `VoyageRankReceipt` JSON（含 `ranked_voyages`、`blocked_items`、`quota_allocation`、`policy_hash`、`cache_hit`、可选 `buoy_current`）。请求体可含 `buoy_observations`（观测列表）与 `buoy_config`（阈值覆盖）。
- `POST /api/buoy/replay` → `200 OK`：请求体 `{"observations": [...], "config": {...}?, "chunk_size": 48?, "verify_chunks": true?}`，返回 `BuoyReplayResult` JSON（含 `warning`、`warning_code`、`basis`、`sites`、`probe_faults` 与可选 `chunk_verification`）；缺少观测列表返回 `400 ERR_INVALID_BUOY_PAYLOAD`。
- `POST /api/season/publish` → `200 OK` 或 `409 Conflict`（版本冲突返回 `ERR_POLICY_STALE_VERSION`）
- `POST /api/season/rollback` → `200 OK` 或 `409 Conflict`
- `GET /api/voyage/receipts` → `200 OK`：返回近期终排凭证列表
