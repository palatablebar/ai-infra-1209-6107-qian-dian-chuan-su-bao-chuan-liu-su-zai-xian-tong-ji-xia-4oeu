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

## 2. CLI 子命令契约

所有子命令输出结构化 JSON 到标准输出：

- `demo`：加载内置样例执行精排、潜域打散、潮汐时效重排与凭证落盘。
- `degraded`：使用脏数据样本（缺失值、极值 logits、异常 OOD 候选、只读路径回退）验证优雅降级与原因码输出。
- `rank-charters --candidates <path> [--top-k 6] [--now-iso ...]`：对指定候选文件执行终排。
- `publish-season --policy-file <path> --expected-version <int>`：按乐观锁发布新封海与打散策略。
- `rollback-season --target-version <int> --expected-version <int>`：回滚到历史策略版本。
- `inspect-receipts [--limit 10]`：查看数据库台账中的终排凭证摘要。

## 3. HTTP JSON API 契约

- `GET /healthz` → `200 OK`：`{"status": "ok", "active_version": 1, "policy_hash": "...", "degraded_storage": false}`
- `GET /routes` → `200 OK`：`{"routes": [...]}`
- `POST /api/charters/rank` → `200 OK`：返回完整 `VoyageRankReceipt` JSON（含 `ranked_voyages`、`blocked_items`、`quota_allocation`、`policy_hash`、`cache_hit`）
- `POST /api/season/publish` → `200 OK` 或 `409 Conflict`（版本冲突返回 `ERR_POLICY_STALE_VERSION`）
- `POST /api/season/rollback` → `200 OK` 或 `409 Conflict`
- `GET /api/voyage/receipts` → `200 OK`：返回近期终排凭证列表
