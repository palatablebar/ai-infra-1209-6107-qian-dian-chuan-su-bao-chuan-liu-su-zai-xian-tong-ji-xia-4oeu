# 系统架构与模块设计

## 1. 设计目标与依赖拓扑

`diving_charter_rank` 采用严格有向无环依赖（DAG）拆分 8 个独立业务子包，跨子包调用仅通过各子包的 `__init__.py`、`contracts.py` 或 `service.py` 暴露的公开类型与门面完成，禁止直接引用其他子包的内部算法实现文件。

```text
season_policy_store (SQLite WAL 策略版本源 + policy_hash 失效广播)
       │
       ├──► dive_fine_scorer ◄── diver_pref_parser & charter_feature_norm
       │          │
       │          ▼
       ├──► reef_diversity_mmr (最大余额配额守恒 + 滑动窗口 MMR)
       │          │
       │          ▼
       ├──► tide_urgency_guard (封海半开区间拦截 + 余位成行 + 潮汐加权)
       │          │
       │          ▼
       ├──► buoy_current_guard (浮标实测流速单趟回放 + 可信度预警 + 有界评分修正)
       │          │
       │          ▼
       └──► voyage_rank_receipt (终排凭证组装、浮标依据、结果缓存与原子 JSON 落盘)
```

`buoy_current_guard` 不反向依赖排船管线：它只产出 `BuoyReplayResult` 与 `BuoyCorrection`；由组合根 `server.CharterRankApp` 在潮汐加权之后、MMR 重排之前把修正系数施加到候选分数上，并把报告与逐船修正审计交给凭证模块。

共享持久化基础设施 `core/charter_wal_db.py` 负责 SQLite WAL 建表、`BEGIN IMMEDIATE` 事务封装、只读目录自动回退至临时目录以及原子文件写入工具，不承载具体排序业务逻辑。

## 2. 关键算法与工程边界

### 2.1 声明顺序无关的规则优先级仲裁（`diver_pref_parser`）

潜水员请求可能同时携带来自安全法规、俱乐部包船合同、个人显式偏好与默认模板的冲突规则。仲裁器不依赖规则输入顺序，而是按 `(-priority, rule_id)` 规范排序执行收敛，并施加证照最大深度硬上限（`OW <= 18m`、`AOW <= 30m`、`NITROX <= 32m`、`TECH <= 55m`）。每条被覆盖规则均写入 `ConflictDecision` 记录。

### 2.2 Welford 单趟稳健统计（`charter_feature_norm`）

对候选船宿的船龄、氮氧配气比、能见度、单潜均价、潜导配比与舱位占比执行 Welford 增量均值与二阶中心矩（`M2`）累计，避免朴素平方均值差在高基线微方差列（例如 `100000 + eps`）上出现浮点数抵消甚至负方差。全常数列方差低于 `1e-12` 时直接输出 `0.0` 并在结果中标记 `zero_variance_fields`，杜绝除零异常；缺失、非有限值由有效样本均值兜底并记录 `imputed_fields`。

### 2.3 平移 Softmax、温度校准、OOD 拒识与批不变性（`dive_fine_scorer`）

- 数值稳定性：所有 LogSumExp 与 Softmax 均先除以温度再减去最大值平移，确保 `±500` 极端 logits 不溢出也不退化为 `NaN`。
- 概率校准与自由能拒识：结合温度缩放校准命中概率，提供 ECE（Expected Calibration Error）评估与最优温度搜索；通过候选特征与类别 logits 联合计算自由能，超过阈值时以 `OOD_ENERGY_REJECTED` 拦截异常船宿。
- 批不变性：单请求与混合长度填充批次共享同一确定性计算核，严格屏蔽 `is_padding` 占位项并禁止跨请求批量统计耦合，使用 `math.fsum` 按固定特征键序求和，保证单条与批处理分值完全一致。

### 2.4 最大余额法配额守恒与滑动窗口 MMR（`reef_diversity_mmr`）

展示坑位 `top_k` 先按策略中的潜域权重通过最大余额法（Hamilton Method）分配整数配额，严格保持 `sum(quotas) == top_k` 且小数余数相等时按确定性键序决胜。MMR 选排阶段结合相关性得分与已选窗口相似度惩罚，强制检查潜域与船东最大连续出现次数，若某潜域合规候选不足则记录配额溢出补位原因码。

### 2.5 潮汐窗口加权与封海硬拦截（`tide_urgency_guard`）

封海规则按半开时间区间 `[start_iso, end_iso)` 判断，命中即硬拦截（`SEASON_CLOSURE_BLOCKED`）；已过发船时刻拦截（`DEPARTURE_EXPIRED`）；余位不足拦截（`SOLD_OUT_BLOCKED`）。对可航候选综合平潮窗口重合度、余位成行确定性与临期余位稀缺度计算时效倍率。

### 2.6 乐观锁版本控制与跨模块缓存失效（`season_policy_store` + `voyage_rank_receipt`）

`season_policy_store` 在 SQLite WAL 模式下使用 `BEGIN IMMEDIATE` 校验 `expected_version == active_version`，版本号过期立即回滚并抛出 `OptimisticLockError`。发布或回滚成功后生成新 `policy_hash` 并广播失效事件至 `dive_fine_scorer`、`reef_diversity_mmr` 与 `tide_urgency_guard` 三个下游模块，同时 `voyage_rank_receipt` 的终排凭证缓存也以 `policy_hash` 为键自动隔离，并通过临时文件加 `os.replace` 原子落盘 JSON 凭证。

### 2.7 浮标实测流速回放、可信度预警与探头隔离（`buoy_current_guard`）

浮标子包是无外部依赖的单趟流式回放核，解决“用实测流速修正排船评分”以及预警时机的两难：报警过早会让船宿空等，过度要求多次确认又会错过暗流初起。

- **按潜点/探头隔离的增量状态**：每条观测按 `site_id`（缺失回退 `probe_id`）路由到独立 `_SiteState`，维护计数、求和/平方和（终局算均值与有限标准差）、快/慢两条 EWMA、证据分与可信度确认质量、故障连串与卡死游程。状态对象之间互不引用，因此一只探头故障（连续坏值 ≥ `fault_invalid_streak`、显式 `status=fault/broken/...`、或 ≥ `stuck_min_readings` 条完全相同读数）只会把自身置为 `probe_fault` 并把修正系数钉在中性 `1.0`，同礁区其他潜点的状态演进与输出逐位不变；礁区汇总只是对健康潜点做只读的可信度加权，不回写状态。
- **可信度驱动的序贯预警**：流速先按记录单位归一到节，再计算绝对强度 `level=(fast-comfortable)/(full-comfortable)` 与起涨强度 `rise=clamp((v-slow)/surge_delta)`。暗流预警证据只由**起涨**贡献（避免稳态潮汐振荡误报）：`evidence += confidence * max(0, rise-deadband)`，平静读数按固定衰减回退；预警需同时满足 `evidence ≥ warn_threshold` 与可信度加权确认质量 `Σconfidence ≥ min_confident_confirmations` 且样本数达标。高可信强上升两三条读数即可越阈（早预警），低可信流每条贡献被可信度缩放、需要数倍确认；单条高可信（≥0.6）且 ≥ `critical_speed_knots`（默认 2.8kt）的极端读数直接发 `CURRENT_CRITICAL_WARNING`，低可信尖峰被临界可信度门挡住。首次越阈时固化触发快照（序号、时间、实测/稳健/基线流速、标准差、可信度、证据分与人类可读依据串），并保留有界证据环。
- **有界且有限的评分修正**：修正系数以稳健 EWMA 流速为输入，在 `[comfortable, full]` 节区间线性施加最多 `max_score_penalty` 的惩罚与小幅平静奖励，原始形状硬钳到 `[correction_floor, correction_ceiling]`（默认 `[0.80, 1.06]`），再按评估可信度向 `1.0` 混合（低可信数据几乎不改动评分），最后对 `tide_weighted_score` 相乘并重新钳到排船管线的 `[0, 1.5]` 域。所有分母带地板、所有输出经 `math.isfinite` 与钳制，常值/近零流不会除零或产生 `NaN/Inf`。
- **整批/分批等价与内存边界**：整批 `replay_observations` 与分批 `replay_in_chunks` 共用同一个 `BuoyReplayEngine` 与同一融合驱动 `_drive_fast`，分块仅把有序日志切片后多次调用 `feed_many`，逐记录更新序列完全相同，故序列化报告（含系数、预警序号、依据）一致；`compare_batch_and_chunks` 提供显式比对。热路径只保留 O(潜点数 + 有界证据环) 状态，不缓存整段观测结果，万条回放的 Python 跟踪峰值内存远低于同批排船链路。
- **回执与缓存联动**：`CharterRankApp.rank_charters` 在潮汐守卫之后调用 `BuoyCurrentGuardService.replay` 与 `correct_candidates`，把修正后的分数送入 MMR；回执新增 `buoy_current` 报告段（`warning`/`alert_level`/`warning_code`/`basis`/`sites`/`probe_faults`）与逐船浮标审计字段，并把报告摘要纳入回执缓存指纹，浮标输入变化不会命中旧凭证。HTTP 暴露 `POST /api/buoy/replay`，CLI 提供 `buoy-replay`、`bench`、`fault-replay`/`fuzz` 与 `rank-charters --buoy-file`。
