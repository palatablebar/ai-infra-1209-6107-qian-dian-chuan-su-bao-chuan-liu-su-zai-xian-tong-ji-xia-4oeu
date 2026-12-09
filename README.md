> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# diving-charter-rank

潜点船宿包船精排与潜域打散潮汐时效重排服务（Python 3.11 纯标准库）。

## 核心职责

面向潜水员周末船宿包船检索与排期场景，将候选船宿班期、潜水员证照与规则约束、船只硬件与价格指标、潜域流派配额以及潮汐封海倒计时窗口组合为可追溯的船宿终排单：

- **规则冲突仲裁**（`diver_pref_parser`）：按显式优先级与确定性规则编号收敛证照上限、深度偏好、预算与潜域过滤，保证规则声明顺序无关。
- **稳健特征归一**（`charter_feature_norm`）：基于 Welford 单趟算法计算船龄、氮氧配气比、能见度、单潜均价等指标的均值与方差，防止高偏置微小方差数值抵消及全常数列除零。
- **温度校准精排与异常拒识**（`dive_fine_scorer`）：采用平移 LogSumExp/Softmax 兼容极端 logits，结合温度缩放校准概率与自由能 OOD 异常候选拒识，并保证单条与混合填充批处理打分一致。
- **潜域打散与配额守恒**（`reef_diversity_mmr`）：采用最大余额法将 `top_k` 展示坑位按流派（珊瑚壁、沉船、放流、微距）精确守恒分配，并结合滑动窗口 MMR 重排消除潜域与船东连屏。
- **潮汐窗口与封海守卫**（`tide_urgency_guard`）：执行半开区间封海期硬拦截、满员成行校验与潮汐平潮窗口加权，缓存与策略哈希强绑定。
- **浮标实测流速修正与可信度预警**（`buoy_current_guard`）：单趟、按潜点/探头隔离回放浮标流速观测，以 Welford/求和统计与快/慢 EWMA 识别暗流初起；预警时机由读数可信度加权的序贯证据决定（高可信强信号可即时预警，低可信需多次确认），修正系数有界并向中性收敛；常值/近零读数绝不产生 inf/NaN；整批与任意分批回放逐位一致；单探头故障只隔离自身潜点，同礁区其他潜点分数不变。回执 `buoy_current` 段写明是否预警、等级、原因码与逐条依据。
- **策略版本台账**（`season_policy_store`）：基于 SQLite WAL 与 `BEGIN IMMEDIATE` 乐观锁发布/回滚封海期与打散配额策略，广播 `policy_hash` 驱动下游缓存失效。
- **终排凭证与原子落盘**（`voyage_rank_receipt`）：汇总终排单、连屏/封海拦截原因码、浮标预警依据与策略版本摘要，缓存结果并原子写入 JSON 凭证文件。

## 目录结构

```text
configs/charter_ranking_policy.json   默认排期与封海策略
docs/DESIGN.md                        模块边界、数据流与并发策略设计
docs/SPEC.md                          数据结构、CLI 与 HTTP 接口契约
sample_data/                          船宿候选、策略版本、脏请求与浮标观测样本
src/diving_charter_rank/              纯标准库核心包（8 个独立业务子包 + core + cli + server）
tests/                                unittest 单元测试与端到端集成测试
scripts/generate_buoy_samples.py      重新生成浮标样例数据（确定性、纯标准库）
```

## 快速开始

### 本地运行 CLI

```bash
PYTHONPATH=src python3 -m diving_charter_rank.cli demo
PYTHONPATH=src python3 -m diving_charter_rank.cli degraded
PYTHONPATH=src python3 -m diving_charter_rank.cli rank-charters --candidates sample_data/charter_candidates.json --top-k 6
# 带浮标实测流速修正的终排（回执含 buoy_current 预警与依据）
PYTHONPATH=src python3 -m diving_charter_rank.cli rank-charters \
  --candidates sample_data/charter_candidates.json \
  --buoy-file sample_data/buoy_observations.json --top-k 6
# 单独回放万条浮标观测（默认附带整批/分批一致性校验）
PYTHONPATH=src python3 -m diving_charter_rank.cli buoy-replay \
  --observations sample_data/buoy_observations.json --chunk-size 48
# 1 万条回放 vs 现版同批排船的耗时/内存预算压测
PYTHONPATH=src python3 -m diving_charter_rank.cli bench --count 10000
# 故障隔离 / 常值近零 / 分批一致 / 可信度预警时序对抗验证（fuzz 为别名）
PYTHONPATH=src python3 -m diving_charter_rank.cli fault-replay --fuzz-iterations 200
PYTHONPATH=src python3 -m diving_charter_rank.cli publish-season --policy-file sample_data/season_policies.json --expected-version 1
PYTHONPATH=src python3 -m diving_charter_rank.cli rollback-season --target-version 1 --expected-version 2
PYTHONPATH=src python3 -m diving_charter_rank.cli inspect-receipts
```

重新生成浮标样例：

```bash
python3 scripts/generate_buoy_samples.py
```

### 运行单元测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 启动 HTTP JSON 服务

```bash
PYTHONPATH=src python3 -m diving_charter_rank.server --host 127.0.0.1 --port 8000
```

或使用 Docker Compose（宿主端口 `18807` 映射容器端口 `8000`）：

```bash
docker compose up --build -d
curl -s http://127.0.0.1:18807/healthz
curl -s http://127.0.0.1:18807/routes
docker compose down --remove-orphans
```

## 主要 API 端点

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/healthz` | 返回服务健康状态、当前策略版本与数据库降级标记 |
| `GET` | `/routes` | 列出所有已注册 HTTP JSON 路由 |
| `POST` | `/api/charters/rank` | 执行完整精排、潜域打散、潮汐封海重排并输出终排单（可选 `buoy_observations` 浮标修正） |
| `POST` | `/api/buoy/replay` | 回放浮标观测，输出可信度预警、逐潜点修正系数与整批/分批一致性校验 |
| `POST` | `/api/season/publish` | 乐观锁发布新封海与打散配额策略版本并广播缓存失效 |
| `POST` | `/api/season/rollback` | 回滚到历史策略版本并生成新策略哈希失效下游缓存 |
| `GET` | `/api/voyage/receipts` | 查询近期落盘与数据库台账中的终排凭证记录 |
