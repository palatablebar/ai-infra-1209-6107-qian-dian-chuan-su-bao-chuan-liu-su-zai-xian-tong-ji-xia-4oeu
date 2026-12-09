# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`fuzz`/`fault-replay`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

浮标实测流速修正（`buoy_current_guard`）的常用验证：

```sh
# 浮标样例回放（含整批/分批一致性），输出是否预警与依据
PYTHONPATH=src python3 -m diving_charter_rank.cli buoy-replay --observations sample_data/buoy_observations.json --chunk-size 48
# 故障隔离 / 常值近零有限性 / 分批一致 / 可信度预警时序（fuzz 为别名）
PYTHONPATH=src python3 -m diving_charter_rank.cli fault-replay --fuzz-iterations 200
# 1 万条观测回放 vs 现版同批排船的七成耗时与内存预算
PYTHONPATH=src python3 -m diving_charter_rank.cli bench --count 10000
# 带浮标修正的完整终排（回执含 buoy_current 预警段）
PYTHONPATH=src python3 -m diving_charter_rank.cli rank-charters \
  --candidates sample_data/charter_candidates.json --buoy-file sample_data/buoy_observations.json
# 重新生成确定性浮标样例
python3 scripts/generate_buoy_samples.py
```
