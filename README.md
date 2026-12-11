> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 镁合金熔炼保温炉精炼除渣微批梯度累积与数值对齐 (`magnesium_flux_accum`)

面向镁合金熔炼保温炉精炼除渣工况的纯 Python 3.11 标准库后端服务。系统针对坩埚出镁取样分片、高基线熔剂配比化验值、多炉膛并行归约以及氧化夹杂突增场景，提供逐条、微批、合批、乱序与多炉膛分片下严格一致的精炼剂投料比例梯度累积与夹杂裁决能力。

## 本地运行与测试

本项目仅依赖 Python 3.11 标准库，无需安装任何第三方包即可直接运行测试与命令行工具：

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本地已安装 pytest，也可直接运行
pytest -q

# 运行端到端精炼除渣取样对齐演示
PYTHONPATH=src python3 -m magnesium_flux_accum.cli demo

# 运行吞吐与线性内存基线基准测试
PYTHONPATH=src python3 -m magnesium_flux_accum.cli bench --items 600 --batches 6

# 运行五态等价与异常撤回/换版回放校验
PYTHONPATH=src python3 -m magnesium_flux_accum.cli fault-replay

# 启动本地 HTTP 服务（默认端口 8000）
PYTHONPATH=src python3 -m magnesium_flux_accum.cli serve --host 127.0.0.1 --port 8000
```

## 系统架构与模块边界

核心包位于 `src/magnesium_flux_accum/`，采用严格单向依赖（DAG）划分 7 个独立业务子包，每个子包仅暴露 `__init__.py`、`dto.py` 与 `facade.py` 公共契约，顶层由 `coordinator.py`、`cli.py` 与 `http_api.py` 编排：

1. `crucible_tap_intake`：坩埚出镁取样分片接入、因果时间窗水位线截断、清炉/空坩埚/坏点掩码隔离与规范键排序。
2. `smelt_epoch_db`：基于 SQLite WAL 的精炼规则代际持久化（`smelt_epochs`、`tap_commits`、`commit_shards`、`hearth_snapshots`），提供 `BEGIN IMMEDIATE` 乐观锁、幂等提交去重、逐批分片归档、撤回登记与原子版本回滚。
3. `dross_assay_scaler`：高基线炉温与熔剂化验指标锚点中心化缩放，处理零方差与空有效炉次保护。
4. `oxide_burst_gate`：氧化夹杂突增漂移监测、极端异常得分防上下溢归一权重计算以及离群保温炉膛隔离。
5. `hearth_shard_merge`：基于 `decimal.Decimal` 24 位高精度定点上下文的多炉膛分片归约、跨切分等价合并与迟到炉次精确撤回。
6. `refining_grad_step`：精炼剂投料比例微批梯度累积、梯度范数限幅、衰减率调度以及规则代际切换时的状态隔离重置。
7. `alloy_equiv_probe`：逐条/微批/合批/乱序/多炉膛分片五态等价对拍器，以及基于 `tracemalloc` 的线性内存与吞吐基线探针。

## HTTP 服务接口

服务内置标准库 `ThreadingHTTPServer`，路由前缀为 `/api/v1/smelting/`：

- `GET /healthz`：健康检查与当前激活精炼规则代际状态。
- `GET /routes`：返回服务全部注册路由清单。
- `POST /api/v1/smelting/taps`：提交一批坩埚出镁精炼取样（支持 `commit_key` 幂等重放、水位线与规则代际校验），返回缩放统计、炉膛归约摘要、梯度更新及氧化夹杂裁决。
- `POST /api/v1/smelting/retract`：撤回已提交批次。当班窗口（默认最近 128 批）内撤回立即生效，汇总/配比/快照与剔除该批后的整批重算一致；隔班旧批撤回登记即时持久、数值延后至下一班次边界压实或服务重启恢复时生效；重试撤回幂等，不重复扣减。
- `GET /api/v1/smelting/state`：查询当前激活精炼规则版本、累积梯度向量、有效出镁计数、炉膛快照与最新水位线。
- `GET /api/v1/smelting/audit`：查询精炼代际变更记录、已提交批次、撤回登记与离群炉膛隔离审计。
- `POST /api/v1/smelting/rollback`：按目标规则版本号与期望乐观锁版本执行精炼规则原子回滚，并触发下游梯度累积器状态隔离。

## 二期演进预留

当前 v1 版本已完整覆盖单代际确定性对齐与撤回回滚，并在文档与契约层为后续迭代保留了三个清晰扩展点（详见 `docs/DESIGN.md` 与 `docs/SPEC.md`）：

- 混合动态微批打包对齐（多合金牌号在同一保温炉队列交错打包时的分桶独立归约）。
- 灰度双代际影子回滚隔离（在线精炼规则升级期间并行维护影子累积器以校验漂移）。
- 自适应离群炉膛降权与增量对账快照（按连续夹杂告警窗口动态调整权重衰减并落盘增量校验点）。

## 可选容器部署

如需通过容器方式运行服务，可使用根目录下的 `Dockerfile` 与 `docker-compose.yml`（宿主机端口映射 `18459:8000`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18459/healthz
```
