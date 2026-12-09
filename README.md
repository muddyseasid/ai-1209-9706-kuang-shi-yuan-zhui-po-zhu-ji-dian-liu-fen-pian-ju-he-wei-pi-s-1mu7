> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# cone_crush_align

露天采矿圆锥破碎机闭边排料（CSS）与主机电流微批分片聚合及多机过载预警参数对齐服务。

## 能力概览

- 多机分片遥测的微批切分、探针隔离、双双精度确定性归约与五态数值等价对拍。
- SQLite WAL 参数账本：乐观锁、幂等提交、版本回滚与迟到批次撤回冻结。
- **影子试算 / 金丝雀切换（`shadow_trial`）**：更换给矿尺度或学习步长的候选版本先并行试算、不改动在用参数；正式回执只出在用版，3 倍耗时/内存预算硬门控，按设备依据少见工况覆盖度与资源节省自动决定何时切换，全程不可变审计留痕。详见 [docs/SPEC.md](docs/SPEC.md) 与 [docs/DESIGN.md](docs/DESIGN.md)。

## 运行要求

- Python 3.11+（仅使用标准库，无第三方运行时依赖）
- 数据持久化：SQLite WAL 模式

## 快速验证

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m cone_crush_align.cli demo
PYTHONPATH=src python3 -m cone_crush_align.cli bench --items 1500 --batch-size 50
PYTHONPATH=src python3 -m cone_crush_align.cli fault-replay
PYTHONPATH=src python3 -m cone_crush_align.cli shadow-demo --batches 8 --readings 1000
```

## HTTP 服务启动

```bash
PYTHONPATH=src python3 -m cone_crush_align.cli serve --host 0.0.0.0 --port 8000
```

容器部署：

```bash
docker compose up -d --build
```
