# 接口与数据契约规范

## 遥测样本结构

每条圆锥破遥测样本包含：
- `crusher_id` (str): 破碎机设备编号（如 `CRUSHER-01`）
- `shard_id` (str): 采矿工位/采集分片标识
- `sample_key` (str): 跨分片全局确定性排序键
- `event_ts_ms` (int): 采集时间戳（毫秒）
- `css_mm` (float): 闭边排料口尺寸（mm）
- `motor_amps` (float): 主机工作电流（A）
- `hydro_mpa` (float): 液压系统压力（MPa）
- `feed_tph` (float): 给矿瞬时流量（t/h）
- `overload_label` (float): 过载风险标签（0.0 ~ 1.0）
- `sample_weight` (float): 样本权重（> 0.0）
- `is_padded` (bool): 是否为微批补齐填充槽位

## CLI 子命令

入口：`python3 -m cone_crush_align.cli`
- `demo`：运行标准多台圆锥破微批对齐主流程并输出诊断 JSON。
- `bench --items <N> --batch-size <B>`：运行线性吞吐、P95 时延与 `tracemalloc` 峰值内存基准。
- `fault-replay`（别名 `fuzz`）：回放大偏移抵消、零方差保护、填充隔离、未来时间窗拦截、五态等价、过铁降权与回滚撤回冻结场景。
- `serve --host <H> --port <P> [--db <PATH>]`：启动内置标准库 HTTP 服务。

## HTTP API 契约

- `GET /healthz`：健康检查，返回 `200` 与当前服务及账本状态摘要。
- `GET /routes`：返回全部已注册路由与方法说明。
- `GET /api/v1/crusher/state`：查询当前策略版本、尺度版本、乐观锁修订号、模型参数及冻结/已提交批次计数。
- `POST /api/v1/crusher/batches`：提交遥测批次并执行分片微批对齐与提交；支持 `expected_revision`、`policy_version`、`scale_version` 校验，冲突返回 `409`，非法输入返回 `400`。
- `POST /api/v1/crusher/policies/rollback`：执行版本回滚或迟到批次撤回并冻结受影响批次，冲突返回 `409`。
- `GET /api/v1/crusher/audit`：查询提交账本、检查点快照与审计事件流水。
- 未定义路由统一返回 `404`。
