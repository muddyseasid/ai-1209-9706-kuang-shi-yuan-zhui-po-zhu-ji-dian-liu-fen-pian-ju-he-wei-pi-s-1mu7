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
- `shadow-demo [--batches N] [--readings M]`：多台圆锥破影子试算/金丝雀切换演练，覆盖自动晋升、3 倍预算拒绝保留旧版、罕见工况覆盖不足保留旧版三种结局及完整审计证据。
- `serve --host <H> --port <P> [--db <PATH>]`：启动内置标准库 HTTP 服务。

## HTTP API 契约

- `GET /healthz`：健康检查，返回 `200` 与当前服务及账本状态摘要。
- `GET /routes`：返回全部已注册路由与方法说明。
- `GET /api/v1/crusher/state`：查询当前策略版本、尺度版本、乐观锁修订号、模型参数及冻结/已提交批次计数。
- `POST /api/v1/crusher/batches`：提交遥测批次并执行分片微批对齐与提交；支持 `expected_revision`、`policy_version`、`scale_version` 校验，冲突返回 `409`，非法输入返回 `400`。
- `POST /api/v1/crusher/policies/rollback`：执行版本回滚或迟到批次撤回并冻结受影响批次，冲突返回 `409`。
- `GET /api/v1/crusher/audit`：查询提交账本、检查点快照与审计事件流水。
- 未定义路由统一返回 `404`。

## 影子试算 / 金丝雀切换 API（`shadow_trial` 子系统）

候选版本（更换给矿特征尺度或模型学习步长）先在影子车道并行试算，绝不改动在用参数；试算结果决定哪一版出具正式回执，系统按设备自动决定何时切换。

- `POST /api/v1/crusher/shadow/register`：为某台圆锥破登记影子试算能力，绑定当前在用版本。入参 `crusher_id`。
- `POST /api/v1/crusher/shadow/trials`：登记并启动一个候选版本试算。入参 `crusher_id`、`candidate_version`、`base_version`、`learning_rate`、`lr_decay`、`ewma_alpha`、`l2_penalty`、`max_grad_norm`、`min_scale_floor`、`scale_multipliers`（4 个特征尺度系数）、`description`。`base_version` 与在用版不符或重复登记返回 `409`，非法超参返回 `400`。
- `POST /api/v1/crusher/shadow/batches`：对同一批读数双算在用版（ACTIVE）与候选版（SHADOW）。入参 `crusher_id`、`candidate_version`、`batch_id`、`readings`、`auto_schedule`。
  - 回执 `receipt.official_branch` 恒为 `ACTIVE`，正式过载参数只取自在用分支，直到晋升完成；`shadow_branch` 仅作证据。
  - 同一 `batch_id` 首次提交即钉选版本（pin）；换版重提返回 `409`，保证切换后乱序/分批与同版整批一致。
  - `resource` 给出双算/单版的耗时与 `tracemalloc` 峰值比；`budget` 为 3 倍预算平滑裁决，持续超限即拒绝候选并保留旧版。
  - `jump` 为两版过载参数（权重/偏置/特征尺度）跳变量；`rare_tags` 为本批观察到的少见工况。
  - `decision` 为金丝雀调度结论：`PROMOTE` / `WAIT` / `RETAIN` / `REJECT`。
- `GET /api/v1/crusher/shadow/trials[?crusher_id=...&candidate_version=...]`：列出试算状态、罕见工况覆盖度、预算与跳变；带 `candidate_version` 时返回含逐批回执的详情。
- `POST /api/v1/crusher/shadow/promote`：手动晋升已通过硬门控的候选；被预算/质量拒绝者返回 `409`。
- `POST /api/v1/crusher/shadow/abort`：终止试算并保留在用版本。
- `GET /api/v1/crusher/shadow/audit[?crusher_id=...&limit=N]`：返回不可变审计事件流（登记、双算、预算超限、自动晋升/拒绝/保留、手动晋升、版本钉选冲突），作为每次接管的可查依据。

### 调度与预算规则

- 预算守卫：千条量级读数双算，平滑后的耗时比或峰值内存比超过单版 3 倍即拒绝候选、保留旧版；首个样本为预热不触发，单个离群点由 EWMA 吸收。
- 金丝雀调度：在「多等几批以覆盖少见工况」与「早切换以停止双算省资源」之间，按覆盖度、资源节省、损失质量加权打分，逐设备独立决策；覆盖度达标且满足最小证据批数则晋升，窗口耗尽仍不达标则保留旧版。
