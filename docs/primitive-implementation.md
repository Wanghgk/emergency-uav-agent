# 原语改造实施与验收

持续自举、探索专用 RESET、实时工作记忆和最新启动命令见 [持续自举说明](primitive-bootstrap-adaptive.md)。该说明替代固定回合批处理用法。

最新的真实候选、主动观察、多机验收结果，以及可直接运行的夜间探索命令见 [2026-11-25 验收记录](primitive-acceptance-2026-11-25.md)。该记录补充并更新下文的初次验收边界。

当前默认自举改为 [白天单人近场复核](primitive-nearfield-bootstrap.md)，从真实首检状态开始并按首检快照复位。历史覆盖搜索自举入口和数据结论不代表当前初始化流程。

依据：`primitive-vlm-refactor-plan.md`；`Harness_VLA.pdf` 第 2.1–2.3 节及附录 A/E。基线为 `66e1ff8`。

## 要完成的任务

1. 保持九个固定原语；每次视觉规划只派发一个命令，执行反馈后再规划。检测、定位、归档仍为默认流水线。
2. 保留无深度、弱提议和单帧候选。身份与位置分别记录，同图复检不能增加物理帧数，未检出不能自动否定人物。
3. 原语运行时负责校验、控制权、幂等、时效、预算、日志和搜索恢复。运动由真实 AirSim 控制执行，不能用瞬移代替。
4. 真实图像以 image_url 数据发送到独立 VLM 接口，原有文本规划继续可用。
5. 从探索轨迹生成参数化任务卡草稿，独立验证后发布任务知识库；跨任务归纳全局规则，保留支持案例和反例。冻结、校验和回滚版本，测试轨迹不能晋升记忆。

## 工程边界

- 新模块按方案拆分，`run_fleet` 显式选择原语模式；复核在本机航点边界接管，其他飞机继续工作。
- P0 先验证静态闭环，再开放 P1；动态成像只声明已实现的 FOV 子能力，默认关闭，曝光/对焦/分辨率切换明确 unsupported。
- NED 坐标为地图参考、米、Z 向下；相对位移绑定参考观测的水平 yaw，up 转换为负 Z。
- 记忆检索不输出原始轨迹中的旧坐标、图像路径或评估标签。任务卡只作为提示先验，不能展开为无反馈动作序列。
- 自举学习是策略记忆积累，不训练模型。验证器须提供独立审核记录；软件流程成功不能替代真人识别成功或系统收益实验。

## 验收

运行 Ruff、pytest、官方任务解析及可用实景验证。记录实现范围与实际验证结果，未验证能力不能称为已通过。正式效果仍需方案 P3 的五组独立对照实验。

## 已实现的接口

| 模块 | 实现 |
| --- | --- |
| `simulation/primitive_runtime.py` | 九原语协议、参数范围与互斥、每机串行、命令幂等、重启未完成识别、预算和状态日志 |
| `cerebellum/primitives.py` | 稳定补拍、相机指向、短程 NED 飞行、角度扫描、FOV 适配、旧图 ROI 复检、证据查询与恢复 |
| `simulation/candidates.py` | UUID、二维候选、弱提议、同图去重、身份/定位分离、保守的证据终结校验 |
| `brain/primitive_planning.py` | 真正的 image_url 视觉消息、单动作闭环、失败反馈、断链/预算退出；固定补拍对照提供方 |
| `brain/memory.py` | 任务卡/全局规则、版本兼容检索、轨迹摘要及失败记录、独立验证门槛、冻结校验和回滚 |
| `bootstrap_primitive_memory.py` | 顺序探索回合、轨迹提炼草稿、重复组合规则假设、任务卡验证、审核包发布 |
| `evaluate_primitive_review.py` | 独立标注下的候选身份及位置评价；不进入在线大脑 |

## 运行

在项目 Conda 环境、仓库根目录执行：

```cmd
python -m scripts.run_fleet --task-id 290 --primitive-review fixed
python -m scripts.verify_esar --primitives
```

`fixed` 是补拍后恢复的固定对照，不调用模型，不自动确认人物。`deepseek` 模式复用既有的 `DeepseekApikey`，使用官方 `https://api.deepseek.com` 和 `ESAR_DEEPSEEK_MODEL`（默认 `deepseek-flash`）。该模型支持图像输入，见 [官方视觉接口](https://api-docs.deepseek.com/guides/vision/)。无需另外设置 `ESAR_LLM_*`。

通用 `vlm` 模式仍使用 `ESAR_LLM_BASE_URL`、`ESAR_LLM_MODEL`、`ESAR_LLM_API_KEY`。加 `--deepseek` 时，宏观规划使用 DeepSeek，且 `--primitive-review vlm` 也复用 DeepSeek；原语模式显式指定 `deepseek` 时，无论通用接口如何配置都使用原有 DeepSeek 凭据。视觉输出预算独立使用 `ESAR_VLM_MAX_TOKENS`，默认 1200，为结构化原语输出留足空间。

```cmd
python -m scripts.run_fleet --task-id 290 --deepseek --primitive-review deepseek
python -m scripts.verify_esar --primitive-vlm deepseek
```

每机每次任务最多调查三个候选，每次最多四轮、90 秒、700000 字节内容预算。上述值为初始工程限额，未经过效果标定。复核在飞行 worker 的动作边界接管，以每机 sensor lock 暂停周期采样；其余飞机继续运行。短程移动/指向/扫描须显式加 `--primitive-motion`。实验性 FOV 须额外加 `--primitive-imaging`；运行前后必须核对内参与深度几何，默认禁用。曝光、对焦和动态分辨率没有实现，协议不接受这些参数。

结果位于 `data/missions`、`data/observations`、`data/primitive-runs/<run>/<vehicle>`。日志区分旧图分析与新物理观测。模型日志记录编码图像字节、内容字节和实际 JSON 请求体字节；这些不是无线网络包级流量。当前链路仍为原有连通模型，没有实现真实带宽/延迟排队，不据此宣称节省空地流量。

## 自举与两类知识库

准备本地 manifest（例如 `data/bootstrap-cases.json`），其 `runs` 中每条包含 `task_id`、`group_id`、`split`、`tags`、`compatibility`。探索调用还可指定 `points_per_scout`；从现有轨迹提炼时另提供 `run_id`、`trace_directory`。

```json
{
  "runs": [{
    "task_id": 290,
    "group_id": "lopnur-snapshot29",
    "split": "exploration",
    "tags": ["single_hit", "small_target"],
    "compatibility": {
      "primitive": "1",
      "detector": "YOLO11s Pose ONNX 307d2ad / RT-DETRv2 ONNX 1e28de7"
    },
    "points_per_scout": 4
  }]
}
```

必须按独立场景实例/目标/录像分组，不能把相邻帧或同一场景的昼夜任务当作独立验证。工具检查同组不能跨 split，但实际独立性仍需案例审核。

```cmd
python -m scripts.bootstrap_primitive_memory explore data/bootstrap-cases.json --planner deepseek --session primitive-adaptive-v2
python -m scripts.bootstrap_primitive_memory draft data/bootstrap-existing-traces.json
```

探索会顺序启动官方场景并记录失败。自举只提炼可重绑定的动作骨架和跨组重复组合；草稿不包含旧动作绝对坐标，不等于已成功的识别策略。草稿位于 `data/memory-drafts`；原始坐标只保留在审计轨迹。当前不做 VLM/检测器微调。

使用不同验证组，在真实反馈闭环中重放任务卡：

```cmd
python -m scripts.run_fleet --task-id 28 --primitive-review deepseek --data-split validation --case-group aotai-independent-case --validation-card data/memory-drafts/CARD.json
python -m scripts.bootstrap_primitive_memory validate data/memory-drafts/CARD.json data/missions/RUN.json data/reviews/RUN-labels.json --reviewer human-audit
```

独立标注文件含 `candidates` 列表，每项为 `candidate_id`、`is_person` 和可选的 `ned_m`。标注不送入规划器。验证器要求实际重放记录包含该任务卡 ID；审核记录保存报告和标注哈希。出现误确认、误排、未标注或 unresolved 不记作成功重放。该评价是候选级审核，不能当成整场景召回率。

至少两个不同验证组成功后，整理发布包：`task_cards` 为审核后的任务卡对象，`global_rules` 为审核后的全局规则对象。规则包含 `rule_id`、`conditions`、`advice`、至少两张不同探索组来源的 `support_cards`、独立 `verifications` 和 `counterexamples`。发布前删除草稿的 `status` 字段；全局规则的验证需要额外进行有/无规则对照，不能仅因组合重复就判定有效。每条验证记录含 `run_id`、`group_id`、`split: validation`、`reviewer`、`evidence_ref`、`independent: true`、`passed`。

```cmd
python -m scripts.bootstrap_primitive_memory publish data/reviewed-memory-package.json --version v1
python -m scripts.run_fleet --task-id 370 --primitive-review deepseek --memory-version v1
python -m scripts.bootstrap_primitive_memory select v1
```

发布目录不可覆盖，校验不匹配拒绝检索。部署使用显式版本；新增经验只进入下一版本草稿。`select` 更改离线默认版本指针，可用于回滚；正在执行且指定版本的任务不受影响。代码可以检查审核记录格式和分组，不能代替审核者核实来源真实性。

## 本次验证与剩余边界

- Ruff 通过，全量回归 169 项通过；最终变更再做 20 项原语定向回归。
- 前端 Vite 构建通过。
- 官方 290 实景 RGB-D、坐标、真实飞行和重放通过；五个 P0 原语在真实图像诊断区域依次执行通过。诊断区域不宣称为人物。
- 单机单航点原语模式完成，采集 22 帧，无候选，因此该次任务没有触发实际候选复核，不作为识别效果证据。
- 2026-11-25 已复用既有 DeepSeek 凭据完成真实仿真图像的在线诊断：最初两轮命令未通过协议校验，补充动作参数约束后，最后一轮返回合法原语、执行成功并恢复 SEARCHING。诊断日志保留在 `data/primitive-runs/acceptance-*`。这是接口与控制闭环验收，不是人物识别质量或多步策略收益证明；没有据此发布正式知识库。
- P1 运动/成像适配尚未完成系统性实景验收。短程地形检查不等于完整避障；RPC 自身超时仍可能使软截止时间略有超出。
- 暂未实现跨机候选融合、无定位候选的跨帧自动关联、完整通信队列、任务中途进程重启后的自动航路恢复、P3 五组效果实验。运行中保留下一未完成路段，进程重启则拒绝重复执行不确定的旧动作，需核对实际状态。
- 身份终结目前要求两帧有独立于 VLM 的姿态支持，阈值待标定；不支持由“未检测到”自动判为非人，缺乏独立否定证据时保留 unresolved。仅有身份确认、位置 coarse/conflicting/unavailable 的候选不进入地面救援路线。

2026-11-26 更新：`RESUME_SEARCH` 仅接受已完成 `confirmed_person` / `rejected_nonperson` 的审查。预算、异常或重复动作退出通过单独资源清理记录，不能生成该原语。自举中成功使用该原语立即结束整个当前场景回合，记录 `review_completed`；未决退出记录 `review_incomplete`，两者均不代表独立验收成功。每次决策显式携带完整核实历史和旧图。自举复核默认要求机位间距至少 10 米；定位有效时还要求目标中心视线夹角至少 20°，未达到则不拍并反馈几何信息，旧帧终结确认也受此门槛约束。`MOVE_TO_VIEWPOINT.orbit_delta_deg` 支持围绕观测目标分段环绕取证。唯一命令 UUID、完整上下文、环绕、几何门槛及外观相似度过滤的后续设计见 [持续自举说明](primitive-bootstrap-adaptive.md)。外观相似度过滤尚未启用。
