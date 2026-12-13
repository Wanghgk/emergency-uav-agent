# 原语系统验收与夜间探索准备

本文记录首轮验收。固定两回合命令已由[持续自举、RESET 和实时记忆](primitive-bootstrap-adaptive.md)中的新命令替代，旧 `--trials` 参数不再使用。

日期：2026-11-25。本次完成进入受预算探索前的功能验收与准备，未启动自举批次，未发布正式记忆。

## 真实场景验收

使用官方罗布泊任务 290。验收初始化位置来自历史观测 `bbe46891f5904b9198115ceee9212e0c` 的无人机位姿，不读取官方目标/线索坐标。初始化完成后，所有观察动作使用真实飞行和相机 RPC。

| 项目 | 结果与证据 |
| --- | --- |
| 实际候选触发 | 新采集图像上由 pose 检测器产生两个真实候选；不是人为给定图像区域 |
| DeepSeek 单帧复核 | 从单帧开始自主选择 AIM_CAMERA，获取新图后 UPDATE_CANDIDATE；具备多帧姿态支持后确认，运行时自动 RESUME_SEARCH |
| 九原语执行 | OBSERVE、REQUEST_EVIDENCE、RECHECK_REGION、AIM_CAMERA、SCAN_LOCAL_REGION、MOVE_TO_VIEWPOINT、SET_IMAGING、UPDATE_CANDIDATE、RESUME_SEARCH 均成功 |
| 几何 | NED 水平侧移 3 米；FOV 调至 80 度后跨视角 1345 个深度样本，中位残差约 0.050 米 |
| 其他飞机继续工作 | Drone0 复核时 Scout2 实际飞行约 8.05 米；Relay 保持高度目标 |
| 三机正式入口 | 两侦察机、一通导机，两航点任务 completed，无 aircraft_errors；58 帧，5 次固定流程复核，通导机完成中继移动 |
| 软件检查 | Ruff、全量 pytest 180 项、最终定向回归 38 项通过；差异空白检查通过 |

详细本地记录：

- `data/primitive-runs/acceptance-47cd8b9f070a4041942175821dc237ee/acceptance.json`
- `data/primitive-runs/acceptance-6970fa788f494a4d9273111186d29162/acceptance.json`
- `data/missions/5d1997c9e3954533a7dc4da506569778.json`

上述记录证明指定场景下的执行能力与闭环。确认策略、定位质量与识别收益仍需独立验证集评价，不能从单个成功案例推断召回率。

## 本次修复

1. 确认/排除终结后立即恢复搜索；阻止同一旧图上的重复决策执行，避免重复确认和重复移动。
2. 二维候选在同车、相机几何一致、位移很小且时间邻近时保守关联；跨视角未知关联仍保留不确定性。
3. 提供独立图像审核证据入口；没有姿态支持或独立审核时，漏检不能自动变为非人结论。
4. 扫描中断保留已覆盖与未执行角度；原语记录候选快照，回传证据上下文限长。
5. 每机使用自己的规划提供方，复核事件不再误记为采图故障；只在公开报警区内消耗复核预算，优先处理有位置或姿态支持的候选。
6. 探索程序改为多机、完整一轮覆盖，支持显式复核预算、逐任务日志、任务/会话超时和断点续跑。
7. 按官方地图与 snapshot 检查数据分组；同场景昼夜任务不能绕过分组检查。
8. 每个候选单独提炼任务卡，保留当前参数绑定说明、采样参数提示、失败分支与来源哈希；任务卡 ID 可重复生成，恢复时不重复写卡。
9. 会话绑定配置、报警范围、代码、检测权重和规划模型设置。配置变化须另起会话，避免混合实验条件。

## 夜间配置

配置：`configs/primitive-bootstrap.json`。

- 探索：28 / 鳌太线 snapshot 2、280 / 罗布泊 snapshot 28、370 / K2 snapshot 37，各两回合，共六次任务。
- 保留验证：290 / 罗布泊 snapshot 29。
- 保留测试：270 / 罗布泊 snapshot 27、360 / K2 snapshot 36；本次未运行这些测试场景。
- 每任务两架侦察机、一架通导机，16 米覆盖间距，完整一轮，不限制为前几个航点。
- 每侦察机最多调查四个候选，每候选最多五轮、120 秒；六次任务合计最多 240 个复核决策轮。HTTP 重试可能增加实际请求次数。
- 开放已验收的相机指向、有限扫描和短程移动；动态 FOV 在夜间配置中仍关闭，避免三个地图同时改变成像条件。
- 单任务最多一小时，单次批处理最多六小时。范围和预算是首批探索设置，尚未做效果最优性标定。
- 报警区域是公开的模拟接警区域，不是官方答案。不同官方场景可能没有检出，程序会记录 `no_candidates` 或 `no_usable_traces`。

预检查已通过，未调用 API，也未启动场景。运行时复用 `DeepseekApikey`，不需要新密钥。

## CMD 启动

在本机 CMD 中执行以下两行，直接使用已经验收的项目 Conda 环境解释器：

```cmd
cd /d E:\study_space\simudemo
D:\anaconda3\envs\emergency-uav-agent\python.exe -u -m scripts.bootstrap_primitive_memory explore configs/primitive-bootstrap.json --planner deepseek --trials 2 --session primitive-night-v1
```

启动前关闭自己正在运行的 UE5 仿真任务，避免占用 AirSim 41451 端口；避免电脑在任务运行期间休眠。程序不会替你关闭已有仿真，也不会自动调整 Windows 电源设置。

可以再次使用同一命令恢复，已完成任务会跳过。失败任务默认保留记录且不重跑；需要重试时，在同一命令后加 `--retry-failed`。被中断的旧动作不会直接重放；需要重试的回合会使用新的 run_id 重新启动场景。代码、配置、模型设置或权重发生变化时使用新的 `--session` 名称。

仅检查配置、完全不启动探索时，在命令后加 `--dry-run`。

## 明早查看

- 总进度与任务状态：`data/bootstrap-sessions/primitive-night-v1/session.json`
- 每次任务完整日志：同目录下 `<run_id>.log`
- 参数化任务卡草稿：`data/memory-drafts/<memory_id>.json`
- 本批次全局规则假设：`data/bootstrap-sessions/primitive-night-v1/global-rule-drafts.json`
- 原始命令、结果、候选快照：`data/primitive-runs/<run_id>/<vehicle>/`
- 仿真任务与图像：`data/missions/`、`data/observations/`

没有可用轨迹时不会捏造卡片。所有产物仍为 draft；后续须完成图像独立审核、不同验证组重放和全局规则有/无对照，才能发布正式任务知识库与全局知识库。跨机候选融合、完整通信队列和自动跨视角二维关联尚未实现，不影响本批次记录探索轨迹，但需要在正式效果实验中单独处理。
