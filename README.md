# Emergency-UAV-Agent

三机搜救的 Windows 启动方式见 [三机任务](docs/fleet-mission.md)。地面救援路线见 [规划与回放](docs/ground-rescue.md)，实验结果见 [地形表示对比](docs/terrain-representations.md)。

基于 ESARBench 的无人机应急搜救仿真平台。无人机从官方起点飞往模拟报警区，采集 RGB-D、检测人员并估计三维位置。搜索结束后，网页可在正射底图上回放航迹，查看人员位置、对应照片和复核状态。

人员检测使用可见光 RGB，深度用于空间定位。所有任务统一在 12:00 启动，普通任务保留官方天气，并在任务记录中保留原始时间。自举在三地图全图有效范围内分层随机布置单人，优先学习森林等困难环境，保持白天晴天，从第一次真实检测后的状态开始核实；RESET 恢复该首检状态，详见 [近场自举](docs/primitive-nearfield-bootstrap.md)。

## 安装和部署

当前默认人物检测器为本地 VisDrone 微调的 YOLO11s（1280 输入，person 单类），部署权重位于 `.external/models/yolo11s-visdrone-person.onnx`。网页机队、自举和 `run_rescue` 均使用此模型；新检测候选不经过旧姿态模型过滤，身份复核仍由现有流程处理。机队命令可用 `--detector pose` 显式对照旧模型。导出及迁移见 [Windows 部署指南](docs/deployment-windows.md)。

首次在另一台电脑使用，请从 [Windows 逐步部署指南](docs/deployment-windows.md) 开始。该指南包含从 GitHub 克隆、创建 Conda 环境、获取官方资源、运行仿真和打开网页的 CMD 命令。

完成首次部署后，单开一个 CMD 或 Anaconda Prompt，在仓库根目录手动启动 FastAPI 后端。前端开发服务只转发 API 请求，后端由这个窗口单独运行。

```cmd
conda activate emergency-uav-agent
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

打开 [搜救回放](http://127.0.0.1:8000/)，点击「启动新任务」卡片里的「选择地图和任务」即可启动机队。也可以在另一个已激活同一 Conda 环境的 CMD 窗口运行任务脚本。

[原语自举控制台](http://127.0.0.1:8000/bootstrap) 支持选择 DeepSeek 官网或 OpenRouter API 服务及模型、设置时长、选择多个白天单人场景轮流自举，通过 UE 独立外部相机观察无人机，并监控原语、核实帧和记忆草稿。OpenRouter 密钥读取后端环境变量 `OPENROUTER_API_KEY`。更新后的构建与操作见 [网页自举](docs/bootstrap-web.md)。

对从当前网页服务启动的机队任务，可以在任务选择栏点击「暂停任务」。暂停会结束本次仿真并保留已经采集的观测；如需再执行，请启动新任务。点击「删除任务」并确认会永久删除任务和观测。删除正在启动或运行的任务时，网页会先停止自己启动的仿真。

```cmd
python -m scripts.run_rescue --task-id 290
```

默认使用本地规则做规划。需要用 DeepSeek 规划时，在 CMD 环境中配置 `DeepseekApikey`，并给运行命令加 `--deepseek`。

## 工程结构

原语视觉复核和知识库自举的实现、运行方式与验收边界见 [原语改造实施说明](docs/primitive-implementation.md)。原有任务入口继续默认使用覆盖搜索；原语模式须显式启用。

当前默认使用 [原语 v2](docs/primitive-v2-action-table.md)：六种飞行/新图采集动作、身份更新及探索 RESET；辅助观察与身份确认取证分开，完整回合历史和所有实拍图像累积进入后续请求。确认机位距离与夹角只作为规划建议，不再拒绝拍摄或身份更新；自举首检统一采用 0.4 置信度门槛。v1 仅用于旧轨迹和显式兼容入口。

| 路径 | 内容 |
| --- | --- |
| `backend/` | FastAPI、规划、人员识别、定位与仿真接口 |
| `frontend/` | React + JavaScript 回放界面，使用 Vite 构建 |
| `configs/` | 模拟报警范围与预计人数 |
| `scripts/` | 场景验收、人员搜救、正射采集与复查 |
| `tests/` | 坐标、规划、匹配与结果数据测试 |
| `.external/` | 本机下载的官方源码、场景与模型权重 |
| `data/` | 仿真生成的地图、RGB-D 与任务记录 |

GitHub 仓库提供源码、配置、测试和文档。场景、权重、观测、构建产物、环境与凭据存放在本机。

- [P0 环境安装及复现](docs/esar-p0.md)
- [P1 正射底图、人员检测和本地 LLM 搜索](docs/esar-p1.md)
- [三地图接警搜救、结果回放及复查](docs/esar-dispatch.md)

本项目依赖 [ESARBench](https://github.com/4amGodvzx/ESAR)、[AirSim-Colosseum](https://github.com/CodexLabsLLC/Colosseum) 和 [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX)。第三方资源保留其上游许可。
