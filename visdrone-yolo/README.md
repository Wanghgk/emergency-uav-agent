# VisDrone YOLO：Windows 本地训练

本机 RTX 3060 Laptop（6GB），默认 YOLO11s / 1280 / batch=2 / workers=0 / AMP，训练预算最多 4 小时，上限 200 轮，patience=40。独立 Conda 环境位于本目录的 `.conda`。

## 环境与数据

以下命令在 Windows PowerShell 执行（环境已准备好时不用重复安装）：

```powershell
cd E:\study_space\simudemo\visdrone-yolo
conda create --prefix .\.conda python=3.11 pip -y
conda activate .\.conda
python -m pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-cache-dir -r requirements.txt
python -m pip check
python prepare_windows.py
```

也可以直接使用 `.\.conda\python.exe` 执行脚本。`prepare_windows.py` 解压上一级“数据集”中的 train/val ZIP，使用同盘硬链接引用图片，避免额外复制图片内容。保留原 ZIP 和解压文件；数据、环境、权重不纳入版本控制。若硬链接失败会尝试软链接，两者都失败则报错，不偷偷复制数据集。

原类别 1 pedestrian、2 people 合并为 person=0，保留有效小人物、遮挡人物与背景图；ignore/others/score=0 不生成正样本。标准 YOLO TXT 没有官方 ignore mask，单类评估不是官方十类榜单指标。

初始模型为 `weights/yolo11s.pt`，来自 Ultralytics 官方发布：
https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt
备用官方地址：https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11s.pt

## 正式训练

```powershell
python train.py --device 0
```

唯一训练检查点固定在：

`runs/detect/yolo11s-person-1280/weights/last.pt`

每轮结束覆盖更新，不保存 best.pt、epoch*.pt 或历史检查点。它是最近一次完成保存的轮次，不保证是历史最高分。写入使用临时文件再原子替换，保存瞬间最多需要两份检查点空间，完成后只留一份。保留 EMA、optimizer、epoch 等恢复状态，结束时也不生成额外推理版。初始 weights/yolo11s.pt 是预训练权重，不属于训练历史。

固定运行目录，不自动递增。已有 last.pt 时拒绝新训练，以免误覆盖；请显式恢复：

```powershell
python train.py --resume runs/detect/yolo11s-person-1280/weights/last.pt --device 0
```

恢复沿用检查点内的原训练参数；本次运行在启动后才收到 4 小时预算，因此由 `finish_budget.py` 对指定的现有训练进程限时，接近上限完成整轮保存后停止，再运行最新权重和预训练权重的验证。限时信息在 `logs/budget.json`，阶段与最终对照指标在 `logs/status.json`。该脚本用于接管已有运行，不要同时重复启动。未来新训练直接使用配置的 `time: 4.0`。

后续 batch=2 实测中，直接恢复旧优化器曾出现 NaN。本地续训推荐保留 latest 权重、重建优化器并重新预热（轮次重新计数，继续覆盖同一个 last.pt）：

```powershell
python train.py --fresh-optimizer --batch 2 --device 0 --hours 4
```

`python run_local.py --fresh-optimizer --hours 4` 会依次训练、评估最新权重、评估预训练权重。最新这次运行使用原生 `time=3.9` 限时，已覆盖更新 `logs/budget.json`；没有使用旧的外部限时脚本。训练入口包含 NaN/Inf 损失检查，遇到非有限损失会立即退出并保留上次已完成的检查点。

不启动额外 smoke 实验，以免多出一个运行目录的检查点。配置禁用磁盘图像缓存和训练绘图，指标持续写到同一个 results.csv。检查点策略限制训练过程增长，环境和原始/解压数据仍需固定磁盘空间。

## 评估最新检查点

```powershell
python evaluate.py --weights runs/detect/yolo11s-person-1280/weights/last.pt --device 0 --batch 1 --workers 0 --name latest-validation
```

输出 Precision、Recall、mAP50、mAP50-95，conf=0.001、max_det=1000。评估不生成新模型检查点。VisDrone 城市航拍效果不直接代表 ESAR 森林、山地、倒地人物效果，仍需实际 RGB 独立验收。

显存不足时，尚未开始的实验可指定 --imgsz 960，评估也须匹配；不把不同分辨率的结果混为一个实验。Windows 训练入口已有 main 保护，默认 workers=0。

## Batch 吞吐量测试

```powershell
python benchmark_batch.py --batches 1 2 4 --workers 0
```

固定 1280 输入、同一组 320 张图片（含 32 张人物最密集图像），每组预热 64 张、计时 256 张。执行真实前向、反向与优化器更新，但在保存或验证前结束，不生成任何检查点；通过 SHA-256 确认原 last.pt 未变化。压力子集偏向拥挤画面，不能直接外推整轮耗时。报告位于 `.runtime/batch-benchmark-w0/report.json`。

## 检查

```powershell
python -m ruff check . --exclude .conda
python -m pytest -q
```
