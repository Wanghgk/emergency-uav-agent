"""Apply the user's time budget to the already running local training job."""

import ctypes
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent


def main():
    logs = ROOT / 'logs'
    status_path = logs / 'status.json'
    initial = json.loads(status_path.read_text(encoding='utf-8'))
    if initial['stage'] != 'training':
        raise RuntimeError(f'Expected active training, got {initial["stage"]}')
    supervisor = psutil.Process(initial['supervisor_pid'])
    children = [p for p in supervisor.children()
                if any(Path(arg).name == 'train.py' for arg in p.cmdline())]
    if len(children) != 1:
        raise RuntimeError('Could not uniquely identify the authorized training process')
    training = children[0]
    started = datetime.fromisoformat(initial['time'])
    deadline = started + timedelta(hours=4)
    boundary = deadline - timedelta(minutes=20)
    checkpoint = ROOT / 'runs/detect/yolo11s-person-1280/weights/last.pt'
    budget = {'started': started.isoformat(), 'deadline': deadline.isoformat(),
              'stop_after_checkpoint_from': boundary.isoformat(), 'hours': 4,
              'training_pid': training.pid, 'supervisor_pid': supervisor.pid}
    (logs / 'budget.json').write_text(json.dumps(budget, indent=2), encoding='utf-8')
    for key, folder in (('YOLO_CONFIG_DIR', 'ultralytics'), ('MPLCONFIGDIR', 'matplotlib')):
        os.environ[key] = str(ROOT / '.runtime' / folder)
    os.environ['PYTHONUTF8'] = '1'
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    keep_awake = ctypes.windll.kernel32.SetThreadExecutionState
    keep_awake.argtypes = [ctypes.c_uint]
    keep_awake.restype = ctypes.c_uint
    keep_awake(0x80000001)

    def record(stage, **extra):
        status_path.write_text(json.dumps({'stage': stage, 'time': datetime.now().isoformat(),
                                           'budget': budget, **extra}, indent=2), encoding='utf-8')

    try:
        print(json.dumps(budget), flush=True)
        reason = 'training_completed'
        while training.is_running():
            saved_at = datetime.fromtimestamp(checkpoint.stat().st_mtime) if checkpoint.exists() else None
            now = datetime.now()
            if now >= deadline or (saved_at and saved_at >= boundary):
                reason = 'four_hour_budget'
                # Stop only our identified child, preserving its most recent atomic save.
                training.terminate()
                training.wait(timeout=60)
                break
            time.sleep(30)
        # The original supervisor reports the controlled interruption and exits.
        # Do not race it for GPU or for status.json ownership.
        supervisor.wait(timeout=120)
        if not checkpoint.exists():
            raise RuntimeError('No completed checkpoint to evaluate')
        import torch

        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        epoch = state['epoch'] + 1
        del state
        for stage, weights, extra in (
            ('evaluation', checkpoint, []),
            ('baseline', ROOT / 'weights/yolo11s.pt', ['--classes', '0']),
        ):
            record(stage, completed_epochs=epoch, stop_reason=reason)
            with (logs / f'{stage}.log').open('w', encoding='utf-8') as stream:
                subprocess.run([sys.executable, '-u', 'evaluate.py', '--weights', str(weights),
                                '--device', '0', '--batch', '1', '--workers', '0',
                                '--name', f'{stage}-four-hour', '--metrics-output',
                                str(logs / f'{stage}-metrics.json'), *extra], cwd=ROOT,
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
        record('complete', completed_epochs=epoch, stop_reason=reason, checkpoint=str(checkpoint),
               latest=json.loads((logs / 'evaluation-metrics.json').read_text()),
               baseline=json.loads((logs / 'baseline-metrics.json').read_text()))
    except Exception as exc:
        record('failed', error=str(exc))
        raise
    finally:
        keep_awake(0x80000000)


if __name__ == '__main__':
    main()
