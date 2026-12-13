"""Run local training then evaluate the sole latest checkpoint; record stage status."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fresh-optimizer', action='store_true')
    parser.add_argument('--hours', type=float, default=4.0)
    args = parser.parse_args()
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    for key, folder in (('YOLO_CONFIG_DIR', 'ultralytics'), ('MPLCONFIGDIR', 'matplotlib')):
        path = ROOT / '.runtime' / folder
        path.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(path)
    os.environ['PYTHONUTF8'] = '1'
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000001))
    status = logs / 'status.json'

    def record(stage, **extra):
        status.write_text(json.dumps({'stage': stage, 'time': datetime.now().isoformat(),
                                      **extra}, indent=2), encoding='utf-8')

    checkpoint = ROOT / 'runs/detect/yolo11s-person-1280/weights/last.pt'
    training_args = ['train.py', '--device', '0', '--batch', '2']
    if args.fresh_optimizer:
        training_args += ['--fresh-optimizer', '--hours', str(args.hours)]
    elif checkpoint.exists():
        training_args += ['--resume', str(checkpoint)]
    stages = [
        ('training', training_args),
        ('evaluation', ['evaluate.py', '--weights',
                        'runs/detect/yolo11s-person-1280/weights/last.pt',
                        '--device', '0', '--batch', '1', '--workers', '0',
                        '--name', 'latest-validation', '--metrics-output',
                        'logs/latest-metrics.json']),
        ('baseline', ['evaluate.py', '--weights', 'weights/yolo11s.pt',
                      '--device', '0', '--batch', '1', '--workers', '0',
                      '--classes', '0', '--name', 'pretrained-person-baseline',
                      '--metrics-output', 'logs/baseline-metrics.json']),
    ]
    for stage, arguments in stages:
        record(stage, supervisor_pid=os.getpid())
        with (logs / f'{stage}.log').open('w', encoding='utf-8') as stream:
            result = subprocess.run([sys.executable, '-u', *arguments], cwd=ROOT,
                                    stdout=stream, stderr=subprocess.STDOUT, check=False)
        if result.returncode:
            record('failed', failed_stage=stage, returncode=result.returncode)
            raise SystemExit(result.returncode)
    record('complete', checkpoint=str(ROOT / 'runs/detect/yolo11s-person-1280/weights/last.pt'),
           latest=json.loads((logs / 'latest-metrics.json').read_text()),
           baseline=json.loads((logs / 'baseline-metrics.json').read_text()))


if __name__ == '__main__':
    main()
