"""Fine-tune or resume YOLO; all defaults are relative to this project."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


def main():
    runtime = ROOT / '.runtime'
    for key, folder in (('YOLO_CONFIG_DIR', 'ultralytics'), ('MPLCONFIGDIR', 'matplotlib')):
        destination = runtime / folder
        destination.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(key, str(destination))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/train.yaml')
    parser.add_argument('--model', help='Existing pretrained .pt path')
    parser.add_argument('--device')
    parser.add_argument('--batch', type=int)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--imgsz', type=int)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--name')
    parser.add_argument('--fresh-optimizer', action='store_true', help='Keep latest weights, reset optimizer and warmup')
    parser.add_argument('--hours', type=float)
    parser.add_argument('--resume', type=Path, help='Resume interrupted last.pt with saved settings')
    parser.add_argument('--smoke', action='store_true', help='1 epoch, 2%% train data, full val')
    args = parser.parse_args()
    from ultralytics import YOLO

    from latest_trainer import LatestOnlyTrainer

    if args.resume:
        if args.fresh_optimizer:
            parser.error('--resume and --fresh-optimizer are mutually exclusive')
        overrides = [args.model, args.epochs, args.imgsz, args.workers,
                     args.name, args.smoke]
        if any(value is not None and value is not False for value in overrides):
            parser.error('--resume accepts optional --device and --batch; uses other saved settings')
        checkpoint = args.resume.resolve()
        if not checkpoint.is_file():
            parser.error(f'Missing checkpoint: {checkpoint}')
        resume_options = {'device': args.device} if args.device else {}
        if args.batch is not None:
            resume_options['batch'] = args.batch
        YOLO(str(checkpoint)).train(trainer=LatestOnlyTrainer, resume=True, **resume_options)
        return
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    if args.hours is not None:
        config['time'] = args.hours
    for key in ('model', 'device', 'batch', 'epochs', 'imgsz', 'workers', 'name'):
        value = getattr(args, key)
        if value is not None:
            config[key] = value
    for key in ('model', 'data', 'project'):
        value = Path(config[key]).expanduser()
        config[key] = str(value if value.is_absolute() else ROOT / value)
    for key in ('model', 'data'):
        if not Path(config[key]).is_file():
            parser.error(f'Missing {key}: {config[key]}; see README.md setup steps')
    if args.smoke:
        config.update(epochs=1, fraction=0.02, patience=0, close_mosaic=0,
                      name=config['name'] + '-smoke')
    existing = Path(config['project']) / config['name'] / 'weights/last.pt'
    if args.fresh_optimizer:
        if not existing.exists():
            parser.error('No latest checkpoint to initialize from')
        config['model'] = str(existing)
    elif existing.exists():
        parser.error(f'Checkpoint exists: {existing}; use --resume to continue it')
    print(json.dumps(config, indent=2))
    model = YOLO(config.pop('model'))
    model.train(trainer=LatestOnlyTrainer, **config)
    destination = Path(model.trainer.save_dir)
    freeze = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)
    (destination / 'environment-freeze.txt').write_text(freeze, encoding='utf-8')
    print(f'Latest checkpoint (validation/export/resume): {destination / "weights/last.pt"}')


if __name__ == '__main__':
    main()
