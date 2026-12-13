"""Compare real training throughput on a fixed subset, without saving weights."""

import argparse
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class BenchmarkComplete(Exception):
    pass


def worker(args):
    import torch
    import yaml
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer

    class NoSaveTrainer(DetectionTrainer):
        def save_model(self):
            raise RuntimeError('Benchmark must never save a checkpoint')

    config = yaml.safe_load((ROOT / 'configs/train.yaml').read_text())
    weights = ROOT / 'runs/detect/yolo11s-person-1280/weights/last.pt'
    config.update(data=str(args.output.parent / 'dataset.yaml'), epochs=1, time=None,
                  batch=args.worker, workers=args.workers, warmup_epochs=0.0,
                  project=str(args.output.parent / 'runs'), name=f'b{args.worker}-w{args.workers}',
                  exist_ok=True, save=False, save_period=-1, plots=False, val=False,
                  close_mosaic=0, device='0', cache=False)
    config.pop('model')
    result = {'batch': args.worker, 'workers': args.workers, 'imgsz': config['imgsz'],
              'warmup_images': args.warmup, 'measured_images': args.images}
    seen = 0
    started = None

    def batch_end(trainer):
        nonlocal seen, started
        seen += trainer.batch_size
        if seen == args.warmup:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            result['measurement_start'] = time.time()
        elif seen >= args.warmup + args.images:
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            result.update(status='ok', seconds=seconds, images_per_second=args.images / seconds,
                          peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                          peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                          device=torch.cuda.get_device_name(0), measurement_end=time.time())
            raise BenchmarkComplete

    try:
        model = YOLO(str(weights))
        model.add_callback('on_train_batch_end', batch_end)
        model.train(trainer=NoSaveTrainer, **config)
        raise RuntimeError('Benchmark ended before reaching target image count')
    except BenchmarkComplete:
        pass
    except torch.cuda.OutOfMemoryError:
        result.update(status='oom', completed_images=seen, error=traceback.format_exc())
    except Exception:
        result.update(status='error', completed_images=seen, error=traceback.format_exc())
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batches', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--warmup', type=int, default=64)
    parser.add_argument('--images', type=int, default=256)
    parser.add_argument('--worker', type=int)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    for key, folder in (('YOLO_CONFIG_DIR', 'ultralytics'), ('MPLCONFIGDIR', 'matplotlib')):
        destination = ROOT / '.runtime' / folder
        destination.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(destination)
    os.environ['PYTHONUTF8'] = '1'
    os.environ.pop('CUDA_VISIBLE_DEVICES', None)
    if args.worker:
        worker(args)
        return
    import yaml

    if any(b <= 0 or args.warmup % b or args.images % b for b in args.batches):
        parser.error('Batch sizes must divide both warmup and measured image counts')
    directory = ROOT / '.runtime' / f'batch-benchmark-w{args.workers}'
    directory.mkdir(parents=True, exist_ok=True)
    image_dir = ROOT / 'data/visdrone-person/images/train'
    label_dir = ROOT / 'data/visdrone-person/labels/train'
    images = sorted(image_dir.glob('*.jpg'))
    counts = {p: len((label_dir / f'{p.stem}.txt').read_text().splitlines()) for p in images}
    dense = sorted(images, key=lambda p: (-counts[p], p.name))[:32]
    others = [p for p in images if p not in set(dense)]
    random.Random(42).shuffle(others)
    chosen = dense + others[:args.warmup + args.images - len(dense)]
    (directory / 'images.txt').write_text('\n'.join(p.as_posix() for p in chosen), encoding='utf-8')
    data = yaml.safe_load((ROOT / 'data/visdrone-person/dataset.yaml').read_text())
    data['train'] = str(directory / 'images.txt')
    (directory / 'dataset.yaml').write_text(yaml.safe_dump(data), encoding='utf-8')
    checkpoint = ROOT / 'runs/detect/yolo11s-person-1280/weights/last.pt'
    before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    results = []
    for batch in args.batches:
        samples = []
        finished = threading.Event()

        def sample_gpu():
            while not finished.is_set():
                output = subprocess.run(['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
                                         '--format=csv,noheader,nounits'], capture_output=True, text=True)
                try:
                    utilization, memory = map(float, output.stdout.strip().split(','))
                    samples.append((time.time(), utilization, memory))
                except ValueError:
                    pass
                finished.wait(1)

        sampler = threading.Thread(target=sample_gpu, daemon=True)
        sampler.start()
        destination = directory / f'batch-{batch}.json'
        print(f'Testing batch={batch}, workers={args.workers}', flush=True)
        with (directory / f'batch-{batch}.log').open('w', encoding='utf-8') as stream:
            process = subprocess.run([sys.executable, '-u', __file__, '--worker', str(batch),
                                      '--workers', str(args.workers), '--warmup', str(args.warmup),
                                      '--images', str(args.images), '--output', str(destination)],
                                     cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        finished.set()
        sampler.join(timeout=5)
        result = json.loads(destination.read_text()) if destination.exists() else {
            'batch': batch, 'workers': args.workers, 'status': 'crashed', 'exit_code': process.returncode}
        measured = [s for s in samples if result.get('measurement_start', float('inf'))
                    <= s[0] <= result.get('measurement_end', 0)]
        if measured:
            result['mean_gpu_utilization_pct'] = statistics.mean(s[1] for s in measured)
            result['peak_nvidia_memory_mib'] = max(s[2] for s in measured)
        results.append(result)
        print(json.dumps(result), flush=True)
    after = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    report = {'results': results, 'checkpoint_unchanged': before == after,
              'checkpoint_sha256': after, 'dense_images': len(dense), 'subset_images': len(chosen),
              'note': 'Fixed stress subset includes 32 densest images; not a full-epoch speed estimate.'}
    (directory / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    assert before == after, 'Existing checkpoint changed unexpectedly'
    assert not list(directory.rglob('*.pt')), 'Unexpected benchmark checkpoint'


if __name__ == '__main__':
    main()
