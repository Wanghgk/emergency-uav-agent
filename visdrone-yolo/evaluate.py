"""Validate the merged person class or predict real RGB images."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/visdrone-person/dataset.yaml')
    parser.add_argument('--source', help='Optional image/directory/video for prediction instead of val')
    parser.add_argument('--device', default='0')
    parser.add_argument('--imgsz', type=int, default=1280)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--conf', type=float, default=0.25, help='Prediction threshold only')
    parser.add_argument('--name', default='person-validation')
    parser.add_argument('--classes', type=int, nargs='+')
    parser.add_argument('--metrics-output', type=Path)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f'Missing weights: {args.weights}')
    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    common = dict(imgsz=args.imgsz, device=args.device, max_det=1000,
                  project=str(ROOT / 'runs/evaluate'), name=args.name, exist_ok=False)
    if args.classes is not None:
        common['classes'] = args.classes
    if args.source:
        # Streaming avoids retaining an entire directory/video in RAM.
        for _ in model.predict(source=args.source, conf=args.conf, save=True,
                               save_txt=True, save_conf=True, stream=True, **common):
            pass
    else:
        if not args.data.is_file():
            parser.error(f'Missing dataset: {args.data}')
        metrics = model.val(data=str(args.data.resolve()), split='val', conf=0.001,
                            batch=args.batch, workers=args.workers, plots=True, **common)
        print(metrics.results_dict)
        summary = args.metrics_output or ROOT / 'runs/evaluate' / f'{args.name}-metrics.json'
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text(json.dumps(metrics.results_dict, indent=2), encoding='utf-8')
        print(f'Metrics saved: {summary}')
        print('Merged-person YOLO metrics; not the official VisDrone 10-class benchmark.')


if __name__ == '__main__':
    main()
