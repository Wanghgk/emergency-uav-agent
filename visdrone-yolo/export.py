"""Export a fixed-size FP32 ONNX detector without embedded NMS."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--imgsz', type=int, default=1280)
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f'Missing weights: {args.weights}')
    from ultralytics import YOLO

    path = YOLO(str(args.weights)).export(format='onnx', imgsz=args.imgsz, batch=1,
                                         dynamic=False, simplify=False, opset=17,
                                         nms=False, half=False, device='cpu')
    print(f'Exported: {path}')
    print('Requires YOLO11 decoding, letterbox inversion and NMS in the consumer.')


if __name__ == '__main__':
    main()
