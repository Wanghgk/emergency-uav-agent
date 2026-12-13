"""VisDrone fine-tuned single-class YOLO11s on observed RGB frames."""

from time import perf_counter

import cv2
import numpy as np

from .person_detector import Detection, PersonDetector


class VisDronePersonDetector(PersonDetector):
    model_name = "YOLO11s / VisDrone person"
    model_version = "YOLO11s VisDrone person / 2026-12-03 / checkpoint 9a3b4517c3a0"

    def __init__(self, weights, threshold=0.30):
        super().__init__(weights, threshold)
        shape = self.session.get_outputs()[0].shape
        if len(shape) != 3 or shape[1] != 5:
            raise ValueError(f'Expected single-class YOLO11 output [1,5,N], got {shape}')

    def predict(self, rgb):
        started = perf_counter()
        scale = min(self.width / rgb.width, self.height / rgb.height)
        width, height = round(rgb.width * scale), round(rgb.height * scale)
        left = round((self.width - width) / 2 - 0.1)
        top = round((self.height - height) / 2 - 0.1)
        canvas = np.full((self.height, self.width, 3), 114, dtype=np.uint8)
        canvas[top:top + height, left:left + width] = cv2.resize(np.asarray(rgb), (width, height))
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        rows = self.session.run(None, {self.input.name: tensor})[0][0].T
        rows = rows[np.isfinite(rows).all(axis=1) & (rows[:, 4] >= self.threshold)]
        corners = np.concatenate((rows[:, :2] - rows[:, 2:4] / 2,
                                  rows[:, :2] + rows[:, 2:4] / 2), axis=1)
        corners = ((corners - [left, top, left, top]) / scale).clip(
            0, [rgb.width, rgb.height, rgb.width, rgb.height])
        valid = (corners[:, 2] > corners[:, 0]) & (corners[:, 3] > corners[:, 1])
        corners, scores = corners[valid], rows[valid, 4]
        boxes = np.column_stack((corners[:, :2], corners[:, 2:] - corners[:, :2]))
        kept = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.threshold, 0.7)
        hits = [Detection(confidence=float(scores[i]), bbox=tuple(map(float, corners[i])))
                for i in np.asarray(kept).reshape(-1)[:1000]]
        return hits, round((perf_counter() - started) * 1000, 2)
