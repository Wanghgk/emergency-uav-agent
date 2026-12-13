from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from backend.cerebellum.visdrone import VisDronePersonDetector


@pytest.mark.parametrize('size,box', [((1280, 640), (100, 50, 200, 250)),
                                     ((640, 1280), (50, 100, 250, 200))])
def test_letterbox_inverse_rgb_and_nms(size, box):
    width, height = size
    left, top = (1280 - width) // 2, (1280 - height) // 2
    x0, y0, x1, y1 = box
    row = [(x0+x1)/2 + left, (y0+y1)/2 + top, x1-x0, y1-y0, 0.9]

    def run(_, feed):
        tensor = feed['images']
        assert tensor.shape == (1, 3, 1280, 1280)
        assert tensor[0, 0, top, left] == 1.0  # RGB, not BGR
        assert tensor[0, 2, top, left] == 0.0
        return [np.array([[row, row, [0, 0, 10, 10, 0.1]]], dtype=np.float32).transpose(0, 2, 1)]

    detector = object.__new__(VisDronePersonDetector)
    detector.width = detector.height = 1280
    detector.threshold = 0.3
    detector.input = SimpleNamespace(name='images')
    detector.session = SimpleNamespace(run=run)
    hits, _ = detector.predict(Image.new('RGB', size, 'red'))
    assert len(hits) == 1
    assert hits[0].bbox == pytest.approx(box)
    assert not hits[0].pose_supported
