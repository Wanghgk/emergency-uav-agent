from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from backend.simulation import person_visibility
from backend.simulation.map_sampling import gap_pixels
from backend.simulation.person_visibility import detection_covers_body, visible_body


def test_invisible_or_head_only_person_is_rejected():
    mask = np.zeros((640, 640), bool)
    assert not visible_body(mask)["passed"]
    mask[310:315, 310:330] = True
    assert not visible_body(mask)["passed"]
    mask[290:325, 315:323] = True
    assert visible_body(mask)["passed"]
    assert detection_covers_body(mask, [308, 285, 333, 330])
    assert not detection_covers_body(mask, [0, 0, 100, 100])


def test_forest_requires_a_clear_footprint_but_keeps_surrounding_trees():
    surface = np.zeros((256, 256))
    forest = np.ones((256, 256), bool)
    assert not gap_pixels(forest, surface)
    forest[116:141, 116:141] = False
    candidates = gap_pixels(forest, surface)
    assert candidates
    assert all(120 <= r <= 136 and 120 <= c <= 136 for r, c in candidates)
    assert not gap_pixels(np.zeros_like(forest), surface)


def test_private_stencil_measurement_restores_the_original_id(monkeypatch):
    before = np.zeros((32, 32, 3), dtype=np.uint8)
    after = before.copy()
    after[4:28, 12:18] = [10, 20, 30]
    monkeypatch.setattr(person_visibility, "image_array", lambda value: value)
    client = Mock()
    client.simGetSegmentationObjectID.return_value = 7
    client.simSetSegmentationObjectID.return_value = True
    client.simGetImages.side_effect = [[before], [after]]
    api = SimpleNamespace(
        ImageRequest=Mock(), ImageType=SimpleNamespace(Segmentation=5)
    )
    mask = person_visibility.person_mask(client, api, "person", "asset")
    assert mask.sum() == 24 * 6
    assert visible_body(mask)["passed"]
    assert client.simSetSegmentationObjectID.call_args.args == ("person", 7)
