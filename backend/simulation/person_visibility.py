"""Initializer-only rendered visibility checks; never planner evidence or labels."""

import numpy as np

from .map_sampling import image_array


def visible_body(mask, *, min_pixels=64, min_height=20):
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return dict(passed=False, pixels=0, height_px=0, bbox=None)
    height = int(rows.max() - rows.min() + 1)
    return dict(
        passed=len(rows) >= min_pixels and height >= min_height,
        pixels=len(rows),
        height_px=height,
        bbox=[
            int(cols.min()),
            int(rows.min()),
            int(cols.max() + 1),
            int(rows.max() + 1),
        ],
    )


def person_mask(client, api, name, asset):
    """Two stencil renders of the same frozen frame isolate only this person."""
    for mesh in (name, asset):
        original = client.simGetSegmentationObjectID(mesh)
        if not client.simSetSegmentationObjectID(mesh, 81):
            continue
        try:
            [before] = client.simGetImages(
                [
                    api.ImageRequest(
                        "front_camera", api.ImageType.Segmentation, False, True
                    )
                ],
                vehicle_name="Drone0",
            )
            if not client.simSetSegmentationObjectID(mesh, 82):
                continue
            [after] = client.simGetImages(
                [
                    api.ImageRequest(
                        "front_camera", api.ImageType.Segmentation, False, True
                    )
                ],
                vehicle_name="Drone0",
            )
            return np.any(image_array(before) != image_array(after), axis=2)
        finally:
            client.simSetSegmentationObjectID(mesh, original if original >= 0 else 0)
    raise RuntimeError("cannot measure rendered bootstrap person visibility")


def detection_covers_body(mask, bbox):
    left, top, right, bottom = bbox
    height, width = mask.shape
    region = mask[
        max(0, int(top)) : min(height, int(np.ceil(bottom))),
        max(0, int(left)) : min(width, int(np.ceil(right))),
    ]
    return bool(mask.any() and region.sum() / mask.sum() >= 0.6)
