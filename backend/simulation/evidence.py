"""Bounded, original-resolution evidence crops with explicit pixel mapping."""

import base64
from io import BytesIO
from pathlib import Path

from PIL import Image


def evidence_image(root, frame_id, bbox=None, *, max_bytes=120000, padding=12):
    if not frame_id.isalnum() or len(frame_id) != 32:
        raise ValueError("invalid observation reference")
    with Image.open(Path(root) / frame_id / "rgb.png") as source:
        image = source.convert("RGB")
    box = (
        (0, 0, image.width, image.height)
        if bbox is None
        else (
            max(0, int(bbox[0]) - padding),
            max(0, int(bbox[1]) - padding),
            min(image.width, int(bbox[2]) + padding),
            min(image.height, int(bbox[3]) + padding),
        )
    )
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError("empty evidence region")
    crop = image.crop(box)
    for quality in (90, 75, 55, 35):
        output = BytesIO()
        crop.save(output, format="JPEG", quality=quality)
        data = output.getvalue()
        if len(data) <= max_bytes:
            url = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
            return dict(
                frame_id=frame_id,
                crop_origin=box[:2],
                scale=1,
                size=crop.size,
                encoded_bytes=len(data),
                wire_image_bytes=len(url.encode()),
                image_url=url,
            )
    raise ValueError("evidence exceeds byte budget")
