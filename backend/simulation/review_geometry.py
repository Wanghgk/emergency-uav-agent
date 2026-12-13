"""Geometry derived solely from observed target estimates and map NED metres."""

import math

import numpy as np


def view_angle_deg(first, second, focus):
    a, b = np.subtract(first, focus), np.subtract(second, focus)
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator < 1e-6:
        return None
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / denominator, -1, 1))))


def orbit_path(start, focus, delta_deg, segment_m=6):
    if not all(math.isfinite(x) for x in (*start, *focus, delta_deg)):
        raise ValueError("finite observed positions and orbit angle required")
    if not 10 <= abs(delta_deg) <= 120:
        raise ValueError("orbit delta must be 10..120 degrees in either direction")
    radius = math.dist(start[:2], focus[:2])
    if radius < 3:
        raise ValueError(
            "observed target is too close to nadir for a stable orbit; move outward first"
        )
    theta = math.atan2(start[1] - focus[1], start[0] - focus[0])
    delta = math.radians(delta_deg)
    count = max(1, math.ceil(radius * abs(delta) / segment_m))
    return [
        (
            focus[0] + radius * math.cos(theta + delta * i / count),
            focus[1] + radius * math.sin(theta + delta * i / count),
            start[2],
        )
        for i in range(1, count + 1)
    ]


def path_length(start, path):
    return sum(math.dist(a, b) for a, b in zip([start] + path[:-1], path, strict=True))
