"""Private full-map stratified placement. No target truth enters planner inputs."""

import math
import random
import time
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from .basemap import CAMERA
from .observation_collector import vector

HOME = (47.641468, -122.140165, 122.0)
RADIUS = 6378137.0


class SceneStateError(RuntimeError):
    """The renderer/scene needs recovery, rather than a different random site."""


def atlas_segmentation(client, api):
    # Reset/reactivation can acknowledge a capture while returning a black render
    # target. Advancing render requests is required; a successful stencil RPC is
    # not proof that the corresponding pixels have reached this camera.
    for _ in range(12):
        [frame] = client.simGetImages(
            [
                api.ImageRequest(
                    "bootstrap_atlas", api.ImageType.Segmentation, False, True
                )
            ],
            external=True,
        )
        if frame.width > 0 and frame.height > 0 and frame.image_data_uint8:
            pixels = image_array(frame)
            if pixels.any():
                return pixels
        time.sleep(0.05)
    raise SceneStateError(
        "forest atlas camera returned black segmentation frames after retries"
    )


def next_stratum(weights, entries, group):
    episodes = {
        e.get("episode_id", e["run_id"]): e.get("sampling_stratum")
        for e in entries
        if e["group_id"] == group and e.get("status") not in {"failed", "interrupted"}
    }
    total = sum(weights.values())
    counts = {key: sum(value == key for value in episodes.values()) for key in weights}
    return max(
        weights,
        key=lambda key: (len(episodes) + 1) * weights[key] / total - counts[key],
    )


def classify_patch(foliage_fraction, relief_m):
    return "forest" if foliage_fraction > 0.15 else "rough" if relief_m > 5 else "open"


def world_bounds(client, origin):
    """Invert AirSim world extents; the packaged RPC already uses world NED."""
    points = []
    lat0, lon0 = map(math.radians, HOME[:2])
    for geo in client.simGetWorldExtents():
        lat, lon = math.radians(geo.latitude), math.radians(geo.longitude)
        delta = lon - lon0
        c = math.acos(
            np.clip(
                math.sin(lat0) * math.sin(lat)
                + math.cos(lat0) * math.cos(lat) * math.cos(delta),
                -1,
                1,
            )
        )
        bearing = math.atan2(
            math.sin(delta) * math.cos(lat),
            math.cos(lat0) * math.sin(lat)
            - math.sin(lat0) * math.cos(lat) * math.cos(delta),
        )
        points.append(
            (
                RADIUS * c * math.cos(bearing),
                RADIUS * c * math.sin(bearing),
                HOME[2] - geo.altitude,
            )
        )
    bounds = np.array(points)
    if bounds.shape != (2, 3) or not np.isfinite(bounds).all():
        raise ValueError("invalid live world bounds")
    low, high = bounds.min(axis=0), bounds.max(axis=0)
    if min(high[:2] - low[:2]) < 200 or max(high[:2] - low[:2]) > 50000:
        raise ValueError("world bounds do not describe a usable map")
    return low, high


def geo_point(api, point, origin):
    """WGS84 tangent NED -> geodetic. Do not add the UE player-start offset."""
    n, e, d = point
    lat, lon = map(math.radians, HOME[:2])
    ecc = 6.69437999014e-3
    radius = RADIUS / math.sqrt(1 - ecc * math.sin(lat) ** 2)
    base = np.array(
        [
            (radius + HOME[2]) * math.cos(lat) * math.cos(lon),
            (radius + HOME[2]) * math.cos(lat) * math.sin(lon),
            (radius * (1 - ecc) + HOME[2]) * math.sin(lat),
        ]
    )
    rotation = np.array(
        [
            [
                -math.sin(lat) * math.cos(lon),
                -math.sin(lat) * math.sin(lon),
                math.cos(lat),
            ],
            [-math.sin(lon), math.cos(lon), 0],
            [
                -math.cos(lat) * math.cos(lon),
                -math.cos(lat) * math.sin(lon),
                -math.sin(lat),
            ],
        ]
    )
    x, y, z = base + rotation.T @ np.array([n, e, d])
    p = math.hypot(x, y)
    latitude = math.atan2(z, p * (1 - ecc))
    for _ in range(8):
        radius = RADIUS / math.sqrt(1 - ecc * math.sin(latitude) ** 2)
        latitude = math.atan2(z + ecc * radius * math.sin(latitude), p)
    altitude = p / math.cos(latitude) - radius
    result = api.GeoPoint()
    result.latitude, result.longitude, result.altitude = (
        math.degrees(latitude),
        math.degrees(math.atan2(y, x)),
        altitude,
    )
    return result


def ground_down(client, api, xy, surface_down, origin):
    """First collision when tracing from below: ground, rather than canopy top."""
    bottom = surface_down + 150

    def clear(down):
        return client.simTestLineOfSightBetweenPoints(
            geo_point(api, (*xy, bottom), origin), geo_point(api, (*xy, down), origin)
        )

    top = surface_down - 5
    if clear(top):
        raise ValueError("no ground collision detected")
    lo, hi = top, bottom
    for _ in range(14):
        middle = (lo + hi) / 2
        if clear(middle):
            hi = middle
        else:
            lo = middle
    # Do not allow an unsupported tree trunk or unknown underground surface.
    if hi - surface_down > 60:
        raise ValueError("ground depth inconsistent with visible surface")
    return hi


def image_array(response):
    return np.asarray(
        Image.open(BytesIO(bytes(response.image_data_uint8))).convert("RGB")
    )


def move_overview(client, api, center, camera=CAMERA):
    client.simSetCameraPose(
        camera,
        api.Pose(api.Vector3r(*center), api.to_quaternion(-math.pi / 2, 0, 0)),
        external=True,
    )


def gap_pixels(foliage, surface, diagnostics=None):
    """Standing-sized clear footprint, with trees in the surrounding annulus."""
    pixels = []
    counters = dict(clear=0, wooded=0, flat=0)
    for row in range(56, foliage.shape[0] - 56, 6):
        for col in range(56, foliage.shape[1] - 56, 6):
            # Placement camera is 64 m / 256 px: 4 px = one metre.
            if foliage[row - 2 : row + 3, col - 2 : col + 3].mean() > 0.1:
                continue
            counters["clear"] += 1
            if foliage[row - 48 : row + 49, col - 48 : col + 49].mean() < 0.08:
                continue
            counters["wooded"] += 1
            foot = surface[row - 1 : row + 2, col - 1 : col + 2]
            if not np.isfinite(foot).all() or np.ptp(foot) > 0.5:
                continue
            counters["flat"] += 1
            pixels.append((row, col))
    if diagnostics is not None:
        diagnostics.update(
            counters,
            foliage_fraction=float(foliage.mean()),
            surface_range=[float(np.nanmin(surface)), float(np.nanmax(surface))],
        )
    return pixels


def forest_gap(client, api, candidate, origin, rng):
    move_overview(
        client, api, (*candidate[:2], candidate[2] - 120), camera="bootstrap_placement"
    )
    [depth] = client.simGetImages(
        [
            api.ImageRequest(
                "bootstrap_placement", api.ImageType.DepthPlanar, True, False
            ),
        ],
        external=True,
    )
    surface = (
        np.asarray(depth.image_data_float).reshape(depth.height, depth.width)
        + depth.camera_position.z_val
    )
    # UE's foliage owner can include grass as well as trees. Only raised
    # vegetation blocks the person's head; keep ground-cover out of this mask.
    ground_background = -cv2.morphologyEx(
        (-surface).astype(np.float32),
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (65, 65)),
    )
    # Local depth excludes low grass and also rejects rocks/other raised cover.
    # Forest membership was already established by the global semantic atlas.
    foliage = ground_background - surface > 2.0
    if foliage.shape != (256, 256) or surface.shape != foliage.shape:
        raise ValueError("unexpected placement camera geometry")
    diagnostics = {}
    pixels = gap_pixels(foliage, surface, diagnostics)
    ground_valid = 0
    rng.shuffle(pixels)
    for row, col in pixels[:12]:
        xy = (
            candidate[0] + 64 * (0.5 - (row + 0.5) / 256),
            candidate[1] + 64 * ((col + 0.5) / 256 - 0.5),
        )
        try:
            ground = ground_down(client, api, xy, float(surface[row, col]), origin)
        except ValueError:
            continue
        if abs(ground - surface[row, col]) > 0.75:
            continue
        ground_valid += 1
        camera_down = min(ground - 14, float(np.nanmin(surface)) - 12)
        bearings = []
        for bearing in (180, 90, 0, 270):
            angle = math.radians(bearing)
            eye = (
                xy[0] + 18 * math.cos(angle),
                xy[1] + 18 * math.sin(angle),
                camera_down,
            )
            clear = sum(
                client.simTestLineOfSightBetweenPoints(
                    geo_point(api, eye, origin),
                    geo_point(api, (*xy, ground - height), origin),
                )
                for height in (0.4, 1.0, 1.6)
            )
            if clear >= 2:
                bearings.append(bearing)
        if bearings:
            return (
                (*xy, float(surface[row, col])),
                ground,
                dict(
                    bearings=bearings,
                    overhead_clear=True,
                    ground_surface_error_m=abs(ground - surface[row, col]),
                ),
            )
    raise ValueError(
        f"no visible forest gap: clear_pixels={len(pixels)} ground_valid={ground_valid}, {diagnostics}"
    )


def build_atlas(client, api, origin, weights):
    """Measure static map categories once per owned UE instance, before placement."""
    low, high = world_bounds(client, origin)
    center = (low + high) / 2
    width = max(high[:2] - low[:2])
    move_overview(client, api, (*center[:2], low[2] - 500), camera="bootstrap_atlas")
    [depth, rgb] = client.simGetImages(
        [
            api.ImageRequest("bootstrap_atlas", api.ImageType.DepthPlanar, True, False),
            api.ImageRequest("bootstrap_atlas", api.ImageType.Scene, False, True),
        ],
        external=True,
    )
    # Atlas configured from live bounds on a preceding probe or settings override.
    info = client.simGetCameraInfo("bootstrap_atlas", external=True)
    atlas_center = vector(info.pose.position)
    scale = np.linalg.norm(np.asarray(info.proj_mat.matrix).reshape(4, 4)[0, :3])
    atlas_width = 2 / (100 * scale)
    if width > atlas_width:
        raise ValueError("map exceeds configured atlas width; increase atlas_width_m")
    down = (
        np.array(depth.image_data_float).reshape(depth.height, depth.width)
        + depth.camera_position.z_val
    )
    color = np.asarray(
        Image.fromarray(image_array(rgb)).resize(
            (depth.width, depth.height), Image.Resampling.BOX
        )
    )
    foliage = np.zeros(down.shape, dtype=bool)
    if "forest" in weights:
        client.simSetSegmentationObjectID(".*", 0, True)
        base_seg = atlas_segmentation(client, api)
        assigned = client.simSetSegmentationObjectID(
            ".*([Tt]ree|[Pp]ine|[Ff]ir|[Ff]oliage|[Bb]irch|[Oo]ak|[Ss]pruce|[Cc]anopy).*",
            42,
            True,
        )
        forest_seg = atlas_segmentation(client, api)
        mask = np.any(base_seg != forest_seg, axis=2)
        foliage = (
            np.asarray(
                Image.fromarray(mask.astype(np.uint8) * 255).resize(
                    (depth.width, depth.height), Image.Resampling.BOX
                )
            )
            > 30
        )
        if not assigned or not foliage.any():
            raise SceneStateError(
                "forest segmentation unavailable; refusing to label grass or a slope as forest"
            )
    if color.shape[:2] != down.shape:
        raise ValueError("atlas RGB/depth mismatch")
    pools = {key: [] for key in weights}
    for row in range(6, down.shape[0] - 6):
        for col in range(6, down.shape[1] - 6):
            xy = (
                atlas_center[0] + atlas_width * (0.5 - (row + 0.5) / down.shape[0]),
                atlas_center[1] + atlas_width * ((col + 0.5) / down.shape[1] - 0.5),
            )
            if not all(low[i] + 90 < xy[i] < high[i] - 90 for i in range(2)):
                continue
            patch = down[row - 1 : row + 2, col - 1 : col + 2]
            if not np.isfinite(patch).all() or abs(down[row, col]) > 5000:
                continue
            spread = float(np.ptp(patch))
            vegetation = float(foliage[row - 3 : row + 4, col - 3 : col + 4].mean())
            kind = classify_patch(vegetation, spread)
            if kind in pools:
                pools[kind].append((*xy, float(down[row, col])))
    return dict(low=low, high=high, width=width, pools=pools)


def prepare_atlas(client, api, origin, weights, atlas_cache=None):
    """Eagerly measure before other cameras/teleports can reset render state."""
    cache = atlas_cache if atlas_cache is not None else {}
    key = tuple(sorted(weights))
    reused = key in cache
    if not reused:
        cache[key] = build_atlas(client, api, origin, weights)
    return cache[key], reused


def select_region(
    client,
    api,
    origin,
    weights,
    *,
    previous=None,
    rng=None,
    desired=None,
    atlas_cache=None,
):
    rng = rng or random.SystemRandom()
    # Never reuse this private atlas across a new UE instance/configuration.
    atlas, atlas_reused = prepare_atlas(client, api, origin, weights, atlas_cache)
    low, high, width = atlas["low"], atlas["high"], atlas["width"]
    pools = {
        kind: [
            p
            for p in points
            if previous is None
            or math.dist(p[:2], previous[:2]) >= max(150, width * 0.15)
        ]
        for kind, points in atlas["pools"].items()
    }
    kind = desired or rng.choices(list(weights), weights=list(weights.values()))[0]
    if not pools.get(kind):
        raise ValueError(
            f"no measured {kind} region in map atlas; no easy-scene fallback"
        )
    candidates = list(pools[kind])
    rng.shuffle(candidates)
    point = None
    ground = None
    visibility = None
    failures = []
    for candidate in candidates[:24]:
        try:
            if kind == "forest":
                point, ground, visibility = forest_gap(
                    client, api, candidate, origin, rng
                )
                if previous and math.dist(point[:2], previous[:2]) < max(
                    150, width * 0.15
                ):
                    point = None
                    continue
            else:
                ground = ground_down(client, api, candidate[:2], candidate[2], origin)
                point = candidate
            break
        except ValueError as exc:
            failures.append(str(exc))
            continue
    if point is None:
        raise ValueError(
            f"no ground-validated {kind} site; no easy-scene fallback; last checks: {failures[-3:]}"
        )
    return (
        kind,
        point,
        dict(
            atlas_reused=atlas_reused,
            bounds_ned_m=[low.tolist(), high.tolist()],
            pools={k: len(v) for k, v in pools.items()},
            classifier="foliage segmentation and DSM relief",
            requested_stratum=kind,
            ground_down_m=ground,
            visibility_precheck=visibility,
        ),
    )
