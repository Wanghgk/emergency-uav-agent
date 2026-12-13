"""Private synthetic scene setup. None of these target poses is planner input."""

import json
import math
import random
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .coordinate_transform import Point
from .observation_collector import vector


class NearfieldScene(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    center_ned_m: Point
    area_half_width_m: float = Field(default=35, ge=25, le=100)
    person_asset: str = "StaticSurvivor"
    drone_radius_m: float = Field(default=18, ge=12, le=35)
    drone_height_m: float = Field(default=14, ge=10, le=30)
    fov_deg: float = Field(default=60, ge=30, le=90)
    camera_mount_ned_m: Point = (0, 0, 0.6)
    full_map: bool = False
    atlas_width_m: float = Field(default=8192, ge=1000, le=50000)
    strata: dict[str, float] = Field(
        default_factory=lambda: {"open": 0.4, "rough": 0.6}
    )
    fixed_person_ned_m: Point | None = None
    environment_stratum: str | None = None
    initial_bearings: tuple[int, ...] = (180, 90, 0, 270)

    @model_validator(mode="after")
    def validate_sampling(self):
        if (
            not self.strata
            or not set(self.strata) <= {"forest", "open", "rough"}
            or any(not math.isfinite(v) or v <= 0 for v in self.strata.values())
        ):
            raise ValueError(
                "strata require positive finite weights for forest/open/rough"
            )
        return self

    def fingerprint(self, map_name):
        return sha256(
            json.dumps(
                dict(
                    map=map_name,
                    scene=self.model_validate(self.model_dump()).model_dump(),
                    time=1200,
                    initializer_version=3,
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()


def load_scene(path, map_name):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("unsupported nearfield scene configuration")
    return NearfieldScene.model_validate(data["scenes"][map_name])


def choose_person_position(scene, terrain, *, previous=None, rng=None):
    """Select a small flat DSM patch, independent of official task target locations."""
    if scene.fixed_person_ned_m is not None:
        return scene.fixed_person_ned_m
    options = []
    north, east, _ = scene.center_ned_m
    for dn in range(-24, 25, 8):
        for de in range(-24, 25, 8):
            point = north + dn, east + de
            if previous is not None and math.dist(point, previous[:2]) < 12:
                continue
            try:
                heights = [
                    terrain.highest(
                        (point[0] + a, point[1] + b), (point[0] + a, point[1] + b)
                    )
                    for a, b in ((0, 0), (2, 0), (-2, 0), (0, 2), (0, -2))
                ]
                if not all(math.isfinite(h) for h in heights):
                    continue
                variation = max(heights) - min(heights)
                canopy_penalty = max(0, scene.center_ned_m[2] - min(heights) - 4)
                if variation + canopy_penalty <= 2.5:
                    options.append((point[0], point[1], heights[0]))
            except ValueError:
                continue
    if not options:
        raise ValueError("no measured terrain patch for nearfield person placement")
    return (rng or random.SystemRandom()).choice(options)


def remove_official_people(client):
    names = client.simListSceneObjects(".*[Ss]urvivor.*")
    for name in names:
        if not client.simDestroyObject(name):
            raise RuntimeError("could not remove an original scenario person")
    return len(names)


def place_person(client, api, scene, position, yaw_deg=0):
    if scene.person_asset not in client.simListAssets():
        raise RuntimeError(f"person asset unavailable: {scene.person_asset}")
    name = client.simSpawnObject(
        "PrimitiveBootstrapPerson",
        scene.person_asset,
        api.Pose(
            api.Vector3r(*position), api.to_quaternion(0, 0, math.radians(yaw_deg))
        ),
        api.Vector3r(1, 1, 1),
        False,
        scene.person_asset.startswith("BP_"),
    )
    if not name:
        raise RuntimeError("could not spawn the synthetic person")
    actual = vector(client.simGetObjectPose(name).position)
    if not all(map(math.isfinite, actual)) or math.dist(actual, position) > 0.25:
        raise RuntimeError("spawned person pose readback differs from setup pose")
    return name, actual


def restore_view(
    client,
    api,
    offset,
    position,
    yaw_deg,
    pitch_deg,
    fov_deg,
    orientation=None,
    camera_mount=(0, 0, 0.6),
):
    """Initialization-only teleport, followed by a fresh live controller hold."""
    client.cancelLastTask(vehicle_name="Drone0")
    client.reset()
    client.simPause(True)
    try:
        q = (
            api.Quaternionr(*orientation)
            if orientation is not None
            else api.to_quaternion(0, 0, 0)
        )
        client.simSetVehiclePose(
            api.Pose(api.Vector3r(*np.subtract(position, offset).tolist()), q),
            True,
            vehicle_name="Drone0",
        )
        client.enableApiControl(True, vehicle_name="Drone0")
        if not client.armDisarm(True, vehicle_name="Drone0"):
            raise RuntimeError("nearfield aircraft arming failed")
        client.simSetCameraPose(
            "front_camera",
            api.Pose(
                api.Vector3r(*camera_mount),
                api.to_quaternion(math.radians(pitch_deg), 0, math.radians(yaw_deg)),
            ),
            vehicle_name="Drone0",
        )
        client.simSetCameraFov("front_camera", fov_deg, vehicle_name="Drone0")
    finally:
        client.simPause(False)
    time.sleep(0.3)
    local = np.subtract(position, offset).tolist()
    deadline = time.monotonic() + 18
    while time.monotonic() < deadline:
        result = client.moveToPositionAsync(
            *local, 3, timeout_sec=12, vehicle_name="Drone0"
        ).get()
        time.sleep(0.2)
        actual = np.add(
            vector(client.simGetVehiclePose(vehicle_name="Drone0").position), offset
        )
        state = client.getMultirotorState(vehicle_name="Drone0")
        speed = float(
            np.linalg.norm(vector(state.kinematics_estimated.linear_velocity))
        )
        if math.dist(actual, position) < 0.5 and speed < 0.4:
            return
    raise RuntimeError(
        f"nearfield position hold failed: error={math.dist(actual, position):.3f}m speed={speed:.3f}m/s landed={state.landed_state} result={result}"
    )


def checkpoint_candidates(scene, person, terrain):
    ring = []
    for angle in np.linspace(0, 2 * math.pi, 13):
        ring.append(
            (
                person[0] + scene.drone_radius_m * math.cos(angle),
                person[1] + scene.drone_radius_m * math.sin(angle),
            )
        )
    ring_top = min(
        terrain.highest(a, b) for a, b in zip(ring[:-1], ring[1:], strict=True)
    )
    for height in (scene.drone_height_m, max(10, scene.drone_height_m - 3)):
        for bearing in scene.initial_bearings:
            angle = math.radians(bearing)
            n, e = (
                person[0] + scene.drone_radius_m * math.cos(angle),
                person[1] + scene.drone_radius_m * math.sin(angle),
            )
            top = terrain.highest((n, e), person[:2])
            position = n, e, min(person[2] - height, top - 10, ring_top - 12)
            yaw = math.degrees(math.atan2(person[1] - e, person[0] - n))
            pitch = -math.degrees(
                math.atan2(person[2] - position[2], scene.drone_radius_m)
            )
            yield position, yaw, pitch


def intended_detection(item, person, *, min_confidence=0.4, require_pose=True):
    # Private checkpoint selection only; the planner never receives this match or truth pose.
    options = [
        d
        for d in item.get("detections", [])
        if (d.get("pose_supported") or not require_pose)
        and d.get("confidence", 0) >= min_confidence
        and d.get("ned_m") is not None
        and math.dist(d["ned_m"], person) <= 4
    ]
    return max(options, key=lambda d: d["confidence"]) if options else None


def write_checkpoint(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)
