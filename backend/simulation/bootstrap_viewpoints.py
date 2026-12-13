"""Per-attempt, fleet-shared spacing guard for physical review captures."""

import math
from contextlib import contextmanager
from threading import RLock

from .review_geometry import view_angle_deg


class BootstrapViewpoints:
    def __init__(self, min_distance_m=10.0, min_view_angle_deg=20.0):
        if not math.isfinite(min_distance_m) or not 0.5 <= min_distance_m <= 50:
            raise ValueError("bootstrap viewpoint distance must be 0.5..50 metres")
        if not math.isfinite(min_view_angle_deg) or not 0 <= min_view_angle_deg <= 90:
            raise ValueError("bootstrap view angle must be 0..90 degrees")
        self.min_distance_m = min_distance_m
        self.min_view_angle_deg = min_view_angle_deg
        self.lock = RLock()
        self.positions = {}

    @staticmethod
    def position(value):
        if len(value) != 3 or not all(math.isfinite(v) for v in value):
            raise ValueError("finite map AirSim NED position in metres required")
        return tuple(float(v) for v in value)

    def remember(self, frame_id, position, vehicle_id, candidate_id):
        with self.lock:
            self.positions.setdefault(
                frame_id,
                dict(
                    frame_id=frame_id,
                    position_ned_m=self.position(position),
                    vehicle_id=vehicle_id,
                    candidate_id=candidate_id,
                    candidate_ids=[candidate_id],
                ),
            )
            row = self.positions[frame_id]
            if candidate_id not in row["candidate_ids"]:
                row["candidate_ids"].append(candidate_id)

    def contains(self, frame_id, candidate_id=None):
        with self.lock:
            return frame_id in self.positions and (
                candidate_id is None
                or candidate_id in self.positions[frame_id]["candidate_ids"]
            )

    def policy(self):
        with self.lock:
            return dict(
                enabled=True,
                min_distance_m=self.min_distance_m,
                min_view_angle_deg=self.min_view_angle_deg,
                angle_definition="angle between target-to-aircraft rays, not camera yaw changes",
                angle_fallback="distance only when observed target localization is not valid; no orbit from an unreliable target estimate",
                coordinate_frame="map_AirSim_NED_m",
                distance_metric="euclidean_3d",
                scope="all review viewpoints in the current fleet scene attempt",
                recorded_positions=len(self.positions),
            )

    @contextmanager
    def reserve(self, current_position, candidate_id=None, focus=None):
        # Hold the lock until capture and remember finish, so concurrent scouts
        # cannot both pass using an outdated view of the same attempt history.
        with self.lock:
            current = self.position(current_position())
            nearby = []
            similar_angles = []
            for previous in self.positions.values():
                distance = math.dist(current, previous["position_ned_m"])
                if distance < self.min_distance_m:
                    nearby.append(dict(previous, distance_m=distance))
                if focus is not None and candidate_id in previous["candidate_ids"]:
                    angle = view_angle_deg(current, previous["position_ned_m"], focus)
                    if angle is None or angle < self.min_view_angle_deg:
                        similar_angles.append(
                            dict(previous, distance_m=distance, view_angle_deg=angle)
                        )
            yield (
                current,
                (
                    dict(
                        code="viewpoint_too_close"
                        if nearby
                        else "view_angle_too_similar",
                        current_position_ned_m=current,
                        conflicting_viewpoints=sorted(
                            nearby, key=lambda p: p["distance_m"]
                        ),
                        similar_angle_viewpoints=similar_angles,
                        observed_target_ned_m=focus,
                        **self.policy(),
                        next_action="Increase spatial AND target-centered angular separation. Prefer a checked target orbit; camera yaw changes alone do not provide a new view of the object.",
                    )
                    if nearby or similar_angles
                    else None
                ),
            )
