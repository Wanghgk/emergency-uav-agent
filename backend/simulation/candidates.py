"""Observation-backed candidate state; deliberately has no official-task access."""

import math
from uuid import uuid4

from backend.cerebellum.pose_person import overlap


class CandidateStore:
    def __init__(self):
        self.items = {}
        self.frames = {}

    def ingest(self, frame, detections, *, observation=None):
        if observation is not None:
            self.frames[frame] = observation
        touched = []
        for detection in detections:
            point = detection.get("ned_m")
            matches = []
            for candidate in self.items.values():
                same_frame = [
                    e for e in candidate["evidence"] if e["frame_id"] == frame
                ]
                if any(overlap(e["bbox"], detection["bbox"]) > 0.5 for e in same_frame):
                    matches.append(candidate)
                elif (
                    not same_frame
                    and point
                    and candidate["ned_m"]
                    and math.dist(point[:2], candidate["ned_m"][:2]) <= 1.8
                ):
                    matches.append(candidate)
                elif not same_frame and observation is not None:
                    previous = candidate["evidence"][-1]
                    old = self.frames.get(previous["frame_id"])
                    if (
                        old
                        and self._same_view(old, observation)
                        and overlap(previous["bbox"], detection["bbox"]) > 0.6
                    ):
                        matches.append(candidate)
            # Ambiguity is preserved rather than silently merging two people.
            candidate = matches[0] if len(matches) == 1 else None
            if candidate is None:
                cid = uuid4().hex
                candidate = dict(
                    candidate_id=cid,
                    identity="pending",
                    localization="unavailable",
                    ned_m=None,
                    visibility="visible",
                    evidence=[],
                    history=[],
                )
                self.items[cid] = candidate
            eid = frame + ":" + ",".join(f"{float(x):.2f}" for x in detection["bbox"])
            existing = next(
                (e for e in candidate["evidence"] if e["evidence_id"] == eid), None
            )
            if existing is not None:
                if point:
                    existing.update(
                        ned_m=point, depth_spread_m=detection.get("depth_spread_m")
                    )
                if detection.get("pose_supported") and detection["confidence"] >= 0.55:
                    existing["review_support"] = "confirmed_person"
            else:
                candidate["evidence"].append(
                    dict(detection, evidence_id=eid, frame_id=frame)
                )
                if detection.get("pose_supported") and detection["confidence"] >= 0.55:
                    candidate["evidence"][-1]["review_support"] = "confirmed_person"
                if candidate["identity"] == "rejected_nonperson":
                    candidate["history"].append(
                        {"reason": "new evidence reopened candidate"}
                    )
                    candidate["identity"] = "pending"
            if point:
                candidate["ned_m"] = point
                candidate["localization"] = "coarse"
                positions = list(
                    {
                        e["frame_id"]: e["ned_m"]
                        for e in candidate["evidence"]
                        if e.get("ned_m")
                        and e.get("depth_spread_m") is not None
                        and e["depth_spread_m"] <= 2
                    }.values()
                )
                if len(positions) >= 2:
                    candidate["localization"] = (
                        "valid"
                        if all(math.dist(p, point) <= 2 for p in positions)
                        else "conflicting"
                    )
            if candidate not in touched:
                touched.append(candidate)
        return touched

    @staticmethod
    def _same_view(old, new):
        from datetime import datetime

        a, b = old.get("camera_pose"), new.get("camera_pose")
        if not a or not b or old.get("vehicle_name") != new.get("vehicle_name"):
            return False
        dt = (
            datetime.fromisoformat(new["captured_at"])
            - datetime.fromisoformat(old["captured_at"])
        ).total_seconds()
        dot = abs(
            sum(
                x * y
                for x, y in zip(
                    a["orientation_xyzw"], b["orientation_xyzw"], strict=True
                )
            )
        )
        return (
            0 < dt <= 5
            and math.dist(a["position"], b["position"]) < 0.25
            and dot > 0.9999
            and old.get("camera_intrinsics") == new.get("camera_intrinsics")
        )

    def review_evidence(self, cid, evidence_id, identity, *, reviewer, source):
        """Independent, observed-image audit. Never a planner-controlled argument."""
        if (
            identity not in {"confirmed_person", "rejected_nonperson"}
            or not reviewer
            or not source
        ):
            raise ValueError("explicit independent image audit required")
        evidence = next(
            (e for e in self.items[cid]["evidence"] if e["evidence_id"] == evidence_id),
            None,
        )
        if evidence is None:
            raise ValueError("audit evidence does not belong to candidate")
        evidence["review_support"] = identity
        evidence.setdefault("audits", []).append(
            dict(reviewer=reviewer, source=source, identity=identity)
        )

    def update(self, cid, identity, evidence_ids, reason):
        candidate = self.items[cid]
        evidence = [
            e for e in candidate["evidence"] if e["evidence_id"] in evidence_ids
        ]
        if len({e["evidence_id"] for e in evidence}) != len(set(evidence_ids)):
            raise ValueError("evidence does not belong to candidate")
        if identity in {"confirmed_person", "rejected_nonperson"}:
            # Conservative initial policy, to be calibrated on independent validation.
            supported = [e for e in evidence if e.get("review_support") == identity]
            if len({e["frame_id"] for e in supported}) < 2:
                raise ValueError(
                    "terminal identity needs two independently reviewed physical frames"
                )
        candidate["history"].append(
            dict(identity=identity, evidence_ids=evidence_ids, reason=reason)
        )
        candidate["identity"] = identity
        return candidate

    def results(self, origin):
        from .coordinate_transform import ned_to_ue

        return [
            dict(
                {k: v for k, v in c.items() if k != "evidence"},
                id=c["candidate_id"],
                status="confirmed"
                if c["identity"] == "confirmed_person"
                else "candidate",
                ue_cm=ned_to_ue(c["ned_m"], origin) if c["ned_m"] else None,
                observations=len({e["frame_id"] for e in c["evidence"]}),
                evidence=max(c["evidence"], key=lambda e: e["confidence"]),
            )
            for c in self.items.values()
        ]
