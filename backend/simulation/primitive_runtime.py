"""Strict single-command protocol and durable per-vehicle execution ownership."""

import json
import time
from copy import deepcopy
from pathlib import Path
from threading import Event, Lock
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.brain.bootstrap_memory import BootstrapNote
from backend.simulation.primitive_protocol import V2_MODEL_ACTIONS


class ResetRequested(RuntimeError):
    """Supervisor must stop the whole scene before rebuilding the frozen initial state."""


Action = Literal[
    "AIM_AND_CAPTURE",
    "CHANGE_ALTITUDE",
    "ORBIT_TARGET",
    "SET_FOV_AND_CAPTURE",
    "OBSERVE",
    "AIM_CAMERA",
    "SET_IMAGING",
    "MOVE_TO_VIEWPOINT",
    "SCAN_LOCAL_REGION",
    "RECHECK_REGION",
    "UPDATE_CANDIDATE",
    "RESUME_SEARCH",
    "REQUEST_EVIDENCE",
    "RESET",
]


class VisualReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evidence_id: str
    identity: Literal["confirmed_person", "rejected_nonperson"]
    reason: str = Field(min_length=8, max_length=400)


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    count: int = Field(default=1, ge=1, le=6)
    interval_s: float = Field(default=0.3, ge=0.1, le=3)
    yaw_deg: float | None = Field(default=None, ge=-180, le=180)
    pitch_deg: float | None = Field(default=None, ge=-90, le=30)
    fov_deg: float | None = Field(default=None, ge=30, le=100)
    ned_m: tuple[float, float, float] | None = None
    offset_forward_right_up_m: tuple[float, float, float] | None = None
    orbit_delta_deg: float | None = Field(default=None, ge=-120, le=120)
    roi: tuple[int, int, int, int] | None = None
    mode: Literal["crop", "yaw_scan"] = "crop"
    yaw_offsets_deg: list[float] = Field(default_factory=list, max_length=7)
    delta_up_m: float | None = Field(default=None, ge=-15, le=15)
    purpose: Literal["diagnostic", "confirmation"] = "confirmation"
    stop_on_candidate_reacquired: bool = True
    identity: Literal[
        "pending", "reviewing", "confirmed_person", "rejected_nonperson", "unresolved"
    ] = "unresolved"
    evidence_ids: list[str] = Field(default_factory=list, max_length=20)
    visual_reviews: list[VisualReview] = Field(default_factory=list, max_length=20)
    reason: str = Field(default="", max_length=500)


class Limits(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    timeout_s: float = Field(default=20, gt=0, le=60)
    max_upload_bytes: int = Field(default=120000, ge=1000, le=500000)
    max_move_m: float = Field(default=8, ge=0, le=120)


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1, 2] = 1
    command_id: str = Field(min_length=1, max_length=100)
    vehicle_id: str = Field(min_length=1, max_length=100)
    candidate_id: str
    based_on_observation: str
    action: Action
    args: Args = Field(default_factory=Args)
    limits: Limits = Field(default_factory=Limits)
    rationale: str = Field(default="", max_length=500)
    bootstrap_note: BootstrapNote | None = None

    @model_validator(mode="after")
    def check_arguments(self):
        a = self.args
        if self.schema_version == 2:
            return self.check_v2()
        allowed = {
            "OBSERVE": {"count", "interval_s"},
            "AIM_CAMERA": {"count", "interval_s", "yaw_deg", "pitch_deg"},
            "SET_IMAGING": {"count", "interval_s", "fov_deg"},
            "MOVE_TO_VIEWPOINT": {
                "count",
                "interval_s",
                "ned_m",
                "offset_forward_right_up_m",
                "yaw_deg",
                "pitch_deg",
                "orbit_delta_deg",
            },
            "SCAN_LOCAL_REGION": {
                "count",
                "interval_s",
                "mode",
                "yaw_offsets_deg",
                "pitch_deg",
            },
            "RECHECK_REGION": {"roi", "mode"},
            "REQUEST_EVIDENCE": {"roi"},
            "UPDATE_CANDIDATE": {"identity", "evidence_ids", "reason"},
            "RESUME_SEARCH": {"reason"},
            "RESET": {"reason"},
        }
        defaults = Args()
        if self.action not in allowed:
            raise ValueError("v2 action requires schema_version=2")
        if any(
            getattr(a, k) != getattr(defaults, k)
            for k in a.model_fields_set - allowed[self.action]
        ):
            raise ValueError("arguments do not belong to primitive")
        if self.action == "AIM_CAMERA" and (a.yaw_deg is None or a.pitch_deg is None):
            raise ValueError("explicit camera yaw/pitch in degrees required")
        if self.action == "MOVE_TO_VIEWPOINT":
            if (
                sum(
                    v is not None
                    for v in (a.ned_m, a.offset_forward_right_up_m, a.orbit_delta_deg)
                )
                != 1
            ):
                raise ValueError(
                    "choose absolute map NED, observation-relative offset, or target orbit"
                )
            if a.orbit_delta_deg is not None and abs(a.orbit_delta_deg) < 10:
                raise ValueError("orbit angle must be at least 10 degrees")
        if self.limits.max_move_m > 15 and not (
            self.action == "MOVE_TO_VIEWPOINT" and a.orbit_delta_deg is not None
        ):
            raise ValueError(
                "movement budget above 15m is reserved for checked bootstrap orbits"
            )
        if self.action == "RECHECK_REGION" and a.roi is None:
            raise ValueError("recheck requires original-image ROI")
        if self.action == "SCAN_LOCAL_REGION" and (
            not a.yaw_offsets_deg or any(abs(v) > 45 for v in a.yaw_offsets_deg)
        ):
            raise ValueError("bounded yaw offsets required")
        return self

    def check_v2(self):
        a = self.args
        if self.action not in V2_MODEL_ACTIONS | {"RESUME_SEARCH"}:
            raise ValueError("action removed from primitive v2")
        allowed = {
            "AIM_AND_CAPTURE": {"yaw_deg", "pitch_deg", "purpose"},
            "MOVE_TO_VIEWPOINT": {
                "ned_m",
                "offset_forward_right_up_m",
                "yaw_deg",
                "pitch_deg",
                "purpose",
            },
            "CHANGE_ALTITUDE": {"delta_up_m", "yaw_deg", "pitch_deg", "purpose"},
            "ORBIT_TARGET": {"orbit_delta_deg", "purpose"},
            "SCAN_LOCAL_REGION": {
                "yaw_offsets_deg",
                "pitch_deg",
                "stop_on_candidate_reacquired",
                "purpose",
            },
            "SET_FOV_AND_CAPTURE": {"fov_deg", "purpose"},
            "UPDATE_CANDIDATE": {
                "identity",
                "evidence_ids",
                "reason",
                "visual_reviews",
            },
            "RESET": {"reason"},
            "RESUME_SEARCH": {"reason"},
        }
        defaults = Args()
        # A short explanation is common metadata, not a flight control parameter.
        allowed[self.action].add("reason")
        invalid = sorted(
            k
            for k in a.model_fields_set - allowed[self.action]
            if getattr(a, k) != getattr(defaults, k)
        )
        if invalid:
            raise ValueError(
                f"{self.action} does not accept {', '.join('args.' + k for k in invalid)}; allowed args: {', '.join(sorted(allowed[self.action]))}"
            )
        if self.action in {
            "AIM_AND_CAPTURE",
            "SCAN_LOCAL_REGION",
            "SET_FOV_AND_CAPTURE",
        }:
            if "purpose" in a.model_fields_set and a.purpose != "diagnostic":
                raise ValueError(
                    "stationary camera actions produce diagnostic frames only"
                )
            a.purpose = "diagnostic"
        if self.action == "AIM_AND_CAPTURE" and (
            a.yaw_deg is None or a.pitch_deg is None
        ):
            raise ValueError("explicit camera yaw/pitch required")
        if self.action == "MOVE_TO_VIEWPOINT":
            if sum(v is not None for v in (a.ned_m, a.offset_forward_right_up_m)) != 1:
                raise ValueError(
                    "choose absolute or observation-relative horizontal movement"
                )
            if (
                a.offset_forward_right_up_m
                and abs(a.offset_forward_right_up_m[2]) > 0.01
            ):
                raise ValueError("use CHANGE_ALTITUDE for vertical movement")
        if self.action == "CHANGE_ALTITUDE" and (
            a.delta_up_m is None or abs(a.delta_up_m) < 0.5
        ):
            raise ValueError("altitude change must be 0.5..15 metres")
        if self.action == "ORBIT_TARGET" and (
            a.orbit_delta_deg is None or abs(a.orbit_delta_deg) < 10
        ):
            raise ValueError("signed orbit angle of 10..120 degrees required")
        if self.action == "SCAN_LOCAL_REGION" and (
            not a.yaw_offsets_deg or any(abs(v) > 45 for v in a.yaw_offsets_deg)
        ):
            raise ValueError("bounded scan offsets within +/-45 degrees required")
        if self.action == "SET_FOV_AND_CAPTURE" and a.fov_deg is None:
            raise ValueError("supported FOV required")
        if self.limits.max_move_m > 15 and self.action != "ORBIT_TARGET":
            raise ValueError("only ORBIT_TARGET permits a movement budget above 15m")
        return self


class ActiveArgs(BaseModel):
    """Only v2 fields are shown to the model; legacy crop/count fields stay offline."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    yaw_deg: float | None = Field(default=None, ge=-180, le=180)
    pitch_deg: float | None = Field(default=None, ge=-90, le=30)
    fov_deg: float | None = Field(default=None, ge=30, le=100)
    ned_m: tuple[float, float, float] | None = None
    offset_forward_right_up_m: tuple[float, float, float] | None = None
    delta_up_m: float | None = Field(default=None, ge=-15, le=15)
    orbit_delta_deg: float | None = Field(default=None, ge=-120, le=120)
    yaw_offsets_deg: list[float] = Field(default_factory=list, max_length=7)
    purpose: Literal["diagnostic", "confirmation"] = "confirmation"
    stop_on_candidate_reacquired: bool = True
    identity: Literal[
        "pending", "reviewing", "confirmed_person", "rejected_nonperson", "unresolved"
    ] = "unresolved"
    evidence_ids: list[str] = Field(default_factory=list, max_length=20)
    reason: str = Field(default="", max_length=500)

    visual_reviews: list[VisualReview] = Field(default_factory=list, max_length=20)


class ActiveCommand(Command):
    schema_version: Literal[2] = 2
    action: Literal[
        "AIM_AND_CAPTURE",
        "MOVE_TO_VIEWPOINT",
        "CHANGE_ALTITUDE",
        "ORBIT_TARGET",
        "SCAN_LOCAL_REGION",
        "SET_FOV_AND_CAPTURE",
        "UPDATE_CANDIDATE",
        "RESET",
    ]
    args: ActiveArgs = Field(default_factory=ActiveArgs)


class ExecutionContext:
    def __init__(self, command, stop):
        self.command, self.stop = command, stop
        self.deadline = time.monotonic() + command.limits.timeout_s

    def check(self):
        if self.stop.is_set():
            raise InterruptedError("task stopped")
        if time.monotonic() >= self.deadline:
            raise TimeoutError("primitive deadline")

    def wait(self, seconds):
        self.stop.wait(min(seconds, max(0, self.deadline - time.monotonic())))
        self.check()


class PrimitiveRuntime:
    def __init__(self, directory, adapter, *, stop=None):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.adapter, self.stop = adapter, stop or Event()
        self.lock = Lock()
        self.states = {}
        self.completed, self.commands = {}, {}
        self.log_lock = Lock()
        for filename, destination, key in (
            ("commands", self.commands, "command_id"),
            ("results", self.completed, "command_id"),
        ):
            path = self.directory / (filename + ".jsonl")
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    destination[row[key]] = row

    def log(self, kind, value):
        with (
            self.log_lock,
            (self.directory / (kind + ".jsonl")).open("a", encoding="utf-8") as f,
        ):
            f.write(json.dumps(value, ensure_ascii=False) + "\n")

    def release_review(self, vehicle_id, candidate_id, reason):
        """Release resources after an incomplete review; never emit RESUME_SEARCH."""
        result = dict(vehicle_id=vehicle_id, candidate_id=candidate_id, reason=reason)
        try:
            if not self.stop.is_set():
                self.adapter.restore_search_camera()
            result["status"] = "success"
        except Exception as exc:
            result.update(status="failed", error=str(exc))
        with self.lock:
            self.states[vehicle_id] = "REVIEW_INCOMPLETE"
            self.log("review-cleanup", result)
        return result

    def execute(self, command):
        command = Command.model_validate(command)
        with self.lock:
            old = self.commands.get(command.command_id)
            if old:
                if old != command.model_dump(mode="json"):
                    raise ValueError("command ID reused with different payload")
                return self.completed.get(
                    command.command_id,
                    dict(
                        command_id=command.command_id,
                        status="failed",
                        reason="interrupted_before_restart; reconcile before retry",
                    ),
                )
            if self.states.get(command.vehicle_id) == "REVIEWING":
                raise ValueError("vehicle already owned by review")
            self.states[command.vehicle_id] = "REVIEWING"
            self.log(
                "state-events",
                dict(
                    vehicle_id=command.vehicle_id,
                    state="REVIEWING",
                    reason=command.action,
                    timestamp=time.time(),
                ),
            )
            self.commands[command.command_id] = command.model_dump(mode="json")
            self.log("commands", self.commands[command.command_id])
        start = time.monotonic()
        result = dict(
            schema_version=command.schema_version,
            command_id=command.command_id,
            vehicle_id=command.vehicle_id,
            candidate_id=command.candidate_id,
            status="success",
            reason="",
            started_at=time.time(),
        )
        try:
            context = ExecutionContext(command, self.stop)
            context.check()
            result.update(self.adapter.execute(command, context))
            context.check()
        except NotImplementedError as exc:
            result.update(status="unsupported", reason=str(exc))
        except TimeoutError as exc:
            result.update(status="timeout", reason=str(exc))
        except InterruptedError as exc:
            result.update(status="cancelled", reason=str(exc))
        except Exception as exc:
            result.update(status="failed", reason=f"{type(exc).__name__}: {exc}")
        finally:
            result.update(elapsed_s=time.monotonic() - start, ended_at=time.time())
            from backend.simulation.candidates import CandidateStore

            if isinstance(getattr(self.adapter, "candidates", None), CandidateStore):
                self.log(
                    "candidate-events",
                    dict(
                        command_id=command.command_id,
                        candidate=self.adapter.candidates.items.get(
                            command.candidate_id
                        ),
                    ),
                )
            with self.lock:
                self.completed[command.command_id] = deepcopy(result)
                self.log("results", result)
                self.states[command.vehicle_id] = (
                    "SEARCHING"
                    if command.action == "RESUME_SEARCH"
                    and result["status"] == "success"
                    else "REVIEW_PENDING"
                )
                self.log(
                    "state-events",
                    dict(
                        vehicle_id=command.vehicle_id,
                        state=self.states[command.vehicle_id],
                        reason=result["status"],
                        timestamp=time.time(),
                    ),
                )
        return result
