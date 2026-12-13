"""Draft -> independently validated -> immutable, checksummed memory releases."""

import hashlib
import json
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.simulation.primitive_protocol import OBSERVATION_ACTIONS
from backend.simulation.primitive_runtime import Action


class ProcedureStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Action
    binding: Literal["current_candidate", "current_observation", "current_geometry"]
    bindings: dict[str, str] = Field(default_factory=dict)
    parameter_hints: dict[str, float] = Field(default_factory=dict)
    on_failure: str = "Inspect actual result and replan within the remaining budget."

    @model_validator(mode="after")
    def deployment_action(self):
        if self.action == "RESET":
            raise ValueError("RESET cannot enter deployment task cards")
        return self


class Verification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_id: str
    group_id: str
    split: Literal["validation"] = "validation"
    reviewer: str = Field(min_length=1)
    evidence_ref: str = Field(min_length=1)
    independent: Literal[True]
    passed: bool


class TaskCard(BaseModel):
    model_config = ConfigDict(extra="forbid")
    memory_id: str = Field(default_factory=lambda: uuid4().hex)
    status: Literal["draft", "validating", "active", "deprecated"] = "draft"
    source_run: str
    source_candidate: str | None = None
    source_trace_sha256: str = ""
    group_id: str
    split: Literal["exploration"] = "exploration"
    tags: list[str]
    compatibility: dict[str, str]
    procedure: list[ProcedureStep] = Field(min_length=1)
    verifications: list[Verification] = Field(default_factory=list)
    counterexamples: list[str] = Field(default_factory=list)
    failures: list[dict[str, str]] = Field(default_factory=list)
    costs: dict[str, float] = Field(default_factory=dict)
    quality: Literal["procedural", "diagnostic_only"] = "procedural"


class GlobalRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rule_id: str
    conditions: list[str]
    advice: str
    support_cards: list[str] = Field(min_length=2)
    verifications: list[Verification] = Field(min_length=2)
    counterexamples: list[str] = Field(default_factory=list)


def digest(data):
    return hashlib.sha256(data).hexdigest()


class MemoryStore:
    def __init__(self, root=Path("data")):
        self.root = Path(root)

    def draft(
        self,
        trace_directory,
        *,
        source_run,
        group_id,
        tags,
        compatibility,
        split="exploration",
        candidate_id=None,
    ):
        if split != "exploration":
            raise ValueError("only exploration traces can create memory")
        directory = Path(trace_directory)
        commands = [
            json.loads(x)
            for x in (directory / "commands.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        if candidate_id is not None:
            commands = [c for c in commands if c["candidate_id"] == candidate_id]
        candidate_ids = {c["candidate_id"] for c in commands}
        if len(candidate_ids) > 1:
            raise ValueError("draft one candidate trajectory at a time")
        parameter_bindings = dict(
            delta_up_m="Choose a signed vertical change from live observed terrain, scale and clearance; hold horizontal position.",
            purpose="Choose diagnostic or confirmation according to the current evidence need; camera-only views cannot become independent confirmation.",
            stop_on_candidate_reacquired="Stop a bounded diagnostic scan when actual observations re-associate the current candidate.",
            ned_m="Select a new viewpoint from current map NED geometry; never replay source coordinates.",
            offset_forward_right_up_m="Choose a bounded displacement in the current observation horizontal frame.",
            orbit_delta_deg="Choose a signed target-centered arc from current observed localization and independent viewpoint requirements; obey the current total path budget.",
            yaw_deg="Solve from current candidate bearing and current body orientation.",
            pitch_deg="Solve from current candidate bearing and supported camera limits.",
            roi="Current candidate region in the referenced original image.",
            fov_deg="Choose supported FOV from current target scale and calibration.",
            yaw_offsets_deg="Choose bounded angular offsets around current search bearing.",
            evidence_ids="Current candidate evidence IDs, never source IDs.",
            identity="Reassess identity from current independent evidence; do not copy source conclusion.",
        )
        results = {
            r["command_id"]: r
            for r in (
                json.loads(x)
                for x in (directory / "results.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            )
        }
        results = {
            key: row
            for key, row in results.items()
            if key in {c["command_id"] for c in commands}
        }
        trace_hash = digest(
            (directory / "commands.jsonl").read_bytes()
            + (directory / "results.jsonl").read_bytes()
        )
        steps = [
            ProcedureStep(
                action=c["action"],
                binding="current_geometry"
                if c["action"]
                in {"MOVE_TO_VIEWPOINT", "CHANGE_ALTITUDE", "ORBIT_TARGET"}
                else "current_candidate",
                bindings={
                    k: parameter_bindings[k]
                    for k, v in c.get("args", {}).items()
                    if k in parameter_bindings and v is not None and v != []
                },
                parameter_hints={
                    k: c["args"][k]
                    for k in ("count", "interval_s")
                    if k in c.get("args", {}) and c["action"] in OBSERVATION_ACTIONS
                },
            )
            for c in commands
            if c["action"] != "RESET"
            and results.get(c["command_id"], {}).get("status") == "success"
        ]
        card = TaskCard(
            quality="procedural"
            if any(s.action in OBSERVATION_ACTIONS for s in steps)
            else "diagnostic_only",
            memory_id=digest(
                (source_run + str(next(iter(candidate_ids), "")) + trace_hash).encode()
            )[:32],
            source_run=source_run,
            source_candidate=next(iter(candidate_ids), None),
            group_id=group_id,
            tags=tags,
            compatibility=compatibility,
            procedure=steps,
            source_trace_sha256=trace_hash,
            failures=[
                dict(
                    action=c["action"],
                    status=results.get(c["command_id"], {}).get(
                        "status", "interrupted"
                    ),
                )
                for c in commands
                if results.get(c["command_id"], {}).get("status") != "success"
            ],
            costs={"elapsed_s": sum(r.get("elapsed_s", 0) for r in results.values())},
        )
        destination = self.root / "memory-drafts" / (card.memory_id + ".json")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(card.model_dump_json(indent=2), encoding="utf-8")
        return card, destination

    def publish(self, version, cards, rules, *, minimum_groups=2):
        if not version.replace("-", "").replace("_", "").isalnum():
            raise ValueError("invalid release version")
        cards = [TaskCard.model_validate(c) for c in cards]
        if not cards:
            raise ValueError("empty memory release")
        if len({c.memory_id for c in cards}) != len(cards):
            raise ValueError("duplicate task card IDs")
        active = []
        for card in cards:
            if card.status == "deprecated":
                raise ValueError(
                    "deprecated task memory requires revision before publication"
                )
            if card.quality == "diagnostic_only" or not any(
                s.action in OBSERVATION_ACTIONS for s in card.procedure
            ):
                raise ValueError(
                    "management-only trace is not a deployable task memory"
                )
            groups = {
                v.group_id
                for v in card.verifications
                if v.passed
                and v.group_id != card.group_id
                and v.run_id != card.source_run
            }
            if len(groups) < minimum_groups or any(
                not v.passed for v in card.verifications
            ):
                raise ValueError(
                    "task card needs independent successful replay groups; failures require revision"
                )
            card.status = "active"
            active.append(card.model_dump(mode="json"))
        rules = [GlobalRule.model_validate(r) for r in rules]
        ids = {c.memory_id: c for c in cards}
        for rule in rules:
            if (
                len(set(rule.support_cards)) < 2
                or not set(rule.support_cards) <= ids.keys()
            ):
                raise ValueError(
                    "global rule requires at least two active source cards"
                )
            if len({ids[i].group_id for i in rule.support_cards}) < 2:
                raise ValueError("global rule needs distinct exploration groups")
            if len(
                {v.group_id for v in rule.verifications if v.passed}
            ) < minimum_groups or any(not v.passed for v in rule.verifications):
                raise ValueError("global rule needs independent validation")
        payload = json.dumps(
            dict(
                schema_version=1,
                task_cards=active,
                global_rules=[r.model_dump(mode="json") for r in rules],
            ),
            ensure_ascii=False,
            sort_keys=True,
        ).encode()
        release = self.root / "memory-releases" / version
        release.mkdir(parents=True, exist_ok=False)
        (release / "memory.json").write_bytes(payload)
        (release / "manifest.json").write_text(
            json.dumps(dict(version=version, sha256=digest(payload))), encoding="utf-8"
        )
        self.select(version)

    def select(self, version):
        self.read(version)
        pointer = self.root / "memory-releases" / "current.json"
        temporary = pointer.with_suffix(".tmp")
        temporary.write_text(json.dumps({"version": version}), encoding="utf-8")
        temporary.replace(pointer)

    def read(self, version=None):
        if version is None:
            version = json.loads(
                (self.root / "memory-releases/current.json").read_text(encoding="utf-8")
            )["version"]
        if not version.replace("-", "").replace("_", "").isalnum():
            raise ValueError("invalid memory version")
        release = self.root / "memory-releases" / version
        data = (release / "memory.json").read_bytes()
        if (
            digest(data)
            != json.loads((release / "manifest.json").read_text(encoding="utf-8"))[
                "sha256"
            ]
        ):
            raise ValueError("memory checksum mismatch")
        return json.loads(data)

    def retrieve(self, tags, compatibility, *, version=None, limit=3):
        data = self.read(version)
        cards = [
            c
            for c in data["task_cards"]
            if c["status"] == "active"
            and c["compatibility"] == compatibility
            and set(tags) & set(c["tags"])
        ]
        cards.sort(key=lambda c: len(set(tags) & set(c["tags"])), reverse=True)
        selected = cards[:limit]
        ids = {c["memory_id"] for c in selected}
        # Allow-list deployment fields. Raw traces, validation evidence and old coordinates stay offline.
        return dict(
            task_cards=[
                {k: c[k] for k in ("memory_id", "tags", "procedure")} for c in selected
            ],
            global_rules=[
                {k: r[k] for k in ("rule_id", "conditions", "advice")}
                for r in data["global_rules"]
                if set(r["support_cards"]) <= ids and set(tags) & set(r["conditions"])
            ],
        )
