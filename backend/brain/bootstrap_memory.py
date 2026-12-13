"""Live, unverified exploration memory, isolated from frozen evaluation releases."""

import json
import os
import time
from hashlib import sha256
from pathlib import Path
from threading import RLock

from pydantic import BaseModel, ConfigDict, Field

from backend.simulation.primitive_protocol import OBSERVATION_ACTIONS


class BootstrapNote(BaseModel):
    model_config = ConfigDict(extra="forbid")
    based_on_command_id: str
    outcome: str = Field(
        pattern="^(progress|recoverable_failure|unrecoverable_failure)$"
    )
    summary: str = Field(min_length=1, max_length=400)
    rule_hypothesis: str = Field(default="", max_length=400)
    retract_rule_ids: list[str] = Field(default_factory=list, max_length=5)


_locks = {}
_registry_lock = RLock()


class BootstrapMemory:
    def __init__(self, path):
        self.path = Path(os.path.abspath(path))
        with _registry_lock:
            self.lock = _locks.setdefault(os.path.normcase(str(self.path)), RLock())

    def initialize(self, *, max_model_calls):
        with self.lock:
            if not self.path.exists():
                self._save(
                    dict(
                        schema_version=1,
                        stage="exploration",
                        formal_release=False,
                        max_model_calls=max_model_calls,
                        used_model_calls=0,
                        groups={},
                        global_hypotheses=[],
                    )
                )
            state = self.read()
            if state["max_model_calls"] != max_model_calls:
                raise ValueError("working memory model-call budget changed")

    def read(self):
        state = json.loads(self.path.read_text(encoding="utf-8"))
        if (
            state.get("stage") != "exploration"
            or state.get("formal_release") is not False
        ):
            raise ValueError("not an exploration working memory")
        return state

    def _save(self, state):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        for attempt in range(6):
            try:
                temp.replace(self.path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(0.02 * (attempt + 1))

    def _record(self, state, event):
        event = dict(timestamp=time.time(), **event)
        with self.path.with_suffix(".jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        self._save(state)

    def claim_model_call(self):
        with self.lock:
            state = self.read()
            if state["used_model_calls"] >= state["max_model_calls"]:
                return False
            state["used_model_calls"] += 1
            self._record(
                state, dict(type="model_call", count=state["used_model_calls"])
            )
            return True

    def context(self, group):
        with self.lock:
            state = self.read()
            info = state["groups"].get(group, {})
            return dict(
                status="unverified_exploration_only",
                task_experience=info.get("steps", [])[-8:],
                previous_attempt=info.get("last_attempt"),
                task_cards=[
                    c
                    for c in info.get("cards", [])
                    if any(s["action"] in OBSERVATION_ACTIONS for s in c["procedure"])
                ][-3:],
                global_hypotheses=[
                    h for h in state["global_hypotheses"] if h["status"] == "draft"
                ][-8:],
                remaining_model_calls=state["max_model_calls"]
                - state["used_model_calls"],
                policy="Hypotheses may be wrong. Re-ground from live observations. Never treat them as identity proof.",
            )

    def observe(self, group, run_id, command, result, note=None):
        with self.lock:
            state = self.read()
            info = state["groups"].setdefault(group, {})
            row = dict(
                run_id=run_id,
                command_id=command.command_id,
                action=command.action,
                execution_status=result["status"],
                identity_result_independently_verified=False,
                outcome="progress"
                if result["status"] == "success"
                else "recoverable_failure",
            )
            if command.schema_version == 2:
                progress = result.get("task_progress", {})
                resolved = command.action == "UPDATE_CANDIDATE" and result.get(
                    "candidate", {}
                ).get("identity") in {"confirmed_person", "rejected_nonperson"}
                row["task_progress"] = progress
                row["outcome"] = (
                    "progress"
                    if any(progress.values()) or resolved
                    else "recoverable_failure"
                )
            if note is not None:
                # A model diagnosis must refer to the previous executed command, never an invented event.
                steps = info.get("steps", [])
                if any(s.get("command_id") == note.based_on_command_id for s in steps):
                    row["agent_diagnosis"] = note.model_dump()
                    for hypothesis in state["global_hypotheses"]:
                        if hypothesis.get("rule_id") in note.retract_rule_ids:
                            hypothesis.update(
                                status="deprecated",
                                counterexample_command_id=note.based_on_command_id,
                            )
                    if note.rule_hypothesis:
                        hypothesis = dict(
                            rule_id=sha256(
                                (
                                    group
                                    + note.based_on_command_id
                                    + note.rule_hypothesis
                                ).encode()
                            ).hexdigest()[:16],
                            status="draft",
                            source_run=run_id,
                            source_group=group,
                            based_on_command_id=note.based_on_command_id,
                            advice=note.rule_hypothesis,
                        )
                        old = [
                            h
                            for h in state["global_hypotheses"]
                            if h["advice"] != hypothesis["advice"]
                        ]
                        state["global_hypotheses"] = (old + [hypothesis])[-40:]
            info["steps"] = (info.get("steps", []) + [row])[-60:]
            self._record(
                state, dict(type="primitive_feedback", group=group, feedback=row)
            )

    def failure(self, group, run_id, kind):
        with self.lock:
            state = self.read()
            info = state["groups"].setdefault(group, {})
            row = dict(
                run_id=run_id,
                action="MODEL_DECISION",
                execution_status="failed",
                outcome="recoverable_failure",
                error_type=kind,
            )
            info["steps"] = (info.get("steps", []) + [row])[-60:]
            self._record(
                state, dict(type="decision_failure", group=group, feedback=row)
            )

    def sampling_failure(self, group, run_id, stratum, reason):
        with self.lock:
            state = self.read()
            info = state["groups"].setdefault(group, {})
            row = dict(
                run_id=run_id,
                action="INITIALIZE_SCENE",
                execution_status="failed",
                outcome="recoverable_failure",
                environment=stratum,
                reason=reason,
                model_called=False,
                independently_verified=False,
            )
            info["steps"] = (info.get("steps", []) + [row])[-60:]
            self._record(
                state, dict(type="sampling_failure", group=group, feedback=row)
            )

    def finish_attempt(self, group, run_id, status, cards=()):
        with self.lock:
            state = self.read()
            info = state["groups"].setdefault(group, {})
            info["last_attempt"] = dict(
                run_id=run_id, status=status, independently_verified=False
            )
            # Keep diverse, cheaper executable skeletons as hypotheses, not certified successful solutions.
            old = info.get("cards", [])
            for card in cards:
                if card.quality == "diagnostic_only" or not any(
                    s.action in OBSERVATION_ACTIONS for s in card.procedure
                ):
                    continue
                public = dict(
                    memory_id=card.memory_id,
                    tags=card.tags,
                    status="draft",
                    procedure=[s.model_dump() for s in card.procedure],
                    failures=card.failures,
                    elapsed_s=card.costs.get("elapsed_s", 0),
                )
                signature = [s["action"] for s in public["procedure"]]
                same = [
                    c
                    for c in old
                    if [s["action"] for s in c["procedure"]] == signature
                    and c.get("tags", []) == public["tags"]
                ]
                if not same or (len(public["failures"]), public["elapsed_s"]) < min(
                    (len(c["failures"]), c["elapsed_s"]) for c in same
                ):
                    old = [c for c in old if c not in same] + [public]
            info["cards"] = old[-10:]
            self._record(
                state,
                dict(
                    type="attempt_finished", group=group, outcome=info["last_attempt"]
                ),
            )
