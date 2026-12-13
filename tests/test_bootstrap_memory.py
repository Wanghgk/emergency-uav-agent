from concurrent.futures import ThreadPoolExecutor

import pytest

from backend.brain.bootstrap_memory import BootstrapMemory, BootstrapNote
from backend.brain.memory import ProcedureStep
from backend.cerebellum.primitives import ReviewAdapter
from backend.simulation.candidates import CandidateStore
from backend.simulation.primitive_runtime import Command, PrimitiveRuntime


def command(action="OBSERVE", cid="c"):
    return Command(
        command_id="one",
        vehicle_id="Drone0",
        candidate_id=cid,
        based_on_observation="a" * 32,
        action=action,
    )


def test_working_memory_updates_immediately_and_survives_reset(tmp_path):
    path = tmp_path / "working.json"
    memory = BootstrapMemory(path)
    memory.initialize(max_model_calls=10)
    c = command()
    memory.observe("group", "run-before-reset", c, {"status": "failed"})
    reopened = BootstrapMemory(path)
    assert (
        reopened.context("group")["task_experience"][-1]["outcome"]
        == "recoverable_failure"
    )
    second = command("REQUEST_EVIDENCE")
    second.command_id = "two"
    note = BootstrapNote(
        based_on_command_id="one",
        outcome="recoverable_failure",
        summary="Observation failed; request context first.",
        rule_hypothesis="After failed observation inspect capability before retrying.",
    )
    reopened.observe("group", "run-after-reset", second, {"status": "success"}, note)
    context = memory.context("group")
    assert context["global_hypotheses"][0]["status"] == "draft"
    assert "run-before-reset" in path.with_suffix(".jsonl").read_text()
    assert not list(tmp_path.glob("memory-releases/*"))


def test_model_budget_is_shared_by_threads_and_persistent(tmp_path):
    memory = BootstrapMemory(tmp_path / "working.json")
    memory.initialize(max_model_calls=3)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(
                lambda _: BootstrapMemory(memory.path).claim_model_call(), range(20)
            )
        )
    assert sum(results) == 3
    assert memory.read()["used_model_calls"] == 3
    assert not memory.claim_model_call()


def test_reset_is_forbidden_by_default_and_is_not_a_deployment_step(tmp_path):
    adapter = ReviewAdapter(CandidateStore(), lambda: None)
    result = PrimitiveRuntime(tmp_path, adapter).execute(command("RESET"))
    assert result["status"] == "unsupported"
    assert "RESET" not in adapter.capabilities()["actions"]
    with pytest.raises(ValueError, match="deployment"):
        ProcedureStep(action="RESET", binding="current_candidate")


def test_reset_request_is_pending_not_fake_success(tmp_path):
    adapter = ReviewAdapter(CandidateStore(), lambda: None, allow_reset=True)
    adapter.frame = lambda c: None
    result = PrimitiveRuntime(tmp_path, adapter).execute(command("RESET"))
    assert result["status"] == "reset_requested"
    assert result["reset_completed"] is False
    assert result["scope"] == "whole_mission"


def test_unreferenced_agent_claim_is_not_added_to_global_memory(tmp_path):
    memory = BootstrapMemory(tmp_path / "working.json")
    memory.initialize(max_model_calls=10)
    note = BootstrapNote(
        based_on_command_id="invented",
        outcome="progress",
        summary="Claim",
        rule_hypothesis="Unsupported rule",
    )
    memory.observe("g", "r", command(), {"status": "success"}, note)
    assert not memory.context("g")["global_hypotheses"]


def test_contradicted_hypothesis_can_be_retracted_without_erasing_trace(tmp_path):
    memory = BootstrapMemory(tmp_path / "working.json")
    memory.initialize(max_model_calls=5)
    c = command()
    memory.observe("g", "r", c, {"status": "success"})
    note = BootstrapNote(
        based_on_command_id="one",
        outcome="progress",
        summary="Proposed",
        rule_hypothesis="Try the prior observation setup.",
    )
    c.command_id = "two"
    memory.observe("g", "r", c, {"status": "failed"}, note)
    rid = memory.context("g")["global_hypotheses"][0]["rule_id"]
    note = BootstrapNote(
        based_on_command_id="two",
        outcome="recoverable_failure",
        summary="Counterexample",
        retract_rule_ids=[rid],
    )
    c.command_id = "three"
    memory.observe("g", "r", c, {"status": "success"}, note)
    assert not memory.context("g")["global_hypotheses"]
    assert memory.read()["global_hypotheses"][0]["status"] == "deprecated"
    assert "Counterexample" in memory.path.with_suffix(".jsonl").read_text()
