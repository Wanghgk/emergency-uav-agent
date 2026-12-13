"""Local, owned bootstrap jobs and a read-only UE spectator feed."""

import json
import os
import re
import socket
import subprocess
import sys
import time
from threading import Lock, Thread
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.brain.llm_services import (
    API_SERVICES,
    service_model,
    service_options,
    validate_model_id,
)
from backend.simulation.bootstrap_observer import ObserverView, capture_observer
from backend.simulation.mission_manifest import write_manifest

from . import launch

ROOT = launch.ROOT
SESSIONS = ROOT / "data" / "bootstrap-sessions"
MANIFEST = ROOT / "configs" / "primitive-bootstrap.json"
router = APIRouter(prefix="/api/bootstrap")
active: tuple[str, subprocess.Popen] | None = None
camera_lock = Lock()


class BootstrapRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenes: list[str] = Field(min_length=1, max_length=3)
    duration_minutes: int = Field(default=360, strict=True, ge=1, le=1440)
    max_model_calls: int = Field(default=240, strict=True, ge=1, le=10000)
    api_service: Literal["deepseek", "openrouter"] = "deepseek"
    model: str | None = Field(default=None, min_length=1, max_length=200)

    @field_validator("model")
    @classmethod
    def valid_model(cls, value):
        return validate_model_id(value) if value is not None else None


def read_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {} if default is None else default


def local_request(request):
    if request.headers.get("sec-fetch-site") == "cross-site":
        raise HTTPException(403, "请从本机自举页面操作。")


def running():
    return active is not None and active[1].poll() is None


def runner_busy():
    """Also detect a CLI runner between scenes, when the RPC port is free."""
    path = SESSIONS / "runner.lock"
    if not path.exists():
        return False
    try:
        with path.open("r+b") as stream:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except OSError:
        return True


def scene_cases():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    result = {}
    for case in manifest["runs"]:
        if case["split"] != "exploration" or case.get("init_mode") != "nearfield":
            continue
        task, _, _ = launch.load_task(launch.ESAR, "task_data.json", case["task_id"])
        result[task.map_name] = case
    return manifest, result


@router.get("/options")
def options():
    try:
        _, cases = scene_cases()
        scenes = []
        for name, case in cases.items():
            task, _, _ = launch.load_task(
                launch.ESAR, "task_data.json", case["task_id"]
            )
            try:
                launch.launch_args(
                    launch.MAPS, launch.ESAR / "settings/settings.json", task
                )
                available = True
            except (OSError, ValueError):
                available = False
            scenes.append(
                dict(id=name, name=launch.LABELS.get(name, name), available=available)
            )
        weights_ready = all(
            (launch.WEIGHTS / n).is_file() for n in ("yolo11s-visdrone-person.onnx",)
        )
        return dict(
            scenes=scenes,
            deepseek_available=bool(os.getenv("DeepseekApikey", "").strip()),
            api_services=service_options(),
            weights_ready=weights_ready,
        )
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(503, "自举配置或官方资源尚未就绪。") from exc


def directory_for(session):
    if not re.fullmatch(r"web-[0-9a-f]{32}", session):
        raise HTTPException(404, "自举会话不存在。")
    directory = SESSIONS / session
    if not (directory / "web.json").is_file():
        raise HTTPException(404, "自举会话不存在。")
    return directory


def tail(path, size=12000):
    try:
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - size))
            return stream.read(size).decode("utf-8", errors="replace")
    except OSError:
        return ""


def snapshot(session, *, detail=True):
    directory = directory_for(session)
    job = read_json(directory / "web.json")
    state = read_json(directory / "session.json")
    owned = active is not None and active[0] == session and running()
    if job.get("status") in {"starting", "running", "stopping"}:
        status = (
            "stopping"
            if (directory / "STOP").exists()
            else "running"
            if state
            else "starting"
        )
        job["status"] = status if owned else "detached"
    entries = state.get("entries", [])
    memory = read_json(directory / "working-memory.json")
    elapsed = (
        (time.time() - job["started_at"])
        if owned
        else job.get("elapsed_seconds", state.get("spent_wall_s", 0))
    )
    result = {
        **job,
        "session": session,
        "owned": owned,
        "can_stop": owned and not (directory / "STOP").exists(),
        "elapsed_seconds": max(0, elapsed),
        "stop_reason": state.get("stop_reason"),
        "attempts": len(entries),
        "episodes": len({e.get("episode_id", e["run_id"]) for e in entries}),
        "completed_attempts": sum(e["status"] != "running" for e in entries),
        "used_model_calls": memory.get("used_model_calls", 0),
        "task_cards": sum(
            len(g.get("cards", [])) for g in memory.get("groups", {}).values()
        ),
        "global_hypotheses": len(memory.get("global_hypotheses", [])),
        "entries": entries[-60:],
    }
    if detail:
        current = entries[-1] if entries else None
        run_id = current["run_id"] if current else None
        report = read_json(ROOT / "data/missions" / f"{run_id}.json") if run_id else {}
        observations = [
            e for e in report.get("events", []) if e["type"] == "observation"
        ]
        frame = observations[-1] if observations else None
        commands, outcomes = [], []
        if run_id:
            trace = ROOT / "data/primitive-runs" / run_id / "Drone0"
            for name, target in (
                ("commands.jsonl", commands),
                ("results.jsonl", outcomes),
            ):
                for line in tail(trace / name, 48000).splitlines():
                    try:
                        target.append(json.loads(line))
                    except ValueError:
                        continue
        result.update(
            current=current,
            run_status=report.get("status"),
            sampling_stratum=report.get("sampling_stratum"),
            people=report.get("people_results", []),
            frame_id=frame.get("frame_id") if frame else None,
            commands=commands[-16:],
            results=outcomes[-16:],
            phase=report.get("phase")
            or (
                "failed"
                if report.get("status") == "failed"
                else "acquiring_first_detection"
                if report.get("status") == "starting" and frame
                else "reviewing"
                if report.get("status") == "running"
                else None
            ),
            phase_error=next(
                (
                    e.get("reason")
                    for e in reversed(report.get("events", []))
                    if e["type"] in {"error", "primitive_review_error"}
                ),
                None,
            ),
            review_exit=report.get("bootstrap_outcome", {}).get("review_exit"),
            review_end_reason=report.get("bootstrap_outcome", {}).get("reason"),
            observer_ready=owned
            and current is not None
            and current["status"] == "running"
            and report.get("status") in {"starting", "running"}
            and any(e["type"] == "observer_ready" for e in report.get("events", [])),
            logs=tail(directory / "supervisor.log")
            + ("\n" + tail(directory / f"{run_id}.log") if run_id else ""),
        )
    return result


@router.get("/sessions")
def sessions():
    records = sorted(
        SESSIONS.glob("web-*/web.json"), key=lambda p: p.stat().st_mtime, reverse=True
    )
    return [
        snapshot(p.parent.name, detail=False)
        for p in records[:30]
        if re.fullmatch(r"web-[0-9a-f]{32}", p.parent.name)
    ]


@router.get("/sessions/{session}")
def session_status(session: str):
    return snapshot(session)


def monitor(session, process):
    global active
    code = process.wait()
    with launch.lock:
        directory = SESSIONS / session
        job = read_json(directory / "web.json")
        job.update(
            status="finished" if code == 0 else "failed",
            exit_code=code,
            elapsed_seconds=max(0, time.time() - job["started_at"]),
        )
        write_manifest(directory / "web.json", job)
        if active == (session, process):
            active = None


@router.post("/sessions", status_code=202)
def start(payload: BootstrapRequest, request: Request):
    global active
    local_request(request)
    with launch.lock:
        if running() or launch.active_mission_id() or runner_busy():
            raise HTTPException(409, "已有任务或自举正在运行，请先结束。")
        with socket.socket() as probe:
            probe.settimeout(0.3)
            if probe.connect_ex((launch.HOST, launch.PORT)) == 0:
                raise HTTPException(409, "已有 AirSim 场景正在运行。")
        ready = options()
        names = payload.scenes
        available = {s["id"] for s in ready["scenes"] if s["available"]}
        if len(set(names)) != len(names) or not set(names) <= available:
            raise HTTPException(422, "请选择不重复且已安装的场景。")
        service = API_SERVICES[payload.api_service]
        if not os.getenv(service["key_env"], "").strip():
            raise HTTPException(422, f"请在后端环境配置 {service['key_env']}。")
        if not ready["weights_ready"]:
            raise HTTPException(422, "请安装本地检测模型。")
        try:
            model = service_model(payload.api_service, payload.model)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        manifest, cases = scene_cases()
        session = "web-" + uuid4().hex
        directory = SESSIONS / session
        selected = {**manifest, "runs": [{**cases[n], "observer": True} for n in names]}
        job = dict(
            session=session,
            status="starting",
            scenes=names,
            duration_minutes=payload.duration_minutes,
            max_model_calls=payload.max_model_calls,
            api_service=payload.api_service,
            model=model,
            started_at=time.time(),
        )
        command = [
            sys.executable,
            "-u",
            "-m",
            "scripts.bootstrap_primitive_memory",
            "explore",
            str(directory / "manifest.json"),
            "--planner",
            payload.api_service,
            "--session",
            session,
            "--session-seconds",
            str(payload.duration_minutes * 60),
            "--max-model-calls",
            str(payload.max_model_calls),
            "--round-robin",
        ]
        child_env = os.environ.copy()
        child_env[service["model_env"]] = model
        try:
            directory.mkdir(parents=True)
            write_manifest(directory / "manifest.json", selected)
            write_manifest(directory / "web.json", job)
            with (directory / "supervisor.log").open("ab") as stream:
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    env=child_env,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
        except OSError as exc:
            if directory.exists():
                write_manifest(directory / "web.json", {**job, "status": "failed"})
            raise HTTPException(503, "无法启动自举进程，请查看本机日志。") from exc
        active = (session, process)
        Thread(target=monitor, args=(session, process), daemon=True).start()
        return snapshot(session)


@router.post("/sessions/{session}/stop")
def stop(session: str, request: Request):
    local_request(request)
    with launch.lock:
        directory = directory_for(session)
        if not running() or active[0] != session:
            raise HTTPException(409, "该会话不归当前服务管理，无法停止。")
        (directory / "STOP").touch()
        return snapshot(session)


@router.get("/sessions/{session}/observer")
def observer(session: str, view: Annotated[ObserverView, Query()], request: Request):
    local_request(request)
    directory = directory_for(session)
    if not running() or active[0] != session:
        raise HTTPException(409, "当前没有可观看的自举仿真。")
    state = read_json(directory / "session.json")
    entries = state.get("entries", [])
    if not entries or entries[-1]["status"] != "running":
        raise HTTPException(409, "正在切换场景。")
    report = read_json(ROOT / "data/missions" / (entries[-1]["run_id"] + ".json"))
    ready = next(
        (e for e in report.get("events", []) if e["type"] == "observer_ready"), None
    )
    if report.get("status") not in {"starting", "running"} or not ready:
        raise HTTPException(409, "等待首检初始化完成。")
    if not camera_lock.acquire(blocking=False):
        raise HTTPException(429, "画面采集中，请稍后重试。")
    try:
        import airsim

        client = airsim.MultirotorClient(
            ip=launch.HOST, port=launch.PORT, timeout_value=3
        )
        try:
            image = capture_observer(client, airsim, ready["offset_ned_m"], view)
        finally:
            rpc = client.client
            rpc.close()
            # msgpackrpc creates a fresh Tornado loop per client, but close()
            # only closes its transport. Release its timer and FDs as well.
            rpc._loop.dettach_periodic_callback()
            rpc._loop._ioloop.clear_current()
            rpc._loop._ioloop.close(all_fds=True)
        return Response(
            image, media_type="image/png", headers={"Cache-Control": "no-store"}
        )
    except Exception as exc:
        raise HTTPException(503, "UE 画面暂不可用，可能正在切换场景。") from exc
    finally:
        camera_lock.release()
