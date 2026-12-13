"""Supervisor side of the sequential, persistent UE worker."""

import json
import subprocess
import sys
import time
from uuid import uuid4

from backend.simulation.mission_manifest import write_manifest


class Attempt:
    def __init__(self, process, result):
        self.process, self.result, self.pid = process, result, process.pid

    def poll(self):
        if self.result.is_file():
            return json.loads(self.result.read_text(encoding="utf-8"))["code"]
        return self.process.poll()

    def wait(self, timeout=None):
        deadline = time.monotonic() + timeout if timeout is not None else float("inf")
        while (code := self.poll()) is None:
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired("bootstrap attempt", timeout)
            time.sleep(0.1)
        return code


class PersistentSceneWorker:
    def __init__(self, directory):
        self.directory = directory.resolve() / "scene-worker"
        self.process = None

    def submit(self, command, log):
        if self.process is None or self.process.poll() is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            (self.directory / "SHUTDOWN").unlink(missing_ok=True)
            (self.directory / "request.json").unlink(missing_ok=True)
            with (self.directory / "worker.log").open("ab") as stream:
                self.process = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "scripts.scene_worker",
                        str(self.directory),
                    ],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
        request_id = uuid4().hex
        write_manifest(
            self.directory / "request.json",
            dict(id=request_id, args=command[3:], log=str(log.resolve())),
        )
        return Attempt(self.process, self.directory / f"{request_id}.json")

    def close(self):
        if self.process is not None and self.process.poll() is None:
            (self.directory / "SHUTDOWN").touch()
            try:
                self.process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(self.process.pid)],
                    capture_output=True,
                    check=False,
                )
                self.process.wait(timeout=15)
        self.process = None
