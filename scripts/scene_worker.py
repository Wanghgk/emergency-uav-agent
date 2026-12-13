"""Private file-mailbox worker; owns the UE process until the session ends."""

import argparse
import contextlib
import json
import time
import traceback
from pathlib import Path

from backend.simulation.mission_manifest import write_manifest
from backend.simulation.reusable_scene import ReusableScene
from scripts.run_nearfield_bootstrap import argument_parser, run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory.resolve()
    root = Path("data/bootstrap-sessions").resolve()
    if not directory.is_relative_to(root):
        raise ValueError("worker mailbox must be inside bootstrap sessions")
    host = ReusableScene()
    last_request = None
    try:
        while not (directory / "SHUTDOWN").exists():
            path = directory / "request.json"
            if not path.is_file():
                time.sleep(0.1)
                continue
            request = json.loads(path.read_text(encoding="utf-8"))
            request_id = request["id"]
            if request_id == last_request:
                time.sleep(0.1)
                continue
            if not request_id.isalnum():
                raise ValueError("invalid request identifier")
            last_request = request_id
            output = Path(request["log"]).resolve()
            if not output.is_relative_to(directory.parent):
                raise ValueError("worker log outside session")
            code = 0
            with (
                output.open("a", encoding="utf-8") as stream,
                contextlib.redirect_stdout(stream),
                contextlib.redirect_stderr(stream),
            ):
                try:
                    args = argument_parser().parse_args(request["args"])
                    run(args, scene_host=host)
                except Exception:
                    traceback.print_exc()
                    code = 1
            write_manifest(directory / f"{request_id}.json", dict(code=code))
    finally:
        host.close()


if __name__ == "__main__":
    main()
