"""Own one UE scene across sequential bootstrap executions."""

from contextlib import contextmanager
from hashlib import sha256
from uuid import uuid4

from .session import simulator


class ReusableScene:
    def __init__(self):
        self.context = None
        self.connection = None
        self.key = None
        self.detector = None
        self.reused = False
        self.instance_id = None
        self.sampling_atlas = {}

    @contextmanager
    def acquire(self, maps, settings, task):
        key = (
            str(maps.resolve()),
            task.map_name,
            task.snapshot_id,
            task.weather_id,
            task.time_of_day,
            sha256(settings.read_bytes()).hexdigest(),
        )
        self.reused = self.connection is not None and key == self.key
        if not self.reused:
            self.close()
            context = simulator(maps, settings, task)
            self.connection = context.__enter__()
            self.context, self.key = context, key
            self.instance_id = uuid4().hex
        client, api = self.connection
        # Finish old motion before resetting physics. Candidate/runtime state is
        # constructed afresh by the caller for each execution.
        client.cancelLastTask(vehicle_name="Drone0")
        client.simPause(False)
        client.reset()
        for name in client.simListSceneObjects("PrimitiveBootstrapPerson.*"):
            if not client.simDestroyObject(name):
                raise RuntimeError("could not remove previous bootstrap person")
        yield client, api

    def close(self):
        context = self.context
        self.context = self.connection = self.key = None
        self.sampling_atlas.clear()
        if context is not None:
            context.__exit__(None, None, None)
