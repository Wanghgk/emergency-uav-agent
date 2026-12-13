"""Complete, non-recursive candidate-review transcript and actual image archive."""

from copy import deepcopy
from hashlib import sha256


class ReviewHistory:
    def __init__(self, runtime):
        self.runtime = runtime
        self.steps = []
        self.archive = {}

    def images(self, current):
        keys = []
        for image in current:
            key = (
                image["frame_id"],
                tuple(image["crop_origin"]),
                tuple(image["size"]),
                sha256(image["image_url"].encode()).hexdigest(),
            )
            self.archive.setdefault(key, image)
            if key not in keys:
                keys.append(key)
        return [
            self.archive[k] for k in keys + [k for k in self.archive if k not in keys]
        ]

    def record(self, context, command, result, **details):
        # Earlier steps already hold their input snapshots. Embedding the history
        # in each snapshot would recursively duplicate the entire conversation.
        row = deepcopy(
            dict(
                input_context={
                    k: v for k, v in context.items() if k != "review_history"
                },
                command=command.model_dump(mode="json")
                if command is not None
                else None,
                result={k: v for k, v in result.items() if k != "evidence"},
                returned_image_metadata=[
                    {k: v for k, v in image.items() if k != "image_url"}
                    for image in result.get("evidence", [])
                ],
                **details,
            )
        )
        self.steps.append(row)
        self.runtime.log("review-transcript", row)
