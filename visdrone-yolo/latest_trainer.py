"""Keep one resumable checkpoint, replacing it atomically after each epoch."""

import os

import torch
from ultralytics.models.yolo.detect import DetectionTrainer


class LatestOnlyTrainer(DetectionTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.best = self.last
        self.save_period = -1
        self.args.save_period = -1
        self.args.save = True
        if self.args.time is None:
            self.args.time = 4.0
        self.add_callback('on_train_batch_end', self.check_finite_loss)

    @staticmethod
    def check_finite_loss(trainer):
        if not torch.isfinite(trainer.loss.detach()).all():
            raise FloatingPointError('Non-finite loss; stopped before saving invalid weights')

    def save_model(self):
        destination = self.last
        temporary = destination.with_suffix('.pt.pending')
        self.last = self.best = temporary
        try:
            super().save_model()
            os.replace(temporary, destination)
        finally:
            self.last = self.best = destination
            temporary.unlink(missing_ok=True)

    def final_eval(self):
        # Base final_eval strips optimizer/epoch from last.pt. Keep resume state.
        if self.last.exists():
            self.validator.args.plots = False
            self.validator.args.compile = False
            self.metrics = self.validator(model=str(self.last))
            self.metrics.pop('fitness', None)
