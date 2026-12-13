from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('ultralytics')

from latest_trainer import LatestOnlyTrainer  # noqa: E402


def fake_trainer(tmp_path):
    trainer = object.__new__(LatestOnlyTrainer)
    trainer.wdir = tmp_path
    trainer.last = trainer.best = tmp_path / 'last.pt'
    trainer.save_period = -1
    trainer.epoch = 0
    trainer.best_fitness = trainer.fitness = 0.2
    model = torch.nn.Linear(2, 1)
    trainer.ema = SimpleNamespace(ema=model, updates=1)
    trainer.optimizer = torch.optim.AdamW(model.parameters())
    trainer.scaler = SimpleNamespace(state_dict=lambda: {})
    trainer.args = SimpleNamespace(epochs=200)
    trainer.metrics = {}
    trainer.read_results_csv = lambda: {}
    return trainer


def test_overwrites_single_resumable_checkpoint(tmp_path):
    trainer = fake_trainer(tmp_path)
    trainer.save_model()
    trainer.epoch = 1
    trainer.fitness = 0.1  # Latest must update even when validation score decreases.
    trainer.save_model()
    assert [p.name for p in tmp_path.iterdir()] == ['last.pt']
    checkpoint = torch.load(trainer.last, weights_only=False, map_location='cpu')
    assert checkpoint['epoch'] == 1
    assert checkpoint['optimizer'] is not None
    assert checkpoint['ema'] is not None


def test_failed_save_preserves_previous_checkpoint(tmp_path, monkeypatch):
    from ultralytics.models.yolo.detect import DetectionTrainer

    trainer = fake_trainer(tmp_path)
    trainer.save_model()
    previous = trainer.last.read_bytes()

    def fail(self):
        self.last.write_bytes(b'incomplete')
        raise OSError('simulated disk error')

    monkeypatch.setattr(DetectionTrainer, 'save_model', fail)
    with pytest.raises(OSError, match='disk error'):
        trainer.save_model()
    assert trainer.last.read_bytes() == previous
    assert [p.name for p in tmp_path.iterdir()] == ['last.pt']


@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf')])
def test_nonfinite_loss_stops_before_checkpoint(value):
    with pytest.raises(FloatingPointError, match='Non-finite loss'):
        LatestOnlyTrainer.check_finite_loss(SimpleNamespace(loss=torch.tensor(value)))


def test_finite_loss_can_continue():
    LatestOnlyTrainer.check_finite_loss(SimpleNamespace(loss=torch.tensor(1.0)))
