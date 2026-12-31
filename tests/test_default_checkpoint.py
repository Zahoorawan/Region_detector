"""The app must use the ID card model when it exists, and best.pt otherwise."""
from regiondet.utils import config


def test_default_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    best, card = tmp_path / "checkpoints" / "best.pt", tmp_path / config.CARD_CHECKPOINT
    assert config.default_checkpoint() == best
    card.parent.mkdir(parents=True)
    card.touch()
    assert config.default_checkpoint() == card
    assert config.default_checkpoint("checkpoints_smoke") == tmp_path / "checkpoints_smoke" / "best.pt"
