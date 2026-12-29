import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def smoke_cfg(tmp_path_factory):
    """Smoke config with every output path inside a temp folder."""
    from regiondet.utils.config import load_config

    tmp = tmp_path_factory.mktemp("smoke")
    cfg = load_config(ROOT / "configs" / "smoke.yaml")
    for k in cfg["paths"]:
        cfg["paths"][k] = str(tmp / k)
    cfg["sources"]["synthetic"]["max_images"] = 30
    cfg["idcards"]["count"] = 16
    cfg["train"]["epochs"] = 1
    return cfg


@pytest.fixture(scope="session")
def built(smoke_cfg):
    from regiondet.data.build_dataset import build as build_photos
    from regiondet.idcards.build_cards import build as build_cards

    return build_photos(smoke_cfg), build_cards(smoke_cfg)
