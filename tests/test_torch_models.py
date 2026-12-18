"""Checkpoint round-trip and tiny training run (needs torch + segmentation_models_pytorch)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
smp = pytest.importorskip("segmentation_models_pytorch")

from orthoextract.config import ModelConfig  # noqa: E402
from orthoextract.models.torch_models import SMPSegmenter  # noqa: E402


def _tiny_dataset(root, n=6, size=64):
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        (root / split).mkdir(parents=True)
        for i in range(n):
            img = rng.integers(0, 255, (3, size, size), dtype=np.uint8)
            mask = np.zeros((size, size), np.uint8)
            mask[10:30, 10:30] = 1
            img[:, 10:30, 10:30] = 200
            np.savez_compressed(root / split / f"{i}.npz", image=img, mask=mask)
    (root / "dataset.json").write_text(json.dumps({
        "classes": ["background", "building"], "gsd": 0.3, "tile_size": size, "in_channels": 3,
        "class_pixel_fraction": [0.9, 0.1]}))


def test_train_and_infer(tmp_path):
    from orthoextract.training.train import train_model

    _tiny_dataset(tmp_path / "data")
    ckpt = tmp_path / "m.pt"
    # encoder_weights="imagenet" would download; patch create_model to skip downloads
    orig = smp.create_model

    def no_download(*a, **k):
        k["encoder_weights"] = None
        return orig(*a, **k)

    smp.create_model = no_download
    try:
        res = train_model(str(tmp_path / "data"), str(ckpt), arch="Unet", encoder="resnet18", epochs=2,
                          batch_size=2, num_workers=0, device="cpu", patience=0)
    finally:
        smp.create_model = orig
    assert ckpt.exists() and res["history"]
    seg = SMPSegmenter("m", ModelConfig(backend="smp", weights=str(ckpt)), "cpu", "fp32")
    out = seg.predict(np.random.rand(2, 3, 64, 64).astype(np.float32))
    assert set(out) == {"building"} and out["building"].shape == (2, 64, 64)
    assert 0 <= out["building"].min() and out["building"].max() <= 1
