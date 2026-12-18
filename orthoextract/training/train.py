"""Fine-tune a segmentation model on tiles produced by ``make-training-tiles``.

Supported architectures
-----------------------
* Any ``segmentation_models_pytorch`` architecture: ``Unet``, ``UnetPlusPlus``,
  ``DeepLabV3Plus``, ``FPN``, ``Segformer`` (with ``mit_b*`` encoders), ``UPerNet`` ...
  with ImageNet-pretrained encoders (resnet34, efficientnet-b4, mit_b2, ...).
* ``dinov2``: frozen DINOv2 backbone + trainable conv head - strong when you have
  only a few hundred labelled tiles.

Output: an OrthoExtract checkpoint (see ``models/torch_models.py``) usable via a
model entry with ``backend: smp`` (or ``dinov2``) and ``weights: <path>``.
"""

from __future__ import annotations

import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np

from ..exceptions import ConfigError, require
from ..logging_utils import get_logger
from ..raster.preprocessing import IMAGENET_MEAN, IMAGENET_STD

log = get_logger(__name__)


def _augment(img: np.ndarray, mask: np.ndarray, rng: random.Random):
    k = rng.randint(0, 3)
    img, mask = np.rot90(img, k, axes=(1, 2)), np.rot90(mask, k)
    if rng.random() < 0.5:
        img, mask = img[:, :, ::-1], mask[:, ::-1]
    if rng.random() < 0.8:  # radiometric jitter - orthophoto mosaics vary in tone
        gain = rng.uniform(0.8, 1.2)
        bias = rng.uniform(-0.08, 0.08)
        img = np.clip(img * gain + bias, 0, 1)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


def _make_dataset(torch, files: list[Path], train: bool, in_channels: int, mean=None, std=None):
    class TileDataset(torch.utils.data.Dataset):
        def __init__(self):
            self.files = files
            self.rng = random.Random()

        def __len__(self):
            return len(self.files)

        def __getitem__(self, i):
            with np.load(self.files[i]) as z:
                img = z["image"][:in_channels].astype(np.float32) / 255.0
                mask = z["mask"].astype(np.int64)
            if train:
                img, mask = _augment(img, mask, self.rng)
            c = img.shape[0]
            m = np.r_[mean if mean is not None else IMAGENET_MEAN, np.full(max(0, c - 3), 0.5)][:c].reshape(-1, 1, 1)
            s = np.r_[std if std is not None else IMAGENET_STD, np.full(max(0, c - 3), 0.25)][:c].reshape(-1, 1, 1)
            img = ((img - m) / s).astype(np.float32)
            return torch.from_numpy(img), torch.from_numpy(mask)

    return TileDataset()


def _pad_batch(torch, x, y, multiple):
    h, w = x.shape[-2:]
    ph, pw = (multiple - h % multiple) % multiple, (multiple - w % multiple) % multiple
    if ph or pw:
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
        y = torch.nn.functional.pad(y, (0, pw, 0, ph), value=255)
    return x, y


def train_model(
    data_dir: str,
    out_path: str,
    arch: str = "Unet",
    encoder: str = "resnet34",
    epochs: int = 50,
    batch_size: int = 8,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    num_workers: int = 2,
    device: str = "auto",
    amp: bool = True,
    patience: int = 10,
    class_weighting: bool = True,
    dinov2_backbone: str = "facebook/dinov2-small",
    resume: str | None = None,
    seed: int = 42,
) -> dict:
    torch = require("torch", "training")
    from ..device import resolve_device

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    data = Path(data_dir)
    meta_path = data / "dataset.json"
    if not meta_path.exists():
        raise ConfigError(f"{meta_path} not found - run `orthoextract make-training-tiles` first")
    meta = json.loads(meta_path.read_text())
    classes = meta["classes"]
    in_ch = int(meta.get("in_channels", 3))
    train_files = sorted((data / "train").glob("*.npz"))
    val_files = sorted((data / "val").glob("*.npz"))
    if not train_files:
        raise ConfigError(f"No training tiles in {data / 'train'}")
    dev = resolve_device(device)

    # ------------------------------------------------------------------ model
    mean, std = IMAGENET_MEAN, IMAGENET_STD
    is_dino = arch.lower() in ("dinov2", "dino")
    if is_dino:
        from ..models.torch_models import build_dinov2_segmenter_module

        if in_ch != 3:
            raise ConfigError("DINO backbones support RGB (3 bands) only")
        model = build_dinov2_segmenter_module(dinov2_backbone, len(classes))
        pad_multiple = model.patch
        try:  # use the backbone's own normalisation (e.g. DINOv3 SAT-493M differs from ImageNet)
            proc = require("transformers", "DINO backbones").AutoImageProcessor.from_pretrained(dinov2_backbone)
            mean = np.asarray(proc.image_mean, np.float32)
            std = np.asarray(proc.image_std, np.float32)
        except Exception:
            log.warning("Could not read image processor for %s; using ImageNet statistics", dinov2_backbone)
    else:
        smp = require("segmentation_models_pytorch", "training U-Net/DeepLabV3+ models")
        model = smp.create_model(arch, encoder_name=encoder, encoder_weights="imagenet",
                                 in_channels=in_ch, classes=len(classes))
        pad_multiple = 32
    model = model.to(dev)

    # ------------------------------------------------------------------ data
    loader_kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=dev == "cuda",
                     persistent_workers=num_workers > 0)
    train_dl = torch.utils.data.DataLoader(_make_dataset(torch, train_files, True, in_ch, mean, std), shuffle=True,
                                           drop_last=len(train_files) > batch_size, **loader_kw)
    val_dl = (torch.utils.data.DataLoader(_make_dataset(torch, val_files, False, in_ch, mean, std), shuffle=False,
                                          **loader_kw) if val_files else None)

    # ------------------------------------------------------------------ loss / optimiser
    weights = None
    if class_weighting and "class_pixel_fraction" in meta:
        frac = np.asarray(meta["class_pixel_fraction"], np.float64) + 1e-4
        w = 1.0 / np.sqrt(frac)
        weights = torch.tensor(w / w.mean(), dtype=torch.float32, device=dev)
    ce = torch.nn.CrossEntropyLoss(weight=weights, ignore_index=255)

    def dice_loss(logits, target):
        valid = (target != 255)
        t = torch.where(valid, target, torch.zeros_like(target))
        probs = logits.softmax(1)
        onehot = torch.nn.functional.one_hot(t, logits.shape[1]).permute(0, 3, 1, 2).float()
        v = valid.unsqueeze(1).float()
        inter = (probs * onehot * v).sum((0, 2, 3))
        denom = ((probs + onehot) * v).sum((0, 2, 3))
        dice = (2 * inter + 1) / (denom + 1)
        return 1 - dice[1:].mean()  # foreground classes

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    steps = max(1, epochs * len(train_dl))
    warm = min(500, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warm, 1) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1)))
    )
    use_amp = amp and dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch, best, history = 0, -1.0, []
    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"], strict=False)
        if "optimizer" in ck:
            opt.load_state_dict(ck["optimizer"])
        start_epoch = int(ck.get("epoch", 0))
        best = float(ck.get("metrics", {}).get("val_miou", -1))
        log.info("Resumed training from %s (epoch %d)", resume, start_epoch)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".log.csv")
    bad_epochs = 0
    for epoch in range(start_epoch, epochs):
        model.train()
        t0, total = time.time(), 0.0
        for x, y in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            x, y = _pad_batch(torch, x, y, pad_multiple)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = ce(logits, y) + dice_loss(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += float(loss.item()) * x.shape[0]
        train_loss = total / len(train_dl.dataset)

        metrics = {"epoch": epoch + 1, "train_loss": round(train_loss, 5), "time_s": round(time.time() - t0, 1)}
        if val_dl is not None:
            metrics.update(_validate(torch, model, val_dl, len(classes), dev, pad_multiple, classes))
        score = metrics.get("val_miou", -train_loss)
        history.append(metrics)
        log.info("epoch %d/%d %s", epoch + 1, epochs, {k: v for k, v in metrics.items() if not isinstance(v, dict)})
        _append_csv(log_path, metrics)

        state = {k: v for k, v in model.state_dict().items() if not (is_dino and k.startswith("backbone."))}
        ckpt = {
            "arch": "dinov2" if is_dino else arch,
            "encoder": encoder,
            "backbone": dinov2_backbone,
            "in_channels": in_ch,
            "classes": classes,
            "activation": "softmax",
            "mean": [float(v) for v in mean] + [0.5] * (in_ch - 3),
            "std": [float(v) for v in std] + [0.25] * (in_ch - 3),
            "gsd": meta.get("gsd"),
            "tile_size": meta.get("tile_size"),
            "state_dict": state,
            "metrics": metrics,
            "epoch": epoch + 1,
        }
        torch.save({**ckpt, "optimizer": opt.state_dict()}, out.with_name(out.stem + "_last.pt"))
        if score > best:
            best = score
            bad_epochs = 0
            torch.save(ckpt, out)
            log.info("Saved new best checkpoint (score %.4f) -> %s", score, out)
        else:
            bad_epochs += 1
            if patience and bad_epochs >= patience:
                log.info("Early stopping after %d epochs without improvement", patience)
                break
    return {"best_score": best, "history": history, "checkpoint": str(out)}


def _validate(torch, model, dl, k, dev, pad_multiple, classes):
    model.eval()
    conf = torch.zeros((k, k), dtype=torch.int64, device=dev)
    with torch.inference_mode():
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            h, w = x.shape[-2:]
            xp, _ = _pad_batch(torch, x, y, pad_multiple)
            pred = model(xp)[:, :, :h, :w].argmax(1)
            valid = y != 255
            idx = y[valid] * k + pred[valid]
            conf += torch.bincount(idx, minlength=k * k).reshape(k, k)
    conf = conf.cpu().numpy().astype(np.float64)
    tp = np.diag(conf)
    iou = tp / np.maximum(conf.sum(0) + conf.sum(1) - tp, 1)
    prec = tp / np.maximum(conf.sum(0), 1)
    rec = tp / np.maximum(conf.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    per_class = {c: {"iou": round(float(iou[i]), 4), "precision": round(float(prec[i]), 4),
                     "recall": round(float(rec[i]), 4), "f1": round(float(f1[i]), 4)} for i, c in enumerate(classes)}
    return {"val_miou": round(float(iou[1:].mean()), 4), "val_per_class": per_class}


def _append_csv(path: Path, metrics: dict):
    flat = {k: v for k, v in metrics.items() if not isinstance(v, dict)}
    for c, m in metrics.get("val_per_class", {}).items():
        flat[f"iou_{c}"] = m["iou"]
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat))
        if new:
            w.writeheader()
        w.writerow(flat)
