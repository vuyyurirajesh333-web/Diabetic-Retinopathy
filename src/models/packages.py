"""Model packages: weights plus a small JSON file that says how to use them.

A package is two files in ``models/``: ``<name>.pth`` and ``<name>.json``. The
website reads the architecture, input size, calibration and thresholds from the
JSON, so a model trained elsewhere (for example in Colab) works after copying
the two files in. No code change is needed.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


def build_network(meta: dict[str, Any], pretrained: bool = False) -> nn.Module:
    kind = meta["kind"]
    if kind in ("ordinal_grader", "quality", "landmarks"):
        import timm

        return timm.create_model(
            meta["arch"], pretrained=pretrained, num_classes=int(meta["outputs"]),
            drop_rate=float(meta.get("drop_rate", 0.0)),
        )
    if kind == "segmenter":
        import segmentation_models_pytorch as smp

        return smp.Unet(
            encoder_name=meta["arch"], encoder_weights="imagenet" if pretrained else None,
            in_channels=3, classes=len(meta["classes"]), activation=None,
        )
    raise ValueError(f"Unknown model kind: {kind}")


def save_package(name: str, model: nn.Module, meta: dict[str, Any], models_dir: Path = MODELS_DIR) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, models_dir / f"{name}.pth")
    (models_dir / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def load_package(name: str, device: torch.device, models_dir: Path = MODELS_DIR) -> tuple[nn.Module, dict[str, Any]]:
    meta = json.loads((models_dir / f"{name}.json").read_text(encoding="utf-8"))
    model = build_network(meta)
    model.load_state_dict(torch.load(models_dir / f"{name}.pth", map_location="cpu", weights_only=True))
    return model.to(device).eval(), meta


def load_local_imagenet(model: nn.Module, arch: str) -> bool:
    """Start from ImageNet weights already on this computer, without a download."""
    home = Path.home() / ".cache"
    if arch == "resnet18":
        files = list((home / "torch/hub/checkpoints").glob("resnet18-*.pth"))
        state = torch.load(files[0], map_location="cpu", weights_only=True) if files else None
    elif arch == "resnet34":
        files = list((home / "huggingface/hub/models--smp-hub--resnet34.imagenet").glob("snapshots/*/model.safetensors"))
        if not files:
            return False
        from safetensors.torch import load_file

        state = load_file(str(files[0]))
    else:
        return False
    if not state:
        return False
    own = model.state_dict()
    usable = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape and not k.startswith("fc.")}
    model.load_state_dict(usable, strict=False)
    return len(usable) > 100
