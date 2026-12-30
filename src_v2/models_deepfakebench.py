"""Standalone PyTorch loader/wrapper for DeepfakeBench Xception & EfficientNet-B4 checkpoints.

Loads `xception_best.pth` and `effnb4_best.pth` directly without importing DeepfakeBench's
`detectors`, `registry`, or `training.utils` packages:
  - EfficientNet-B4: `efficientnet_pytorch.EfficientNet.from_name("efficientnet-b4")` + Linear(1792, 2)
  - Xception: standalone `Xception` class loaded via `importlib.util.spec_from_file_location`
    from `C:\\Users\\ddoru\\Capstone\\DeepfakeBench\\training\\networks\\xception.py` (or resolved root)
"""

import importlib.util
import os
from pathlib import Path
import sys
import types
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SUPPORTED_DFB_MODELS: Dict[str, Dict[str, object]] = {
    "xception": {
        "weight_name": "xception_best.pth",
        "feat_dim": 2048,
        "resolution": 256,
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
    },
    "effnb4": {
        "weight_name": "effnb4_best.pth",
        "feat_dim": 1792,
        "resolution": 256,
        "mean": [0.5, 0.5, 0.5],
        "std": [0.5, 0.5, 0.5],
    },
}


class StandaloneEffNetB4(nn.Module):
    """Matches DeepfakeBench `effnb4_best.pth` state_dict (`efficientnet.*` + `last_layer.*`)."""

    def __init__(self, num_classes: int = 2):
        super().__init__()
        from efficientnet_pytorch import EfficientNet

        self.efficientnet = EfficientNet.from_name("efficientnet-b4")
        self.last_layer = nn.Linear(1792, num_classes)

    def forward(self, data_dict: Dict[str, torch.Tensor], inference: bool = True) -> Dict[str, torch.Tensor]:
        x = data_dict["image"]
        feat_map = self.efficientnet.extract_features(x)
        feat = F.adaptive_avg_pool2d(feat_map, 1).flatten(1)
        cls_logits = self.last_layer(feat)
        return {"cls": cls_logits, "feat": feat}


class StandaloneXception(nn.Module):
    """Wraps DeepfakeBench standalone `Xception` backbone (`networks/xception.py`)."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, data_dict: Dict[str, torch.Tensor], inference: bool = True) -> Dict[str, torch.Tensor]:
        x = data_dict["image"]
        feat_map = self.backbone.features(x)
        if feat_map.ndim == 4:
            feat = F.adaptive_avg_pool2d(feat_map, 1).flatten(1)
        else:
            feat = feat_map
        if hasattr(self.backbone, "last_linear"):
            cls_logits = self.backbone.last_linear(feat)
        else:
            cls_logits = self.backbone.classifier(feat_map)
        return {"cls": cls_logits, "feat": feat}


def resolve_xception_py(dfb_root: Optional[str] = None) -> Path:
    """Finds standalone `training/networks/xception.py` without importing DeepfakeBench packages."""
    candidates = []
    if dfb_root:
        p = Path(dfb_root)
        candidates.append(p / "training" / "networks" / "xception.py" if p.is_dir() else p)
    env_root = os.environ.get("DEEPFAKEBENCH_ROOT")
    if env_root:
        candidates.append(Path(env_root) / "training" / "networks" / "xception.py")
    candidates.extend(
        [
            Path(r"C:\Users\ddoru\Capstone\DeepfakeBench\training\networks\xception.py"),
            Path("../Capstone/DeepfakeBench/training/networks/xception.py"),
            Path.home() / "Capstone" / "DeepfakeBench" / "training" / "networks" / "xception.py",
            Path("/content/DeepfakeBench/training/networks/xception.py"),
            Path("v2_outputs/checkpoints/DeepfakeBench/training/networks/xception.py"),
            Path("checkpoints_v2/DeepfakeBench/training/networks/xception.py"),
            Path("DeepfakeBench/training/networks/xception.py"),
        ]
    )
    for path in candidates:
        if path.is_file():
            return path.resolve()
    searched = "\n  - ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not locate standalone `xception.py`.\nSearched:\n  - "
        + searched
        + "\nSet DEEPFAKEBENCH_ROOT to your DeepfakeBench folder if placed elsewhere."
    )


def _load_standalone_xception_cls(xception_py: Path):
    """Loads `Xception` directly from `xception.py` via spec_from_file_location."""
    # DeepfakeBench's xception.py imports BACKBONE from metrics.registry (or utils.registry).
    # Provide temporary no-op stubs so zero DeepfakeBench packages are imported.
    class _NoOpRegistry:
        def register_module(self, *args, **kwargs):
            return lambda cls: cls

    stub_names = ("utils", "utils.registry", "metrics", "metrics.registry")
    created = []
    for name in stub_names:
        if name not in sys.modules:
            mod_stub = types.ModuleType(name)
            if name.endswith(".registry"):
                mod_stub.BACKBONE = _NoOpRegistry()  # type: ignore[attr-defined]
            sys.modules[name] = mod_stub
            created.append(name)

    try:
        spec = importlib.util.spec_from_file_location("standalone_dfb_xception", str(xception_py))
        if spec is None or spec.loader is None:
            raise ImportError(f"Failed to create module spec for {xception_py}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.Xception
    finally:
        for name in reversed(created):
            sys.modules.pop(name, None)


def _strip_prefixes(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    if "state_dict" in state_dict and isinstance(state_dict["state_dict"], dict):
        state_dict = state_dict["state_dict"]
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module.") :]
        if k.startswith("backbone."):
            k = k[len("backbone.") :]
        cleaned[k] = v
    return cleaned


def load_deepfakebench_detector(
    model_key: str,
    weights_path: str,
    device: str = "cpu",
    dfb_root: Optional[str] = None,
    strict: bool = False,
) -> nn.Module:
    """Loads `xception_best.pth` or `effnb4_best.pth` directly using standalone PyTorch."""
    if model_key not in SUPPORTED_DFB_MODELS:
        raise ValueError(f"Unsupported model_key={model_key!r}. Choose from {list(SUPPORTED_DFB_MODELS)}")

    wpath = Path(weights_path)
    if not wpath.exists():
        raise FileNotFoundError(
            f"DeepfakeBench checkpoint not found at {wpath}. "
            "No fallback is allowed—place the official weights there first."
        )

    raw_ckpt = torch.load(str(wpath), map_location="cpu", weights_only=True)
    state_dict = _strip_prefixes(raw_ckpt)

    if model_key == "effnb4":
        model: nn.Module = StandaloneEffNetB4(num_classes=2)
        model.load_state_dict(state_dict, strict=strict)
    else:
        xception_py = resolve_xception_py(dfb_root)
        xception_cls = _load_standalone_xception_cls(xception_py)
        backbone = xception_cls({"num_classes": 2, "inc": 3, "dropout": False, "mode": "Original"})
        backbone.load_state_dict(state_dict, strict=strict)
        model = StandaloneXception(backbone)

    # strict=False above would silently leave random weights if the file did not match
    target = model.backbone if model_key == "xception" else model
    absent = [k for k in target.state_dict()
              if k not in state_dict and "num_batches" not in k and "._fc." not in k]
    if absent:
        raise RuntimeError(f"{wpath.name} does not match the {model_key} model; missing e.g. {absent[:3]}")

    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def extract_dfb_batch(
    model: nn.Module,
    images: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Runs a DeepfakeBench detector on normalized (N, 3, 256, 256) images.

    Returns:
      - emb:   (N, D) pooled backbone feature vector (2048 for Xception, 1792 for EffNet-B4)
      - logit: (N,) binary fake-vs-real logit (cls[:, 1] - cls[:, 0])
      - prob:  (N,) softmax P(Fake)
    """
    out = model({"image": images}, inference=True)
    cls_logits = out["cls"]
    if cls_logits.ndim == 2 and cls_logits.shape[1] == 2:
        fake_logit = cls_logits[:, 1] - cls_logits[:, 0]
        fake_prob = torch.softmax(cls_logits, dim=-1)[:, 1]
    else:
        fake_logit = cls_logits.squeeze(-1)
        fake_prob = torch.sigmoid(fake_logit)

    feat = out["feat"]
    if feat.ndim == 4:
        feat = feat.mean(dim=(2, 3))
    elif feat.ndim > 2:
        feat = feat.flatten(start_dim=1)

    return feat.float(), fake_logit.float(), fake_prob.float()
