"""Inferência do U^2-Net cloth segmentation: imagem -> mapa de classes por pixel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cabide_lab.config import load_config, resolve_path
from cabide_lab.segmentation.u2net import U2NET, load_u2net_checkpoint


def _pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class ClothSegmenter:
    """Encapsula o modelo pré-treinado.

    Exemplo::

        seg = ClothSegmenter.from_config()
        label_map = seg.predict(Image.open("foto.jpg"))  # (H, W) com valores 0..3
    """

    def __init__(
        self,
        weights_path: str | Path,
        num_classes: int = 4,
        in_channels: int = 3,
        input_size: int = 768,
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
        device: str = "auto",
    ):
        weights_path = resolve_path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Checkpoint não encontrado em {weights_path}. "
                "Rode `python scripts/download_weights.py` primeiro."
            )
        self.device = _pick_device(device)
        self.input_size = input_size
        self.num_classes = num_classes
        self.mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)

        self.model = U2NET(in_ch=in_channels, out_ch=num_classes)
        load_u2net_checkpoint(self.model, str(weights_path), map_location="cpu")
        self.model.to(self.device).eval()

    @classmethod
    def from_config(cls, config: dict[str, Any] | str | Path | None = None) -> "ClothSegmenter":
        cfg = config if isinstance(config, dict) else load_config(config) if config else load_config()
        m, p = cfg["model"], cfg["preprocessing"]
        return cls(
            weights_path=m["weights_path"],
            num_classes=m["num_classes"],
            in_channels=m["in_channels"],
            input_size=p["input_size"],
            mean=p["mean"],
            std=p["std"],
            device=m.get("device", "auto"),
        )

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        img = image.convert("RGB").resize((self.input_size, self.input_size), Image.BICUBIC)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        x = x.unsqueeze(0)
        return (x - self.mean) / self.std

    @torch.inference_mode()
    def predict_logits(self, image: Image.Image) -> torch.Tensor:
        """Logits (1, C, H, W) já redimensionados para o tamanho original da imagem."""
        x = self._preprocess(image).to(self.device)
        d0 = self.model(x)[0]
        w, h = image.size
        return F.interpolate(d0, size=(h, w), mode="bilinear", align_corners=False)

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> np.ndarray:
        """Mapa de rótulos (H, W) uint8 no tamanho original: 0=fundo, 1..C-1=peças."""
        logits = self.predict_logits(image)
        return logits.argmax(dim=1)[0].to(torch.uint8).cpu().numpy()

    @torch.inference_mode()
    def predict_proba(self, image: Image.Image) -> np.ndarray:
        """Probabilidades (C, H, W) float32 no tamanho original."""
        return F.softmax(self.predict_logits(image), dim=1)[0].cpu().numpy()
