"""Pipeline: foto do usuário -> peças de roupa separadas, sem fundo, salvas em disco."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch.nn.functional as F
from PIL import Image, ImageOps

from cabide_lab.config import load_config, resolve_path
from cabide_lab.segmentation.postprocess import GarmentPiece, colorize, extract_pieces, overlay
from cabide_lab.segmentation.segmenter import ClothSegmenter


@dataclass
class ExtractionResult:
    source: Path | None
    image: Image.Image
    label_map: np.ndarray
    pieces: list[GarmentPiece]


class GarmentExtractor:
    """Orquestra segmentação + pós-processamento + persistência."""

    def __init__(self, config: dict[str, Any] | str | Path | None = None, segmenter: ClothSegmenter | None = None):
        self.cfg = config if isinstance(config, dict) else load_config(config) if config else load_config()
        self.segmenter = segmenter or ClothSegmenter.from_config(self.cfg)

    def extract(self, image: Image.Image | str | Path) -> ExtractionResult:
        source = None
        if not isinstance(image, Image.Image):
            source = Path(image)
            image = Image.open(source)
        image = ImageOps.exif_transpose(image).convert("RGB")  # corrige rotação de fotos de celular

        logits = self.segmenter.predict_logits(image)
        proba = F.softmax(logits, dim=1)[0].cpu().numpy()
        label_map = proba.argmax(axis=0).astype(np.uint8)

        pp = self.cfg["postprocessing"]
        pieces = extract_pieces(
            image,
            label_map,
            self.cfg["classes"],
            proba=proba,
            min_area_ratio=pp["min_area_ratio"],
            keep_largest_component=pp["keep_largest_component"],
            min_component_ratio=pp["min_component_ratio"],
            crop_padding=pp["crop_padding"],
            crop_to_bbox=pp["crop_to_bbox"],
        )
        return ExtractionResult(source=source, image=image, label_map=label_map, pieces=pieces)

    def save(self, result: ExtractionResult, out_dir: str | Path | None = None, name: str | None = None) -> Path:
        """Salva cada peça como PNG transparente em ``<out_dir>/<name>/``."""
        oc = self.cfg["output"]
        name = name or (result.source.stem if result.source else "image")
        target = resolve_path(out_dir or oc["dir"]) / name
        target.mkdir(parents=True, exist_ok=True)

        meta = {"source": str(result.source) if result.source else None,
                "size": list(result.image.size), "pieces": []}
        for piece in result.pieces:
            fname = f"{piece.label}.png"
            piece.image.save(target / fname)
            if oc.get("save_masks"):
                Image.fromarray(piece.mask.astype(np.uint8) * 255).save(target / f"{piece.label}_mask.png")
            meta["pieces"].append({
                "class_id": piece.class_id,
                "label": piece.label,
                "file": fname,
                "bbox": list(piece.bbox),
                "area_ratio": round(piece.area_ratio, 5),
                "confidence": round(piece.confidence, 4) if piece.confidence is not None else None,
            })

        if oc.get("save_overlay"):
            overlay(result.image, result.label_map).save(target / "_overlay.jpg", quality=90)
            colorize(result.label_map).save(target / "_segmentation.png")
        if oc.get("save_metadata"):
            (target / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return target
