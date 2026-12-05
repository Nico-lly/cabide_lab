"""Pós-processamento: mapa de classes -> peças individuais (RGBA sem fundo)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass
class GarmentPiece:
    class_id: int
    label: str
    mask: np.ndarray                 # (H, W) bool no tamanho da imagem original
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) exclusivo em x1/y1
    area_ratio: float                # fração da imagem ocupada
    confidence: float | None = None  # prob. média da classe dentro da máscara
    image: Image.Image | None = field(default=None, repr=False)  # RGBA recortada


def clean_mask(mask: np.ndarray, keep_largest: bool = True, min_component_ratio: float = 0.1) -> np.ndarray:
    """Preenche buracos e remove componentes pequenos (ruído) da máscara."""
    if not mask.any():
        return mask
    mask = ndimage.binary_fill_holes(mask)
    if not keep_largest:
        return mask
    labeled, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, labeled, index=np.arange(1, n + 1))
    keep_ids = np.flatnonzero(sizes >= sizes.max() * min_component_ratio) + 1
    return np.isin(labeled, keep_ids)


def mask_bbox(mask: np.ndarray, padding: int = 0) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return (
        max(int(xs.min()) - padding, 0),
        max(int(ys.min()) - padding, 0),
        min(int(xs.max()) + 1 + padding, w),
        min(int(ys.max()) + 1 + padding, h),
    )


def cutout(image: Image.Image, mask: np.ndarray, bbox: tuple[int, int, int, int] | None = None) -> Image.Image:
    """Aplica a máscara como canal alpha (fundo transparente) e recorta opcionalmente."""
    rgba = image.convert("RGBA")
    alpha = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    rgba.putalpha(alpha)
    return rgba.crop(bbox) if bbox else rgba


def extract_pieces(
    image: Image.Image,
    label_map: np.ndarray,
    classes: dict[int, str],
    proba: np.ndarray | None = None,
    min_area_ratio: float = 0.005,
    keep_largest_component: bool = True,
    min_component_ratio: float = 0.1,
    crop_padding: int = 10,
    crop_to_bbox: bool = True,
) -> list[GarmentPiece]:
    """Gera uma ``GarmentPiece`` para cada classe de roupa presente na imagem."""
    total = label_map.size
    pieces: list[GarmentPiece] = []
    for class_id, label in sorted(classes.items()):
        if class_id == 0:  # fundo
            continue
        mask = clean_mask(label_map == class_id, keep_largest_component, min_component_ratio)
        area_ratio = float(mask.sum()) / total
        if area_ratio < min_area_ratio:
            continue
        bbox = mask_bbox(mask, crop_padding)
        conf = float(proba[class_id][mask].mean()) if proba is not None else None
        pieces.append(
            GarmentPiece(
                class_id=class_id,
                label=label,
                mask=mask,
                bbox=bbox,
                area_ratio=area_ratio,
                confidence=conf,
                image=cutout(image, mask, bbox if crop_to_bbox else None),
            )
        )
    return pieces


# Cores (RGB) para visualização de cada classe
PALETTE = {0: (0, 0, 0), 1: (230, 80, 80), 2: (70, 130, 230), 3: (90, 200, 120)}


def colorize(label_map: np.ndarray) -> Image.Image:
    rgb = np.zeros((*label_map.shape, 3), dtype=np.uint8)
    for cid, color in PALETTE.items():
        rgb[label_map == cid] = color
    return Image.fromarray(rgb)


def overlay(image: Image.Image, label_map: np.ndarray, alpha: float = 0.5) -> Image.Image:
    base = image.convert("RGB")
    color = colorize(label_map)
    blended = Image.blend(base, color, alpha)
    # mantém o fundo original onde não há roupa
    keep = Image.fromarray(((label_map > 0) * 255).astype(np.uint8), mode="L")
    return Image.composite(blended, base, keep)
