"""Converte fotos JPEG em PNG.

Padrão: lê ``data/jpeg_samples/`` e salva em ``data/png_samples/``.

Uso:
    python -m cabide_lab.utils.convert_images
    python -m cabide_lab.utils.convert_images --src data/raw --dst data/interim --overwrite
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageOps

from cabide_lab.config import resolve_path

JPEG_EXTENSIONS = {".jpg", ".jpeg", ".jfif"}
DEFAULT_SRC = "data/jpeg_samples"
DEFAULT_DST = "data/png_samples"


def jpeg_to_png(src: Path, dst: Path) -> Path:
    """Converte uma imagem, aplicando a rotação EXIF (fotos de celular)."""
    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode not in ("RGB", "RGBA", "L"):
            img = img.convert("RGB")
        img.save(dst, format="PNG", optimize=True)
    return dst


def convert_folder(src_dir: str | Path = DEFAULT_SRC, dst_dir: str | Path = DEFAULT_DST,
                   overwrite: bool = False) -> list[Path]:
    src_dir, dst_dir = resolve_path(src_dir), resolve_path(dst_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Pasta de origem não encontrada: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)

    converted = []
    for src in sorted(src_dir.iterdir()):
        if src.suffix.lower() not in JPEG_EXTENSIONS:
            continue
        dst = dst_dir / f"{src.stem}.png"
        if dst.exists() and not overwrite:
            print(f"[pulado] {dst.name} já existe")
            continue
        try:
            converted.append(jpeg_to_png(src, dst))
            print(f"[ok] {src.name} -> {dst.name}")
        except OSError as e:
            print(f"[erro] {src.name}: {e}")
    return converted


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=DEFAULT_SRC, help=f"pasta com os JPEGs (padrão: {DEFAULT_SRC})")
    ap.add_argument("--dst", default=DEFAULT_DST, help=f"pasta de saída (padrão: {DEFAULT_DST})")
    ap.add_argument("--overwrite", action="store_true", help="sobrescreve PNGs existentes")
    args = ap.parse_args()

    converted = convert_folder(args.src, args.dst, args.overwrite)
    print(f"{len(converted)} imagem(ns) convertida(s) em {resolve_path(args.dst)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
