"""Converte fotos para JPG (padrão) ou PNG.

Padrão: lê ``data/jpeg_samples/`` e salva ``.jpg`` em ``data/png_samples/``.

Uso:
    python -m cabide_lab.utils.convert_images
    python -m cabide_lab.utils.convert_images --format png
    python -m cabide_lab.utils.convert_images --src data/raw --dst data/interim --overwrite
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageOps

from cabide_lab.config import resolve_path

INPUT_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp"}
DEFAULT_SRC = "data/jpeg_samples"
DEFAULT_DST = "data/png_samples"


def convert_image(src: Path, dst: Path, fmt: str = "jpg", quality: int = 95) -> Path:
    """Converte uma imagem, aplicando a rotação EXIF (fotos de celular)."""
    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img)
        if fmt == "jpg":
            # JPG não tem transparência: compõe sobre fundo branco
            if img.mode in ("RGBA", "LA", "P"):
                img = img.convert("RGBA")
                bg = Image.new("RGB", img.size, (255, 255, 255))
                bg.paste(img, mask=img.getchannel("A"))
                img = bg
            else:
                img = img.convert("RGB")
            img.save(dst, format="JPEG", quality=quality)
        else:
            if img.mode not in ("RGB", "RGBA", "L"):
                img = img.convert("RGB")
            img.save(dst, format="PNG", optimize=True)
    return dst


def convert_folder(src_dir: str | Path = DEFAULT_SRC, dst_dir: str | Path = DEFAULT_DST,
                   fmt: str = "jpg", overwrite: bool = False) -> list[Path]:
    src_dir, dst_dir = resolve_path(src_dir), resolve_path(dst_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Pasta de origem não encontrada: {src_dir}")
    dst_dir.mkdir(parents=True, exist_ok=True)

    converted = []
    for src in sorted(src_dir.iterdir()):
        if src.suffix.lower() not in INPUT_EXTENSIONS:
            continue
        dst = dst_dir / f"{src.stem}.{fmt}"
        if dst.exists() and not overwrite:
            print(f"[pulado] {dst.name} já existe")
            continue
        try:
            converted.append(convert_image(src, dst, fmt))
            print(f"[ok] {src.name} -> {dst.name}")
        except OSError as e:
            print(f"[erro] {src.name}: {e}")
    return converted


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=DEFAULT_SRC, help=f"pasta de origem (padrão: {DEFAULT_SRC})")
    ap.add_argument("--dst", default=DEFAULT_DST, help=f"pasta de saída (padrão: {DEFAULT_DST})")
    ap.add_argument("--format", choices=["jpg", "png"], default="jpg", help="formato de saída (padrão: jpg)")
    ap.add_argument("--overwrite", action="store_true", help="sobrescreve arquivos existentes")
    args = ap.parse_args()

    converted = convert_folder(args.src, args.dst, args.format, args.overwrite)
    print(f"{len(converted)} imagem(ns) convertida(s) em {resolve_path(args.dst)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
