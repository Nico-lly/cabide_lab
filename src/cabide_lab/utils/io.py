"""Utilitários de entrada/saída."""

from __future__ import annotations

from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def list_images(path: str | Path) -> list[Path]:
    """Aceita um arquivo ou uma pasta; retorna as imagens encontradas (ordenadas)."""
    p = Path(path)
    if p.is_file():
        return [p]
    return sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS)
