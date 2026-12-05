"""Segmenta roupas de uma imagem (ou pasta) e salva cada peça separadamente.

Uso:
    python scripts/segment_image.py data/raw/foto.jpg
    python scripts/segment_image.py data/raw/ --out data/processed
"""

from __future__ import annotations

import argparse
import time

from cabide_lab.pipeline import GarmentExtractor
from cabide_lab.utils import list_images


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="imagem ou pasta com imagens")
    ap.add_argument("--out", default=None, help="pasta de saída (padrão: output.dir do YAML)")
    ap.add_argument("--config", default=None, help="YAML de configuração")
    args = ap.parse_args()

    images = list_images(args.input)
    if not images:
        print(f"Nenhuma imagem encontrada em {args.input}")
        return 1

    extractor = GarmentExtractor(args.config)
    print(f"Modelo carregado em: {extractor.segmenter.device}")

    for path in images:
        t0 = time.perf_counter()
        result = extractor.extract(path)
        target = extractor.save(result, args.out)
        dt = time.perf_counter() - t0
        found = ", ".join(f"{p.label} ({p.area_ratio:.1%}, conf {p.confidence:.2f})" for p in result.pieces)
        print(f"[{dt:.2f}s] {path.name}: {found or 'nenhuma peça encontrada'} -> {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
