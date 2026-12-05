"""Baixa o checkpoint pré-treinado do U^2-Net cloth segmentation.

Tenta o Google Drive original (levindabhi/cloth-segmentation) e, se falhar,
o mirror do Hugging Face configurado em ``weights_fallback_url``.

Uso:
    python scripts/download_weights.py
    python scripts/download_weights.py --config configs/segmentation.yaml --force
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

from cabide_lab.config import load_config, resolve_path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def from_gdrive(file_id: str, dest: Path) -> bool:
    try:
        import gdown

        return bool(gdown.download(id=file_id, output=str(dest), quiet=False)) and dest.exists()
    except Exception as e:  # cota excedida, permissão, gdown ausente...
        print(f"Google Drive falhou: {type(e).__name__}", file=sys.stderr)
        return False


def from_url(url: str, dest: Path) -> bool:
    try:
        with urllib.request.urlopen(url) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)
        return True
    except Exception as e:
        print(f"Download de {url} falhou: {e}", file=sys.stderr)
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="YAML de configuração (padrão: configs/segmentation.yaml)")
    ap.add_argument("--force", action="store_true", help="baixa novamente mesmo se já existir")
    args = ap.parse_args()

    m = (load_config(args.config) if args.config else load_config())["model"]
    dest = resolve_path(m["weights_path"])
    if dest.exists() and not args.force:
        print(f"Checkpoint já existe: {dest}")
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)

    ok = False
    if m.get("weights_gdrive_id"):
        print(f"Baixando do Google Drive (id={m['weights_gdrive_id']}) ...")
        ok = from_gdrive(m["weights_gdrive_id"], dest)
    if not ok and m.get("weights_fallback_url"):
        print(f"Baixando do mirror: {m['weights_fallback_url']} ...")
        ok = from_url(m["weights_fallback_url"], dest)
    if not ok:
        print(f"Falha no download. Salve o checkpoint manualmente em {dest}", file=sys.stderr)
        return 1

    expected = m.get("weights_sha256")
    if expected:
        got = sha256(dest)
        if got != expected.lower():
            print(f"AVISO: SHA256 diferente do esperado ({got})", file=sys.stderr)
    print(f"OK: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
