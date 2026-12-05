"""Segmentação de roupas. Imports preguiçosos: ``postprocess`` funciona sem torch."""

from importlib import import_module

_EXPORTS = {
    "U2NET": "u2net",
    "load_u2net_checkpoint": "u2net",
    "ClothSegmenter": "segmenter",
    "GarmentPiece": "postprocess",
    "extract_pieces": "postprocess",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(name)
