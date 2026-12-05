import numpy as np
from PIL import Image

from cabide_lab.segmentation.postprocess import clean_mask, extract_pieces

CLASSES = {0: "background", 1: "upper_body", 2: "lower_body", 3: "full_body"}


def test_clean_mask_removes_small_islands():
    m = np.zeros((100, 100), bool)
    m[10:60, 10:60] = True   # componente grande
    m[90:92, 90:92] = True   # ruído
    out = clean_mask(m, keep_largest=True, min_component_ratio=0.1)
    assert out[30, 30] and not out[91, 91]


def test_extract_pieces_separates_classes():
    img = Image.new("RGB", (100, 100), (200, 100, 50))
    lm = np.zeros((100, 100), np.uint8)
    lm[5:45, 20:80] = 1
    lm[50:95, 30:70] = 2
    pieces = extract_pieces(img, lm, CLASSES, crop_padding=0)
    assert [p.label for p in pieces] == ["upper_body", "lower_body"]
    upper = pieces[0]
    assert upper.bbox == (20, 5, 80, 45)
    assert upper.image.mode == "RGBA" and upper.image.size == (60, 40)
    assert np.asarray(upper.image)[..., 3].min() == 255  # tudo opaco dentro do bbox


def test_small_pieces_are_dropped():
    img = Image.new("RGB", (100, 100))
    lm = np.zeros((100, 100), np.uint8)
    lm[0:2, 0:2] = 3
    assert extract_pieces(img, lm, CLASSES, min_area_ratio=0.005) == []
