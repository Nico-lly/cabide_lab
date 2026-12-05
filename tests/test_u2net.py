import torch

from cabide_lab.segmentation.u2net import U2NET


def test_forward_shapes():
    model = U2NET(in_ch=3, out_ch=4).eval()
    with torch.inference_mode():
        outs = model(torch.randn(1, 3, 96, 96))
    assert len(outs) == 7
    for o in outs:
        assert o.shape == (1, 4, 96, 96)


def test_state_dict_keys_match_original_naming():
    keys = U2NET(3, 4).state_dict().keys()
    # amostras de chaves do checkpoint original (sem o prefixo "module.")
    for k in [
        "stage1.rebnconvin.conv_s1.weight",
        "stage1.rebnconv7.conv_s1.weight",
        "stage1.rebnconv6d.bn_s1.running_mean",
        "stage4.rebnconv4.conv_s1.weight",
        "stage5.rebnconv4.conv_s1.weight",
        "stage5d.rebnconv1d.conv_s1.weight",
        "side6.weight",
        "outconv.weight",
    ]:
        assert k in keys, k
