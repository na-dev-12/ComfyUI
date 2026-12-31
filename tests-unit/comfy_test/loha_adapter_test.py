import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from comfy.weight_adapter.bypass import BypassForwardHook
from comfy.weight_adapter.loha import LoHaAdapter, LohaDiff


@pytest.mark.parametrize(
    "conv_cls,conv_fn,kernel,stride,padding,dilation,x_shape",
    [
        (nn.Conv1d, F.conv1d, (3,), (1,), (1,), (1,), (2, 16, 10)),
        (nn.Conv2d, F.conv2d, (3, 3), (2, 2), (2, 2), (2, 2), (2, 16, 10, 10)),
        (nn.Conv3d, F.conv3d, (3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 16, 4, 4, 4)),
    ],
)
def test_loha_tucker_supports_1d_2d_3d_convs(
    conv_cls, conv_fn, kernel, stride, padding, dilation, x_shape
):
    torch.manual_seed(0)
    in_c, out_c, rank = 16, 24, 4
    layer = conv_cls(
        in_c,
        out_c,
        kernel_size=kernel,
        stride=stride,
        padding=padding,
        dilation=dilation,
        bias=True,
    )

    w1a = torch.randn(rank, out_c) * 0.1
    w1b = torch.randn(rank, in_c) * 0.1
    w2a = torch.randn(rank, out_c) * 0.1
    w2b = torch.randn(rank, in_c) * 0.1
    t1 = torch.randn(rank, rank, *kernel) * 0.1
    t2 = torch.randn(rank, rank, *kernel) * 0.1
    alpha = 2.0
    strength = 0.75

    adapter = LoHaAdapter(set(), (w1a, w1b, alpha, w2a, w2b, t1, t2, None))

    merged_w = adapter.calculate_weight(
        layer.weight.detach().clone(),
        "conv.weight",
        strength,
        1.0,
        None,
        lambda t: t,
    )
    assert merged_w.shape == layer.weight.shape

    merged_full = adapter.calculate_weight(
        layer.weight.detach().clone(),
        "conv.weight",
        1.0,
        1.0,
        None,
        lambda t: t,
    )
    train_merged = LohaDiff(adapter.weights)(layer.weight.detach().clone())
    assert torch.allclose(merged_full, train_merged, atol=1e-6, rtol=1e-6)

    x = torch.randn(*x_shape)
    expected = conv_fn(
        x, merged_w, layer.bias, stride=stride, padding=padding, dilation=dilation
    )

    BypassForwardHook(layer, adapter, multiplier=strength)
    actual = layer.forward(x) + adapter.h(x, None)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_loha_standard_linear_unaffected():
    torch.manual_seed(1)
    in_c, out_c, rank = 16, 24, 4
    layer = nn.Linear(in_c, out_c, bias=True)

    w1a = torch.randn(out_c, rank) * 0.1
    w1b = torch.randn(rank, in_c) * 0.1
    w2a = torch.randn(out_c, rank) * 0.1
    w2b = torch.randn(rank, in_c) * 0.1
    adapter = LoHaAdapter(set(), (w1a, w1b, 2.0, w2a, w2b, None, None, None))

    x = torch.randn(2, in_c)
    merged_w = adapter.calculate_weight(
        layer.weight.detach().clone(),
        "linear.weight",
        0.5,
        1.0,
        None,
        lambda t: t,
    )
    expected = F.linear(x, merged_w, layer.bias)

    BypassForwardHook(layer, adapter, multiplier=0.5)
    actual = layer.forward(x) + adapter.h(x, None)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
