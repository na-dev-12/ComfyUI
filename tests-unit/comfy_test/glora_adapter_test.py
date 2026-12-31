import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from comfy.weight_adapter.bypass import BypassForwardHook
from comfy.weight_adapter.glora import GLoRAAdapter


def _make_glora_weights(in_dim, out_dim, rank, old_format=False, conv_kernel=None):
    if old_format:
        a1 = torch.randn(rank, in_dim) * 0.1
        a2 = torch.randn(in_dim, rank) * 0.1
        b1 = torch.randn(rank, in_dim) * 0.1
        b2 = torch.randn(out_dim, rank) * 0.1
    else:
        a1 = torch.randn(in_dim, rank) * 0.1
        a2 = torch.randn(rank, in_dim) * 0.1
        b1 = torch.randn(out_dim, rank) * 0.1
        if conv_kernel is None:
            b2 = torch.randn(rank, in_dim) * 0.1
        else:
            b2 = torch.randn(rank, in_dim, *conv_kernel) * 0.1
    return a1, a2, b1, b2


@pytest.mark.parametrize("old_format", [False, True])
@pytest.mark.parametrize(
    "in_dim,out_dim,rank",
    [
        (32, 64, 8),
        (32, 32, 8),
        (16, 32, 16),
    ],
)
def test_glora_linear_bypass_matches_merged(old_format, in_dim, out_dim, rank):
    torch.manual_seed(0)
    layer = nn.Linear(in_dim, out_dim, bias=True)
    a1, a2, b1, b2 = _make_glora_weights(in_dim, out_dim, rank, old_format=old_format)
    alpha = 4.0
    strength = 0.75
    adapter = GLoRAAdapter(set(), (a1, a2, b1, b2, alpha, None))
    x = torch.randn(2, 5, in_dim)

    merged_w = adapter.calculate_weight(
        layer.weight.detach().clone(),
        "linear.weight",
        strength,
        1.0,
        None,
        lambda t: t,
    )
    expected = F.linear(x, merged_w, layer.bias)

    BypassForwardHook(layer, adapter, multiplier=strength)
    actual = adapter.bypass_forward(layer.forward, x)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "conv_cls,conv_fn,in_c,out_c,rank,kernel,stride,padding,dilation,x_shape,old_format,flatten_2d",
    [
        (nn.Conv1d, F.conv1d, 16, 24, 4, (3,), (2,), (1,), (1,), (2, 16, 10), False, False),
        (nn.Conv2d, F.conv2d, 64, 64, 8, (1, 1), (1, 1), (0, 0), (1, 1), (1, 64, 8, 8), False, False),
        (nn.Conv2d, F.conv2d, 64, 64, 8, (1, 1), (1, 1), (0, 0), (1, 1), (64, 8, 8), False, False),
        (nn.Conv2d, F.conv2d, 16, 24, 4, (3, 3), (1, 1), (2, 2), (2, 2), (2, 16, 10, 10), False, True),
        (nn.Conv2d, F.conv2d, 32, 32, 8, (1, 1), (1, 1), (0, 0), (1, 1), (1, 32, 8, 8), True, False),
        (nn.Conv3d, F.conv3d, 16, 24, 4, (3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1), (1, 16, 4, 4, 4), False, False),
    ],
)
def test_glora_conv_bypass_matches_merged(
    conv_cls,
    conv_fn,
    in_c,
    out_c,
    rank,
    kernel,
    stride,
    padding,
    dilation,
    x_shape,
    old_format,
    flatten_2d,
):
    torch.manual_seed(1)
    layer = conv_cls(
        in_c,
        out_c,
        kernel_size=kernel,
        stride=stride,
        padding=padding,
        dilation=dilation,
        bias=True,
    )
    a1, a2, b1, b2 = _make_glora_weights(
        in_c, out_c, rank, old_format=old_format, conv_kernel=None if old_format else kernel
    )
    if flatten_2d:
        b2 = b2.flatten(start_dim=1)
    elif not old_format:
        ones = (1,) * len(kernel)
        a1 = a1.view(*a1.shape, *ones)
        a2 = a2.view(*a2.shape, *ones)
        b1 = b1.view(*b1.shape, *ones)

    alpha = 4.0
    strength = 0.5
    adapter = GLoRAAdapter(set(), (a1, a2, b1, b2, alpha, None))
    x = torch.randn(*x_shape)

    merged_w = adapter.calculate_weight(
        layer.weight.detach().clone(),
        "conv.weight",
        strength,
        1.0,
        None,
        lambda t: t,
    )
    expected = conv_fn(
        x, merged_w, layer.bias, stride=stride, padding=padding, dilation=dilation
    )

    BypassForwardHook(layer, adapter, multiplier=strength)
    actual = adapter.bypass_forward(layer.forward, x)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
