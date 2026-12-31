import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from comfy.cli_args import args

if not torch.cuda.is_available() and not torch.backends.mps.is_available():
    args.cpu = True

import comfy.model_management  # noqa: E402
from comfy.weight_adapter.bypass import BypassForwardHook  # noqa: E402
from comfy.weight_adapter.lora import LoRAAdapter, LoraDiff  # noqa: E402


@pytest.mark.parametrize(
    "conv_cls,conv_fn,in_c,out_c,r_out,r_in,kernel,spatial,kw",
    [
        (nn.Conv1d, F.conv1d, 6, 8, 4, 4, (3,), (10,), {"stride": 2, "padding": 1}),
        (
            nn.Conv2d,
            F.conv2d,
            6,
            8,
            4,
            4,
            (3, 3),
            (8, 8),
            {"stride": 1, "padding": 2, "dilation": 2},
        ),
        (
            nn.Conv3d,
            F.conv3d,
            6,
            8,
            4,
            4,
            (3, 3, 3),
            (6, 6, 6),
            {"stride": (1, 2, 2), "padding": (1, 1, 1)},
        ),
        # Asymmetric Tucker ranks (r_out != r_in) on Conv2d and Conv3d
        (
            nn.Conv2d,
            F.conv2d,
            6,
            10,
            5,
            3,
            (3, 3),
            (8, 8),
            {"stride": 2, "padding": 1},
        ),
        (
            nn.Conv3d,
            F.conv3d,
            6,
            10,
            5,
            3,
            (3, 3, 3),
            (6, 6, 6),
            {"stride": 1, "padding": 1},
        ),
    ],
)
def test_tucker_locon_calculate_weight_to_train_and_bypass(
    monkeypatch, conv_cls, conv_fn, in_c, out_c, r_out, r_in, kernel, spatial, kw
):
    monkeypatch.setattr(
        comfy.model_management, "get_torch_device", lambda: torch.device("cpu")
    )
    torch.manual_seed(0)
    conv_dim = len(kernel)
    ones = (1,) * conv_dim

    up = torch.randn(out_c, r_out, *ones)
    down = torch.randn(r_in, in_c, *ones)
    mid = torch.randn(r_out, r_in, *kernel)
    alpha = 2.0
    strength = 0.75

    state = {
        "layer.lora_up.weight": up,
        "layer.lora_down.weight": down,
        "layer.lora_mid.weight": mid,
    }
    adapter = LoRAAdapter.load("layer", state, alpha, None)
    assert adapter is not None

    base = conv_cls(in_c, out_c, kernel, bias=False, **kw)
    x = torch.randn(2, in_c, *spatial)

    # 1. LoRAAdapter.calculate_weight merges Tucker diff cleanly for 1D/2D/3D and asymmetric ranks
    merged_w = adapter.calculate_weight(
        base.weight.detach().clone(),
        "conv.weight",
        strength,
        1.0,
        None,
        lambda t: t,
    )
    expected_diff = torch.einsum(
        "m n ..., i m, n j -> i j ...",
        mid,
        up.reshape(out_c, r_out),
        down.reshape(r_in, in_c),
    )
    expected_w = base.weight.detach() + (strength * (alpha / r_in)) * expected_diff
    assert torch.allclose(merged_w, expected_w, atol=1e-5, rtol=1e-5)
    y_merged = conv_fn(x, merged_w, **kw)

    # 2. LoRAAdapter bypass forward matches merged weights (both ND and 2D up/down)
    for up_in, down_in in [
        (up, down),
        (up.reshape(out_c, r_out), down.reshape(r_in, in_c)),
    ]:
        bypass_adapter = LoRAAdapter(set(), (up_in, down_in, alpha, mid, None, None))
        mod = conv_cls(in_c, out_c, kernel, bias=False, **kw)
        mod.weight.data.copy_(base.weight.data)
        hook = BypassForwardHook(mod, bypass_adapter, multiplier=strength)
        hook.inject()
        try:
            y_bypass = mod(x)
        finally:
            hook.eject()
        assert torch.allclose(y_bypass, y_merged, atol=1e-5, rtol=1e-5)

    # 3. LoRAAdapter.to_train() constructs LoraDiff cleanly; __call__, bypass h(), and backward work
    train_diff = adapter.to_train()
    assert isinstance(train_diff, LoraDiff)
    assert isinstance(train_diff.lora_mid, conv_cls)
    assert train_diff.lora_mid.weight.shape == mid.shape
    assert train_diff.lora_up.weight.shape == (out_c, r_out, *ones)
    assert train_diff.lora_down.weight.shape == (r_in, in_c, *ones)
    assert set(dict(train_diff.named_parameters()).keys()) == {
        "lora_up.weight",
        "lora_down.weight",
        "lora_mid.weight",
        "alpha",
    }

    merged_train_w = train_diff(base.weight.detach().clone())
    expected_train_w = base.weight.detach() + (alpha / r_in) * expected_diff
    assert torch.allclose(merged_train_w, expected_train_w, atol=1e-5, rtol=1e-5)

    mod_train = conv_cls(in_c, out_c, kernel, bias=False, **kw)
    mod_train.weight.data.copy_(base.weight.data)
    train_hook = BypassForwardHook(mod_train, train_diff, multiplier=strength)
    train_hook.inject()
    try:
        y_train_bypass = mod_train(x)
    finally:
        train_hook.eject()
    assert torch.allclose(y_train_bypass, y_merged, atol=1e-5, rtol=1e-5)

    # Numerical gradient parity between bypass LoraDiff.h (multiplier=1.0) and merged LoraDiff.__call__
    train_diff_bypass = adapter.to_train()
    mod_grad_bypass = conv_cls(in_c, out_c, kernel, bias=False, **kw)
    mod_grad_bypass.weight.data.copy_(base.weight.data)
    grad_hook = BypassForwardHook(mod_grad_bypass, train_diff_bypass, multiplier=1.0)
    grad_hook.inject()
    try:
        mod_grad_bypass(x).sum().backward()
    finally:
        grad_hook.eject()

    train_diff_merged = adapter.to_train()
    conv_fn(x, train_diff_merged(base.weight.detach().clone()), **kw).sum().backward()

    for name in ("lora_up", "lora_down", "lora_mid"):
        g_bypass = getattr(train_diff_bypass, name).weight.grad
        g_merged = getattr(train_diff_merged, name).weight.grad
        assert g_bypass is not None and g_merged is not None
        assert torch.allclose(g_bypass, g_merged, atol=1e-4, rtol=1e-4)


def test_lora_to_train_non_tucker_conv_and_none_alpha(monkeypatch):
    monkeypatch.setattr(
        comfy.model_management, "get_torch_device", lambda: torch.device("cpu")
    )
    torch.manual_seed(1)
    in_c, out_c, rank = 6, 8, 4
    kernel = (3, 3)
    kw = {"stride": 2, "padding": 1}

    up = torch.randn(out_c, rank, 1, 1)
    down = torch.randn(rank, in_c, *kernel)
    adapter = LoRAAdapter(set(), (up, down, None, None, None, None))

    train_diff = adapter.to_train()
    base = nn.Conv2d(in_c, out_c, kernel, bias=False, **kw)
    x = torch.randn(2, in_c, 8, 8)

    merged_adapter = adapter.calculate_weight(
        base.weight.detach().clone(),
        "conv.weight",
        1.0,
        1.0,
        None,
        lambda t: t,
    )
    merged_train = train_diff(base.weight.detach().clone())
    assert torch.allclose(merged_train, merged_adapter, atol=1e-5, rtol=1e-5)

    mod = nn.Conv2d(in_c, out_c, kernel, bias=False, **kw)
    mod.weight.data.copy_(base.weight.data)
    hook = BypassForwardHook(mod, train_diff, multiplier=1.0)
    hook.inject()
    try:
        y_bypass = mod(x)
    finally:
        hook.eject()
    y_merged = F.conv2d(x, merged_train, **kw)
    assert torch.allclose(y_bypass, y_merged, atol=1e-5, rtol=1e-5)


def test_lora_tucker_2d_linear_mid(monkeypatch):
    monkeypatch.setattr(
        comfy.model_management, "get_torch_device", lambda: torch.device("cpu")
    )
    torch.manual_seed(2)
    in_f, out_f, r_out, r_in = 6, 10, 5, 3
    up = torch.randn(out_f, r_out)
    down = torch.randn(r_in, in_f)
    mid = torch.randn(r_out, r_in)
    adapter = LoRAAdapter(set(), (up, down, 3.0, mid, None, None))
    base = nn.Linear(in_f, out_f, bias=False)
    x = torch.randn(2, in_f)

    merged = adapter.calculate_weight(
        base.weight.detach().clone(), "lin.weight", 0.5, 1.0, None, lambda t: t
    )
    train_diff = adapter.to_train()
    assert isinstance(train_diff.lora_mid, nn.Linear)
    mod = nn.Linear(in_f, out_f, bias=False)
    mod.weight.data.copy_(base.weight.data)
    hook = BypassForwardHook(mod, train_diff, multiplier=0.5)
    hook.inject()
    try:
        y_bypass = mod(x)
    finally:
        hook.eject()
    assert torch.allclose(y_bypass, F.linear(x, merged), atol=1e-5, rtol=1e-5)


def test_lora_diff_unsupported_mid_ndim_raises():
    up = torch.randn(8, 4)
    down = torch.randn(4, 6)
    mid = torch.randn(4, 4, 2, 2, 2, 2)  # 6D invalid
    with pytest.raises(ValueError, match="Unsupported lora_mid dimension"):
        LoraDiff((up, down, 4.0, mid, None, None))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_mid", [True, False])
def test_lora_to_train_preserves_dtype_and_int_alpha(monkeypatch, dtype, use_mid):
    monkeypatch.setattr(
        comfy.model_management, "get_torch_device", lambda: torch.device("cpu")
    )
    torch.manual_seed(3)
    in_c, out_c, rank = 6, 8, 4
    kernel = (3, 3)
    kw = {"stride": 2, "padding": 1}

    if use_mid:
        up = torch.randn(out_c, rank, 1, 1, dtype=dtype)
        down = torch.randn(rank, in_c, 1, 1, dtype=dtype)
        mid = torch.randn(rank, rank, *kernel, dtype=dtype)
    else:
        up = torch.randn(out_c, rank, 1, 1, dtype=dtype)
        down = torch.randn(rank, in_c, *kernel, dtype=dtype)
        mid = None

    # Integer alpha (matching safetensors int32/int64 .alpha -> .item()) must stay float
    int_alpha = torch.tensor(4, dtype=torch.int32).item()
    adapter = LoRAAdapter(set(), (up, down, int_alpha, mid, None, None))
    train_diff = adapter.to_train()
    assert train_diff.lora_up.weight.dtype == dtype
    assert train_diff.lora_down.weight.dtype == dtype
    if use_mid:
        assert train_diff.lora_mid.weight.dtype == dtype
    assert train_diff.alpha.dtype == dtype
    assert train_diff.alpha.is_floating_point()

    # Matches nodes_train.py: .to(lora_dtype).train().requires_grad_(True)
    train_diff.to(dtype).train().requires_grad_(True)

    mod = nn.Conv2d(in_c, out_c, kernel, bias=False, **kw).to(dtype=dtype)
    x = torch.randn(2, in_c, 8, 8, dtype=dtype)
    hook = BypassForwardHook(mod, train_diff, multiplier=0.5)
    hook.inject()
    try:
        y = mod(x)
        y.float().sum().backward()
    finally:
        hook.eject()
    assert y.dtype == dtype
    assert train_diff.lora_up.weight.grad is not None

    # alpha=0.0 must stay 0.0 and not fall back to rank
    zero_alpha_diff = LoRAAdapter(set(), (up, down, 0.0, mid, None, None)).to_train()
    assert zero_alpha_diff.alpha.item() == 0.0


def test_tucker_locon_dora_and_malformed_mid_handled(monkeypatch):
    monkeypatch.setattr(
        comfy.model_management, "get_torch_device", lambda: torch.device("cpu")
    )
    torch.manual_seed(4)
    in_c, out_c, rank = 4, 6, 3
    up = torch.randn(out_c, rank, 1, 1)
    down = torch.randn(rank, in_c, 1, 1)
    mid = torch.randn(rank, rank, 3, 3)
    dora_scale = torch.ones(out_c, 1, 1, 1)
    base_w = torch.randn(out_c, in_c, 3, 3)

    adapter = LoRAAdapter(set(), (up, down, 2.0, mid, dora_scale, None))
    out_w = adapter.calculate_weight(
        base_w.clone(), "conv.weight", 0.5, 1.0, None, lambda t: t
    )
    assert out_w.shape == base_w.shape
    assert torch.isfinite(out_w).all()

    # Malformed mid shape must be caught inside try: and return weight unchanged
    bad_mid = torch.randn(rank + 1, rank, 3, 3)
    bad_adapter = LoRAAdapter(set(), (up, down, 2.0, bad_mid, None, None))
    returned_w = bad_adapter.calculate_weight(
        base_w.clone(), "conv.weight", 0.5, 1.0, None, lambda t: t
    )
    assert torch.equal(returned_w, base_w)


def test_tucker_2d_mid_on_strided_1x1_conv2d(monkeypatch):
    monkeypatch.setattr(
        comfy.model_management, "get_torch_device", lambda: torch.device("cpu")
    )
    torch.manual_seed(5)
    in_c, out_c, r_out, r_in = 6, 8, 5, 3
    up = torch.randn(out_c, r_out)
    down = torch.randn(r_in, in_c)
    mid = torch.randn(r_out, r_in)
    kw = {"stride": 2, "padding": 0}
    adapter = LoRAAdapter(set(), (up, down, 2.0, mid, None, None))
    base = nn.Conv2d(in_c, out_c, (1, 1), bias=False, **kw)
    x = torch.randn(2, in_c, 6, 6)

    merged = adapter.calculate_weight(
        base.weight.detach().clone(), "conv.weight", 0.75, 1.0, None, lambda t: t
    )
    y_merged = F.conv2d(x, merged, **kw)

    train_diff = adapter.to_train()
    mod = nn.Conv2d(in_c, out_c, (1, 1), bias=False, **kw)
    mod.weight.data.copy_(base.weight.data)
    hook = BypassForwardHook(mod, train_diff, multiplier=0.75)
    hook.inject()
    try:
        y_bypass = mod(x)
    finally:
        hook.eject()
    assert torch.allclose(y_bypass, y_merged, atol=1e-5, rtol=1e-5)
