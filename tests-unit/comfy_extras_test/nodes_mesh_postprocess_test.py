import pytest
import torch
from torch.overrides import TorchFunctionMode

from comfy.cli_args import args as cli_args

if not torch.cuda.is_available():
    cli_args.cpu = True

from comfy_extras.nodes_mesh_postprocess import (
    _any_hit_rays_bvh,
    _closest_points_on_mesh_bvh,
    _msb_int64,
    _torch_triangle_bvh,
)

_RSHIFT_OPS = (
    torch.Tensor.__rshift__,
    torch.bitwise_right_shift,
    torch.Tensor.bitwise_right_shift,
    torch.Tensor.__irshift__,
    torch.Tensor.bitwise_right_shift_,
)


class _SafeRightShiftMode(TorchFunctionMode):
    def __init__(self):
        self.shifts_checked = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func in _RSHIFT_OPS:
            x, shift = args[0], args[1]
            bits = x.element_size() * 8
            if isinstance(shift, torch.Tensor):
                assert shift.numel() == 0 or bool(((shift >= 0) & (shift < bits)).all())
            else:
                shift_val = int(shift)
                assert 0 <= shift_val < bits, f"shift {shift_val} out of range for {x.dtype} ({bits} bits)"
            self.shifts_checked += 1
        return func(*args, **kwargs)


def _assert_valid_bvh_tree(bvh):
    left = bvh["left"].cpu().tolist()
    right = bvh["right"].cpu().tolist()
    T = bvh["T"]
    visited = set()
    seen_leaves = set()
    stack = [0]
    while stack:
        node = stack.pop()
        if node >= T:
            assert node not in seen_leaves
            seen_leaves.add(node)
            continue
        assert 0 <= node < T - 1
        assert node not in visited
        visited.add(node)
        stack.append(left[node])
        stack.append(right[node])
    assert len(visited) == T - 1
    assert seen_leaves == set(range(T, 2 * T))


def _duplicate_morton_mesh():
    g = torch.Generator().manual_seed(0)
    spread = torch.rand(512, 3, generator=g)
    identical = torch.full((32, 3), 0.3)
    clustered = 0.3 + torch.rand(32, 3, generator=g) * 3e-6
    centers = torch.cat([spread, identical, clustered])
    tri = centers[:, None] + (torch.rand(576, 3, 3, generator=g) - 0.5) * 0.02
    base_tri = torch.tensor([[-1e-5, -1e-5, 0.0], [1e-5, -1e-5, 0.0], [0.0, 1e-5, 0.0]])
    tri[512:544] = identical[:, None] + base_tri
    tri[544:] = clustered[:, None] + (tri[544:] - clustered[:, None]) * 1e-5
    cent = (tri.amin(1) + tri.amax(1)) * 0.5
    q = (((cent - cent.amin(0)) / (cent.amax(0) - cent.amin(0)).clamp_min(1e-12)).clamp(0, 1) * float((1 << 21) - 1)).long()
    assert torch.unique(q, dim=0).shape[0] <= 576 - 31
    target = tri[:512].mean(1)
    direction = torch.nn.functional.normalize(torch.randn(512, 3, generator=g), dim=-1)
    origin = target - direction
    return tri, target, origin, direction


@pytest.mark.parametrize(
    "dtype,values",
    [
        (torch.uint8, [1, 2, 3, 4, 15, 16, 127, 128, 255]),
        (torch.int8, [1, 2, 3, 4, 15, 16, 63, 64, 127]),
        (torch.int16, [1, 2, 3, 15, 16, 255, 256, (1 << 14) - 1, 1 << 14, (1 << 15) - 1]),
        (torch.int32, [1, 2, 3, 4, 15, 16, 100, (1 << 16) - 1, 1 << 16, (1 << 30) - 1, (1 << 31) - 1]),
        (torch.int64, [1, 2, 3, 15, 16, (1 << 31) - 1, 1 << 31, (1 << 32) - 1, 1 << 32, (1 << 62) - 1, (1 << 63) - 1]),
    ],
)
def test_msb_int64_all_integer_widths_without_ub_shifts(dtype, values):
    x = torch.tensor(values, dtype=dtype)
    expected = [v.bit_length() - 1 for v in values]

    with _SafeRightShiftMode() as mode:
        out = _msb_int64(x)

    assert mode.shifts_checked > 0
    assert out.dtype == dtype
    assert out.tolist() == expected
    assert x.tolist() == values


def test_msb_int64_edge_inputs():
    with _SafeRightShiftMode() as mode:
        zero = _msb_int64(torch.tensor([0, 1, 2], dtype=torch.int32))
        scalar = _msb_int64(torch.tensor(16, dtype=torch.int32))
        empty = _msb_int64(torch.empty(0, dtype=torch.int32))

    assert mode.shifts_checked > 0
    assert zero.dtype == torch.int32 and zero.tolist() == [0, 0, 1]
    assert scalar.ndim == 0 and scalar.dtype == torch.int32 and scalar.item() == 4
    assert empty.shape == (0,) and empty.dtype == torch.int32


def test_torch_triangle_bvh_duplicate_morton_codes_cpu_safe_shifts():
    tri, target, origin, direction = _duplicate_morton_mesh()
    with _SafeRightShiftMode() as mode:
        bvh = _torch_triangle_bvh(tri)

    assert mode.shifts_checked > 0
    _assert_valid_bvh_tree(bvh)

    hits = _any_hit_rays_bvh(origin, direction, tri, bvh, tmin=0.0, tmax=2.0)
    assert bool(hits.all())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS not available")
def test_mps_bvh_matches_cpu_with_duplicate_morton_codes():
    x32 = torch.tensor([1, 2, 3, 4, 15, 16, 100, (1 << 31) - 1], dtype=torch.int32)
    assert _msb_int64(x32.to("mps")).cpu().tolist() == _msb_int64(x32).tolist()

    tri, target, origin, direction = _duplicate_morton_mesh()
    bvh_cpu = _torch_triangle_bvh(tri)
    bvh_mps = _torch_triangle_bvh(tri.to("mps"))

    _assert_valid_bvh_tree(bvh_mps)

    assert torch.allclose(bvh_mps["nmin"][0].cpu(), bvh_cpu["nmin"][0])
    assert torch.allclose(bvh_mps["nmax"][0].cpu(), bvh_cpu["nmax"][0])

    hit_cpu = _any_hit_rays_bvh(origin, direction, tri, bvh_cpu, tmin=0.0, tmax=2.0)
    hit_mps = _any_hit_rays_bvh(origin.to("mps"), direction.to("mps"), tri.to("mps"), bvh_mps, tmin=0.0, tmax=2.0).cpu()
    assert torch.equal(hit_cpu, hit_mps)

    cp_cpu = _closest_points_on_mesh_bvh(target[:100], tri, bvh_cpu)
    cp_mps = _closest_points_on_mesh_bvh(target[:100].to("mps"), tri.to("mps"), bvh_mps).cpu()
    assert (cp_cpu - cp_mps).abs().max().item() < 1e-4
