"""v2 test copy: the two kornia functions utils/fine_matching.py uses (kornia.utils.grid.create_meshgrid, kornia.geometry.subpix.dsnt.
spatial_expectation2d), written from kornia's definitions, for a machine without kornia."""
import types

import torch


def create_meshgrid(height, width, normalized_coordinates=True, device=None, dtype=None):
    xs = torch.linspace(0, width - 1, width, device=device, dtype=dtype)
    ys = torch.linspace(0, height - 1, height, device=device, dtype=dtype)
    if normalized_coordinates:
        xs = (xs / (width - 1) - 0.5) * 2
        ys = (ys / (height - 1) - 0.5) * 2
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], -1)[None]


def spatial_expectation2d(inp, normalized_coordinates=True):
    b, c, h, w = inp.shape
    grid = create_meshgrid(h, w, normalized_coordinates, inp.device, inp.dtype).reshape(-1, 2)
    flat = inp.reshape(b, c, -1)
    ex = (grid[:, 0] * flat).sum(-1)
    ey = (grid[:, 1] * flat).sum(-1)
    return torch.stack([ex, ey], -1)


dsnt = types.SimpleNamespace(spatial_expectation2d=spatial_expectation2d)
