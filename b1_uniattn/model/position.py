import math

import torch
from torch import nn


def patch_centers_pixels(G, p, *, device=None, dtype=torch.float32):
    centers = 4 * (torch.arange(G, device=device, dtype=dtype) * p + (p - 1) / 2)
    return torch.stack(torch.meshgrid(centers, centers, indexing='ij'), -1).reshape(-1, 2)


def rope_coords_anchor(pixels, renderer, p):
    # Image content uses (row, col). Rotary axes use (col, row, depth_mm).
    return torch.cat((pixels.flip(-1) / (4 * p), renderer[..., 1:2]), -1)


def rope_coords_patch(G, p, **options):
    pixels = patch_centers_pixels(G, p, **options)
    return rope_coords_anchor(pixels, torch.zeros_like(pixels), p)


def sincos_2d(pixels, dim, G, p):
    if dim < 4 or dim % 4:
        raise ValueError('Expected a positive multiple of four')
    frequencies = math.pi * G ** -torch.linspace(0, 1, dim // 4, device=pixels.device, dtype=pixels.dtype)
    row, col = (pixels[..., None] * frequencies / (4 * p)).unbind(-2)
    return torch.cat((row.sin(), row.cos(), col.sin(), col.cos()), -1)


def upsampling_grid():
    index = torch.arange(64, dtype=torch.float32)
    axis = 2 * (index / 2 + 0.5) / 32 - 1
    row, col = torch.meshgrid(axis, axis, indexing='ij')
    return torch.stack((col, row), -1)[None]


class Rotary3D(nn.Module):
    def __init__(self, splits, grid, depth_min_mm, depth_span_mm):
        super().__init__()
        axes, frequencies = [], []
        for split in splits:
            axes.append(torch.repeat_interleave(torch.arange(3), torch.tensor(split)))
            freqs = []
            for axis, count in enumerate(split):
                if count == 0:
                    continue
                start = 1 if axis < 2 else 1 / depth_min_mm
                end = math.pi / (grid if axis < 2 else depth_span_mm)
                exponent = torch.linspace(0, 1, count)
                freqs.append(start * (end / start) ** exponent)
            frequencies.append(torch.cat(freqs))
        self.register_buffer('axis_idx', torch.stack(axes), persistent=False)
        self.register_buffer('freqs', torch.stack(frequencies), persistent=False)

    def forward(self, coords):
        angles = coords.float()[:, :, self.axis_idx].permute(0, 2, 1, 3) * self.freqs[None, :, None, :]
        return angles.cos(), angles.sin()


def rotate(x, phases):
    cos, sin = phases
    even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), -1).flatten(-2).to(x.dtype)
