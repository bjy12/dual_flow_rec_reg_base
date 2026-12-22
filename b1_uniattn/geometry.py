import math

import torch
from torch.nn import functional as F


def verify_projector(meta, expected):
    p = meta['projector']
    if p['angles_degrees'] != [90, 0] or p['mode'] != 'cone' or p['nDetector'] != [256, 256]:
        raise ValueError('Expected AP90/LAT0 cone geometry on a 256x256 detector')
    if not 0 < p['DSO'] < p['DSD'] < math.inf:
        raise ValueError('Invalid source or detector distance')
    spacing = torch.as_tensor(p['dDetector'])
    if spacing.shape != (2,) or not torch.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError('Invalid detector spacing')
    actual = {k: p[k] for k in ('mode', 'DSD', 'DSO', 'nDetector', 'dDetector', 'offOrigin', 'offDetector')}
    actual.update(angle_degrees=90, rotDetector=p.get('rotDetector', [0, 0, 0]), COR=p.get('COR', 0))
    for key, shape in [('offOrigin', (3,)), ('offDetector', (2,)), ('rotDetector', (3,)), ('COR', ())]:
        value = torch.as_tensor(actual[key])
        if value.shape != shape or value.any():
            raise ValueError(f'Only zero {key} is supported')
    if actual.keys() != expected.keys() or actual['mode'] != expected['mode']:
        raise ValueError('Projector configuration mismatch')
    for key in actual.keys() - {'mode'}:
        a, b = (torch.as_tensor(v[key], dtype=torch.float64) for v in (actual, expected))
        if a.shape != b.shape or not torch.allclose(a, b, atol=1e-7, rtol=0):
            raise ValueError(f'Projector mismatch: {key}')


def projection_depth(points_renderer, projector):
    """Axial source-to-point-plane distance in renderer mm."""
    x, y, _ = points_renderer.unbind(-1)
    theta = math.radians(projector['angle_degrees'])
    denominator = projector['DSO'] - x * math.cos(theta) - y * math.sin(theta)
    if not torch.isfinite(points_renderer).all() or not (torch.isfinite(denominator) & (denominator > 0)).all():
        raise ValueError('Points must be finite and in front of the source plane')
    return denominator


def project_points(points_renderer, projector):
    """Return (row,col) in detector pixels."""
    x, y, z = points_renderer.unbind(-1)
    theta = math.radians(projector['angle_degrees'])
    denominator = projection_depth(points_renderer, projector)
    magnification = projector['DSD'] / denominator
    h, w = projector['nDetector']
    dr, dc = projector['dDetector']
    row = (h - 1) / 2 - magnification * z / dr
    col = (w - 1) / 2 + magnification * (-x * math.sin(theta) + y * math.cos(theta)) / dc
    return torch.stack((row, col), dim=-1)


def pixel_to_grid(row_col, feature_hw=(32, 32), stride=8):
    h, w = feature_hw
    row, col = (row_col / stride).unbind(-1)
    return torch.stack((2 * (col + .5) / w - 1, 2 * (row + .5) / h - 1), dim=-1)


def sample_2d(features, grid):
    if features.ndim != 4 or grid.ndim != 3 or grid.shape[0] != features.shape[0] or grid.shape[-1] != 2:
        raise ValueError('Expected features [B,C,H,W] and grid [B,N,2]')
    with torch.autocast(device_type=features.device.type, enabled=False):
        sampled = F.grid_sample(features.float(), grid.float()[:, :, None],
                                mode='bilinear', padding_mode='zeros', align_corners=False)
    return sampled.squeeze(-1).transpose(1, 2).to(features.dtype)


def project_cloud(local, centers, spine_center, projector):
    renderer = local + centers.unsqueeze(-2) - spine_center[..., None, None, :]
    return renderer, project_points(renderer, projector)
