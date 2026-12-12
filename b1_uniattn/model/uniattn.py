import math

import torch
from torch import nn

from ..geometry import project_cloud
from ..pose_codec import frame_from_q, motion_from_frame, rotation_error_rad
from .condition import UniAttnCondition
from .encoder import FPNDRREncoder
from .pose_flow import build_pose_flow


def sample_flow_time(batch_size, device, sampling):
    u = torch.rand(batch_size, 1, 1, device=device)
    if sampling == 'uniform':
        return u
    if sampling == 'pi0_low_t':
        # Noise at t=0. Inverse CDF of Beta(1, 1.5), scaled to [0, 0.999].
        return 0.999 * (1 - (1 - u).pow(2 / 3))
    raise ValueError(f'Unsupported training time_sampling: {sampling}')


class UniAttnModel(nn.Module):
    condition_keys = ('pre_drr_ap', 'intra_drr_ap', 'q_pre',
                      'frame_pre_lps', 'normalization_origin_mm', 'normalization_scale_mm',
                      'pre_mass_points', 'pre_mass_weights', 'pre_spine_center')

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.delta = config['data']['delta']
        self.encoder = FPNDRREncoder(config['encoder']['out_channels'])
        self.condition = UniAttnCondition(**config['uni_attn'])
        self.pose_flow = build_pose_flow(**config['pose_model'])

    def encode(self, batch):
        pre, intra = batch['pre_drr_ap'], batch['intra_drr_ap']
        if pre.shape != intra.shape or pre.shape[1:] != (1, 256, 256):
            raise ValueError('Expected matching AP images [B,1,256,256]')
        pre, intra = self.encoder(torch.cat((pre, intra))).chunk(2)
        local = batch['pre_mass_points'].float()
        renderer, pixels = project_cloud(local, batch['frame_pre_lps'][..., :3, 3].float(),
                                         batch['pre_spine_center'].float(), self.config['geometry']['projector'])
        return self.condition(pre, intra, local, renderer, pixels, batch['pre_mass_weights'].float(),
                              batch['normalization_scale_mm'].float())

    def decode_prediction(self, q, batch):
        frame, invalid = frame_from_q(q, batch['normalization_origin_mm'],
                                      batch['normalization_scale_mm'], self.delta)
        return dict(q_intra=q, frame_intra_lps=frame,
                    pose_matrices=motion_from_frame(frame, batch['frame_pre_lps']),
                    degenerate=invalid)

    def forward(self, batch):
        m, g = self.encode(batch)
        target = batch['q_intra']
        source = torch.randn_like(target)
        time = sample_flow_time(len(target), target.device,
                                self.config['training'].get('time_sampling', 'uniform'))
        state = (1-time) * source + time * target
        velocity = self.pose_flow(state, time.flatten(), m, g, batch['q_pre'])
        fm = (velocity - (target-source)).square().mean()
        endpoint = self.decode_prediction(state + (1-time) * velocity, batch)
        geo = rotation_error_rad(endpoint['pose_matrices'], batch['object_t_matrix']).mean() * (180.0 / math.pi)
        weights = self.config['loss_weights']
        return dict(loss=weights['pose_fm']*fm + weights['geo']*geo, pose_fm=fm,
                    geo=geo, degenerate_fraction=endpoint['degenerate'].float().mean())

    @torch.no_grad()
    def predict_pose(self, batch, pose_steps=2, noise=None):
        if self.training:
            raise ValueError('Call eval() before inference')
        m, g = self.encode(batch)
        if noise is None:
            noise = torch.randn_like(batch['q_pre'])
        if noise.shape != batch['q_pre'].shape or not torch.isfinite(noise).all():
            raise ValueError('Invalid source noise')
        q = self.pose_flow.integrate(noise, m, g, batch['q_pre'], pose_steps)
        return self.decode_prediction(q, batch)
