import math

import torch
from torch import nn

from ..geometry import project_cloud
from ..pose_codec import frame_from_q, motion_from_frame, rotation_error_rad
from .condition import UniAttnCondition
from .encoder import FPNDRREncoder
from .pose_flow import PoseFlow


class UniAttnModel(nn.Module):
    condition_keys = ('pre_drr_ap', 'intra_drr_ap', 'q_pre',
                      'frame_pre_lps', 'normalization_origin_mm', 'normalization_scale_mm',
                      'pre_mass_points', 'pre_mass_weights', 'pre_spine_center')

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.delta = config['data']['delta']
        self.encoder = FPNDRREncoder(config['encoder']['out_channels'])
        self.sharing = config['encoder'].get('sharing', 'shared')
        # Copy initial values, not parameter storage. Keep downstream initialization paired.
        self.intra_encoder = None
        if self.sharing == 'split_layer1':
            self.intra_encoder = self.encoder.copy_through_layer1()
        elif self.sharing != 'shared':
            raise ValueError(f'Unsupported encoder sharing: {self.sharing}')
        self.condition = UniAttnCondition(**config['uni_attn'], projector=config['geometry']['projector'])
        self.pose_flow = PoseFlow(**config['pose_model'])

    def encode_images(self, pre, intra):
        """Return separate pre/intra feature maps on the same stride-4 grid."""
        if pre.shape != intra.shape or pre.shape[1:] != (1, 256, 256):
            raise ValueError('Expected matching AP images [B,1,256,256]')
        if self.sharing == 'shared':
            return self.encoder(torch.cat((pre, intra))).chunk(2)
        c1 = torch.cat((self.encoder.backbone[:5](pre), self.intra_encoder(intra)))
        return self.encoder.forward_from_c1(c1).chunk(2)

    def encode(self, batch):
        pre, intra = self.encode_images(batch['pre_drr_ap'], batch['intra_drr_ap'])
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
        time = torch.rand(len(target), 1, 1, device=target.device)
        state = (1-time) * source + time * target
        velocity = self.pose_flow(state, time.flatten(), m, g, batch['q_pre'])
        fm = (velocity - (target-source)).square().mean()
        endpoint = self.decode_prediction(state + (1-time) * velocity, batch)
        geo = rotation_error_rad(endpoint['pose_matrices'], batch['object_t_matrix']).mean() * (180.0 / math.pi)
        weights = self.config['loss_weights']
        loss = weights['pose_fm']*fm + weights['geo']*geo
        return dict(loss=loss, pose_fm=fm,
                    geo=geo, degenerate_fraction=endpoint['degenerate'].float().mean())

    @torch.no_grad()
    def predict_pose(self, batch, pose_steps=2, noise=None):
        if self.training:
            raise ValueError('Call eval() before inference')
        if type(pose_steps) is not int or pose_steps < 1:
            raise ValueError('pose_steps must be a positive integer')
        m, g = self.encode(batch)
        if noise is None:
            noise = torch.randn_like(batch['q_pre'])
        if noise.shape != batch['q_pre'].shape or not torch.isfinite(noise).all():
            raise ValueError('Invalid source noise')
        q = self.pose_flow.integrate(noise, m, g, batch['q_pre'], pose_steps)
        return self.decode_prediction(q, batch)
