import math
from copy import deepcopy

import torch
from torch import nn

from ..geometry import project_cloud
from ..pose_codec import frame_from_q, motion_from_frame, perturb_q, rotation_error_rad
from .condition import UniAttnCondition
from .encoder import FPNDRREncoder
from .pose_flow import build_pose_flow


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
        elif self.sharing == 'independent':
            self.intra_encoder = deepcopy(self.encoder)
        elif self.sharing != 'shared':
            raise ValueError(f'Unsupported encoder sharing: {self.sharing}')
        self.condition = UniAttnCondition(**config['uni_attn'])
        self.anchor_memory = config['pose_model'].get('anchor_memory', False)
        self.direct_regression = config['pose_model'].get('arch') == 'direct_regression'
        pose_options = dict(config['pose_model'])
        if pose_options.get('arch') == 'spine_dit':
            pose_options['delta'] = self.delta
        self.pose_flow = None if self.direct_regression else build_pose_flow(**pose_options)

        self.aux_head = None
        if 'aux_head' in config:
            width = 2 * config['pose_model']['d_model']
            hidden = config['aux_head']['hidden_dim']
            self.aux_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden),
                                          nn.SiLU(), nn.Linear(hidden, 9))
            nn.init.zeros_(self.aux_head[-1].weight)
            nn.init.zeros_(self.aux_head[-1].bias)
        self.shared_aux_head = None
        if 'shared_aux' in config:
            width = 5 * config['uni_attn']['out_dim']
            hidden = config['shared_aux']['hidden_dim']
            with torch.random.fork_rng(devices=[]):
                self.shared_aux_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, hidden),
                                                     nn.SiLU(), nn.Linear(hidden, 3))
                nn.init.zeros_(self.shared_aux_head[-1].weight)
                nn.init.zeros_(self.shared_aux_head[-1].bias)
        source = config.get('flow_source', {'type': 'gaussian'})
        self.source_type = 'direct_regression' if self.direct_regression else source['type']
        if self.source_type == 'aux_structured':
            self.global_mm = tuple(source['global_mm'])
            self.local_mm = tuple(source['local_mm'])
            self.rotation_rad = math.radians(source['rotation_deg'])

    def initialize_from_d2(self, state):
        """Import D2 weights into a fresh M32. Normal checkpoint resume stays strict."""
        if (not self.anchor_memory or self.sharing != 'split_layer1'
                or self.config['pose_model'].get('arch', 'dual_expert') != 'dual_expert'):
            raise ValueError('Expected a D2-M32 target')
        prefix = 'pose_flow.local_blocks.'
        if any(key.startswith(prefix) for key in state):
            raise ValueError('Use strict loading for a checkpoint with local blocks')
        local = self.pose_flow.local_blocks
        if any(torch.count_nonzero(block.out_proj.weight) for block in local):
            raise ValueError('Expected zero-initialized local output projections')
        self.load_state_dict({**state, **local.state_dict(prefix=prefix)}, strict=True)

    def aux_pose(self, m, g, q_pre):
        features = torch.cat((m, g[:, None].expand_as(m)), dim=-1)
        return q_pre + self.aux_head(features)

    def shared_shift_pred(self, m):
        """Predict the mean normalized LPS shift across all five vertebrae."""
        return self.shared_aux_head(m.flatten(1))

    def flow_source(self, q_aux, eps, scale_mm):
        local = eps[..., :3] * eps.new_tensor(self.local_mm)
        shared = eps[:, :1, 6:9] * eps.new_tensor(self.global_mm)
        shift = (local + shared) / scale_mm[:, None, None]
        q, _ = perturb_q(q_aux, shift, eps[..., 3:6] * self.rotation_rad, self.delta)
        return q

    def source_label(self, steps):
        if self.direct_regression:
            return 'direct_regression'
        if steps == 0:
            return 'aux_direct'
        return 'aux_structured' if self.source_type == 'aux_structured' else 'standard_gaussian'

    def encode_images(self, pre, intra):
        """Return separate pre/intra feature maps on the same stride-4 grid."""
        if pre.shape != intra.shape or pre.shape[1:] != (1, 256, 256):
            raise ValueError('Expected matching AP images [B,1,256,256]')
        if self.sharing == 'shared':
            return self.encoder(torch.cat((pre, intra))).chunk(2)
        if self.sharing == 'split_layer1':
            c1 = torch.cat((self.encoder.backbone[:5](pre), self.intra_encoder(intra)))
            return self.encoder.forward_from_c1(c1).chunk(2)
        return self.encoder(pre), self.intra_encoder(intra)

    def encode(self, batch):
        """Return (m, g), plus [B,5,32,D] anchors when the pose expert uses memory."""
        pre, intra = self.encode_images(batch['pre_drr_ap'], batch['intra_drr_ap'])
        local = batch['pre_mass_points'].float()
        renderer, pixels = project_cloud(local, batch['frame_pre_lps'][..., :3, 3].float(),
                                         batch['pre_spine_center'].float(), self.config['geometry']['projector'])
        return self.condition(pre, intra, local, renderer, pixels, batch['pre_mass_weights'].float(),
                              batch['normalization_scale_mm'].float(), return_memory=self.anchor_memory)

    def decode_prediction(self, q, batch):
        frame, invalid = frame_from_q(q, batch['normalization_origin_mm'],
                                      batch['normalization_scale_mm'], self.delta)
        return dict(q_intra=q, frame_intra_lps=frame,
                    pose_matrices=motion_from_frame(frame, batch['frame_pre_lps']),
                    degenerate=invalid)

    def forward_direct(self, batch, m, g):
        q_pred = self.aux_pose(m, g, batch['q_pre'])
        residual = q_pred - batch['q_intra']
        pose_mse = residual.square().mean()
        centroid_mm = (residual[..., :3].detach().norm(dim=-1)
                       * batch['normalization_scale_mm'][:, None]).mean()
        weights = self.config['loss_weights']
        # R0 records the same rotation diagnostics as R1 without optimizing them.
        prediction = self.decode_prediction(q_pred if weights['geo'] else q_pred.detach(), batch)
        geo = rotation_error_rad(prediction['pose_matrices'], batch['object_t_matrix']).mean().rad2deg()
        loss = weights['pose_mse'] * pose_mse
        if weights['geo'] > 0:
            loss = loss + weights['geo'] * geo
        return dict(loss=loss, pose_mse=pose_mse, geo=geo.detach(), centroid_mm=centroid_mm,
                    degenerate_fraction=prediction['degenerate'].float().mean())

    def forward(self, batch):
        m, g, *memory = self.encode(batch)
        if self.direct_regression:
            return self.forward_direct(batch, m, g)
        target = batch['q_intra']
        source = torch.randn_like(target)
        extra = {}
        if self.shared_aux_head is not None:
            gt_shift = (target[..., :3] - batch['q_pre'][..., :3]).mean(dim=1)
            diff = self.shared_shift_pred(m) - gt_shift
            scale = batch['normalization_scale_mm']
            extra['shared_aux'] = diff.square().mean()
            extra['shared_aux_mm'] = (diff.detach().norm(dim=-1) * scale).mean()
            extra['shared_aux_p_mm'] = (diff[:, 1].detach().abs() * scale).mean()
        if self.aux_head is not None:
            q_aux = self.aux_pose(m, g, batch['q_pre'])
            residual = q_aux - target
            extra['aux'] = residual.square().mean()
            extra['aux_centroid_mm'] = (residual[..., :3].detach().norm(dim=-1)
                                        * batch['normalization_scale_mm'][:, None]).mean()
            if self.source_type == 'aux_structured':
                source = self.flow_source(q_aux.detach(), source, batch['normalization_scale_mm'])
        time = torch.rand(len(target), 1, 1, device=target.device)
        state = (1-time) * source + time * target
        velocity = self.pose_flow(state, time.flatten(), m, g, batch['q_pre'], *memory)
        fm = (velocity - (target-source)).square().mean()
        endpoint = self.decode_prediction(state + (1-time) * velocity, batch)
        geo = rotation_error_rad(endpoint['pose_matrices'], batch['object_t_matrix']).mean() * (180.0 / math.pi)
        weights = self.config['loss_weights']
        loss = weights['pose_fm']*fm + weights['geo']*geo
        if 'aux' in extra:
            loss = loss + weights['aux'] * extra['aux']
        if 'shared_aux' in extra:
            loss = loss + weights['shared_aux'] * extra['shared_aux']
        return dict(loss=loss, pose_fm=fm,
                    geo=geo, degenerate_fraction=endpoint['degenerate'].float().mean(), **extra)

    @torch.no_grad()
    def predict_pose(self, batch, pose_steps=2, noise=None, *, shared_depth_alpha=0.0):
        if self.training:
            raise ValueError('Call eval() before inference')
        if type(pose_steps) is not int or pose_steps < 0:
            raise ValueError('pose_steps must be a nonnegative integer')
        if self.direct_regression and pose_steps != 0:
            raise ValueError('Direct regression requires pose_steps=0')
        if type(shared_depth_alpha) not in (int, float) or not 0 <= shared_depth_alpha <= 1:
            raise ValueError('shared_depth_alpha must be in [0, 1]')
        if shared_depth_alpha and self.shared_aux_head is None:
            raise ValueError('shared_depth_alpha requires shared_aux_head')
        m, g, *memory = self.encode(batch)
        if pose_steps == 0:
            if self.aux_head is None:
                raise ValueError('pose_steps=0 requires aux_head')
            return self.decode_prediction(self.aux_pose(m, g, batch['q_pre']), batch)
        if noise is None:
            noise = torch.randn_like(batch['q_pre'])
        if noise.shape != batch['q_pre'].shape or not torch.isfinite(noise).all():
            raise ValueError('Invalid source noise')
        if self.source_type == 'aux_structured':
            q_aux = self.aux_pose(m, g, batch['q_pre'])
            noise = self.flow_source(q_aux, noise, batch['normalization_scale_mm'])
        q = self.pose_flow.integrate(noise, m, g, batch['q_pre'], pose_steps, *memory)
        prediction = self.decode_prediction(q, batch)
        if shared_depth_alpha:
            flow_p = (q[..., 1] - batch['q_pre'][..., 1]).mean(dim=1)
            shift = shared_depth_alpha * (self.shared_shift_pred(m)[:, 1] - flow_p)
            # Translate all three points after decoding to avoid rotation roundoff.
            prediction['q_intra'][..., 1::3] += shift[:, None, None]
            shift_mm = shift * batch['normalization_scale_mm']
            prediction['frame_intra_lps'][..., 1, 3] += shift_mm[:, None]
            prediction['pose_matrices'][..., 1, 3] += shift_mm[:, None]
        return prediction
