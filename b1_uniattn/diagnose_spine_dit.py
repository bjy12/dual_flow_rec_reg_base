"""Frozen four-step validation probes for S1/S2/S3. No training or parameter changes."""

import argparse
import hashlib
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch

from .checkpoint import load_model
from .config import full_fp32
from .dataset import UniAttnDataset
from .evaluate import _eval_batches, _make_batch_noise, distribution, to_device, write_json
from .model.spine_dit import SpineDiTFlow
from .pose_codec import rotation_error_rad


def paired_donors(records):
    """Cycle within each patient; singleton cases have no swap observation."""
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[row['case_uid']].append(i)
    return {i: group[j - 1] for group in groups.values() if len(group) > 1
            for j, i in enumerate(group)}


@torch.no_grad()
def probe_batch(flow, noise, q_pre, encoded, swapped=None):
    """Hold state, patient geometry and noise fixed. Collect gate statistics on the intact path."""
    if flow.training or not isinstance(flow, SpineDiTFlow):
        raise ValueError('Expected a frozen SpineDiT in eval mode')
    m, g, *memory = encoded
    cache = flow.prepare_context(m, g, q_pre, *memory)
    gates, updates = [], []

    def record_gate(module, args, output):
        gates.append(output[1].abs().mean(dim=(1, 2)))

    def record_update(module, args, output):
        updates.append(output.norm(dim=-1).mean(dim=1))

    def suppress(module, args, output):
        return torch.zeros_like(output)

    def run(off_steps=(), off_layers=()):
        pose = noise
        for step in range(4):
            t = noise.new_full((len(noise),), step / 4)
            with ExitStack() as stack:
                if step in off_steps:
                    for layer in off_layers:
                        stack.enter_context(flow.pose_blocks[layer].local.register_forward_hook(suppress))
                pose = pose + flow._step(pose, t, q_pre, cache) / 4
        return pose

    stats = {}
    outputs = {}
    with ExitStack() as stack:
        if flow.anchor_memory:
            for block in flow.pose_blocks:
                stack.enter_context(block.local.adaln.register_forward_hook(record_gate))
                stack.enter_context(block.local.register_forward_hook(record_update))
        outputs['full'] = run()
    if flow.anchor_memory:
        # Per case, time and layer; average across vertebrae before aggregating cases.
        for name, values in [('gate_abs', gates), ('update_l2', updates)]:
            stats[name] = torch.stack(values, dim=1).reshape(len(noise), 4, flow.depth)
        layers = range(flow.depth)
        outputs['off_all'] = run(range(4), layers)
        outputs['off_early'] = run((0, 1), layers)
        outputs['off_late'] = run((2, 3), layers)
        for layer in layers:
            outputs[f'off_layer_{layer + 1}'] = run(range(4), (layer,))
    if swapped is not None:
        other_m, other_g, *other_memory = swapped
        outputs['swap_m_g'] = flow.integrate(noise, other_m, other_g, q_pre, 4, *memory)
        if flow.anchor_memory:
            outputs['swap_anchors'] = flow.integrate(noise, m, g, q_pre, 4, *other_memory)
            outputs['swap_both'] = flow.integrate(noise, other_m, other_g, q_pre, 4, *other_memory)
    return outputs, stats


def metrics(model, batch, q):
    pred = model.decode_prediction(q, batch)
    if not all(torch.isfinite(x).all() for x in pred.values()):
        raise RuntimeError('Nonfinite SpineDiT prediction')
    points = batch['points_xyz_mm']
    target, estimated = batch['object_t_matrix'], pred['pose_matrices']

    def move(transform):
        return points @ transform[..., :3, :3].mT + transform[..., :3, 3].unsqueeze(-2)

    # Match evaluate(): average over points within each vertebra first.
    tre = (move(estimated) - move(target)).norm(dim=-1).mean(-1).mean(-1)
    angle = rotation_error_rad(estimated, target).rad2deg().mean(1)
    delta = pred['frame_intra_lps'][..., :3, 3] - batch['frame_intra_lps'][..., :3, 3]
    return torch.stack([tre, angle, *delta.mean(1).unbind(1), pred['degenerate'].float().mean(1)], 1)


@torch.inference_mode()
@full_fp32()
def diagnose(model, data, device, batch_size, swap=False):
    if not data.evaluation or model.source_type != 'gaussian':
        raise ValueError('Expected evaluation points and Gaussian flow')
    seed = model.config['training']['validation_seed']
    donors = paired_donors(data.records) if swap else {}
    if swap and not donors:
        raise ValueError('No same-patient pairs available for swap')
    rows, traces = defaultdict(list), defaultdict(list)
    indices = list(range(len(data)))
    names = ('tre_mm', 'rotation_deg', 'common_L_mm', 'common_P_mm', 'common_S_mm', 'degenerate_fraction')
    for samples in _eval_batches(data, indices, batch_size, 0, seed, device):
        ids = samples['dataset_index'].tolist()
        if ids != indices[len(rows['full']):len(rows['full']) + len(ids)]:
            raise ValueError('Unexpected evaluation order')
        batch = to_device(samples, device)
        inputs = {k: batch[k] for k in model.condition_keys}
        noise = _make_batch_noise(ids, seed, (5, 9), device)
        other = None
        if swap:
            images = torch.stack([data[donors.get(i, i)]['intra_drr_ap'] for i in ids]).to(device)
            other = model.encode(dict(inputs, intra_drr_ap=images))
        outputs, stats = probe_batch(model.pose_flow, noise, inputs['q_pre'], model.encode(inputs), other)
        for key, value in stats.items():
            traces[key].append(value.cpu())
        for name, pose in outputs.items():
            values = metrics(model, batch, pose).tolist()
            for j, i in enumerate(ids):
                if name.startswith('swap_') and i not in donors:
                    continue
                rows[name].append(dict(dataset_index=i, sample_uid=samples['sample_uid'][j],
                                       donor_index=donors.get(i) if name.startswith('swap_') else None,
                                       **dict(zip(names, values[j]))))
    if len(rows['full']) != len(data):
        raise ValueError('Incomplete evaluation population')
    summary = {}
    for name, cases in rows.items():
        # Cases store signed L/P/S errors. Summaries use per-case absolute common error.
        scores = {k: distribution([abs(c[k]) for c in cases]) for k in names}
        paired = [rows['full'][c['dataset_index']] for c in cases]
        deltas = {k: distribution([abs(c[k]) - abs(b[k]) for c, b in zip(cases, paired)]) for k in names}
        summary[name] = dict(count=len(cases), absolute=scores, delta_vs_full=deltas)
    return dict(seed=seed, steps=4, times=[0, .25, .5, .75], summary=summary, cases=rows,
                mean_by_step_layer={k: torch.cat(v).mean(0).tolist() for k, v in traces.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--swap', action='store_true', help='Also swap intra-op images within patients')
    args = parser.parse_args()
    path = args.output / 'spine_dit_validation.json'
    if path.exists() or args.batch_size < 1:
        parser.error('Expected a new report path and positive batch size')
    device = torch.device(args.device)
    model, cfg = load_model(args.checkpoint, device, Path.cwd())
    if not isinstance(model.pose_flow, SpineDiTFlow):
        parser.error('Expected an S1, S2 or S3 checkpoint')
    data = UniAttnDataset.from_config(cfg, split='validation', evaluation=True)
    result = diagnose(model, data, device, args.batch_size, args.swap)
    digest = hashlib.sha256()
    with args.checkpoint.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    result.update(pose_model=cfg['pose_model'], checkpoint=str(args.checkpoint),
                  sha256=digest.hexdigest(), training_seed=cfg['training']['seed'])
    write_json(path, result)


if __name__ == '__main__':
    main()
