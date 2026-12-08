import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_model
from .dataset import UniAttnDataset
from .pose_codec import rotation_error_rad


def to_device(batch, device):
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def distribution(values):
    x = np.asarray(values)
    return dict(mean=float(x.mean()), median=float(np.median(x)),
                p90=float(np.percentile(x,90)), p95=float(np.percentile(x,95)))


@torch.no_grad()
def evaluate(model, dataset, device, steps, seed, output, indices=None, selection_indices=None, save_pose=False):
    if not dataset.evaluation:
        raise ValueError('Evaluation requires mask-based evaluation points')
    data_config = model.config['data']
    if dataset.normalization_mode != data_config.get('normalization_mode', 'stored'):
        raise ValueError('Model and evaluation dataset normalization modes differ')
    if dataset.normalization_mode == 'lps_zero' and dataset.scale != data_config['normalization_scale_mm']:
        raise ValueError('Model and evaluation dataset normalization scales differ')
    indices = list(range(len(dataset))) if indices is None else list(indices)
    if not indices:
        raise ValueError('Empty evaluation population')
    was_training = model.training
    model.eval()
    devices = [device.index or 0] if device.type == 'cuda' else []
    rows = []
    try:
        with torch.random.fork_rng(devices=devices):
            for position, index in enumerate(indices):
                sample = dataset[index]
                batch = to_device({k: v.unsqueeze(0) for k,v in sample.items()
                                   if isinstance(v,torch.Tensor)}, device)
                # Match the baseline: one draw per pair; same seed at every step count.
                torch.manual_seed(seed + index)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                prediction = model.predict_pose({k:batch[k] for k in model.condition_keys}, steps)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                elapsed = (time.perf_counter()-start)*1000
                if not all(torch.isfinite(v).all() for v in prediction.values()):
                    raise RuntimeError('Nonfinite evaluation output')
                points = batch['points_xyz_mm']
                def move(matrix):
                    return points @ matrix[..., :3,:3].transpose(-1,-2) + matrix[..., :3,3].unsqueeze(-2)
                predicted, target = prediction['pose_matrices'], batch['object_t_matrix']
                tre = (move(predicted)-move(target)).norm(dim=-1).mean(-1)[0]
                baseline = (points-move(target)).norm(dim=-1).mean(-1)[0]
                centroid = (prediction['frame_intra_lps'][..., :3,3]-batch['frame_intra_lps'][..., :3,3]).norm(dim=-1)[0]
                angle = torch.rad2deg(rotation_error_rad(predicted, target))[0]
                rows.append(dict(sample_uid=sample['sample_uid'], dataset_index=index, seed=seed+index,
                                 point_tre_mm=float(tre.mean()), baseline_tre_mm=float(baseline.mean()),
                                 per_vertebra_tre_mm=tre.tolist(), centroid_error_mm=centroid.tolist(),
                                 rotation_deg=angle.tolist(), degenerate=prediction['degenerate'][0].tolist(),
                                 inference_ms=elapsed))
                if save_pose:
                    rows[-1]['pose_matrices'] = predicted[0].tolist()
                if (position+1) % 100 == 0:
                    print(f'Evaluation {position+1}/{len(indices)} steps={steps}', flush=True)
        summary = dict(num_samples=len(rows), pose_steps=steps, source='standard_gaussian', seed=seed,
                       normalization=dataset.normalization,
                       point_tre_mm=distribution([r['point_tre_mm'] for r in rows]),
                       baseline_tre_mm=distribution([r['baseline_tre_mm'] for r in rows]),
                       degenerate_fraction=float(np.mean([r['degenerate'] for r in rows])),
                       inference_ms=distribution([r['inference_ms'] for r in rows]),
                       per_vertebra={name:dict(tre_mm=distribution([r['per_vertebra_tre_mm'][i] for r in rows]),
                                              centroid_mm=distribution([r['centroid_error_mm'][i] for r in rows]),
                                              rotation_deg=distribution([r['rotation_deg'][i] for r in rows]))
                                     for i,name in enumerate(['L5','L4','L3','L2','L1'])})
        if selection_indices is not None:
            scores = {row['dataset_index']: row['point_tre_mm'] for row in rows}
            summary['selection_num_samples'] = len(selection_indices)
            summary['selection_mean_tre_mm'] = float(np.mean([scores[i] for i in selection_indices]))
        write_json(output, dict(summary=summary, cases=rows))
        return summary
    finally:
        model.train(was_training)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--role', choices=('last', 'best', 'ema', 'ema_best'),
                        help='Select weights when --checkpoint is a run directory')
    parser.add_argument('--split', default='validation', choices=('validation', 'test'))
    parser.add_argument('--steps', nargs='+', type=int, default=[2, 4])
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--asset-root', type=Path, default=Path.cwd(),
                        help='Base directory for relative data paths in an old checkpoint')
    parser.add_argument('--index', type=int, help='Predict a single sample and save its pose matrices')
    args = parser.parse_args()
    paths = [args.output / f'{args.split}_{step}steps.json' for step in args.steps]
    if min(args.steps) < 1 or len(set(paths)) != len(paths) or any(p.exists() for p in paths):
        parser.error('Expected unique positive steps and new output files')
    device = torch.device(args.device)
    checkpoint = args.checkpoint
    if checkpoint.is_dir():
        checkpoint = checkpoint / f'checkpoint_{args.role or "last"}.pt'
    elif args.role:
        parser.error('--role requires a run directory')
    model, cfg = load_model(checkpoint, device, args.asset_root)
    data = UniAttnDataset.from_config(cfg, split=args.split, evaluation=True)
    if args.index is not None and not 0 <= args.index < len(data):
        parser.error('--index outside the split')
    for step, path in zip(args.steps, paths):
        evaluate(model, data, device, step, cfg['training']['validation_seed'], path,
                 indices=None if args.index is None else [args.index], save_pose=args.index is not None)


if __name__ == '__main__':
    main()
