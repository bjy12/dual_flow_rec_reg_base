import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader, Subset, default_collate

from .config import full_fp32
from .checkpoint import load_model
from .dataset import UniAttnDataset
from .pose_codec import rotation_error_rad


def to_device(batch, device, non_blocking=False):
    return {k: v.to(device, non_blocking=non_blocking) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def distribution(values):
    x = np.asarray(values)
    return dict(mean=float(x.mean()), median=float(np.median(x)),
                p90=float(np.percentile(x,90)), p95=float(np.percentile(x,95)))


def _make_batch_noise(indices, seed, q_shape, device):
    noise = []
    for idx in indices:
        torch.manual_seed(seed + int(idx))
        noise.append(torch.randn(q_shape, dtype=torch.float32, device=device))
    return torch.stack(noise)


def _eval_batches(dataset, indices, batch_size, num_workers, seed, device):
    if num_workers:
        yield from DataLoader(Subset(dataset, indices), batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=device.type == 'cuda',
                              generator=torch.Generator().manual_seed(seed))
    else:
        for start in range(0, len(indices), batch_size):
            yield default_collate([dataset[i] for i in indices[start:start + batch_size]])


@torch.no_grad()
@full_fp32()
def evaluate(model, dataset, device, steps, seed, output, indices=None, selection_indices=None,
             save_pose=False, batch_size=1, num_workers=0):
    if type(batch_size) is not int or batch_size < 1 or type(num_workers) is not int or num_workers < 0:
        raise ValueError('Invalid evaluation batch size or worker count')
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
    direct = getattr(model, 'direct_regression', False)
    was_training = model.training
    model.eval()
    # manual_seed also reseeds every initialized CUDA generator. Fork them all then, but do not
    # create a CUDA context just to evaluate on CPU.
    use_cuda = device.type == 'cuda' or torch.cuda.is_initialized()
    devices = list(range(torch.cuda.device_count())) if use_cuda else []
    batch_times = []
    rows = []
    try:
        with torch.random.fork_rng(devices=devices):
            for samples in _eval_batches(dataset, indices, batch_size, num_workers, seed, device):
                chunk = samples['dataset_index'].tolist()
                if chunk != indices[len(rows):len(rows) + len(chunk)]:
                    raise ValueError('Evaluation dataset indices differ')
                batch = to_device({k: v for k, v in samples.items() if torch.is_tensor(v)},
                                  device, non_blocking=bool(num_workers and device.type == 'cuda'))
                noise = None if direct else _make_batch_noise(chunk, seed, batch['q_pre'].shape[1:], device)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                prediction = model.predict_pose({k:batch[k] for k in model.condition_keys}, steps, noise=noise)
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                elapsed = (time.perf_counter()-start)*1000
                batch_times.append(elapsed)
                if not all(torch.isfinite(v).all() for v in prediction.values()):
                    raise RuntimeError('Nonfinite evaluation output')
                points = batch['points_xyz_mm']
                def move(matrix):
                    return points @ matrix[..., :3,:3].transpose(-1,-2) + matrix[..., :3,3].unsqueeze(-2)
                predicted, target = prediction['pose_matrices'], batch['object_t_matrix']
                tre = (move(predicted)-move(target)).norm(dim=-1).mean(-1)
                baseline = (points-move(target)).norm(dim=-1).mean(-1)
                delta = prediction['frame_intra_lps'][..., :3, 3] - batch['frame_intra_lps'][..., :3, 3]
                centroid = delta.norm(dim=-1)
                angle = torch.rad2deg(rotation_error_rad(predicted, target))
                for j, index in enumerate(chunk):
                    rows.append(dict(sample_uid=samples['sample_uid'][j], dataset_index=index,
                                     seed=None if direct else seed+index,
                                     point_tre_mm=float(tre[j].mean()), baseline_tre_mm=float(baseline[j].mean()),
                                     per_vertebra_tre_mm=tre[j].tolist(), centroid_error_mm=centroid[j].tolist(),
                                     centroid_delta_lps_mm=delta[j].tolist(), rotation_deg=angle[j].tolist(),
                                     degenerate=prediction['degenerate'][j].tolist(), inference_ms=elapsed/len(chunk)))
                    if save_pose:
                        rows[-1]['pose_matrices'] = predicted[j].tolist()
                    if len(rows) % 100 == 0:
                        print(f'Evaluation {len(rows)}/{len(indices)} steps={steps}', flush=True)
        if len(rows) != len(indices):
            raise ValueError('Incomplete evaluation population')
        source = model.source_label(steps) if hasattr(model, 'source_label') else 'standard_gaussian'
        summary = dict(num_samples=len(rows), pose_steps=steps, source=source, seed=None if direct else seed,
                       eval_batch_size=batch_size, inference_ms_per_batch=distribution(batch_times),
                       inference_ms_semantics='latency_ms' if batch_size == 1 else 'amortized_throughput_ms',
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
    parser.add_argument('--steps', nargs='+', type=int, help='Defaults to 0 for direct regression, 2 4 for flow')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--asset-root', type=Path, default=Path.cwd(),
                        help='Base directory for relative data paths in an old checkpoint')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--index', type=int, help='Predict a single sample and save its pose matrices')
    args = parser.parse_args()
    device = torch.device(args.device)
    checkpoint = args.checkpoint
    if checkpoint.is_dir():
        checkpoint = checkpoint / f'checkpoint_{args.role or "last"}.pt'
    elif args.role:
        parser.error('--role requires a run directory')
    model, cfg = load_model(checkpoint, device, args.asset_root)
    if args.steps is None:
        args.steps = [0] if model.direct_regression else [2, 4]
    if model.direct_regression and args.steps != [0]:
        parser.error('Direct regression requires --steps 0')
    paths = [args.output / f'{args.split}_{step}steps.json' for step in args.steps]
    if min(args.steps) < 0 or len(set(paths)) != len(paths) or any(p.exists() for p in paths):
        parser.error('Expected unique nonnegative steps and new output files')
    if 0 in args.steps and model.aux_head is None:
        parser.error('steps=0 requires a checkpoint with aux_head')
    data = UniAttnDataset.from_config(cfg, split=args.split, evaluation=True)
    if args.index is not None and not 0 <= args.index < len(data):
        parser.error('--index outside the split')
    for step, path in zip(args.steps, paths):
        evaluate(model, data, device, step, cfg['training']['validation_seed'], path,
                 indices=None if args.index is None else [args.index], save_pose=args.index is not None,
                 batch_size=args.batch_size if args.index is None else 1,
                 num_workers=args.num_workers if args.index is None else 0)


if __name__ == '__main__':
    main()
