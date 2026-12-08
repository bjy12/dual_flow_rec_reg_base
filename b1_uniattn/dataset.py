"""Dedicated local-frame dataset. No CT volume, VAE or latent dependency."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from torch.utils.data import Dataset

from .geometry import project_cloud, verify_projector
from .pose_codec import encode

LABELS = [33, 34, 35, 36, 37]


class UniAttnDataset(Dataset):
    def __init__(self, mass_pointcloud_root, projector, num_points, *, root, split='train', delta=0.2,
                 drr_intensity_max=0.095, evaluation=False, normalization_mode='stored', normalization_scale_mm=None):
        if normalization_mode not in ('stored', 'lps_zero'):
            raise ValueError(f'Unknown normalization mode: {normalization_mode}')
        if normalization_mode == 'stored' and normalization_scale_mm is not None:
            raise ValueError('Stored normalization uses the scale saved with the dataset')
        if normalization_mode == 'lps_zero' and normalization_scale_mm is None:
            raise ValueError('LPS-zero normalization requires normalization_scale_mm')
        self.normalization_mode = normalization_mode
        self.root = Path(root)
        if not self.root.is_absolute():
            raise ValueError('Expected an absolute frame dataset path')
        index = json.loads((self.root / 'index.json').read_text(encoding='utf-8'))
        self.source = Path(index['source_dataset'])
        if normalization_mode == 'stored':
            stats = json.loads((self.root / 'normalization.json').read_text(encoding='utf-8'))
            self.scale = float(stats['scale_mm'])
        else:
            self.scale = float(normalization_scale_mm)
        self.delta, self.drr_max, self.evaluation = delta, drr_intensity_max, evaluation
        if split not in ('train', 'validation', 'test') or delta <= 0 or drr_intensity_max <= 0:
            raise ValueError('Invalid dataset options')
        if not np.isfinite([self.scale, delta, drr_intensity_max]).all() or self.scale <= 0:
            raise ValueError('Nonfinite/invalid normalization')
        self.normalization = dict(mode=normalization_mode, scale_mm=self.scale,
                                  origin='saved_per_pair' if normalization_mode == 'stored' else 'LPS_zero')
        if index['coordinate_convention'] != 'LPS' or index['vertebra_order'] != ['L5','L4','L3','L2','L1']:
            raise ValueError('Unexpected coordinate convention')
        original = json.loads((self.source / 'index.json').read_text(encoding='utf-8'))['pairs']
        originals = {(r['case_uid'], int(r['pair'])): r for r in original}
        seen, case_splits = set(), {}
        for row in index['pairs']:
            key = (row['case_uid'], int(row['pair']))
            if key in seen or key not in originals:
                raise ValueError(f'Duplicate/missing source pair: {key}')
            seen.add(key)
            if any(row[k] != originals[key][k] for k in ('directory', 'split')):
                raise ValueError(f'Source identity mismatch: {key}')
            if case_splits.setdefault(key[0], row['split']) != row['split']:
                raise ValueError(f'Case crosses splits: {key[0]}')
        if len(seen) != len(original):
            raise ValueError('Frame/source population mismatch')
        self.records = [r for r in index['pairs'] if r['split'] == split]
        if not self.records:
            raise ValueError('Empty split')

        self.mass_root = Path(mass_pointcloud_root)
        self._eval_points_cache = {} if self.evaluation else None
        self._checked_folders = set()
        self.projector = projector
        self.num_points = num_points
        index = json.loads((self.mass_root / 'index.json').read_text(encoding='utf-8'))
        clouds = {(r['case_uid'], r['pair']): r for r in index['pairs']}
        if len(clouds) != len(index['pairs']) or index['vertebra_order'] != ['L5','L4','L3','L2','L1']:
            raise ValueError('Duplicate mass records or unexpected vertebra order')
        self.cloud_files = []
        for row in self.records:
            cloud = clouds.get((row['case_uid'], row['pair']))
            if cloud is None or any(cloud[k] != row[k] for k in ('directory', 'split')):
                raise ValueError(f'Missing or mismatched mass record: {row}')
            self.cloud_files.append(self.mass_root / cloud['pointcloud_file'])

    @classmethod
    def from_config(cls, config, **options):
        return cls(**config['data'], projector=config['geometry']['projector'],
                   num_points=config['uni_attn']['num_points'], **options)

    def __len__(self):
        return len(self.records)

    def load_labels(self, index):
        """Float64 labels for full-population geometric validation."""
        row = self.records[index]
        shapes = dict(frame_pre_lps=(5, 4, 4), frame_intra_lps=(5, 4, 4),
                      position_pre_norm=(5, 3), position_intra_norm=(5, 3),
                      rotation_pre=(5, 3, 3), rotation_intra=(5, 3, 3),
                      normalization_origin_mm=(3,), normalization_scale_mm=())
        with np.load(self.root / row['frame_file'], allow_pickle=False) as z:
            for key in ('case_uid', 'pair', 'split'):
                if z[key].item() != row[key]:
                    raise ValueError(f'Frame identity mismatch: {row}')
            np.testing.assert_array_equal(z['labels'], LABELS)
            fields = shapes if self.normalization_mode == 'stored' else ('frame_pre_lps', 'frame_intra_lps')
            data = {key: torch.from_numpy(z[key].copy()) for key in fields}
        if self.normalization_mode == 'lps_zero':
            data['normalization_origin_mm'] = torch.zeros(3, dtype=torch.float64)
            data['normalization_scale_mm'] = torch.tensor(self.scale, dtype=torch.float64)
            for state in ('pre', 'intra'):
                frame = data[f'frame_{state}_lps'].double()
                data[f'frame_{state}_lps'] = frame
                data[f'position_{state}_norm'] = frame[:, :3, 3] / self.scale
                data[f'rotation_{state}'] = frame[:, :3, :3].clone()
        for key, shape in shapes.items():
            if data[key].shape != shape or not torch.isfinite(data[key]).all():
                raise ValueError(f'Invalid {key}: {row}')
        if float(data['normalization_scale_mm']) != self.scale:
            raise ValueError('Fixed scale mismatch')
        folder = self.source / row['directory']
        with np.load(folder / 'training_transforms.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal(z['labels'], LABELS)
            spine_center = torch.from_numpy(z['pre_spine_center'].copy()).float()
            data['object_t_matrix'] = torch.from_numpy(z['object_t_matrix'].copy()).double()
        for state in ('pre', 'intra'):
            data[f'q_{state}'] = encode(data[f'position_{state}_norm'], data[f'rotation_{state}'], self.delta)
        with np.load(self.cloud_files[index], allow_pickle=False) as cloud:
            if any(cloud[k].item() != row[k] for k in ('case_uid', 'pair', 'split')):
                raise ValueError(f'Mass cloud identity mismatch: {row}')
            np.testing.assert_array_equal(cloud['labels'], LABELS)
            # Compare mass-cloud centers to the stored float64 frames before casting.
            np.testing.assert_array_equal(cloud['centroids'], data['frame_pre_lps'][:, :3, 3].numpy())
            local, mass = coarsen_mass(cloud['points'], cloud['mass'], self.num_points)
        if folder not in self._checked_folders:
            meta = json.loads((folder / 'geometry.json').read_text(encoding='utf-8'))
            verify_projector(meta, self.projector)
            self._checked_folders.add(folder)
        local = torch.from_numpy(local).float()
        centers = data['frame_pre_lps'][:, :3, 3].float()
        _, pixels = project_cloud(local, centers, spine_center, self.projector)
        if ((pixels < 0) | (pixels > 255)).any():
            raise ValueError(f'Mass cloud outside detector: {row}')
        weights = self.num_points * mass / mass.sum(axis=1, keepdims=True)
        data.update(pre_mass_points=local, pre_mass_weights=torch.from_numpy(weights).float(),
                    pre_spine_center=spine_center)
        return data

    def __getitem__(self, index):
        row = self.records[index]
        folder = self.source / row['directory']
        data = {k: v.float() for k, v in self.load_labels(index).items()}
        with np.load(folder / 'drr.npz', allow_pickle=False) as z:
            np.testing.assert_array_equal(z['angles_degrees'], [90, 0])
            for state in ('pre', 'intra'):
                raw = z[f'{state}_drr']
                if raw.shape != (2,256,256) or not np.isfinite(raw).all():
                    raise ValueError(f'Invalid DRR: {folder}')
                data[f'{state}_drr_ap'] = torch.from_numpy(
                    np.clip(raw[:1].astype(np.float32), 0, self.drr_max) / self.drr_max)
        if self.evaluation:
            data['points_xyz_mm'] = self.evaluation_points(folder)
        data.update(case_uid=row['case_uid'], pair=int(row['pair']), split=row['split'],
                    sample_uid=f"{row['case_uid']}::pair_{row['pair']:02d}", dataset_index=index)
        return data

    def evaluation_points(self, folder):
        if self._eval_points_cache is None:
            return self._read_evaluation_points(folder)
        if folder not in self._eval_points_cache:
            self._eval_points_cache[folder] = self._read_evaluation_points(folder)
        return self._eval_points_cache[folder].clone()

    @staticmethod
    def _read_evaluation_points(folder):
        """Exactly the old B1 mask protocol: 128 linspace points per vertebra."""
        import SimpleITK as sitk
        image = sitk.ReadImage(str(folder / 'pre_mask.nii.gz'))
        mask = torch.from_numpy(sitk.GetArrayFromImage(image).astype(np.int64))
        affine = np.eye(4)
        affine[:3, :3] = np.asarray(image.GetDirection()).reshape(3,3) * np.asarray(image.GetSpacing())
        affine[:3, 3] = image.GetOrigin()
        affine = torch.from_numpy(affine).float()
        points = []
        for label in LABELS:
            zyx = (mask == label).nonzero()
            if not len(zyx):
                raise ValueError(f'Missing mask label {label}: {folder}')
            xyz = zyx[torch.linspace(0, len(zyx)-1, 128).long()][:, [2,1,0]].float()
            points.append(xyz @ affine[:3,:3].T + affine[:3,3])
        return torch.stack(points)


def coarsen_mass(points, mass, count):
    """Assign each stored FPS site to the nearest retained site, first index wins."""
    if points.shape != (5, 1024, 3) or mass.shape != (5, 1024) or not 1 <= count <= 1024:
        raise ValueError('Unexpected mass cloud dimensions or point count')
    if not np.isfinite(points).all() or not np.isfinite(mass).all() or (mass < 0).any():
        raise ValueError('Invalid mass cloud')
    retained = points[:, :count].copy()
    coarse = np.empty((5, count), dtype=np.float64)
    for k in range(5):
        owners = cdist(points[k], retained[k], metric='sqeuclidean').argmin(axis=1)
        coarse[k] = np.bincount(owners, weights=mass[k], minlength=count)
    if (coarse.sum(axis=1) <= 0).any():
        raise ValueError('Expected positive mass per vertebra')
    return retained, coarse
