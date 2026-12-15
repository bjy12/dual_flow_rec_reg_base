"""D0/D2/D4 contracts. CPU only, no optimizer steps or training runs."""
from pathlib import Path
import tempfile
import unittest

import torch

from b1_uniattn import checkpoint, train
from b1_uniattn.config import model_config, read
from b1_uniattn.model import UniAttnModel
from b1_uniattn.pose_codec import encode


ROOT = Path(__file__).resolve().parents[1]
MODES = {'d2': 'split_layer1', 'd4': 'independent'}


def settings(variant, seed=42, remote=False):
    name = f'v1_fpn_fast_{variant}'
    suffix = '_3090' if remote else ''
    return read(ROOT / 'configs' / f'{name}_s{seed}{suffix}.json')


def expected_d2_ablation(seed, remote):
    cfg = settings('d2', seed, remote)
    if seed == 42:
        cfg['validation']['late_schedule'] = [
            {'after_epoch': 200, 'every_epochs': 10},
            {'after_epoch': 220, 'every_epochs': 5},
        ]
    return cfg


def make_model(variant, seed=42):
    torch.manual_seed(seed)
    return UniAttnModel(settings(variant, seed)).eval()


def sample():
    pre = torch.eye(4).expand(1, 5, 4, 4).clone()
    pre[0, :, 2, 3] = torch.arange(-2, 3) * 30.
    q = encode(pre[..., :3, 3] / 30., pre[..., :3, :3])
    return dict(pre_drr_ap=torch.rand(1, 1, 256, 256), intra_drr_ap=torch.rand(1, 1, 256, 256),
                q_pre=q, q_intra=q + .1, frame_pre_lps=pre, object_t_matrix=torch.eye(4).expand_as(pre),
                normalization_scale_mm=torch.tensor([30.]), normalization_origin_mm=torch.zeros(1, 3),
                pre_mass_points=torch.randn(1, 5, 32, 3), pre_mass_weights=torch.ones(1, 5, 32),
                pre_spine_center=torch.zeros(1, 3))


class EncoderSharingTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(42)

    def test_config_and_paths(self):
        for seed in (42, 43):
            for remote in (False, True):
                root = '/root/data-fs/b1-uniattn/runs' if remote else 'H:/code_space/b1-uniattn/runs'
                suffix = '_3090' if remote else ''
                base = read(ROOT / 'configs' / f'v1_fpn_fast_s{seed}{suffix}.json')
                base['training'].update(output_dir=f'{root}/encshare_v1_d0_s{seed}', snapshot_every_epochs=20,
                                        state_snapshot_every_epochs=20, snapshot_on_validation=True)
                base['validation'].update(first_epoch=160, every_epochs=20,
                                          late_schedule={'after_epoch': 200, 'every_epochs': 5})
                self.assertEqual(settings('d0', seed, remote), base)
                for variant, sharing in MODES.items():
                    expected = settings('d0', seed, remote)
                    expected['encoder']['sharing'] = sharing
                    expected['training']['output_dir'] = f'{root}/encshare_v1_{variant}_s{seed}'
                    cfg = settings(variant, seed, remote)
                    self.assertEqual(cfg, expected)
                    self.assertEqual(model_config(cfg), cfg)

    def test_serial_validation_and_snapshot_schedule(self):
        expected_val = [160, 180, 200, 205, 210, 215, 220, 225, 230]
        expected_snaps = list(range(20, 141, 20)) + expected_val
        for variant in ('d0', 'd2', 'd4'):
            for seed in (42, 43):
                for remote in (False, True):
                    cfg = settings(variant, seed, remote)
                    t, v = cfg['training'], cfg['validation']
                    vals, weights, states = [], [], []
                    for epoch in range(1, t['epochs'] + 1):
                        due = train.validation_due(epoch, t['epochs'], v)
                        raw_ema, state = train.snapshots_due(epoch, t, due)
                        if due:
                            vals.append(epoch)
                        if raw_ema:
                            weights.append(epoch)
                        if state:
                            states.append(epoch)
                    self.assertEqual(vals, expected_val)
                    self.assertEqual(weights, expected_snaps)
                    self.assertEqual(states, expected_snaps)
        original = read(ROOT / 'configs/v1_fpn_fast_s42.json')
        self.assertEqual([e for e in range(1, 231) if train.validation_due(e, 230, original['validation'])],
                         list(range(20, 231, 5)))
        self.assertEqual(train.snapshots_due(205, original['training'], True), (False, False))
        self.assertTrue(train.validation_due(228, 228, v))

    def test_d2_multistage_validation_and_snapshots(self):
        cfg = expected_d2_ablation(42, False)
        t, v = cfg['training'], cfg['validation']
        epochs = [e for e in range(1, t['epochs'] + 1) if train.validation_due(e, t['epochs'], v)]
        self.assertEqual(epochs, [160, 180, 200, 210, 220, 225, 230])
        for epoch in epochs:
            self.assertEqual(train.snapshots_due(epoch, t, True), (True, True))
        self.assertTrue(train.validation_due(228, 228, v))
        early, late = v['late_schedule']
        for invalid in ([], [late, early], [early, early], [early, None],
                        [early, dict(late, after_epoch=230)], [early, dict(late, every_epochs=0)]):
            v['late_schedule'] = invalid
            with self.assertRaisesRegex(ValueError, 'late_schedule'):
                model_config(cfg)

    def test_reject_invalid_cadence(self):
        for late in (None, {}, {'after_epoch': 140, 'every_epochs': 5},
                     {'after_epoch': 230, 'every_epochs': 5}, {'after_epoch': 200, 'every_epochs': 0},
                     {'after_epoch': 200, 'every_epochs': True}):
            cfg = settings('d0')
            cfg['validation']['late_schedule'] = late
            with self.assertRaisesRegex(ValueError, 'late_schedule'):
                model_config(cfg)
        cfg = settings('d0')
        cfg['training']['snapshot_on_validation'] = 1
        with self.assertRaisesRegex(ValueError, 'snapshot_on_validation'):
            model_config(cfg)

    def test_legacy_and_invalid_settings(self):
        cfg = settings('d0')
        self.assertEqual(cfg['encoder'], {'out_channels': 128})
        legacy = dict(type='resnet50_fpn_layer12', weights=None, input_channels=1,
                      views=[12], normalization='group')
        for extra in (legacy, {'sharing': 'shared'}):
            self.assertEqual(model_config(cfg | {'encoder': cfg['encoder'] | extra}), cfg)
        for extra in ({'sharing': 'split'}, {'sharing': None}, {'sharing': True}, {'share': False},
                      legacy | {'normalization': 'batch', 'sharing': 'independent'}):
            with self.assertRaises(ValueError):
                model_config(cfg | {'encoder': cfg['encoder'] | extra})

    @torch.no_grad()
    def test_paired_initialization_and_inference(self):
        batch = sample()
        inputs = {k: batch[k] for k in UniAttnModel.condition_keys}
        noise = torch.randn_like(batch['q_pre'])
        for seed in (42, 43):
            ref = make_model('d0', seed)
            rng = torch.get_rng_state()
            shared = ref.state_dict()
            self.assertFalse(any(k.startswith('intra_encoder.') for k in shared))
            features = ref.encoder(torch.cat((batch['pre_drr_ap'], batch['intra_drr_ap']))).chunk(2)
            conditions = ref.encode(inputs)
            prediction = ref.predict_pose(inputs, 4, noise)
            for variant, count in [('d0', 5936203), ('d2', 6155275), ('d4', 7621387)]:
                model = make_model(variant, seed)
                self.assertTrue(torch.equal(torch.get_rng_state(), rng))
                self.assertEqual(sum(p.numel() for p in model.parameters()), count)
                state = model.state_dict()
                for k, value in shared.items():
                    self.assertTrue(torch.equal(state[k], value), k)
                if variant != 'd0':
                    pre = model.encoder.backbone[:5] if variant == 'd2' else model.encoder
                    other = model.intra_encoder
                    torch.testing.assert_close(pre.state_dict(), other.state_dict(), rtol=0, atol=0)
                    self.assertTrue({p.data_ptr() for p in model.encoder.parameters()}.isdisjoint(
                        p.data_ptr() for p in other.parameters()))
                torch.testing.assert_close(model.encode_images(inputs['pre_drr_ap'], inputs['intra_drr_ap']),
                                           features, rtol=1e-5, atol=2e-5)
                torch.testing.assert_close(model.encode(inputs), conditions, rtol=1e-5, atol=2e-5)
                torch.testing.assert_close(model.predict_pose(inputs, 4, noise), prediction,
                                           rtol=1e-5, atol=2e-5)

    @torch.no_grad()
    def test_image_order_batch_sizes_and_isolation(self):
        pre, intra = torch.rand(2, 3, 1, 256, 256)
        for variant in ('d0', 'd2', 'd4'):
            model = make_model(variant)
            with self.assertRaises(ValueError):
                model.encode_images(pre, intra[:1])
            with self.assertRaises(ValueError):
                model.encode_images(pre[..., :128], intra[..., :128])
            p, i = model.encode_images(pre, intra)
            self.assertEqual(p.shape, (3, 128, 64, 64))
            self.assertEqual(p.shape, i.shape)
            torch.testing.assert_close(model.encode_images(pre, intra.flip(0))[0], p)
            torch.testing.assert_close(model.encode_images(pre.flip(0), intra)[1], i)
            if model.intra_encoder is not None:
                # Make the branches distinguishable without taking an optimizer step.
                next(model.intra_encoder.parameters()).zero_()
                new_p, new_i = model.encode_images(pre, intra)
                torch.testing.assert_close(new_p, p)
                self.assertFalse(torch.equal(new_i, i))

    def test_private_and_shared_gradients(self):
        pre, intra = torch.rand(2, 1, 1, 256, 256)
        for variant in MODES:
            model = make_model(variant)
            p, i = model.encode_images(pre, intra)
            probes = [next(model.encoder.parameters()), next(model.intra_encoder.parameters()),
                      model.encoder.lat2[0].weight]
            for output, expected in [(p, [True, False, True]), (i, [False, True, variant == 'd2'])]:
                grads = torch.autograd.grad(output.square().mean(), probes, allow_unused=True,
                                            retain_graph=output is p)
                for grad, active in zip(grads, expected):
                    if grad is not None:
                        self.assertTrue(torch.isfinite(grad).all())
                    self.assertEqual(grad is not None and bool(grad.any()), active)

    def test_full_loss_and_gradient_sum(self):
        batch = sample()
        for variant in ('d0', 'd2', 'd4'):
            model = make_model(variant)
            terms = model(batch)
            terms['loss'].backward()
            for k, p in model.named_parameters():
                self.assertIsNotNone(p.grad, k)
                self.assertTrue(p.grad.isfinite().all(), k)
            shallow = model.encoder.backbone[:5]
            grad = torch.cat([p.grad.flatten() for p in shallow.parameters()])
            if variant == 'd0':
                ref_grad, ref_loss, rng = grad, terms['loss'].detach(), torch.get_rng_state()
                continue
            self.assertTrue(torch.equal(torch.get_rng_state(), rng))
            torch.testing.assert_close(terms['loss'].detach(), ref_loss)
            other = model.intra_encoder if variant == 'd2' else model.intra_encoder.backbone[:5]
            other_grad = torch.cat([p.grad.flatten() for p in other.parameters()])
            self.assertGreater(min(grad.norm(), other_grad.norm()).item(), 0)
            self.assertLess((grad + other_grad - ref_grad).norm().item(), 1e-4 * ref_grad.norm().item())

    def test_strict_checkpoints_optimizer_and_ema(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'state.pt'
            for variant in MODES:
                model = make_model(variant)
                cfg = model.config
                t = cfg['training']
                opt, sched = train.optimizer_for(model, t, t['warmup_steps'])
                params = [p for group in opt.param_groups for p in group['params']]
                self.assertEqual([id(p) for p in params], [id(p) for p in model.parameters()])
                ema = train.init_ema(model)
                self.assertEqual(ema.keys(), model.state_dict().keys())
                self.assertEqual(len(train.ema_pairs(ema, model)[0]), len(params))
                with torch.no_grad():
                    next(model.intra_encoder.parameters()).zero_()
                shuffle = torch.Generator().manual_seed(t['seed'])
                checkpoint.save_state_snapshot(path, model, ema, opt, sched, shuffle, cfg, 0, 0,
                                               float('inf'), float('inf'))
                restored, saved_cfg = checkpoint.load_model(path, torch.device('cpu'), ROOT)
                self.assertEqual(saved_cfg['encoder'], cfg['encoder'])
                torch.testing.assert_close(restored.state_dict(), model.state_dict(), atol=0, rtol=0)
                saved = torch.load(path, map_location='cpu', weights_only=False)
                restored_opt, restored_sched = train.optimizer_for(restored, t, t['warmup_steps'])
                restored_opt.load_state_dict(saved['optimizer_state'])
                restored_sched.load_state_dict(saved['scheduler_state'])
                self.assertEqual(restored_opt.state_dict(), opt.state_dict())
                self.assertEqual(restored_sched.state_dict(), sched.state_dict())
                self.assertTrue(torch.equal(saved['shuffle_rng'], shuffle.get_state()))
                with self.assertRaises(RuntimeError):
                    make_model('d0').load_state_dict(saved['model_state'], strict=True)
                checkpoint.save_ema_checkpoint(path, saved['ema_state'], cfg, 'training', 0, 0, float('inf'))
                restored, _ = checkpoint.load_model(path, torch.device('cpu'), ROOT)
                torch.testing.assert_close(restored.state_dict(), ema, atol=0, rtol=0)
