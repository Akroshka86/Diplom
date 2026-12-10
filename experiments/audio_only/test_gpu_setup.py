"""Small checks only: exactly one synthetic forward, no fitting or audio access."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from architectures import Network
from data import SIGN, PAUSE
from runtime import add_device_arguments, resolve_device, atomic_checkpoint, autocast
import run as runner

DEVICE = torch.device('cpu')
AMP = False


class GPUSetupTests(unittest.TestCase):
    def test_strict_cuda_does_not_fall_back(self):
        with patch('torch.cuda.is_available', return_value=False):
            for name, required in [('cuda', False), ('auto', True)]:
                with self.assertRaises(RuntimeError):
                    resolve_device(name, required)
            self.assertEqual(resolve_device('auto').type, 'cpu')

    def test_contradictory_flags(self):
        with self.assertRaises(ValueError):
            resolve_device('cpu', True)

    def test_cuda_selection_reports_device(self):
        with patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.mem_get_info', return_value=(2**30, 6*2**30)), \
             patch('torch.cuda.get_device_name', return_value='mock GPU'):
            self.assertEqual(resolve_device('auto', True).type, 'cuda')

    def test_portable_checkpoint_and_one_forward(self):
        torch.manual_seed(17)
        model = Network('M3', 47).to(DEVICE).eval()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'last.pt'
            atomic_checkpoint(path, {'model': model.state_dict(), 'epoch': 3})
            restored = torch.load(path, map_location='cpu', weights_only=True)
            self.assertTrue(all(v.device.type == 'cpu' for v in restored['model'].values()))
            self.assertFalse(path.with_suffix('.tmp').exists())
            model.load_state_dict(restored['model'])
        # This is the only model forward call in the entire test suite.
        with torch.inference_mode(), autocast(DEVICE, AMP):
            outputs = model(torch.randn(2, 15, 47, device=DEVICE))
        self.assertEqual([tuple(v.shape) for v in outputs], [(2, len(SIGN)), (2, len(PAUSE))])
        self.assertTrue(all(v.device.type == DEVICE.type and torch.isfinite(v).all() for v in outputs))
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_completed_run_skips_data_and_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'predictions').mkdir()
            (root/'predictions/M3_F4_1_fold0_seeds17.json').write_text(
                json.dumps({'signature': 'test', 'completed': True}), encoding='utf-8')
            with patch.object(runner, 'RESULTS', root), patch.object(runner, 'SIGNATURE', 'test'), \
                 patch.object(runner, 'arrays', side_effect=AssertionError('Must not read data')), \
                 patch.object(runner, 'fit', side_effect=AssertionError('Must not train')):
                self.assertTrue(runner.run('M3', 'F4', 1., 0, [], [], [17])['completed'])

    def test_completed_run_rejects_configuration_change(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'predictions').mkdir()
            (root/'predictions/M3_F4_1_fold0_seeds17.json').write_text(
                json.dumps({'signature': 'old'}), encoding='utf-8')
            with patch.object(runner, 'RESULTS', root), patch.object(runner, 'SIGNATURE', 'new'), \
                 patch.object(runner, 'arrays', side_effect=AssertionError('Must not read data')):
                with self.assertRaises(ValueError):
                    runner.run('M3', 'F4', 1., 0, [], [], [17])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_device_arguments(parser)
    args = parser.parse_args()
    DEVICE = resolve_device(args.device, args.require_cuda)
    AMP = args.amp
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(GPUSetupTests))
    raise SystemExit(0 if result.wasSuccessful() else 1)
