import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from lag_opt_lib import energy_and_grad
from lag_opt_lib.steepest_descent import ase_opt


class MACECacheTests(unittest.TestCase):
    def setUp(self):
        energy_and_grad._load_mace_model.cache_clear()
        self.addCleanup(energy_and_grad._load_mace_model.cache_clear)
        torch = types.ModuleType('torch')
        self.model = Mock()
        self.model.atomic_numbers = [1]
        self.model.r_max = 2.
        self.model.return_value = {
            'energy': np.array([3.]),
            'forces': np.array([[1., 2., 3.]]),
        }
        self.load = torch.load = Mock(return_value=self.model)

        data = types.ModuleType('mace.data')
        data.config_from_atoms = Mock(return_value=object())
        data.AtomicData = types.SimpleNamespace(from_config=Mock(return_value=object()))
        batch = Mock()
        batch.to.return_value = batch
        batch.to_dict.return_value = {}
        batch.ptr = [0, 1]
        tools = types.ModuleType('mace.tools')
        tools.torch_geometric = types.SimpleNamespace(
            dataloader=types.SimpleNamespace(DataLoader=Mock(return_value=[batch])))
        tools.utils = types.SimpleNamespace(AtomicNumberTable=Mock())
        tools.torch_tools = types.SimpleNamespace(
            set_default_dtype=Mock(), init_device=lambda device: device,
            to_numpy=lambda value: value)
        mace = types.ModuleType('mace')
        mace.data = data
        mace.tools = tools
        self.modules = patch.dict(sys.modules, {'torch': torch, 'mace': mace,
                                               'mace.data': data, 'mace.tools': tools})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_reuses_model_for_repeated_evaluations(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'model'
            path.write_text('model')
            first = energy_and_grad.mace_wrapper(path, [object()], default_dtype='float64')
            second = energy_and_grad.mace_wrapper(str(path), [object()], default_dtype='float64')

        self.assertEqual(self.load.call_count, 1)
        for energy, forces in (first, second):
            np.testing.assert_array_equal(energy, [3.])
            np.testing.assert_array_equal(forces, [[[1., 2., 3.]]])

    def test_reloads_for_changed_file_device_and_dtype(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'model'
            path.write_text('first')
            energy_and_grad.mace_wrapper(path, [object()], default_dtype='float64')
            mtime = path.stat().st_mtime_ns
            path.write_text('newer')
            os.utime(path, ns=(mtime + 1_000_000_000, mtime + 1_000_000_000))
            energy_and_grad.mace_wrapper(path, [object()], default_dtype='float64')
            energy_and_grad.mace_wrapper(path, [object()], default_dtype='float32')
            energy_and_grad.mace_wrapper(path, [object()], default_dtype='float32', device='cuda')
            other = Path(temp_dir) / 'other'
            other.write_text('other model')
            energy_and_grad.mace_wrapper(other, [object()], default_dtype='float32', device='cuda')

        self.assertEqual(self.load.call_count, 5)

    def test_failed_load_is_not_cached(self):
        self.load.side_effect = [OSError('cannot load'), self.model]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'model'
            path.write_text('model')
            with self.assertRaisesRegex(OSError, 'cannot load'):
                energy_and_grad.mace_wrapper(path, [object()], default_dtype='float64')
            energy_and_grad.mace_wrapper(path, [object()], default_dtype='float64')

        self.assertEqual(self.load.call_count, 2)

    def test_removed_model_is_not_reused(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / 'model'
            path.write_text('model')
            energy_and_grad.mace_wrapper(path, [object()], default_dtype='float64')
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                energy_and_grad.mace_wrapper(path, [object()], default_dtype='float64')

        self.assertEqual(self.load.call_count, 1)

    def test_ase_endpoint_optimizations_share_the_path_model(self):
        ase = types.ModuleType('ase')
        calculators = types.ModuleType('ase.calculators')
        calculator = types.ModuleType('ase.calculators.calculator')
        optimize = types.ModuleType('ase.optimize')

        class Atoms:
            def __init__(self, symbols, positions):
                self.positions = np.asarray(positions)

            def set_calculator(self, calc):
                self.calc = calc

            def copy(self):
                return self

            def get_positions(self):
                return self.positions

        class Calculator:
            def __init__(self):
                self.results = {}

            def calculate(self, atoms, properties, system_changes):
                pass

        class ExistingMACECalculator(Calculator):
            def __init__(self, model_path, device):
                super().__init__()
                sys.modules['torch'].load(model_path, map_location=device)

            def calculate(self, atoms, properties, system_changes):
                self.results = {'energy': 3., 'forces': np.array([[1., 2., 3.]])}

        class BFGS:
            def __init__(self, atoms):
                self.atoms = atoms

            def run(self, fmax):
                self.atoms.calc.calculate(self.atoms, ['energy', 'forces'], [])
                np.testing.assert_array_equal(self.atoms.calc.results['forces'], [[1., 2., 3.]])
                energy = self.atoms.calc.results['energy']
                if energy != 3.:
                    raise AssertionError(f'Unexpected energy: {energy}')

        ase.Atoms = Atoms
        calculator.Calculator = Calculator
        calculator.all_changes = []
        optimize.BFGS = BFGS
        mace_calculators = types.ModuleType('mace.calculators')
        mace_calculators.MACECalculator = ExistingMACECalculator
        with patch.dict(sys.modules, {'ase': ase, 'ase.calculators': calculators,
                                     'ase.calculators.calculator': calculator, 'ase.optimize': optimize,
                                     'mace.calculators': mace_calculators}):
            with tempfile.TemporaryDirectory() as temp_dir:
                path = Path(temp_dir) / 'model'
                path.write_text('model')
                for _ in range(2):
                    result = ase_opt(coords0=[[0., 0., 0.]], labels=['H'], ml_model_path=path)
                    np.testing.assert_array_equal(result, [0., 0., 0.])
                energy_and_grad.mace_wrapper(path, [object()], default_dtype='float64')

        self.assertEqual(self.load.call_count, 1)


if __name__ == '__main__':
    unittest.main()
