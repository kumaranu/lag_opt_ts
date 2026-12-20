import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lag_opt_lib.energy_and_grad import get_e_and_e_grad
from lag_opt_lib.steepest_descent import steepest_descent


class AnalyticEnergyTests(unittest.TestCase):
    def test_single_point_matches_batch(self):
        point = np.array([0.1, 0.1])
        for calc_type in (1, 2):
            with self.subTest(calc_type=calc_type):
                energy, gradient = get_e_and_e_grad(point, calc_type=calc_type)
                batch_energies, batch_gradients = get_e_and_e_grad(
                    np.array([point, [0.2, -0.3]]), calc_type=calc_type
                )
                self.assertEqual(len(energy), 1)
                self.assertAlmostEqual(energy[0], batch_energies[0])
                self.assertEqual(np.shape(gradient), (2,))
                np.testing.assert_allclose(gradient, batch_gradients[0])
                self.assertEqual(len(batch_energies), 2)
                self.assertEqual(np.shape(batch_gradients), (2, 2))
                _, singleton_batch_gradients = get_e_and_e_grad(
                    [point], calc_type=calc_type
                )
                self.assertEqual(np.shape(singleton_batch_gradients), (1, 2))
                finite_difference = []
                for axis in range(2):
                    delta = np.zeros(2)
                    delta[axis] = 1e-6
                    plus, _ = get_e_and_e_grad(point + delta, calc_type=calc_type)
                    minus, _ = get_e_and_e_grad(point - delta, calc_type=calc_type)
                    finite_difference.append((plus[0] - minus[0]) / (2e-6))
                np.testing.assert_allclose(gradient, finite_difference, rtol=1e-6)

    def test_invalid_point_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Analytic coordinates'):
            get_e_and_e_grad([1, 2, 3], calc_type=1)

    def test_gradients_match_finite_differences_at_varied_points(self):
        points = np.array([[-1.3, 0.7], [0.35, -1.1], [1.4, 1.2]])
        for calc_type in (1, 2):
            _, gradients = get_e_and_e_grad(points, calc_type=calc_type)
            for point, gradient in zip(points, gradients):
                with self.subTest(calc_type=calc_type, point=point):
                    numerical = []
                    for axis in range(2):
                        displacement = np.zeros(2)
                        displacement[axis] = 1e-6
                        plus, _ = get_e_and_e_grad(point + displacement, calc_type=calc_type)
                        minus, _ = get_e_and_e_grad(point - displacement, calc_type=calc_type)
                        numerical.append((plus[0] - minus[0]) / (2e-6))
                    np.testing.assert_allclose(gradient, numerical, rtol=1e-6, atol=1e-7)

    def test_steepest_descent_reduces_analytic_energy(self):
        initial = np.array([0.1, 0.1])
        initial_energy, _ = get_e_and_e_grad(initial, calc_type=1)
        with tempfile.TemporaryDirectory() as output_dir, \
                patch('lag_opt_lib.steepest_descent.get_logger'):
            coords, _, _, path, _ = steepest_descent(
                initial, 0.0001, 1e-9, 500, calc_type=1, output_dir=output_dir
            )
        final_energy, _ = get_e_and_e_grad(coords, calc_type=1)
        self.assertEqual(coords.shape, (2,))
        self.assertGreater(len(path), 1)
        self.assertLess(final_energy[0], initial_energy[0])

    def test_harmonic_optimization_converges_to_known_minimum(self):
        initial = np.array([2., -1.])
        with tempfile.TemporaryDirectory() as output_dir, \
                patch('lag_opt_lib.steepest_descent.get_logger'):
            coords, energy, iterations, _, history = steepest_descent(
                initial, 0.1, 1e-12, 500, calc_type=2, output_dir=output_dir
            )
        self.assertLess(iterations, 500)
        self.assertLess(np.linalg.norm(coords), 2e-6)
        self.assertTrue(np.all(np.diff(history) < 0))
        actual_energy, _ = get_e_and_e_grad(coords, calc_type=2)
        self.assertAlmostEqual(float(np.asarray(energy).reshape(-1)[0]), actual_energy[0])

    def test_initial_energy_equal_to_ten_does_not_converge_immediately(self):
        initial = np.array([np.sqrt(10.), 0.])
        with tempfile.TemporaryDirectory() as output_dir, \
                patch('lag_opt_lib.steepest_descent.get_logger'):
            coords, _, iterations, _, _ = steepest_descent(
                initial, 0.1, 1e-6, 100, calc_type=2, output_dir=output_dir
            )
        self.assertGreater(iterations, 1)
        self.assertLess(np.linalg.norm(coords), np.linalg.norm(initial))

    def test_iteration_limit_reports_energy_at_returned_geometry(self):
        with tempfile.TemporaryDirectory() as output_dir, \
                patch('lag_opt_lib.steepest_descent.get_logger'):
            coords, energy, iterations, _, _ = steepest_descent(
                [2., -1.], 0.1, 0., 1, calc_type=2, output_dir=output_dir
            )
        actual_energy, _ = get_e_and_e_grad(coords, calc_type=2)
        self.assertEqual(iterations, 1)
        self.assertAlmostEqual(float(np.asarray(energy).reshape(-1)[0]), actual_energy[0])

    def test_default_command_completes(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as output_dir:
            result = subprocess.run(
                [sys.executable, '-m', 'lag_opt_lib', '--output_dir', output_dir],
                cwd=root,
                env={**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1'},
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            run_dirs = list(Path(output_dir).glob('run-*'))
            self.assertEqual(len(run_dirs), 1)
            self.assertIn('Minimum energy geometry:', (run_dirs[0] / 'lag_opt.log').read_text())
            self.assertTrue((run_dirs[0] / 'optimization.png').is_file())


if __name__ == '__main__':
    unittest.main()
