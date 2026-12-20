import os
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lag_opt_lib.energy_and_grad import get_path_e
from lag_opt_lib.lagrangian import action, find_critical_path, grad_lagrangian, lagrangian, re_meshing


class PathGradientTests(unittest.TestCase):
    def test_path_gradient_matches_finite_differences(self):
        path = np.array([[-1.2, 0.3], [-0.5, 0.7], [0.2, -0.4], [1.1, 0.8]])
        coefficients = [0.2, 0.35, 0.15]

        def objective(points, action_type):
            energies, _ = get_path_e(points, calc_type=1)
            return sum(action(points[i], points[i + 1], energies[i], energies[i + 1],
                              coefficients[i], action_type=action_type)
                       for i in range(len(points) - 1))

        energies, gradients = get_path_e(path, calc_type=1)
        for action_type in (0, 1):
            with self.subTest(action_type=action_type):
                analytic = grad_lagrangian(path, coefficients, energies, gradients,
                                           action_type=action_type)
                numerical = np.zeros_like(analytic)
                for image in range(1, len(path) - 1):
                    for axis in range(2):
                        displacement = np.zeros_like(path)
                        displacement[image, axis] = 1e-6
                        numerical[image - 1, axis] = (
                            objective(path + displacement, action_type)
                            - objective(path - displacement, action_type)
                        ) / (2e-6)
                np.testing.assert_allclose(analytic, numerical, rtol=1e-6, atol=1e-5)


class RemeshingTests(unittest.TestCase):
    def remesh(self, x_values):
        path = np.column_stack((x_values, np.zeros(len(x_values))))
        energies, gradients = get_path_e(path, calc_type=2)
        result = re_meshing(path, energies, gradients, [1.] * (len(path) - 1),
                            None, 2, None)
        return path, energies, gradients, result

    def test_endpoint_maximum_skips_remeshing(self):
        for points in ([4., 1., 2., 0.], [0., 2., 1., 4.]):
            with self.subTest(points=points), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                path, energies, gradients, (new_path, new_energies, new_gradients, _) = \
                    self.remesh(points)
                self.assertTrue(any('endpoint' in str(w.message) for w in caught))
                np.testing.assert_array_equal(new_path, path)
                np.testing.assert_array_equal(new_energies, energies)
                np.testing.assert_array_equal(new_gradients, gradients)

    def test_peak_near_either_endpoint_is_preserved(self):
        for points in ([0., 3., 1., 2., 1.5, 0.], [0., 1.5, 2., 1., 3., 0.],
                       [0., 1., 3., 2., 1., 0.]):
            with self.subTest(points=points):
                path, _, _, (new_path, energies, gradients, springs) = self.remesh(points)
                self.assertEqual(len(new_path), len(path))
                self.assertEqual(len(springs), len(path) - 1)
                np.testing.assert_array_equal(new_path[[0, -1]], path[[0, -1]])
                self.assertEqual(np.count_nonzero(new_path[:, 0] == 3.), 1)
                expected_energies, expected_gradients = get_path_e(new_path, calc_type=2)
                np.testing.assert_allclose(energies, expected_energies)
                np.testing.assert_allclose(gradients, expected_gradients)

    def test_spring_weight_is_centered_on_remeshed_peak(self):
        path = np.column_stack(([0., 1.5, 2., 1., 3., 0.], np.zeros(6)))
        energies, gradients = get_path_e(path, calc_type=2)
        new_path, _, _, springs = re_meshing(
            path, energies, gradients, [1.] * 5, None, 2, None, re_meshing_type=2
        )
        self.assertEqual(np.argmax(springs), np.argmax(new_path[:, 0]))

    def test_too_few_images_skip_remeshing(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            path, _, _, (new_path, _, _, _) = self.remesh([0., 2., 1., 0.])
            self.assertTrue(any('at least' in str(w.message) for w in caught))
            np.testing.assert_array_equal(new_path, path)


class ConvergenceTests(unittest.TestCase):
    def optimize(self, output_dir, **kwargs):
        options = dict(
            calc_type=2,
            initial_points=np.array([[1., 0.], [0.5, 0.]]),
            start=np.array([0., 0.]),
            end=np.array([0., 0.]),
            num_steps=3,
            step_factor=1.,
            path_grad_type=0,
            a=1.,
            eps=0.01,
            re_meshing_type=0,
            output_dir=output_dir,
            all_path_e_file=str(Path(output_dir) / 'energies.txt'),
            output_path_file=str(Path(output_dir) / 'path.txt'),
        )
        options.update(kwargs)
        return find_critical_path(**options)

    def test_energy_increase_does_not_converge(self):
        gradient = np.array([[-1., 0.], [0., 0.]])
        with tempfile.TemporaryDirectory() as output_dir, \
                patch('lag_opt_lib.lagrangian.grad_lagrangian', return_value=gradient) as grad:
            result = self.optimize(output_dir, convergence_type=1)
            self.assertEqual(grad.call_count, 3)
            self.assertEqual(result[1, 0], 4.)

    def test_energy_convergence_returns_evaluated_path(self):
        gradient = np.array([[-1., 0.], [0., 0.]])
        with tempfile.TemporaryDirectory() as output_dir, \
                patch('lag_opt_lib.lagrangian.grad_lagrangian', return_value=gradient) as grad:
            result = self.optimize(output_dir, convergence_type=1,
                                   start=np.array([5., 0.]), end=np.array([5., 0.]))
            self.assertEqual(grad.call_count, 1)
            self.assertEqual(result[1, 0], 2.)
            np.testing.assert_allclose(np.loadtxt(Path(output_dir) / 'path.txt'), result[1:-1])

    def test_path_convergence_compares_previous_path_not_zero(self):
        gradients = [np.array([[1., 0.], [0.5, 0.]]), np.zeros((2, 2))]
        with tempfile.TemporaryDirectory() as output_dir, \
                patch('lag_opt_lib.lagrangian.grad_lagrangian', side_effect=gradients) as grad:
            self.optimize(output_dir, convergence_type=0)
            self.assertEqual(grad.call_count, 2)

    def test_analytic_path_optimization_reduces_action(self):
        start, end = np.array([-1., 0.]), np.array([1., 0.])
        initial = np.array([[-0.5, 0.2], [0., 0.5], [0.5, 0.2]])
        initial_path = np.vstack((start, initial, end))
        initial_energy, _ = get_path_e(initial_path, calc_type=2)
        with tempfile.TemporaryDirectory() as output_dir:
            result = self.optimize(
                output_dir, start=start, end=end, initial_points=initial,
                convergence_type=0, step_factor=0.01, num_steps=10
            )
        final_energy, _ = get_path_e(result, calc_type=2)
        self.assertTrue(np.all(np.isfinite(result)))
        self.assertLess(lagrangian(result, final_energy, 1.),
                        lagrangian(initial_path, initial_energy, 1.))

    def test_endpoint_maximum_skips_remeshing_in_optimizer(self):
        start, end = np.array([3., 0.]), np.array([0., 0.])
        initial = np.array([[2.4, 0.2], [1.8, 0.1], [1.3, 0.2]])
        original_path = np.vstack((start, initial, end))
        expected_energies, _ = get_path_e(original_path, calc_type=2)
        with tempfile.TemporaryDirectory() as output_dir, \
                self.assertWarnsRegex(RuntimeWarning, 'endpoint'):
            result = self.optimize(
                output_dir, start=start, end=end, initial_points=initial,
                convergence_type=0, step_factor=0.01, num_steps=1,
                re_meshing_type=2, re_mesh_frequency=1
            )
            saved_energies = np.loadtxt(Path(output_dir) / 'energies.txt')
            saved_distances = np.loadtxt(Path(output_dir) / 'path_dists.txt')
        self.assertEqual(result.shape, original_path.shape)
        np.testing.assert_array_equal(result[[0, -1]], original_path[[0, -1]])
        self.assertTrue(np.all(np.isfinite(result)))
        np.testing.assert_allclose(saved_energies, expected_energies, atol=1e-8)
        self.assertEqual(saved_distances.shape, (4,))

    def test_analytic_path_command_completes(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as output_dir:
            result = subprocess.run(
                [sys.executable, str(root / 'main.py'), '--job_type', 'ts_lag',
                 '--output_dir', output_dir, '--n_images', '6', '--max_iter_l_opt', '3',
                 '--convergence_type', '0', '--re_meshing_type', '1',
                 '--lag_opt_plot_type', '0'],
                cwd=root,
                env={**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1'},
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            run_dirs = list(Path(output_dir).glob('run-*'))
            self.assertEqual(len(run_dirs), 1)
            path = np.loadtxt(run_dirs[0] / 'output_path.txt')
            self.assertEqual(path.shape, (6, 2))
            self.assertTrue(np.all(np.isfinite(path)))


if __name__ == '__main__':
    unittest.main()
