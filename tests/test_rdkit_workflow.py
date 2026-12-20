import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from lag_opt_lib.energy_and_grad import get_path_e
from lag_opt_lib.lagrangian import find_critical_path, re_meshing
from lag_opt_lib.plot_functions import plot_contour, plot_multiple_path_es
from lag_opt_lib.readIn import read_in


SYMBOLS = ['O', 'H', 'H']
WATER = np.array([0., 0., 0., 0.96, 0., 0., -0.24, 0.93, 0.])


class RDKitWorkflowTests(unittest.TestCase):
    def test_path_uses_rdkit_for_images_and_remeshing(self):
        path = np.tile(WATER, (5, 1))
        path[:, 3] = [0.96, 1.0, 1.1, 1.0, 0.96]
        with tempfile.TemporaryDirectory() as output_dir, \
                patch('lag_opt_lib.lagrangian.e_r_diff', return_value=[0.] * 4), \
                patch('lag_opt_lib.lagrangian.re_meshing', wraps=re_meshing) as remesh:
            result = find_critical_path(
                calc_type=0, model_software='rdkit', atomic_symbols=SYMBOLS,
                start=path[0], end=path[-1], initial_points=path[1:-1],
                num_steps=2, step_factor=1e-5, path_grad_type=0, a=1.,
                convergence_type=0, re_meshing_type=1, re_mesh_frequency=1,
                output_dir=output_dir,
                all_path_e_file=str(Path(output_dir) / 'energies.txt'),
                output_path_file=str(Path(output_dir) / 'path.txt'),
            )
            self.assertGreater(remesh.call_count, 0)
            energies, gradients = get_path_e(
                result, atomic_symbols=SYMBOLS, calc_type=0, model_software='rdkit'
            )
        self.assertEqual(result.shape, path.shape)
        self.assertEqual(len(energies), len(path))
        self.assertTrue(np.all(np.isfinite(gradients)))

    def test_transition_state_does_not_require_separate_initial_geometry(self):
        with tempfile.TemporaryDirectory() as output_dir:
            xyz = Path(output_dir) / 'endpoints.xyz'
            xyz.write_text('1\nreactant\nH 0 0 0\n1\nproduct\nH 1 0 0\n')
            with patch.object(sys, 'argv', ['main.py', '--job_type', 'ts_lag',
                                           '--calc_type', '0', '--model_software', 'rdkit',
                                           '--xyz_r_p', str(xyz), '--output_dir', output_dir]), \
                    patch('lag_opt_lib.readIn.get_logger'):
                args = read_in()
                self.assertEqual(args.model_software, 'rdkit')

    def test_rejects_mace_only_ase_optimizer_for_rdkit(self):
        with tempfile.TemporaryDirectory() as output_dir, \
                patch.object(sys, 'argv', ['main.py', '--job_type', 'ts_lag',
                                           '--calc_type', '0', '--model_software', 'rdkit',
                                           '--opt_type', '1', '--output_dir', output_dir]), \
                patch('sys.stderr', new_callable=io.StringIO) as stderr:
            with self.assertRaises(SystemExit):
                read_in()
            self.assertIn('requires --opt_type 0', stderr.getvalue())

    def test_geometry_optimization_command(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temp_dir:
            xyz = root / 'tests' / 'fixtures' / 'examples' / 'water.xyz'
            output_dir = Path(temp_dir) / 'output'
            result = subprocess.run(
                [sys.executable, '-m', 'lag_opt_lib', '--calc_type', '0',
                 '--model_software', 'rdkit', '--xyz_file_init_geom', str(xyz),
                 '--output_dir', str(output_dir), '--max_iter_g_opt', '3'],
                cwd=root,
                env={**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1'},
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            run_dirs = list(output_dir.glob('run-*'))
            self.assertEqual(len(run_dirs), 1)
            self.assertIn('Minimum energy geometry:', (run_dirs[0] / 'lag_opt.log').read_text())
            self.assertTrue((run_dirs[0] / 'optimization.png').is_file())

    def test_path_command_with_real_geodesic(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as output_dir:
            result = subprocess.run(
                [sys.executable, '-m', 'lag_opt_lib', '--job_type', 'ts_lag',
                 '--calc_type', '0', '--model_software', 'rdkit',
                 '--xyz_r_p', str(root / 'tests' / 'fixtures' / 'examples' / 'water-endpoints.xyz'),
                 '--n_images', '5', '--max_iter_g_opt', '3', '--max_iter_l_opt', '2',
                 '--step_size_l_opt', '0.000001', '--re_meshing_type', '0',
                 '--path_grad_type', '0', '--nth', '1', '--output_dir', output_dir],
                cwd=root,
                env={**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1'},
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            run_dirs = list(Path(output_dir).glob('run-*'))
            self.assertEqual(len(run_dirs), 1)
            self.assertTrue(np.all(np.isfinite(np.loadtxt(run_dirs[0] / 'path_dists.txt'))))

    def test_plots_label_and_preserve_rdkit_energy_units(self):
        try:
            with patch('matplotlib.pyplot.show'):
                plot_contour(calc_type=0, path_e=[1., 2.], model_software='rdkit')
            axes = plt.gcf().axes
            np.testing.assert_array_equal(axes[0].lines[0].get_ydata(), [1., 2.])
            self.assertEqual(axes[0].get_ylabel(), 'Energy (kcal/mol)')

            with patch('matplotlib.pyplot.show'):
                plot_contour(calc_type=0, path_e=[1., 2.], model_software='mace_model')
            axes = plt.gcf().axes
            np.testing.assert_array_equal(axes[0].lines[0].get_ydata(), [1., 2.])
            self.assertEqual(axes[0].get_ylabel(), 'Energy (eV)')

            with tempfile.TemporaryDirectory() as output_dir:
                energy_file = Path(output_dir) / 'energies.txt'
                distance_file = Path(output_dir) / 'distances.txt'
                energy_file.write_text('1 2 3\n')
                distance_file.write_text('1 2\n')
                plot_multiple_path_es(1, file_name=str(energy_file),
                                      dist_file_name=str(distance_file),
                                      output_dir=output_dir, energy_unit='kcal/mol')
                self.assertEqual(plt.gcf().axes[0].get_ylabel(), 'Energy (kcal/mol)')
        finally:
            plt.close('all')


if __name__ == '__main__':
    unittest.main()
