import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lag_opt_lib.readIn import read_in


ROOT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def test_help_succeeds_without_creating_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / 'not-created'
            result = subprocess.run(
                [sys.executable, '-m', 'lag_opt_lib', '--help',
                 '--output_dir', str(output_dir)],
                env={**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1'},
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('--xyz_r_p', result.stdout)
            self.assertIn('--init_geom', result.stdout)
            self.assertFalse(output_dir.exists())

    def test_installed_entry_points_work_from_another_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            script = Path(sys.executable).parent / ('lag-opt.exe' if os.name == 'nt' else 'lag-opt')
            commands = ([sys.executable, '-m', 'lag_opt_lib', '--help'], [str(script), '--help'])
            env = {**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1'}
            env.pop('PYTHONPATH', None)
            for command in commands:
                with self.subTest(command=command):
                    result = subprocess.run(command, cwd=temp_dir, env=env,
                                            capture_output=True, text=True, timeout=60)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn('--job_type', result.stdout)
            self.assertFalse((Path(temp_dir) / 'outputs').exists())

    def test_installed_entry_points_run_from_another_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            script = Path(sys.executable).parent / ('lag-opt.exe' if os.name == 'nt' else 'lag-opt')
            commands = ([sys.executable, '-m', 'lag_opt_lib'], [str(script)])
            env = {**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1'}
            env.pop('PYTHONPATH', None)
            for command in commands:
                with self.subTest(command=command):
                    result = subprocess.run(
                        [*command, '--max_iter_g_opt', '3'], cwd=temp_dir, env=env,
                        capture_output=True, text=True, timeout=60,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(len(list((Path(temp_dir) / 'outputs').glob('run-*'))), 2)

    def test_legacy_main_script_still_works(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / 'main.py'), '--help'], cwd=ROOT,
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--job_type', result.stdout)

    def test_coordinate_arguments_and_custom_energy_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            energy_file = Path(temp_dir) / 'energy profile.txt'
            argv = ['main.py', '--job_type', 'ts_lag', '--output_dir', temp_dir,
                    '--init_geom', '0.3', '-0.2', '--minima1', '-1.2', '1.4',
                    '--minima2', '1.1', '-1.5', '--special_point', '0.0', '0.2',
                    '--all_path_e_file', str(energy_file)]
            with patch.object(sys, 'argv', argv), patch('lag_opt_lib.readIn.get_logger'):
                args = read_in()
            self.assertEqual(args.init_geom, [0.3, -0.2])
            self.assertEqual(args.minima1, [-1.2, 1.4])
            self.assertEqual(args.minima2, [1.1, -1.5])
            self.assertEqual(args.special_point, [0., 0.2])
            self.assertEqual(args.all_path_e_file, energy_file)
            self.assertEqual(energy_file.read_text(), '')

    def test_invalid_options_fail_before_creating_output(self):
        cases = [
            (['--job_type', 'unknown'], 'invalid choice'),
            (['--calc_type', '2'], 'invalid choice'),
            (['--model_software', 'unknown'], 'invalid choice'),
            (['--delta', '0'], '--delta'),
            (['--step_size_g_opt', 'nan'], '--step_size_g_opt'),
            (['--max_iter_l_opt', '0'], '--max_iter_l_opt'),
            (['--re_mesh_frequency', '0'], '--re_mesh_frequency'),
            (['--opt_type', '1'], '--opt_type 1'),
            (['--x_min', '2', '--x_max', '1'], '--x_min'),
            (['--calc_type', '0', '--model_software', 'rdkit'], '--xyz_file_init_geom'),
            (['--calc_type', '0', '--job_type', 'ts_lag',
              '--model_software', 'rdkit'], '--xyz_r_p'),
            (['--calc_type', '0', '--model_software', 'rdkit',
              '--xyz_file_init_geom', '/file/does/not/exist'], '--xyz_file_init_geom'),
        ]
        for options, message in cases:
            with self.subTest(options=options), tempfile.TemporaryDirectory() as temp_dir:
                output_dir = Path(temp_dir) / 'not-created'
                with patch.object(sys, 'argv', ['main.py', '--output_dir', str(output_dir), *options]), \
                        contextlib.redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as exc:
                        read_in()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
                self.assertFalse(output_dir.exists())

    def test_existing_custom_energy_file_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            energy_file = Path(temp_dir) / 'energies.txt'
            energy_file.write_text('existing result')
            output_dir = Path(temp_dir) / 'out'
            argv = ['main.py', '--job_type', 'ts_lag', '--output_dir', str(output_dir),
                    '--all_path_e_file', str(energy_file)]
            with patch.object(sys, 'argv', argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    read_in()
            self.assertEqual(energy_file.read_text(), 'existing result')
            self.assertFalse(output_dir.exists())

    def test_zero_convergence_threshold_remains_supported(self):
        with tempfile.TemporaryDirectory() as output_dir, \
                patch.object(sys, 'argv', ['main.py', '--output_dir', output_dir,
                                           '--eps_g_opt', '0', '--eps_l_opt', '0']), \
                patch('lag_opt_lib.readIn.get_logger'):
            args = read_in()
            self.assertEqual(args.eps_g_opt, 0)
            self.assertEqual(args.eps_l_opt, 0)

    def test_malformed_molecular_geometry_fails_before_output_creation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            xyz = Path(temp_dir) / 'incomplete molecule.xyz'
            xyz.write_text('2\nwater\nO 0 0 0\n')
            output_dir = Path(temp_dir) / 'out'
            argv = ['main.py', '--calc_type', '0', '--model_software', 'rdkit',
                    '--xyz_file_init_geom', str(xyz), '--output_dir', str(output_dir)]
            with patch.object(sys, 'argv', argv), contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as exc:
                    read_in()
            self.assertEqual(exc.exception.code, 2)
            self.assertIn('incomplete coordinates', stderr.getvalue())
            self.assertFalse(output_dir.exists())
            self.assertEqual(xyz.read_text(), '2\nwater\nO 0 0 0\n')

    def test_custom_path_energy_file_is_used_by_command(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            energy_file = Path(temp_dir) / 'energies.txt'
            output_dir = Path(temp_dir) / 'out'
            result = subprocess.run(
                [sys.executable, '-m', 'lag_opt_lib', '--job_type', 'ts_lag',
                 '--output_dir', str(output_dir), '--all_path_e_file', str(energy_file),
                 '--n_images', '5', '--max_iter_l_opt', '2', '--lag_opt_plot_type', '0',
                 '--re_meshing_type', '0'],
                cwd=ROOT, env={**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1'},
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertTrue(energy_file.is_file())
            self.assertTrue(energy_file.read_text().strip())
            self.assertTrue(next(output_dir.glob('run-*')).joinpath('lag_path.png').is_file())

    def test_single_iteration_path_animation_is_saved(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as output_dir:
            result = subprocess.run(
                [sys.executable, '-m', 'lag_opt_lib', '--job_type', 'ts_lag',
                 '--output_dir', output_dir, '--n_images', '5', '--max_iter_l_opt', '1',
                 '--lag_opt_plot_type', '1', '--re_meshing_type', '0'],
                cwd=ROOT, env={**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONDONTWRITEBYTECODE': '1'},
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            animation = next(Path(output_dir).glob('run-*')) / 'lag_opt_path.gif'
            with Image.open(animation) as image:
                self.assertEqual(image.format, 'GIF')


if __name__ == '__main__':
    unittest.main()
