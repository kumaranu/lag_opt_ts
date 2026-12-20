import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from lag_opt_lib.lagrangian import get_initial_path
from lag_opt_lib.readIn import read_in_multiple_xyz_file


class GeodesicCLITests(unittest.TestCase):
    def make_executable(self, directory, body):
        executable = directory / 'geodesic_interpolate'
        executable.write_text(f'#!{sys.executable}\n' + body)
        executable.chmod(0o755)
        return executable

    def test_relative_input_with_spaces_uses_isolated_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            work_dir = root / 'geodesic work'
            work_dir.mkdir()
            binary_dir = root / 'bin'
            binary_dir.mkdir()
            xyz = root / 'reactant ; product.xyz'
            xyz.write_text('2\nreactant\nH 0 0 0\nH 1 0 0\n'
                           '2\nproduct\nH 0 0 0\nH 2 0 0\n')
            existing = work_dir / 'output.xyz'
            existing.write_text('do not overwrite')
            self.make_executable(
                binary_dir,
                "import argparse\nfrom pathlib import Path\n"
                "p = argparse.ArgumentParser()\n"
                "p.add_argument('xyz'); p.add_argument('--output'); p.add_argument('--nimages', type=int)\n"
                "a = p.parse_args()\n"
                "frame = ''.join(Path(a.xyz).read_text().splitlines(keepends=True)[:4])\n"
                "Path(a.output).write_text(frame * a.nimages)\n"
            )
            cwd = os.getcwd()
            with patch.dict(os.environ, {'PATH': str(binary_dir)}):
                reactant, product, path, symbols = get_initial_path(
                    0, None, None, 3, None, geodesic_code=str(work_dir),
                    xyz_r_p=os.path.relpath(xyz, cwd)
                )
            self.assertEqual(os.getcwd(), cwd)
            self.assertEqual(existing.read_text(), 'do not overwrite')
            self.assertEqual(symbols, ['H', 'H'])
            np.testing.assert_array_equal(reactant, [0., 0., 0., 1., 0., 0.])
            np.testing.assert_array_equal(product, [0., 0., 0., 2., 0., 0.])
            self.assertEqual(path.shape, (3, 6))

    def test_failed_geodesic_does_not_read_stale_output_or_change_cwd(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            xyz = root / 'endpoints.xyz'
            xyz.write_text('1\nr\nH 0 0 0\n1\np\nH 1 0 0\n')
            (root / 'output.xyz').write_text('stale output')
            self.make_executable(root, 'import sys\nsys.exit(7)\n')
            cwd = os.getcwd()
            with patch.dict(os.environ, {'PATH': str(root)}):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    get_initial_path(0, None, None, 3, None,
                                     geodesic_code=str(root), xyz_r_p=xyz)
            self.assertEqual(error.exception.returncode, 7)
            self.assertEqual(os.getcwd(), cwd)
            self.assertEqual((root / 'output.xyz').read_text(), 'stale output')

    def test_xyz_frames_must_have_consistent_atoms_and_coordinates(self):
        cases = [
            '1\nfirst\nH 0 0 0\n',
            '1\nfirst\nH 0 0 0\n1\nsecond\nO 1 0 0\n',
            '1\nfirst\nH 0 0 0\n1\nsecond\nH nan 0 0\n',
        ]
        for contents in cases:
            with self.subTest(contents=contents), tempfile.TemporaryDirectory() as temp_dir:
                xyz = Path(temp_dir) / 'frames.xyz'
                xyz.write_text(contents)
                with self.assertRaises(ValueError):
                    read_in_multiple_xyz_file(xyz, n_images=2)

    def test_geodesic_output_atom_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            xyz = root / 'endpoints.xyz'
            xyz.write_text('1\nr\nH 0 0 0\n1\np\nH 1 0 0\n')
            self.make_executable(
                root,
                "import sys\nfrom pathlib import Path\n"
                "output = sys.argv[sys.argv.index('--output') + 1]\n"
                "Path(output).write_text('1\\nimage\\nO 0 0 0\\n' * 3)\n"
            )
            with patch.dict(os.environ, {'PATH': str(root)}):
                with self.assertRaisesRegex(ValueError, 'atom count or order'):
                    get_initial_path(0, None, None, 3, None,
                                     geodesic_code=str(root), xyz_r_p=xyz)

    def test_missing_geodesic_executable_is_reported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            xyz = root / 'endpoints.xyz'
            xyz.write_text('1\nr\nH 0 0 0\n1\np\nH 1 0 0\n')
            with patch.dict(os.environ, {'PATH': str(root)}):
                with self.assertRaisesRegex(FileNotFoundError, 'geodesic_interpolate'):
                    get_initial_path(0, None, None, 3, None,
                                     geodesic_code=str(root), xyz_r_p=xyz)


if __name__ == '__main__':
    unittest.main()
