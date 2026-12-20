import os
import unittest
from pathlib import Path

import numpy as np

from lag_opt_lib import energy_and_grad
from lag_opt_lib.readIn import read_in_one_xyz_file


FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'mace'


@unittest.skipUnless(os.environ.get('LAG_OPT_TEST_MACE') == '1',
                     'Set LAG_OPT_TEST_MACE=1 to run the real MACE test')
class MACEIntegrationTests(unittest.TestCase):
    def test_included_model_matches_legacy_results_and_is_cached(self):
        symbols, coords = read_in_one_xyz_file(FIXTURES / 'config.xyz')
        model = FIXTURES / 'MACE_model_cpu_double.model'
        expected_gradient = [
            -0.994644368, -3.875650121, -0.424336796,
            0.599620543, 2.951625673, -0.668220646,
            -1.759870714, 5.353201698, 3.012617058,
            0.411028026, -0.342241828, 0.582358953,
            1.167152110, -0.782551850, -1.186449156,
            0.387389368, -1.516933030, 0.244995893,
            -0.519624721, -1.180716517, -1.046775736,
            0.405331746, -0.480351941, -0.331385145,
            0.179802013, -0.200476047, -0.219677537,
            0.123815997, 0.074093964, 0.036873112,
        ]
        energy_and_grad._load_mace_model.cache_clear()
        self.addCleanup(energy_and_grad._load_mace_model.cache_clear)

        for _ in range(2):
            energy, gradient = energy_and_grad.get_e_and_e_grad(
                coords.flatten(), atomic_symbols=symbols, calc_type=0,
                ml_model_path=model)
            np.testing.assert_allclose(energy, [-7473.673815476923], rtol=0, atol=1e-5)
            np.testing.assert_allclose(gradient, expected_gradient, rtol=0, atol=1e-6)

        cache = energy_and_grad._load_mace_model.cache_info()
        self.assertEqual((cache.misses, cache.hits), (1, 1))


if __name__ == '__main__':
    unittest.main()
