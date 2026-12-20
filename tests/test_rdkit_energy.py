import unittest

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

from lag_opt_lib.energy_and_grad import get_e_and_e_grad


SYMBOLS = ['O', 'H', 'H']
WATER = np.array([0., 0., 0., 0.96, 0., 0., -0.24, 0.93, 0.])


def reference_force_field(coords):
    molecule = Chem.AddHs(Chem.MolFromSmiles('O'))
    conformer = Chem.Conformer(3)
    for i, position in enumerate(coords.reshape(-1, 3)):
        conformer.SetAtomPosition(i, position.tolist())
    molecule.AddConformer(conformer)
    return molecule, AllChem.UFFGetMoleculeForceField(molecule)


class RDKitEnergyTests(unittest.TestCase):
    def evaluate(self, coords):
        return get_e_and_e_grad(coords, atomic_symbols=SYMBOLS,
                                model_software='rdkit', calc_type=0)

    def test_single_geometry_matches_rdkit_uff(self):
        energies, gradient = self.evaluate(WATER)
        molecule, reference = reference_force_field(WATER)
        self.assertEqual(len(energies), 1)
        self.assertEqual(gradient.shape, WATER.shape)
        self.assertAlmostEqual(energies[0], reference.CalcEnergy(), places=8)
        np.testing.assert_allclose(gradient, reference.CalcGrad(), atol=1e-8)

    def test_batch_and_singleton_batch_preserve_shape(self):
        second = WATER.copy()
        second[3] += 0.02
        energies, gradients = self.evaluate(np.array([WATER, second]))
        self.assertEqual(len(energies), 2)
        self.assertEqual(np.shape(gradients), (2, len(WATER)))
        for i, coords in enumerate((WATER, second)):
            expected_e, expected_grad = self.evaluate(coords)
            self.assertAlmostEqual(energies[i], expected_e[0])
            np.testing.assert_allclose(gradients[i], expected_grad)
        _, singleton_gradient = self.evaluate(WATER[np.newaxis, :])
        self.assertEqual(np.shape(singleton_gradient), (1, len(WATER)))

    def test_gradient_matches_finite_difference_at_sub_pdb_precision(self):
        _, gradient = self.evaluate(WATER)
        delta = np.zeros_like(WATER)
        delta[3] = 1e-5
        plus, _ = self.evaluate(WATER + delta)
        minus, _ = self.evaluate(WATER - delta)
        self.assertAlmostEqual(gradient[3], (plus[0] - minus[0]) / (2e-5), places=5)

    def test_double_bond_matches_rdkit_uff(self):
        coords = np.array([[-0.67, 0., 0.], [0.67, 0., 0.],
                           [-1.23, 0.92, 0.], [-1.23, -0.92, 0.],
                           [1.23, 0.92, 0.], [1.23, -0.92, 0.]])
        molecule = Chem.AddHs(Chem.MolFromSmiles('C=C'))
        conformer = Chem.Conformer(len(coords))
        for i, position in enumerate(coords):
            conformer.SetAtomPosition(i, position.tolist())
        molecule.AddConformer(conformer)
        reference = AllChem.UFFGetMoleculeForceField(molecule)

        energy, gradient = get_e_and_e_grad(
            coords.flatten(), atomic_symbols=['C', 'C', 'H', 'H', 'H', 'H'],
            model_software='rdkit', calc_type=0
        )
        self.assertAlmostEqual(energy[0], reference.CalcEnergy(), places=8)
        np.testing.assert_allclose(gradient, reference.CalcGrad(), atol=1e-8)

    def test_rejects_mismatched_coordinates(self):
        with self.assertRaisesRegex(ValueError, 'coordinates'):
            self.evaluate(WATER[:-1])
        with self.assertRaisesRegex(ValueError, 'coordinates'):
            self.evaluate(np.empty((0, len(WATER))))

    def test_rejects_missing_uff_parameters(self):
        with self.assertRaisesRegex(ValueError, 'parameters are unavailable'):
            get_e_and_e_grad([0., 0., 0.], atomic_symbols=['He'],
                             model_software='rdkit', calc_type=0)


if __name__ == '__main__':
    unittest.main()
