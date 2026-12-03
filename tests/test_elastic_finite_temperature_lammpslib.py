import os
import unittest

import numpy as np
from ase.build import bulk

try:
    from lammpsparser import get_potential_by_name

    from atomistics.calculators import (
        calc_elastic_matrix_deformation_with_lammpslib,
        calc_elastic_matrix_quasi_harmonic_with_lammpslib,
        calc_elastic_matrix_stress_fluctuation_with_lammpslib,
        calc_molecular_dynamics_npt_volumes_with_lammpslib,
        evaluate_with_lammpslib,
    )
    from atomistics.calculators.lammps.elastic import (
        _calc_molecular_dynamics_stress_with_lammpslib,
        _rotate_voigt_matrix,
    )

    skip_lammps_test = False
except ImportError:
    skip_lammps_test = True


C_STATIC = np.array([114.10311701, 60.51102935, 31.67489592])  # C11, C12, C44 in GPa
INDEX = ([0, 0, 3], [0, 1, 3])


def get_cubic_elastic_matrix(c11, c12, c44):
    elastic_matrix = np.full((3, 3), float(c12))
    np.fill_diagonal(elastic_matrix, c11)
    return np.block(
        [[elastic_matrix, np.zeros((3, 3))], [np.zeros((3, 3)), c44 * np.eye(3)]]
    )


@unittest.skipIf(
    skip_lammps_test, "LAMMPS is not installed, so the LAMMPS tests are skipped."
)
class TestElasticFiniteTemperatureLammps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.potential_dataframe = get_potential_by_name(
            potential_name="1999--Mishin-Y--Al--LAMMPS--ipr1",
            resource_path=os.path.join(os.path.dirname(__file__), "static", "lammps"),
        )
        cls.structure = evaluate_with_lammpslib(
            task_dict={"optimize_positions_and_volume": bulk("Al", cubic=True)},
            potential_dataframe=cls.potential_dataframe,
        )["structure_with_optimized_positions_and_volume"]
        cls.volume = cls.structure.get_volume()

    def test_rotate_voigt_matrix(self):
        c11, c12, c44 = C_STATIC
        elastic_matrix = get_cubic_elastic_matrix(c11=c11, c12=c12, c44=c44)
        self.assertTrue(
            np.allclose(
                _rotate_voigt_matrix(matrix=elastic_matrix, rotation=np.eye(3)),
                elastic_matrix,
            )
        )
        angle = np.pi / 4
        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        rotated = _rotate_voigt_matrix(matrix=elastic_matrix, rotation=rotation)
        self.assertAlmostEqual(rotated[0, 0], (c11 + c12) / 2 + c44)
        self.assertAlmostEqual(rotated[0, 1], (c11 + c12) / 2 - c44)
        self.assertAlmostEqual(rotated[5, 5], (c11 - c12) / 2)
        self.assertAlmostEqual(rotated[2, 2], c11)

    def test_born_matrix_non_orthogonal_cell(self):
        born_matrix = []
        for structure in (
            self.structure.repeat(3),
            bulk("Al", a=self.structure.cell[0, 0]).repeat(3),  # LAMMPS rotates the cell
        ):
            result = _calc_molecular_dynamics_stress_with_lammpslib(
                structure=structure,
                potential_dataframe=self.potential_dataframe,
                temperature=1e-6,
                n_steps=10,
                born_matrix=True,
                create_velocities=False,
            )
            self.assertEqual(result["born_matrix"].shape, (1, 6, 6))
            self.assertEqual(result["stress"].shape, (1, 6))
            self.assertEqual(len(result["structure"]), len(structure))
            born_matrix.append(result["born_matrix"].mean(axis=0))
        self.assertTrue(np.allclose(born_matrix[0], born_matrix[1], atol=1e-3))
        self.assertTrue(np.allclose(born_matrix[0][INDEX], C_STATIC, atol=1.5))

    def test_unknown_ensemble(self):
        with self.assertRaises(ValueError):
            _calc_molecular_dynamics_stress_with_lammpslib(
                structure=self.structure.repeat(2),
                potential_dataframe=self.potential_dataframe,
                temperature=300.0,
                n_steps=10,
                ensemble="nve",
            )

    def test_npt_volumes(self):
        volumes = calc_molecular_dynamics_npt_volumes_with_lammpslib(
            structure=self.structure,
            potential_dataframe=self.potential_dataframe,
            temperatures=[1.0, 300.0],
            n_steps=2000,
            repeat=3,
        )
        self.assertEqual(volumes.shape, (2,))
        self.assertAlmostEqual(volumes[0], self.volume)  # static volume below t_static
        self.assertTrue(1.0 < volumes[1] / self.volume < 1.03)
        with self.assertWarns(UserWarning):
            calc_molecular_dynamics_npt_volumes_with_lammpslib(
                structure=self.structure,
                potential_dataframe=self.potential_dataframe,
                temperatures=[300.0],
                n_steps=200,
                repeat=2,
                drift_tolerance=0.0,
            )

    def test_quasi_harmonic(self):
        result = calc_elastic_matrix_quasi_harmonic_with_lammpslib(
            structure=self.structure,
            potential_dataframe=self.potential_dataframe,
            temperatures=[1.0, 300.0],
            volumes=[self.volume, np.nan],
            quantum_mechanical=False,
        )
        self.assertEqual(result["method"], "qha")
        self.assertEqual(result["elastic_matrix"].shape, (2, 6, 6))
        self.assertTrue(np.allclose(result["volumes"][0], self.volume))
        self.assertTrue(np.allclose(result["elastic_matrix"][0][INDEX], C_STATIC, atol=0.5))
        self.assertTrue(np.all(result["elastic_matrix_err"][0] == 0.0))
        self.assertTrue(np.isnan(result["elastic_matrix"][1]).all())
        self.assertTrue(np.isnan(result["elastic_matrix_err"][1]).all())
        with self.assertRaises(ValueError):
            calc_elastic_matrix_quasi_harmonic_with_lammpslib(
                structure=self.structure,
                potential_dataframe=self.potential_dataframe,
                temperatures=[1.0, 300.0],
                volumes=[self.volume],
            )

    def test_quasi_harmonic_default_volume(self):
        result = calc_elastic_matrix_quasi_harmonic_with_lammpslib(
            structure=self.structure,
            potential_dataframe=self.potential_dataframe,
            temperatures=300.0,
            quantum_mechanical=True,
        )
        self.assertEqual(result["method"], "qha-quantum")
        self.assertTrue(np.allclose(result["volumes"], [self.volume]))
        self.assertTrue(np.all(np.isfinite(result["elastic_matrix"])))

    def test_stress_fluctuation(self):
        result = calc_elastic_matrix_stress_fluctuation_with_lammpslib(
            structure=self.structure,
            potential_dataframe=self.potential_dataframe,
            temperatures=[300.0],
            volumes=[1.011 * self.volume],
            n_steps=2000,
            n_equil=1000,
            repeat=3,
            keep_time_series=True,
        )
        self.assertEqual(result["method"], "fluctuation")
        elastic_matrix = result["elastic_matrix"][0]
        error = result["elastic_matrix_err"][0]
        self.assertTrue(np.all(error[INDEX] > 0.0))
        self.assertTrue(np.allclose(elastic_matrix[INDEX], [111.0, 64.0, 34.0], atol=6.0))
        self.assertAlmostEqual(elastic_matrix[0, 0], elastic_matrix[2, 2])  # projected to cubic
        self.assertEqual(elastic_matrix[0, 3], 0.0)
        contributions = result["contributions"][0]
        self.assertTrue(
            np.allclose(
                contributions["total"],
                contributions["born"]
                + contributions["fluctuation"]
                + contributions["kinetic"],
            )
        )
        self.assertLess(contributions["fluctuation"][0, 0], 0.0)
        self.assertLess(abs(result["pressure"][0]), 0.5)
        time_series = result["time_series"][0]
        self.assertEqual(time_series["born_matrix"].shape, (200, 6, 6))
        self.assertEqual(time_series["virial_stress"].shape, (200, 6))
        self.assertEqual(time_series["number_of_atoms"], 108)
        with self.assertWarns(UserWarning):
            calc_elastic_matrix_stress_fluctuation_with_lammpslib(
                structure=self.structure,
                potential_dataframe=self.potential_dataframe,
                temperatures=[300.0],
                n_steps=200,
                n_equil=0,
                repeat=2,
                n_blocks=2,
                pressure_tolerance=0.0,
            )

    def test_deformation(self):
        result = calc_elastic_matrix_deformation_with_lammpslib(
            structure=self.structure,
            potential_dataframe=self.potential_dataframe,
            temperatures=[300.0],
            volumes=[1.011 * self.volume],
            n_steps=1000,
            n_equil=200,
            n_equil_supercell=1000,
            repeat=3,
            n_blocks=5,
        )
        self.assertEqual(result["method"], "deformation")
        self.assertEqual(result["LC"], "CI")
        elastic_matrix = result["elastic_matrix"][0]
        self.assertTrue(np.all(result["elastic_matrix_err"][0][INDEX] > 0.0))
        self.assertTrue(np.allclose(elastic_matrix[INDEX], [113.0, 64.0, 34.0], atol=8.0))
        self.assertEqual(set(result["strain_stress"][0]), {"01", "08", "23"})
        self.assertEqual(len(result["strain_stress"][0]["01"]), 5)
        self.assertLess(abs(result["pressure"][0]), 0.5)

    def test_deformation_invalid_input(self):
        kwargs = {
            "structure": self.structure,
            "potential_dataframe": self.potential_dataframe,
            "temperatures": [300.0],
        }
        with self.assertRaises(ValueError):
            calc_elastic_matrix_deformation_with_lammpslib(
                strains=(-0.01, 0.01), fit_order=3, **kwargs
            )
        with self.assertRaises(ValueError):
            calc_elastic_matrix_deformation_with_lammpslib(n_blocks=1, **kwargs)


if __name__ == "__main__":
    unittest.main()
