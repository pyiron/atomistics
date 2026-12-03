import unittest

import numpy as np
from ase.build import bulk

from atomistics.workflows import (
    get_elastic_matrix_from_stress_fluctuations,
    get_elastic_matrix_from_stress_fluctuations_with_error,
    get_elastic_matrix_from_stress_strain,
    project_elastic_matrix_to_laue_class,
)
from atomistics.workflows.elastic.finite_temperature import (
    EV_A3_TO_GPA,
    KB,
    tensor_to_voigt,
    voigt_to_tensor,
)
from atomistics.workflows.elastic.symmetry import Ls_Dic, symmetry_analysis

try:
    from ase.calculators.emt import EMT
    from ase.optimize import LBFGS

    from atomistics.calculators import evaluate_with_ase
    from atomistics.workflows import (
        analyse_results_for_elastic_matrix,
        analyse_results_for_quasi_harmonic_elastic_matrix,
        get_tasks_for_elastic_matrix,
        get_tasks_for_quasi_harmonic_elastic_matrix,
        optimize_volume,
    )

    skip_phonopy_test = False
except ImportError:
    skip_phonopy_test = True


def get_cubic_elastic_matrix(c11, c12, c44):
    elastic_matrix = np.full((3, 3), float(c12))
    np.fill_diagonal(elastic_matrix, c11)
    return np.block(
        [[elastic_matrix, np.zeros((3, 3))], [np.zeros((3, 3)), c44 * np.eye(3)]]
    )


def get_hexagonal_elastic_matrix(c11, c12, c13, c33, c44):
    elastic_matrix = np.zeros((6, 6))
    elastic_matrix[0, 0] = elastic_matrix[1, 1] = c11
    elastic_matrix[2, 2] = c33
    elastic_matrix[0, 1] = elastic_matrix[1, 0] = c12
    elastic_matrix[0, 2] = elastic_matrix[2, 0] = c13
    elastic_matrix[1, 2] = elastic_matrix[2, 1] = c13
    elastic_matrix[3, 3] = elastic_matrix[4, 4] = c44
    elastic_matrix[5, 5] = (c11 - c12) / 2
    return elastic_matrix


def get_synthetic_strain_stress(elastic_matrix, lag_strain_list, strains):
    return {
        key: [(eps, elastic_matrix @ (eps * np.array(Ls_Dic[key]))) for eps in strains]
        for key in lag_strain_list
    }


class TestVoigt(unittest.TestCase):
    def test_round_trip(self):
        voigt = np.arange(1.0, 7.0)
        tensor = voigt_to_tensor(voigt)
        self.assertTrue(np.allclose(tensor, tensor.T))
        self.assertEqual(tensor[1, 2], 4.0)
        self.assertEqual(tensor[0, 1], 6.0)
        self.assertTrue(np.allclose(tensor_to_voigt(tensor), voigt))


class TestStressFluctuation(unittest.TestCase):
    def setUp(self):
        self.n_samples, self.volume, self.temperature, self.n_atoms = (
            1000,
            5905.2,
            300.0,
            500,
        )
        self.c_born = get_cubic_elastic_matrix(c11=169.9, c12=122.6, c44=76.2)
        self.born_matrix = np.tile(self.c_born, (self.n_samples, 1, 1))

    def test_contributions(self):
        result = get_elastic_matrix_from_stress_fluctuations(
            born_matrix=self.born_matrix,
            stress=np.zeros((self.n_samples, 6)),
            volume=self.volume,
            temperature=self.temperature,
            number_of_atoms=self.n_atoms,
        )
        self.assertTrue(np.allclose(result["born"], self.c_born))
        self.assertTrue(np.allclose(result["fluctuation"], 0.0))
        kinetic = self.n_atoms * KB * self.temperature / self.volume * EV_A3_TO_GPA
        self.assertAlmostEqual(result["kinetic"][0, 0], 2 * kinetic)
        self.assertAlmostEqual(result["kinetic"][3, 3], kinetic)
        self.assertEqual(result["kinetic"][0, 1], 0.0)
        self.assertTrue(
            np.allclose(
                result["total"],
                result["born"] + result["fluctuation"] + result["kinetic"],
            )
        )

    def test_fluctuation_term(self):
        rng = np.random.default_rng(0)
        stress = np.zeros((self.n_samples, 6))
        stress[:, 0] = rng.normal(0.0, 0.1, self.n_samples)
        result = get_elastic_matrix_from_stress_fluctuations(
            born_matrix=self.born_matrix,
            stress=stress,
            volume=self.volume,
            temperature=self.temperature,
            number_of_atoms=self.n_atoms,
        )
        expected = (
            -self.volume
            / (KB * self.temperature)
            * np.var(stress[:, 0])
            / EV_A3_TO_GPA
        )
        self.assertAlmostEqual(result["fluctuation"][0, 0], expected)
        self.assertLess(result["fluctuation"][0, 0], 0.0)
        self.assertAlmostEqual(result["fluctuation"][1, 1], 0.0)

    def test_jackknife(self):
        rng = np.random.default_rng(1)
        n_samples = 2000
        stress = np.zeros((n_samples, 6))
        x = 0.0
        for i in range(n_samples):  # correlated time series
            x = 0.9 * x + rng.normal(0.0, 0.1)
            stress[i, 0] = x
        born_matrix = np.tile(self.c_born, (n_samples, 1, 1))
        result = get_elastic_matrix_from_stress_fluctuations_with_error(
            born_matrix=born_matrix,
            stress=stress,
            volume=self.volume,
            temperature=self.temperature,
            number_of_atoms=self.n_atoms,
            n_blocks=10,
        )
        full = get_elastic_matrix_from_stress_fluctuations(
            born_matrix=born_matrix,
            stress=stress,
            volume=self.volume,
            temperature=self.temperature,
            number_of_atoms=self.n_atoms,
        )
        # the estimate is the full-series estimate, not a mean of per-block estimates
        self.assertTrue(np.allclose(result["elastic_matrix"], full["total"]))
        self.assertGreater(result["elastic_matrix_err"][0, 0], 0.0)
        self.assertAlmostEqual(result["elastic_matrix_err"][3, 3], 0.0)
        projected = get_elastic_matrix_from_stress_fluctuations_with_error(
            born_matrix=born_matrix,
            stress=stress,
            volume=self.volume,
            temperature=self.temperature,
            number_of_atoms=self.n_atoms,
            n_blocks=10,
            LC="CI",
        )
        self.assertTrue(
            np.allclose(
                projected["elastic_matrix"],
                project_elastic_matrix_to_laue_class(
                    elastic_matrix=full["total"], LC="CI"
                ),
            )
        )
        self.assertAlmostEqual(
            projected["elastic_matrix"][0, 0], projected["elastic_matrix"][2, 2]
        )
        self.assertTrue(np.allclose(projected["total"], full["total"]))
        with self.assertRaises(ValueError):
            get_elastic_matrix_from_stress_fluctuations_with_error(
                born_matrix=born_matrix,
                stress=stress,
                volume=self.volume,
                temperature=self.temperature,
                number_of_atoms=self.n_atoms,
                n_blocks=1,
            )


class TestLaueProjection(unittest.TestCase):
    def test_cubic(self):
        elastic_matrix = get_cubic_elastic_matrix(c11=169.9, c12=122.6, c44=76.2)
        noisy = elastic_matrix.copy()
        noisy[1, 1] += 2.0
        noisy[2, 2] -= 2.0
        noisy[0, 3] = noisy[3, 0] = 0.5
        projected = project_elastic_matrix_to_laue_class(elastic_matrix=noisy, LC="CI")
        self.assertTrue(np.allclose(projected, elastic_matrix))

    def test_hexagonal(self):
        elastic_matrix = get_hexagonal_elastic_matrix(
            c11=60.0, c12=26.0, c13=22.0, c33=62.0, c44=17.0
        )
        projected = project_elastic_matrix_to_laue_class(
            elastic_matrix=elastic_matrix, LC="HI"
        )
        self.assertTrue(np.allclose(projected, elastic_matrix))


class TestStressStrain(unittest.TestCase):
    def test_cubic(self):
        structure = bulk("Al", cubic=True)
        _, _, LC, lag_strain_list, _ = symmetry_analysis(
            structure=structure, num_of_point=5, eps_range=0.005
        )
        elastic_matrix = get_cubic_elastic_matrix(c11=169.9, c12=122.6, c44=76.2)
        strain_stress = get_synthetic_strain_stress(
            elastic_matrix=elastic_matrix,
            lag_strain_list=lag_strain_list,
            strains=(-0.01, -0.005, 0.0, 0.005, 0.01),
        )
        for fit_order in (1, 3):
            self.assertTrue(
                np.allclose(
                    get_elastic_matrix_from_stress_strain(
                        strain_stress=strain_stress, LC=LC, fit_order=fit_order
                    ),
                    elastic_matrix,
                )
            )

    def test_hexagonal(self):
        structure = bulk("Mg", orthorhombic=True)
        _, _, LC, lag_strain_list, _ = symmetry_analysis(
            structure=structure, num_of_point=5, eps_range=0.005
        )
        self.assertEqual(LC, "HI")
        elastic_matrix = get_hexagonal_elastic_matrix(
            c11=60.0, c12=26.0, c13=22.0, c33=62.0, c44=17.0
        )
        strain_stress = get_synthetic_strain_stress(
            elastic_matrix=elastic_matrix,
            lag_strain_list=lag_strain_list,
            strains=(-0.01, -0.005, 0.0, 0.005, 0.01),
        )
        self.assertTrue(
            np.allclose(
                get_elastic_matrix_from_stress_strain(
                    strain_stress=strain_stress, LC=LC, fit_order=3
                ),
                elastic_matrix,
            )
        )

    def test_too_few_strains(self):
        strain_stress = get_synthetic_strain_stress(
            elastic_matrix=np.eye(6),
            lag_strain_list=["01", "08", "23"],
            strains=(-0.01, 0.0, 0.01),
        )
        with self.assertRaises(ValueError):
            get_elastic_matrix_from_stress_strain(
                strain_stress=strain_stress, LC="CI", fit_order=3
            )


@unittest.skipIf(
    skip_phonopy_test, "phonopy is not installed, so the phonopy tests are skipped."
)
class TestQuasiHarmonicElasticMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.structure = evaluate_with_ase(
            task_dict=optimize_volume(structure=bulk("Al", cubic=True)),
            ase_calculator=EMT(),
            ase_optimizer=LBFGS,
            ase_optimizer_kwargs={"fmax": 0.000001},
        )["structure_with_optimized_volume"]
        cls.task_dict, cls.sym_dict = get_tasks_for_quasi_harmonic_elastic_matrix(
            structure=cls.structure,
            eps_range=0.005,
            num_of_point=5,
            interaction_range=6.0,
        )
        cls.output_dict = evaluate_with_ase(
            task_dict=cls.task_dict, ase_calculator=EMT()
        )
        task_dict, sym_dict = get_tasks_for_elastic_matrix(
            structure=cls.structure, eps_range=0.005, num_of_point=5
        )
        cls.static_elastic_matrix = analyse_results_for_elastic_matrix(
            output_dict=evaluate_with_ase(task_dict=task_dict, ase_calculator=EMT()),
            sym_dict=sym_dict,
        )[0]["elastic_matrix"]

    def test_tasks(self):
        self.assertEqual(len(self.task_dict["calc_energy"]), 13)
        self.assertEqual(
            set(self.sym_dict["phonopy_dict"]), set(self.task_dict["calc_energy"])
        )
        self.assertTrue(
            all(
                key[0] in self.task_dict["calc_energy"]
                for key in self.task_dict["calc_forces"]
            )
        )
        for phonopy_obj in self.sym_dict["phonopy_dict"].values():
            self.assertEqual(len(phonopy_obj.primitive), len(self.structure))

    def test_classical(self):
        result = analyse_results_for_quasi_harmonic_elastic_matrix(
            output_dict=self.output_dict,
            sym_dict=self.sym_dict,
            temperatures=[1.0, 300.0],
            quantum_mechanical=False,
        )
        self.assertEqual(result["elastic_matrix"].shape, (2, 6, 6))
        self.assertTrue(np.allclose(result["temperatures"], [1.0, 300.0]))
        self.assertEqual(result["free_energy"]["s_e_0"].shape, (2,))
        # classical vibrations do not change the elastic constants near 0 K
        self.assertTrue(
            np.allclose(
                result["elastic_matrix"][0], self.static_elastic_matrix, atol=0.5
            )
        )
        self.assertFalse(
            np.allclose(
                result["elastic_matrix"][1], self.static_elastic_matrix, atol=0.5
            )
        )

    def test_quantum(self):
        result = analyse_results_for_quasi_harmonic_elastic_matrix(
            output_dict=self.output_dict,
            sym_dict=self.sym_dict,
            temperatures=300.0,
            quantum_mechanical=True,
        )
        classical = analyse_results_for_quasi_harmonic_elastic_matrix(
            output_dict=self.output_dict,
            sym_dict=self.sym_dict,
            temperatures=300.0,
            quantum_mechanical=False,
        )
        self.assertEqual(result["elastic_matrix"].shape, (1, 6, 6))
        # above the Debye temperature quantum and classical phonons nearly agree
        self.assertTrue(
            np.allclose(
                result["elastic_matrix"], classical["elastic_matrix"], atol=2.0
            )
        )
        # zero-point free energy
        self.assertGreater(
            result["free_energy"]["s_e_0"][0], classical["free_energy"]["s_e_0"][0]
        )


if __name__ == "__main__":
    unittest.main()
