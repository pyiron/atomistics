from ase.build import bulk
from ase.calculators.emt import EMT
from ase.optimize import LBFGS
import numpy as np
import unittest

from atomistics.calculators import evaluate_with_ase

try:
    from atomistics.workflows import (
        get_tasks_for_quasi_harmonic_approximation,
        get_thermal_properties_for_quasi_harmonic_approximation,
        analyse_results_for_quasi_harmonic_approximation,
        optimize_volume,
    )
    skip_phonopy_test = False
except ImportError:
    skip_phonopy_test = True


@unittest.skipIf(
    skip_phonopy_test, "Phonopy is not installed, so the Phonopy tests are skipped."
)
class TestPhonons(unittest.TestCase):
    def test_calc_phonons(self):
        structure = bulk("Al", cubic=True)
        task_dict = optimize_volume(structure=structure)
        result_dict = evaluate_with_ase(
            task_dict=task_dict,
            ase_calculator=EMT(),
            ase_optimizer=LBFGS,
            ase_optimizer_kwargs={"fmax": 0.000001},
        )
        task_dict, qh_dict = get_tasks_for_quasi_harmonic_approximation(
            structure=result_dict["structure_with_optimized_volume"],
            num_points=11,
            vol_range=0.10,
            interaction_range=10,
            displacement=0.01,
            number_of_snapshots=None,
        )
        result_dict = evaluate_with_ase(task_dict=task_dict, ase_calculator=EMT())
        eng_internal_dict, phonopy_collect_dict = analyse_results_for_quasi_harmonic_approximation(
            output_dict=result_dict,
            qh_dict=qh_dict,
        )
        tp_collect_dict = get_thermal_properties_for_quasi_harmonic_approximation(
            eng_internal_dict=eng_internal_dict,
            task_dict=task_dict,
            qh_dict=qh_dict,
            fit_type="polynomial",
            fit_order=3,
            t_min=1,
            t_max=1500,
            t_step=50,
            temperatures=None,
        )
        thermal_properties_dict = get_thermal_properties_for_quasi_harmonic_approximation(
            eng_internal_dict=eng_internal_dict,
            task_dict=task_dict,
            qh_dict=qh_dict,
            fit_type="polynomial",
            fit_order=3,
            temperatures=[100, 1000],
            output_keys=["free_energy", "temperatures", "volumes"],
            quantum_mechanical=True,
        )
        temperatures_qh_qm, volumes_qh_qm = (
            thermal_properties_dict["temperatures"],
            thermal_properties_dict["volumes"],
        )
        thermal_properties_dict = get_thermal_properties_for_quasi_harmonic_approximation(
            eng_internal_dict=eng_internal_dict,
            task_dict=task_dict,
            qh_dict=qh_dict,
            fit_type="polynomial",
            fit_order=3,
            temperatures=[100, 1000],
            output_keys=["free_energy", "temperatures", "volumes"],
            quantum_mechanical=False,
        )
        temperatures_qh_cl, volumes_qh_cl, cells_qh_cl = (
            thermal_properties_dict["temperatures"],
            thermal_properties_dict["volumes"],
            thermal_properties_dict["cells"],
        )
        self.assertEqual(len(eng_internal_dict.keys()), 11)
        self.assertEqual(len(tp_collect_dict.keys()), 6)
        self.assertEqual(len(temperatures_qh_qm), 2)
        self.assertEqual(len(volumes_qh_qm), 2)
        self.assertTrue(volumes_qh_qm[0] < volumes_qh_qm[-1])
        self.assertEqual(len(temperatures_qh_cl), 2)
        self.assertEqual(len(volumes_qh_cl), 2)
        self.assertTrue(volumes_qh_cl[0] < volumes_qh_cl[-1])
        for cells, volumes in [
            (tp_collect_dict["cells"], tp_collect_dict["volumes"]),
            (cells_qh_cl, volumes_qh_cl),
        ]:
            self.assertEqual(cells.shape, (len(volumes), 3, 3))
            self.assertTrue(np.allclose(np.linalg.det(cells), volumes))
            # the quasi-harmonic approximation strains isotropically
            reference = qh_dict["phonopy_dict"][1.0].unitcell
            for cell, volume in zip(cells, volumes):
                self.assertTrue(
                    np.allclose(
                        cell * (reference.volume / volume) ** (1 / 3),
                        reference.cell,
                    )
                )

    def _get_thermal_properties(self, structure, num_points, output_keys):
        task_dict, qh_dict = get_tasks_for_quasi_harmonic_approximation(
            structure=structure,
            num_points=num_points,
            vol_range=0.05,
            interaction_range=6,
        )
        result_dict = evaluate_with_ase(task_dict=task_dict, ase_calculator=EMT())
        eng_internal_dict, _ = analyse_results_for_quasi_harmonic_approximation(
            output_dict=result_dict,
            qh_dict=qh_dict,
        )
        for strain, phonopy_obj in qh_dict["phonopy_dict"].items():
            forces = [v for k, v in result_dict["forces"].items() if k[0] == strain]
            self.assertEqual(len(phonopy_obj.forces), len(forces))
            self.assertTrue(np.allclose(phonopy_obj.forces, forces))
        return get_thermal_properties_for_quasi_harmonic_approximation(
            eng_internal_dict=eng_internal_dict,
            task_dict=task_dict,
            qh_dict=qh_dict,
            fit_type="polynomial",
            fit_order=3,
            temperatures=[100, 300],
            output_keys=output_keys,
        )

    def test_multiple_displacements(self):
        # Two inequivalent atoms, so there are two displaced supercells per strain
        structure = bulk("Cu", a=3.71, cubic=True)
        structure.symbols[0] = "Au"
        result = self._get_thermal_properties(
            structure=structure,
            num_points=5,
            output_keys=["free_energy", "temperatures", "volumes"],
        )
        self.assertTrue(result["volumes"][0] < result["volumes"][1])

    def test_strains_without_zero(self):
        # An even number of points does not include the unstrained structure
        output_keys = ["free_energy", "temperatures", "volumes"]
        structure = bulk("Al", a=3.995, cubic=True)
        even = self._get_thermal_properties(structure, 6, output_keys)
        odd = self._get_thermal_properties(structure, 7, output_keys)
        self.assertTrue(np.allclose(even["volumes"], odd["volumes"], rtol=1e-3))

    def test_output_keys_without_temperatures(self):
        result = self._get_thermal_properties(
            bulk("Al", a=3.995, cubic=True), 5, output_keys=["volumes"]
        )
        self.assertEqual(list(result.keys()), ["volumes"])
        self.assertTrue(result["volumes"][0] < result["volumes"][1])


@unittest.skipIf(
    skip_phonopy_test, "Phonopy is not installed, so the Phonopy tests are skipped."
)
class TestQuasiHarmonicThermalPropertiesCells(unittest.TestCase):
    def _get_properties(self, **kwargs):
        from atomistics.workflows.quasiharmonic import QuasiHarmonicThermalProperties

        return QuasiHarmonicThermalProperties(
            temperatures=np.array([100.0, 200.0]),
            thermal_properties_dict={},
            strain_lst=np.array([1.0]),
            volumes_lst=np.array([8.0]),
            volumes_selected_lst=np.array([8.0, 27.0]),
            **kwargs,
        )

    def test_cells_from_reference_cell(self):
        qhp = self._get_properties(reference_cell=np.eye(3) * 2.0)
        cells = qhp.cells()
        self.assertTrue(np.allclose(cells[0], np.eye(3) * 2.0))
        self.assertTrue(np.allclose(cells[1], np.eye(3) * 3.0))

    def test_cells_without_reference_cell(self):
        with self.assertRaises(ValueError):
            self._get_properties().cells()
