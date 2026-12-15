import unittest
from unittest.mock import Mock, patch

try:
    import numpy as np

    from atomistics.workflows import conductivity

    skip_phono3py_test = False
except ImportError:
    skip_phono3py_test = True


@unittest.skipIf(
    skip_phono3py_test,
    "Phono3py and its dependencies are not installed, so these tests are skipped.",
)
class TestConductivityWorkflow(unittest.TestCase):
    def test_analysis_requires_generated_structures(self):
        workflow = conductivity.ConductivityWorkflow(structure=Mock())
        with self.assertRaisesRegex(ValueError, "generate_structures"):
            workflow.analyse_structures([])

    def test_generate_structures_helper(self):
        structure = Mock()
        structure.cell.array = np.diag([4.0, 4.0, 4.0])
        primitive_cell = Mock()
        primitive_cell.cell.array = np.diag([4.0, 4.0, 4.0])
        supercells = [object(), object()]
        phonon_supercells = [object()]
        phono = Mock(
            supercells_with_displacements=supercells,
            phonon_supercells_with_displacements=phonon_supercells,
        )
        atoms = [object(), object(), object()]

        with (
            patch.object(conductivity, "Phono3py", return_value=phono) as create,
            patch.object(
                conductivity.structuretoolkit.analyse,
                "get_primitive_cell",
                return_value=primitive_cell,
            ),
            patch.object(
                conductivity.structuretoolkit.common,
                "atoms_to_phonopy",
                return_value="phonopy unit cell",
            ),
            patch.object(
                conductivity.structuretoolkit.common,
                "phonopy_to_atoms",
                side_effect=atoms,
            ),
        ):
            tasks, supercell_count, phonocell_count, result = (
                conductivity.generate_structures_helper(structure)
            )

        self.assertIs(result, phono)
        self.assertEqual((supercell_count, phonocell_count), (2, 1))
        self.assertEqual(tasks, [{"calc_forces": atom} for atom in atoms])
        self.assertEqual(
            create.call_args.kwargs["unitcell"],
            "phonopy unit cell",
        )
        np.testing.assert_array_equal(
            create.call_args.kwargs["primitive_matrix"], np.eye(3)
        )
        self.assertEqual(create.call_args.kwargs["supercell_matrix"], [2, 2, 2])
        self.assertEqual(
            create.call_args.kwargs["phonon_supercell_matrix"], [4, 4, 4]
        )
        phono.generate_displacements.assert_called_once_with()
        phono.generate_fc2_displacements.assert_called_once_with()
        self.assertEqual(phono.mesh_numbers, [11, 11, 11])

    def test_analyse_structures_helper(self):
        temperatures = np.array([100.0, 200.0])
        kappa = np.ones((1, 2, 3, 3))
        phono = Mock()
        phono.thermal_conductivity.get_temperatures.return_value = temperatures
        phono.thermal_conductivity.kappa = kappa
        forces = [np.zeros((2, 3)), np.ones((2, 3)), np.full((2, 3), 2)]

        result = conductivity.analyse_structures_helper(
            phono=phono,
            forces_lst=forces,
            supercell_count=1,
        )

        np.testing.assert_array_equal(phono.forces, np.array(forces[:1]))
        np.testing.assert_array_equal(phono.phonon_forces, np.array(forces[1:]))
        for method in (
            phono.produce_fc2,
            phono.produce_fc3,
            phono.init_phph_interaction,
            phono.run_phonon_solver,
            phono.run_thermal_conductivity,
        ):
            method.assert_called_once_with()
        np.testing.assert_array_equal(result["temperature"], temperatures)
        np.testing.assert_array_equal(result["kappa"], kappa[0])

    def test_workflow_delegates_generation_and_analysis(self):
        structure = Mock()
        settings = {
            "supercell_matrix": [3, 2, 1],
            "primitive_matrix": np.diag([0.5, 1.0, 1.5]),
            "phonon_supercell_matrix": [2, 3, 4],
            "mesh_numbers": [5, 6, 7],
            "cutoff_frequency": 0.02,
            "frequency_factor_to_THz": 3.0,
            "is_symmetry": False,
            "is_mesh_symmetry": False,
            "use_grg": True,
            "SNF_coordinates": "direct",
            "make_r0_average": False,
            "symprec": 0.001,
            "log_level": 1,
        }
        workflow = conductivity.ConductivityWorkflow(structure=structure, **settings)
        generated_tasks = [{"calc_forces": object()}]
        phono = Mock()
        forces = [np.zeros((1, 3))]
        expected_result = {
            "temperature": np.array([100.0]),
            "kappa": np.ones((1, 3, 3)),
        }

        with patch.object(
            conductivity,
            "generate_structures_helper",
            return_value=(generated_tasks, 1, 0, phono),
        ) as generate, patch.object(
            conductivity,
            "analyse_structures_helper",
            return_value=expected_result,
        ) as analyse:
            tasks = workflow.generate_structures()
            result = workflow.analyse_structures(forces)

        self.assertIs(tasks, generated_tasks)
        self.assertIs(result, expected_result)
        generate.assert_called_once_with(structure=structure, **settings)
        analyse.assert_called_once_with(
            phono=phono,
            forces_lst=forces,
            supercell_count=1,
        )
