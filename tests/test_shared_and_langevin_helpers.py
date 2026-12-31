from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch
import unittest

from ase.build import bulk
import numpy as np

from atomistics.shared.parallel import (
    _convert_task_dict_to_task_lst,
    _convert_task_lst_to_task_dict,
    evaluate_with_parallel_executor,
)
from atomistics.shared.thermal_expansion import (
    ThermalExpansionProperties,
    get_thermal_expansion_output,
)
from atomistics.shared.tqdm_iterator import get_tqdm_iterator
import atomistics.shared.tqdm_iterator as tqdm_iterator_module
from atomistics.workflows.langevin import (
    EV_TO_U_ANGSQ_PER_FSSQ,
    KB,
    LangevinWorkflow,
    convert_to_acceleration,
    get_first_half_step,
    get_initial_velocities,
    langevin_delta_v,
)
from atomistics.workflows.molecular_dynamics import (
    calc_molecular_dynamics_thermal_expansion,
)


class TestSharedHelpers(unittest.TestCase):
    def test_convert_task_dict_to_task_lst(self):
        self.assertEqual(
            _convert_task_dict_to_task_lst({"calc": {1: "a", 2: "b"}, "other": "c"}),
            [{"calc": {1: "a"}}, {"calc": {2: "b"}}, {"other": "c"}],
        )

    def test_convert_task_lst_to_task_dict(self):
        self.assertEqual(
            _convert_task_lst_to_task_dict(
                [{"calc": {1: "a"}}, {"calc": {2: "b"}}, {"other": "c"}]
            ),
            {"calc": {1: "a", 2: "b"}, "other": "c"},
        )

    def test_evaluate_with_parallel_executor(self):
        def evaluate_function(task_dict: dict, shift: int) -> dict:
            result = {}
            for key, value in task_dict.items():
                if isinstance(value, dict):
                    result[key] = {k: v + shift for k, v in value.items()}
                else:
                    result[key] = value + shift
            return result

        with ThreadPoolExecutor(max_workers=2) as executor:
            result = evaluate_with_parallel_executor(
                evaluate_function=evaluate_function,
                task_dict={"calc": {1: 2, 3: 4}, "other": 5},
                executor=executor,
                shift=10,
            )
        self.assertEqual(result, {"calc": {1: 12, 3: 14}, "other": 15})

    def test_thermal_expansion_properties_and_output(self):
        temperatures = np.array([100.0, 200.0])
        volumes = np.array([10.0, 11.0])
        cells = np.array([np.eye(3) * v ** (1 / 3) for v in volumes])
        thermal = ThermalExpansionProperties(
            temperatures_lst=temperatures, volumes_lst=volumes, cells_lst=cells
        )
        self.assertTrue(np.array_equal(thermal.temperatures(), temperatures))
        self.assertTrue(np.array_equal(thermal.volumes(), volumes))
        self.assertTrue(np.array_equal(thermal.cells(), cells))
        output = get_thermal_expansion_output(
            temperatures_lst=temperatures,
            volumes_lst=volumes,
            cells_lst=cells,
            output_keys=("temperatures", "volumes", "cells"),
        )
        self.assertTrue(np.array_equal(output["temperatures"], temperatures))
        self.assertTrue(np.array_equal(output["volumes"], volumes))
        self.assertTrue(np.array_equal(output["cells"], cells))

    def test_get_tqdm_iterator_without_tqdm(self):
        lst = [1, 2, 3]
        with patch.object(tqdm_iterator_module, "tqdm_available", False):
            self.assertIs(get_tqdm_iterator(lst), lst)

    def test_get_tqdm_iterator_with_tqdm(self):
        lst = [1, 2, 3]
        with (
            patch.object(tqdm_iterator_module, "tqdm_available", True),
            patch.object(
                tqdm_iterator_module, "tqdm", side_effect=lambda x: iter(x), create=True
            ),
        ):
            self.assertEqual(list(get_tqdm_iterator(lst)), lst)

    def test_calc_molecular_dynamics_thermal_expansion(self):
        structure = bulk("Al", cubic=True)
        task_dict = calc_molecular_dynamics_thermal_expansion(structure=structure)
        self.assertEqual(len(task_dict), 1)
        self.assertEqual(
            list(task_dict.keys()), ["calc_molecular_dynamics_thermal_expansion"]
        )
        self.assertIs(task_dict["calc_molecular_dynamics_thermal_expansion"], structure)


class TestLangevinHelpers(unittest.TestCase):
    def test_convert_to_acceleration(self):
        forces = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
        masses = np.array([[2.0], [4.0]])
        acceleration = convert_to_acceleration(forces=forces, masses=masses)
        expected = forces * EV_TO_U_ANGSQ_PER_FSSQ / masses
        self.assertTrue(np.allclose(acceleration, expected))

    def test_langevin_delta_v_without_damping(self):
        self.assertTrue(
            np.allclose(
                    langevin_delta_v(
                    temperature=300.0,
                    time_step=1.0,
                    masses=np.array([[27.0]]),
                    velocities=np.array([[0.0, 0.0, 0.0]]),
                    damping_timescale=None,
                ),
                np.array([0.0]),
            )
        )

    def test_langevin_delta_v_with_damping(self):
        velocities = np.array([[0.1, 0.2, 0.3], [0.0, -0.1, 0.2]])
        damping_timescale = 100.0
        time_step = 1.0
        masses = np.array([[27.0], [27.0]])
        random_values = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        rng = MagicMock()
        rng.standard_normal.return_value = random_values
        delta_v = langevin_delta_v(
            temperature=300.0,
            time_step=time_step,
            masses=masses,
            velocities=velocities,
            damping_timescale=damping_timescale,
            rng=rng,
        )
        drag = -0.5 * time_step * velocities / damping_timescale
        noise_scale = np.sqrt(
            EV_TO_U_ANGSQ_PER_FSSQ
            * KB
            * 300.0
            * time_step
            / (masses * damping_timescale)
        )
        expected_noise = noise_scale * random_values
        expected_noise -= np.mean(expected_noise, axis=0)
        self.assertTrue(np.allclose(delta_v, drag + expected_noise))

    def test_get_initial_velocities_zero_centered(self):
        rng = MagicMock()
        rng.standard_normal.return_value = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
        velocities = get_initial_velocities(
            temperature=500.0, masses=np.array([[27.0], [27.0]]), rng=rng
        )
        self.assertTrue(np.allclose(np.mean(velocities, axis=0), 0.0))

    def test_get_initial_velocities_default_rng(self):
        velocities = get_initial_velocities(
            temperature=500.0, masses=np.array([[27.0], [27.0]])
        )
        self.assertTrue(np.allclose(np.mean(velocities, axis=0), 0.0))

    def test_get_first_half_step(self):
        forces = np.array([[1.0, 0.0, 0.0]])
        masses = np.array([[2.0]])
        velocities = np.array([[0.5, 0.0, 0.0]])
        first_half = get_first_half_step(
            forces=forces, masses=masses, time_step=2.0, velocities=velocities
        )
        self.assertTrue(first_half[0, 0] > velocities[0, 0])

    def test_langevin_workflow_generate_and_analyse(self):
        structure = bulk("Al", cubic=True)
        nat = len(structure)
        with patch(
            "atomistics.workflows.langevin.get_initial_velocities",
            return_value=np.zeros((nat, 3)),
        ):
            workflow = LangevinWorkflow(
                structure=structure,
                temperature=300.0,
                damping_timescale=100.0,
                time_step=1.0,
                seed=4928459,
            )

        initial_tasks = workflow.generate_structures()
        self.assertIs(initial_tasks["calc_forces"][0], structure)
        self.assertIs(initial_tasks["calc_energy"][0], structure)

        workflow.forces = np.ones((nat, 3))
        expected_positions = structure.positions + (
            0.5
            * convert_to_acceleration(
                forces=np.ones((nat, 3)), masses=workflow.masses
            )
            * workflow.time_step
            * workflow.time_step
        )
        with patch(
            "atomistics.workflows.langevin.langevin_delta_v",
            return_value=np.zeros((nat, 3)),
        ) as mocked_delta_v:
            stepped_tasks = workflow.generate_structures()
            eng_pot, eng_kin = workflow.analyse_structures(
                output_dict={
                    "forces": {0: np.ones((nat, 3)) * 2.0},
                    "energy": {0: -1.5},
                }
            )
        self.assertEqual(mocked_delta_v.call_count, 2)

        self.assertEqual(eng_pot, -1.5)
        self.assertGreater(eng_kin, 0.0)
        self.assertTrue(
            np.allclose(stepped_tasks["calc_forces"][0].positions, expected_positions)
        )

    def test_langevin_workflow_seed_reproducibility(self):
        structure = bulk("Al", cubic=True)

        workflow_a = LangevinWorkflow(structure=structure, seed=42)
        workflow_b = LangevinWorkflow(structure=structure, seed=42)
        workflow_c = LangevinWorkflow(structure=structure, seed=123)

        self.assertTrue(
            np.allclose(workflow_a.velocities, workflow_b.velocities)
        )
        self.assertFalse(
            np.allclose(workflow_a.velocities, workflow_c.velocities)
        )

        nat = len(structure)
        for workflow in (workflow_a, workflow_b):
            workflow.forces = np.ones((nat, 3))
            workflow.generate_structures()
            workflow.analyse_structures(
                output_dict={
                    "forces": {0: np.ones((nat, 3)) * 2.0},
                    "energy": {0: -1.5},
                }
            )
        self.assertTrue(
            np.allclose(workflow_a.velocities, workflow_b.velocities)
        )

    def _run_harmonic_oscillators(
        self, steps: int, damping_timescale: float, temperature: float = 600.0
    ):
        """Run independent harmonic oscillators, for which the energies are known."""
        spring_constant = 2.0
        structure = bulk("Al", cubic=True).repeat([3, 3, 3])
        positions = structure.positions.copy()
        workflow = LangevinWorkflow(
            structure=structure,
            temperature=temperature,
            damping_timescale=damping_timescale,
            time_step=1,
            seed=1,
        )
        eng_pot_lst, eng_kin_lst = [], []
        for _ in range(steps):
            task_dict = workflow.generate_structures()
            displacements = task_dict["calc_forces"][0].positions - positions
            eng_pot, eng_kin = workflow.analyse_structures(
                output_dict={
                    "forces": {0: -spring_constant * displacements},
                    "energy": {0: 0.5 * spring_constant * np.sum(displacements**2)},
                }
            )
            eng_pot_lst.append(eng_pot)
            eng_kin_lst.append(eng_kin)
        # the total momentum is zero, so three degrees of freedom are missing
        eng_target = 1.5 * (len(structure) - 1) * KB * temperature
        return np.array(eng_pot_lst), np.array(eng_kin_lst), eng_target

    def test_langevin_workflow_energy_conservation(self):
        # the thermostat is negligible with such a long damping timescale
        eng_pot, eng_kin, _ = self._run_harmonic_oscillators(
            steps=500, damping_timescale=1e12
        )
        eng_tot = eng_pot + eng_kin
        self.assertGreater(np.max(eng_pot), 0.5 * eng_tot[0])
        self.assertTrue(np.allclose(eng_tot, eng_tot[0], rtol=1e-3))

    def test_langevin_workflow_equipartition(self):
        eng_pot, eng_kin, eng_target = self._run_harmonic_oscillators(
            steps=5000, damping_timescale=100.0
        )
        self.assertAlmostEqual(np.mean(eng_pot[1000:]) / eng_target, 1.0, delta=0.1)
        self.assertAlmostEqual(np.mean(eng_kin[1000:]) / eng_target, 1.0, delta=0.1)


if __name__ == "__main__":
    unittest.main()
