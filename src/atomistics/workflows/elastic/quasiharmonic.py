"""
Finite-temperature elastic constants in the quasi-harmonic approximation.

For every strained cell of the elastic matrix workflow the harmonic phonons are calculated, and the
elastic matrix is fitted to the Helmholtz free energy F(strain, T) = E_0(strain) + F_vib(strain, T)
instead of the static energy. The elastic constants are evaluated at the volume of the input
structure; to include thermal expansion, scale the structure to the quasi-harmonic volume V(T) for
each temperature, for example from :func:`get_thermal_properties_for_quasi_harmonic_approximation`.
"""

from typing import Any

import numpy as np
from ase.atoms import Atoms

from atomistics.workflows.elastic.helper import (
    _get_elastic_matrix,
    get_tasks_for_elastic_matrix,
)
from atomistics.workflows.phonons.helper import (
    analyse_results_for_harmonic_approximation,
    get_tasks_for_harmonic_approximation,
    get_thermal_properties_for_harmonic_approximation,
)
from atomistics.workflows.quasiharmonic import _get_thermal_properties_classical


def get_tasks_for_quasi_harmonic_elastic_matrix(
    structure: Atoms,
    eps_range: float = 0.005,
    num_of_point: int = 5,
    zero_strain_job_name: str = "s_e_0",
    sqrt_eta: bool = True,
    displacement: float = 0.01,
    number_of_snapshots: int | None = None,
    interaction_range: float = 10.0,
) -> tuple[dict[str, dict[Any, Atoms]], dict[str, Any]]:
    """
    Generate the strained cells and their displaced phonon supercells.

    Args:
        structure (Atoms): The input structure, scaled to the volume of interest.
        eps_range (float): The range of the Lagrangian strain. Defaults to 0.005.
        num_of_point (int): The number of strain points. Defaults to 5.
        zero_strain_job_name (str): The name of the zero strain job. Defaults to "s_e_0".
        sqrt_eta (bool): Whether to take the square root of the eta matrix. Defaults to True.
        displacement (float): The phonon displacement in Angstrom. Defaults to 0.01.
        number_of_snapshots (int | None): The number of random displacement snapshots. Defaults to None.
        interaction_range (float): The interaction range for the phonon supercell. Defaults to 10.0.

    Returns:
        tuple[dict, dict]: The task dictionary with ``"calc_energy"`` (strained cells) and
            ``"calc_forces"`` (displaced supercells, keyed by ``(strain_job_name, index)``), and the
            symmetry dictionary of the elastic workflow extended by the ``"phonopy_dict"``.
    """
    task_dict, sym_dict = get_tasks_for_elastic_matrix(
        structure=structure,
        eps_range=eps_range,
        num_of_point=num_of_point,
        zero_strain_job_name=zero_strain_job_name,
        sqrt_eta=sqrt_eta,
    )
    structure_forces_dict: dict[Any, Atoms] = {}
    phonopy_dict: dict[str, Any] = {}
    for job_name, strained_structure in task_dict["calc_energy"].items():
        phonon_task_dict, phonopy_obj = get_tasks_for_harmonic_approximation(
            structure=strained_structure,
            displacement=displacement,
            number_of_snapshots=number_of_snapshots,
            interaction_range=interaction_range,
        )
        phonopy_dict[job_name] = phonopy_obj
        structure_forces_dict.update(
            {
                (job_name, ind): displaced
                for ind, displaced in phonon_task_dict["calc_forces"].items()
            }
        )
    sym_dict["phonopy_dict"] = phonopy_dict
    return {
        "calc_energy": task_dict["calc_energy"],
        "calc_forces": structure_forces_dict,
    }, sym_dict


def analyse_results_for_quasi_harmonic_elastic_matrix(
    output_dict: dict,
    sym_dict: dict,
    temperatures: float | list[float] | np.ndarray,
    quantum_mechanical: bool = True,
    fit_order: int = 2,
    zero_strain_job_name: str = "s_e_0",
    dos_mesh: int = 20,
    number_of_snapshots: int | None = None,
    cutoff_frequency: float | None = None,
) -> dict[str, Any]:
    """
    Fit the elastic matrix to the quasi-harmonic free energy at each temperature.

    Args:
        output_dict (dict): Calculator output with ``"energy"`` and ``"forces"`` for the tasks of
            :func:`get_tasks_for_quasi_harmonic_elastic_matrix`.
        sym_dict (dict): The symmetry dictionary of :func:`get_tasks_for_quasi_harmonic_elastic_matrix`.
        temperatures (float | list[float] | np.ndarray): Temperatures in K.
        quantum_mechanical (bool): Quantum (True) or classical (False) phonon free energy. Defaults to True.
        fit_order (int): Order of the polynomial free energy fit. Defaults to 2.
        zero_strain_job_name (str): The name of the zero strain job. Defaults to "s_e_0".
        dos_mesh (int): Phonon mesh density. Defaults to 20.
        number_of_snapshots (int | None): The number of random displacement snapshots. Defaults to None.
        cutoff_frequency (float | None): Phonon frequencies below this cutoff (THz) are ignored. Defaults to None.

    Returns:
        dict: ``"temperatures"`` (K), ``"elastic_matrix"`` (n_temperatures x 6 x 6, GPa) and
            ``"free_energy"``, the free energy (eV per input cell) of each strained cell versus temperature.
    """
    temperatures = np.atleast_1d(np.asarray(temperatures, dtype=float))
    free_energy_dict = {}
    for job_name, phonopy_obj in sym_dict["phonopy_dict"].items():
        analyse_results_for_harmonic_approximation(
            phonopy=phonopy_obj,
            output_dict={
                key[1]: forces
                for key, forces in output_dict["forces"].items()
                if key[0] == job_name
            },
            dos_mesh=dos_mesh,
            number_of_snapshots=number_of_snapshots,
            output_keys=("force_constants", "mesh_dict"),
        )
        if quantum_mechanical:
            free_energy_vib = get_thermal_properties_for_harmonic_approximation(
                phonopy=phonopy_obj,
                temperatures=temperatures,
                cutoff_frequency=cutoff_frequency,
                output_keys=("free_energy",),
            )["free_energy"]
        else:
            free_energy_vib = _get_thermal_properties_classical(
                phonopy_dict={job_name: phonopy_obj},
                temperatures=temperatures,
                cutoff_frequency=cutoff_frequency,
            )[job_name]["free_energy"]
        # phonopy reports the free energy per primitive cell, convert it to the input cell
        cell_ratio = len(phonopy_obj.unitcell) / len(phonopy_obj.primitive)
        free_energy_dict[job_name] = (
            output_dict["energy"][job_name] + np.asarray(free_energy_vib) * cell_ratio
        )
    elastic_matrix = np.array(
        [
            _get_elastic_matrix(
                output_dict={k: v[i] for k, v in free_energy_dict.items()},
                Lag_strain_list=sym_dict["Lag_strain_list"],
                epss=sym_dict["epss"],
                v0=sym_dict["v0"],
                LC=sym_dict["LC"],
                fit_order=fit_order,
                zero_strain_job_name=zero_strain_job_name,
            )[0]
            for i in range(len(temperatures))
        ]
    )
    return {
        "temperatures": temperatures,
        "elastic_matrix": elastic_matrix,
        "free_energy": free_energy_dict,
    }
