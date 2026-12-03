"""
Finite-temperature (isothermal) elastic constants with LAMMPS.

Three interchangeable methods share one result format, a dictionary with the keys ``"method"``,
``"temperatures"`` (K), ``"volumes"`` (Angstrom^3 per input cell), ``"elastic_matrix"`` and
``"elastic_matrix_err"`` (both n_temperatures x 6 x 6, GPa):

* :func:`calc_elastic_matrix_quasi_harmonic_with_lammpslib`: quasi-harmonic free energy versus strain.
* :func:`calc_elastic_matrix_stress_fluctuation_with_lammpslib`: Born term, minus stress fluctuations,
  plus the kinetic term from a single NVT run per temperature, following M. Krief and Y. Ashkenazy,
  Phys. Rev. E 103, 063307 (2021).
* :func:`calc_elastic_matrix_deformation_with_lammpslib`: NVT stress versus applied strain.

The molecular dynamics methods should be evaluated at the zero-pressure volume of the same
potential, see :func:`calc_molecular_dynamics_npt_volumes_with_lammpslib`.
"""

import warnings
from typing import Any

import numpy as np
import pandas
from ase.atoms import Atoms
from pylammpsmpi.wrapper.ase import _check_ortho_prism

from atomistics.calculators.lammps.helpers import (
    lammps_get_structure,
    lammps_run,
    lammps_shutdown,
)
from atomistics.calculators.lammps.libcalculator import evaluate_with_lammpslib
from atomistics.workflows.elastic.finite_temperature import (
    EV_A3_TO_GPA,
    VOIGT_INDICES,
    get_elastic_matrix_from_stress_fluctuations_with_error,
    get_elastic_matrix_from_stress_strain,
    tensor_to_voigt,
    voigt_to_tensor,
)
from atomistics.workflows.elastic.helper import _get_eta_matrix, _subjob_name
from atomistics.workflows.elastic.symmetry import symmetry_analysis

BAR_TO_GPA = 1e-4

# Order of the 21 components of the LAMMPS compute born/matrix:
# C11 C22 C33 C44 C55 C66 C12 C13 C14 C15 C16 C23 C24 C25 C26 C34 C35 C36 C45 C46 C56
_BORN_MATRIX_ORDER = [(i, i) for i in range(6)] + [
    (i, j) for i in range(6) for j in range(i + 1, 6)
]


def _lammps_pressure_to_tensor(pressure: np.ndarray) -> np.ndarray:
    """LAMMPS pressure vector (xx, yy, zz, xy, xz, yz) to a symmetric 3x3 matrix."""
    return voigt_to_tensor(
        np.array(
            [
                pressure[0],
                pressure[1],
                pressure[2],
                pressure[5],
                pressure[4],
                pressure[3],
            ]
        )
    )


def _born_vector_to_matrix(born: np.ndarray) -> np.ndarray:
    """21 components of the LAMMPS compute born/matrix to a symmetric 6x6 matrix."""
    matrix = np.zeros((6, 6))
    for value, (i, j) in zip(born, _BORN_MATRIX_ORDER, strict=True):
        matrix[i, j] = matrix[j, i] = value
    return matrix


def _rotate_voigt_matrix(matrix: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """
    Rotate a 6x6 Voigt matrix of a fourth-rank tensor with stiffness symmetry.

    Args:
        matrix (np.ndarray): 6x6 matrix in Voigt notation (xx, yy, zz, yz, xz, xy).
        rotation (np.ndarray): 3x3 rotation matrix R, the tensor transforms as R_ia R_jb R_kc R_ld C_abcd.

    Returns:
        np.ndarray: The rotated 6x6 matrix.
    """
    voigt_index = np.zeros((3, 3), dtype=int)
    for k, (i, j) in enumerate(VOIGT_INDICES):
        voigt_index[i, j] = voigt_index[j, i] = k
    tensor = matrix[voigt_index[:, :, None, None], voigt_index[None, None, :, :]]
    rotated = np.einsum(
        "ia,jb,kc,ld,abcd->ijkl", rotation, rotation, rotation, rotation, tensor
    )
    return np.array(
        [[rotated[i, j, k, m] for k, m in VOIGT_INDICES] for i, j in VOIGT_INDICES]
    )


def _scale_to_volume(structure: Atoms, volume: float) -> Atoms:
    """Copy of the structure, isotropically scaled to the given volume."""
    scaled = structure.copy()
    scaled.set_cell(
        scaled.cell * (volume / scaled.get_volume()) ** (1 / 3), scale_atoms=True
    )
    return scaled


def _get_volumes(
    structure: Atoms, temperatures: np.ndarray, volumes: Any | None
) -> np.ndarray:
    """Volumes per input cell for each temperature, defaulting to the volume of the structure."""
    if volumes is None:
        return np.full(len(temperatures), structure.get_volume())
    volumes = np.atleast_1d(np.asarray(volumes, dtype=float))
    if len(volumes) != len(temperatures):
        raise ValueError("temperatures and volumes need to have the same length.")
    return volumes


def _calc_molecular_dynamics_stress_with_lammpslib(
    structure: Atoms,
    potential_dataframe: pandas.DataFrame,
    temperature: float,
    n_steps: int,
    ensemble: str = "nvt",
    sample_every: int = 10,
    n_equil: int = 0,
    timestep: float = 0.002,
    tdamp: float = 0.05,
    tchain: int = 10,
    pdamp: float = 0.5,
    born_matrix: bool = False,
    create_velocities: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Run NVT or zero-pressure isotropic NPT molecular dynamics and sample the stress.

    Args:
        structure (Atoms): The structure, velocities are taken from it if ``create_velocities`` is False.
        potential_dataframe (pandas.DataFrame): The interatomic potential.
        temperature (float): Temperature in K.
        n_steps (int): Number of production steps.
        ensemble (str): ``"nvt"`` or ``"npt"``. Defaults to ``"nvt"``.
        sample_every (int): Sampling interval in steps. Defaults to 10.
        n_equil (int): Number of equilibration steps before sampling. Defaults to 0.
        timestep (float): Timestep in ps. Defaults to 0.002.
        tdamp (float): Thermostat damping in ps. Defaults to 0.05.
        tchain (int): Length of the Nose-Hoover chain. Defaults to 10.
        pdamp (float): Barostat damping in ps. Defaults to 0.5.
        born_matrix (bool): Sample the Born matrix with ``compute born/matrix``. Defaults to False.
        create_velocities (bool): Draw velocities at twice the temperature. Defaults to True.
        seed (int): Random seed for the velocities. Defaults to 42.

    Returns:
        dict: Time series ``"temperature"`` (K), ``"volume"`` (Angstrom^3), ``"stress"`` (total stress,
            Voigt, GPa), ``"virial_stress"`` (configurational stress, Voigt, GPa) and, if requested,
            ``"born_matrix"`` (6x6, GPa), plus the final ``"structure"`` with velocities.
    """
    lines = [f"timestep {timestep}"]
    if create_velocities:
        lines.append(f"velocity all create {2.0 * temperature} {seed} dist gaussian")
    if ensemble == "nvt":
        lines.append(
            f"fix ensemble all nvt temp {temperature} {temperature} {tdamp} tchain {tchain}"
        )
    elif ensemble == "npt":
        lines.append(
            f"fix ensemble all npt temp {temperature} {temperature} {tdamp} "
            f"iso 0.0 0.0 {pdamp} tchain {tchain}"
        )
    else:
        raise ValueError(f"Unknown ensemble {ensemble}, use 'nvt' or 'npt'.")
    lines.append("compute virial all pressure NULL virial")
    thermo = "thermo_style custom step temp pe vol press c_virial[*]"
    if born_matrix:
        lines.append("compute born all born/matrix numdiff 1e-6 virial")
        thermo += " c_born[*]"
    lines += [thermo, f"thermo {sample_every}"]

    lmp = lammps_run(
        structure=structure,
        potential_dataframe=potential_dataframe,
        input_template="\n".join(lines),
    )
    library = lmp._interactive_library
    # LAMMPS uses a rotated frame for general cells, rotate the tensors back to the ASE frame
    rotation = np.eye(3) if _check_ortho_prism(prism=lmp._prism) else lmp._prism.rot_mat
    library.command(f"run {int(n_equil)}")
    output: dict[str, list] = {
        "temperature": [],
        "volume": [],
        "stress": [],
        "virial_stress": [],
        "born_matrix": [],
    }
    for _ in range(int(n_steps) // sample_every):
        library.command(f"run {sample_every} pre no post no")
        volume = library.get_thermo("vol")
        output["temperature"].append(library.get_thermo("temp"))
        output["volume"].append(volume)
        for key, compute in (("stress", "thermo_press"), ("virial_stress", "virial")):
            pressure = _lammps_pressure_to_tensor(
                np.array(library.numpy.extract_compute(compute, 0, 1))
            )
            output[key].append(
                -tensor_to_voigt(rotation @ pressure @ rotation.T) * BAR_TO_GPA
            )
        if born_matrix:
            born = _born_vector_to_matrix(
                np.array(library.numpy.extract_compute("born", 0, 1))
            )
            output["born_matrix"].append(
                _rotate_voigt_matrix(matrix=born, rotation=rotation)
                / volume
                * EV_A3_TO_GPA
            )
    final_structure = lammps_get_structure(
        structure=structure, lmp_instance=lmp, set_velocities=True, scale_atoms=False
    )
    lammps_shutdown(lmp_instance=lmp, close_instance=True)
    result: dict[str, Any] = {k: np.array(v) for k, v in output.items() if len(v) > 0}
    result["structure"] = final_structure
    return result


def calc_molecular_dynamics_npt_volumes_with_lammpslib(
    structure: Atoms,
    potential_dataframe: pandas.DataFrame,
    temperatures: list[float] | np.ndarray,
    n_steps: int = 20000,
    repeat: int = 5,
    t_static: float = 20.0,
    sample_every: int = 10,
    timestep: float = 0.002,
    tdamp: float = 0.05,
    tchain: int = 10,
    pdamp: float = 0.5,
    seed: int = 42,
    drift_tolerance: float = 0.001,
) -> np.ndarray:
    """
    Zero-pressure volume per input cell from NPT molecular dynamics, one run per temperature.

    Each volume is the average over the second half of the run. Below ``t_static`` the Nose-Hoover
    barostat is unstable (its mass scales with k_B T) and the thermal expansion is negligible, so
    the volume of the input structure is used instead.

    Args:
        structure (Atoms): The relaxed input structure.
        potential_dataframe (pandas.DataFrame): The interatomic potential.
        temperatures (list[float] | np.ndarray): Temperatures in K.
        n_steps (int): Number of NPT steps per temperature. Defaults to 20000.
        repeat (int): Repetitions of the input cell along each axis. Defaults to 5.
        t_static (float): Temperature in K below which the static volume is used. Defaults to 20.0.
        sample_every (int): Sampling interval in steps. Defaults to 10.
        timestep (float): Timestep in ps. Defaults to 0.002.
        tdamp (float): Thermostat damping in ps. Defaults to 0.05.
        tchain (int): Length of the Nose-Hoover chain. Defaults to 10.
        pdamp (float): Barostat damping in ps. Defaults to 0.5.
        seed (int): Random seed for the velocities. Defaults to 42.
        drift_tolerance (float): Warn if the mean volume of the last quarter differs from the third
            quarter by more than this relative amount. Defaults to 0.001.

    Returns:
        np.ndarray: Volume per input cell in Angstrom^3 for each temperature.
    """
    volumes = []
    for temperature in temperatures:
        if temperature < t_static:
            volumes.append(structure.get_volume())
            continue
        volume = (
            _calc_molecular_dynamics_stress_with_lammpslib(
                structure=structure.repeat(repeat),
                potential_dataframe=potential_dataframe,
                temperature=temperature,
                n_steps=n_steps,
                ensemble="npt",
                sample_every=sample_every,
                timestep=timestep,
                tdamp=tdamp,
                tchain=tchain,
                pdamp=pdamp,
                seed=seed,
            )["volume"]
            / repeat**3
        )
        second_half = volume[len(volume) // 2 :]
        third_quarter, fourth_quarter = np.array_split(second_half, 2)
        if abs(fourth_quarter.mean() / third_quarter.mean() - 1) > drift_tolerance:
            warnings.warn(
                f"NPT volume drift at {temperature} K: {third_quarter.mean():.4f} -> "
                f"{fourth_quarter.mean():.4f} Angstrom^3, consider a longer run.",
                stacklevel=2,
            )
        volumes.append(second_half.mean())
    return np.array(volumes)


def calc_elastic_matrix_quasi_harmonic_with_lammpslib(
    structure: Atoms,
    potential_dataframe: pandas.DataFrame,
    temperatures: list[float] | np.ndarray,
    volumes: list[float] | np.ndarray | None = None,
    quantum_mechanical: bool = True,
    eps_range: float = 0.005,
    num_of_point: int = 5,
    fit_order: int = 2,
    displacement: float = 0.01,
    interaction_range: float = 10.0,
    dos_mesh: int = 20,
) -> dict[str, Any]:
    """
    Isothermal elastic matrix in the quasi-harmonic approximation.

    For each temperature the structure is scaled to the given volume, and the elastic matrix is
    fitted to the free energy E_0 + F_vib of the strained cells. The method is deterministic, so
    the errors are zero. Anharmonic softening is missing, so the elastic constants are typically
    too stiff at high temperature. Temperatures with a NaN volume (no quasi-harmonic minimum)
    return a NaN elastic matrix.

    Args:
        structure (Atoms): The relaxed input structure.
        potential_dataframe (pandas.DataFrame): The interatomic potential.
        temperatures (list[float] | np.ndarray): Temperatures in K.
        volumes (list[float] | np.ndarray | None): Volume per input cell for each temperature, e.g. the
            quasi-harmonic volumes from :func:`get_thermal_properties_for_quasi_harmonic_approximation`.
            Defaults to the volume of the structure for all temperatures.
        quantum_mechanical (bool): Quantum (True) or classical (False) phonons. Defaults to True.
        eps_range (float): The range of the Lagrangian strain. Defaults to 0.005.
        num_of_point (int): The number of strain points. Defaults to 5.
        fit_order (int): Order of the polynomial free energy fit. Defaults to 2.
        displacement (float): The phonon displacement in Angstrom. Defaults to 0.01.
        interaction_range (float): The interaction range for the phonon supercell. Defaults to 10.0.
        dos_mesh (int): Phonon mesh density. Defaults to 20.

    Returns:
        dict: The shared finite-temperature elastic constants result format.
    """
    from atomistics.workflows.elastic.quasiharmonic import (
        analyse_results_for_quasi_harmonic_elastic_matrix,
        get_tasks_for_quasi_harmonic_elastic_matrix,
    )

    temperatures = np.atleast_1d(np.asarray(temperatures, dtype=float))
    volumes_array = _get_volumes(
        structure=structure, temperatures=temperatures, volumes=volumes
    )
    elastic_matrix = np.full((len(temperatures), 6, 6), np.nan)
    for volume in np.unique(volumes_array[np.isfinite(volumes_array)]):
        selected = volumes_array == volume
        task_dict, sym_dict = get_tasks_for_quasi_harmonic_elastic_matrix(
            structure=_scale_to_volume(structure=structure, volume=volume),
            eps_range=eps_range,
            num_of_point=num_of_point,
            displacement=displacement,
            interaction_range=interaction_range,
        )
        output_dict = evaluate_with_lammpslib(
            task_dict=task_dict, potential_dataframe=potential_dataframe
        )
        elastic_matrix[selected] = analyse_results_for_quasi_harmonic_elastic_matrix(
            output_dict=output_dict,
            sym_dict=sym_dict,
            temperatures=temperatures[selected],
            quantum_mechanical=quantum_mechanical,
            fit_order=fit_order,
            dos_mesh=dos_mesh,
        )["elastic_matrix"]
    return {
        "method": "qha-quantum" if quantum_mechanical else "qha",
        "temperatures": temperatures,
        "volumes": volumes_array,
        "elastic_matrix": elastic_matrix,
        "elastic_matrix_err": np.where(np.isnan(elastic_matrix), np.nan, 0.0),
    }


def _check_residual_pressure(
    pressure: float, temperature: float, tolerance: float
) -> None:
    """Warn if the mean NVT pressure (GPa) indicates the volume is not at zero pressure."""
    if abs(pressure) > tolerance:
        warnings.warn(
            f"Residual NVT pressure {pressure:.3f} GPa at {temperature} K, "
            "the volume is not at zero pressure.",
            stacklevel=3,
        )


def calc_elastic_matrix_stress_fluctuation_with_lammpslib(
    structure: Atoms,
    potential_dataframe: pandas.DataFrame,
    temperatures: list[float] | np.ndarray,
    volumes: list[float] | np.ndarray | None = None,
    n_steps: int = 50000,
    n_equil: int = 10000,
    repeat: int = 5,
    n_blocks: int = 10,
    sample_every: int = 10,
    timestep: float = 0.002,
    tdamp: float = 0.05,
    tchain: int = 10,
    seed: int = 42,
    pressure_tolerance: float = 0.1,
    keep_time_series: bool = False,
) -> dict[str, Any]:
    """
    Isothermal elastic matrix from the stress-fluctuation formula.

    One NVT run per temperature samples the Born matrix (LAMMPS ``compute born/matrix``, works for
    any potential) and the virial stress. The elastic matrix follows Eq. (21) of M. Krief and
    Y. Ashkenazy, Phys. Rev. E 103, 063307 (2021), projected onto the symmetry-allowed form of the
    Laue class of the structure. Errors are jackknife estimates over ``n_blocks`` blocks.

    Args:
        structure (Atoms): The relaxed input structure.
        potential_dataframe (pandas.DataFrame): The interatomic potential.
        temperatures (list[float] | np.ndarray): Temperatures in K.
        volumes (list[float] | np.ndarray | None): Volume per input cell for each temperature, ideally
            the zero-pressure molecular dynamics volume from
            :func:`calc_molecular_dynamics_npt_volumes_with_lammpslib`. Defaults to the volume of the structure.
        n_steps (int): Number of NVT production steps. Defaults to 50000.
        n_equil (int): Number of NVT equilibration steps. Defaults to 10000.
        repeat (int): Repetitions of the input cell along each axis. Defaults to 5.
        n_blocks (int): Number of blocks for the jackknife error. Defaults to 10.
        sample_every (int): Sampling interval in steps. Defaults to 10.
        timestep (float): Timestep in ps. Defaults to 0.002.
        tdamp (float): Thermostat damping in ps. Defaults to 0.05.
        tchain (int): Length of the Nose-Hoover chain. Defaults to 10.
        seed (int): Random seed for the velocities. Defaults to 42.
        pressure_tolerance (float): Warn if the mean NVT pressure exceeds this value in GPa. Defaults to 0.1.
        keep_time_series (bool): Return the sampled Born matrix and virial stress. Defaults to False.

    Returns:
        dict: The shared result format, plus ``"contributions"`` (the unprojected ``"born"``,
            ``"fluctuation"``, ``"kinetic"`` and ``"total"`` matrices per temperature), ``"pressure"``
            (mean NVT pressure in GPa per temperature) and, if requested, ``"time_series"``.
    """
    temperatures = np.atleast_1d(np.asarray(temperatures, dtype=float))
    volumes_array = _get_volumes(
        structure=structure, temperatures=temperatures, volumes=volumes
    )
    LC = symmetry_analysis(structure=structure, num_of_point=5, eps_range=0.005)[2]
    elastic_matrix = np.zeros((len(temperatures), 6, 6))
    elastic_matrix_err = np.zeros((len(temperatures), 6, 6))
    contributions, pressure, time_series = [], [], []
    for i, (temperature, volume) in enumerate(
        zip(temperatures, volumes_array, strict=True)
    ):
        supercell = _scale_to_volume(structure=structure, volume=volume).repeat(repeat)
        md = _calc_molecular_dynamics_stress_with_lammpslib(
            structure=supercell,
            potential_dataframe=potential_dataframe,
            temperature=temperature,
            n_steps=n_steps,
            n_equil=n_equil,
            sample_every=sample_every,
            timestep=timestep,
            tdamp=tdamp,
            tchain=tchain,
            born_matrix=True,
            seed=seed,
        )
        fluctuation = get_elastic_matrix_from_stress_fluctuations_with_error(
            born_matrix=md["born_matrix"],
            stress=md["virial_stress"],
            volume=md["volume"].mean(),
            temperature=temperature,
            number_of_atoms=len(supercell),
            n_blocks=n_blocks,
            LC=LC,
        )
        elastic_matrix[i] = fluctuation["elastic_matrix"]
        elastic_matrix_err[i] = fluctuation["elastic_matrix_err"]
        contributions.append(
            {k: fluctuation[k] for k in ("total", "born", "fluctuation", "kinetic")}
        )
        pressure.append(-np.mean(md["stress"][:, :3]))
        _check_residual_pressure(
            pressure=pressure[-1],
            temperature=temperature,
            tolerance=pressure_tolerance,
        )
        if keep_time_series:
            time_series.append(
                {
                    "born_matrix": md["born_matrix"],
                    "virial_stress": md["virial_stress"],
                    "volume": md["volume"].mean(),
                    "number_of_atoms": len(supercell),
                }
            )
    result = {
        "method": "fluctuation",
        "temperatures": temperatures,
        "volumes": volumes_array,
        "elastic_matrix": elastic_matrix,
        "elastic_matrix_err": elastic_matrix_err,
        "contributions": contributions,
        "pressure": np.array(pressure),
    }
    if keep_time_series:
        result["time_series"] = time_series
    return result


def calc_elastic_matrix_deformation_with_lammpslib(
    structure: Atoms,
    potential_dataframe: pandas.DataFrame,
    temperatures: list[float] | np.ndarray,
    volumes: list[float] | np.ndarray | None = None,
    strains: tuple[float, ...] = (-0.01, -0.005, 0.005, 0.01),
    fit_order: int = 3,
    n_steps: int = 20000,
    n_equil: int = 5000,
    n_equil_supercell: int = 10000,
    repeat: int = 5,
    n_blocks: int = 10,
    sample_every: int = 10,
    timestep: float = 0.002,
    tdamp: float = 0.05,
    tchain: int = 10,
    seed: int = 42,
    pressure_tolerance: float = 0.1,
) -> dict[str, Any]:
    """
    Isothermal elastic matrix from explicit deformations in NVT molecular dynamics.

    For each temperature the supercell is equilibrated, then every symmetry-reduced Lagrangian
    strain is applied at each magnitude in ``strains``, starting from the same equilibrated snapshot.
    The averaged NVT stress is fitted against the strain with a polynomial of order ``fit_order``,
    and the symmetry-allowed elastic matrix is fitted to all stress components of all strain types.
    Errors are the standard error over ``n_blocks`` blocks of the stress time series.

    Args:
        structure (Atoms): The relaxed input structure.
        potential_dataframe (pandas.DataFrame): The interatomic potential.
        temperatures (list[float] | np.ndarray): Temperatures in K.
        volumes (list[float] | np.ndarray | None): Volume per input cell for each temperature, ideally
            the zero-pressure molecular dynamics volume from
            :func:`calc_molecular_dynamics_npt_volumes_with_lammpslib`. Defaults to the volume of the structure.
        strains (tuple[float, ...]): Non-zero Lagrangian strain magnitudes. Defaults to (-0.01, -0.005, 0.005, 0.01).
        fit_order (int): Order of the polynomial stress-strain fit. Defaults to 3.
        n_steps (int): Number of NVT production steps per strain. Defaults to 20000.
        n_equil (int): Number of NVT equilibration steps per strain. Defaults to 5000.
        n_equil_supercell (int): Number of NVT steps to equilibrate the unstrained supercell. Defaults to 10000.
        repeat (int): Repetitions of the input cell along each axis. Defaults to 5.
        n_blocks (int): Number of blocks for the error estimate. Defaults to 10.
        sample_every (int): Sampling interval in steps. Defaults to 10.
        timestep (float): Timestep in ps. Defaults to 0.002.
        tdamp (float): Thermostat damping in ps. Defaults to 0.05.
        tchain (int): Length of the Nose-Hoover chain. Defaults to 10.
        seed (int): Random seed for the velocities. Defaults to 42.
        pressure_tolerance (float): Warn if the mean NVT pressure exceeds this value in GPa. Defaults to 0.1.

    Returns:
        dict: The shared result format, plus ``"strain_stress"`` (per temperature, the averaged stress in
            GPa for each strain key and magnitude), ``"LC"`` (the Laue class) and ``"pressure"`` (mean NVT
            pressure of the unstrained run in GPa per temperature).
    """
    temperatures = np.atleast_1d(np.asarray(temperatures, dtype=float))
    volumes_array = _get_volumes(
        structure=structure, temperatures=temperatures, volumes=volumes
    )
    if n_blocks < 2:
        raise ValueError("The block error estimate requires n_blocks >= 2.")
    if len(strains) + 1 <= fit_order:
        raise ValueError(
            f"A fit of order {fit_order} needs more than {fit_order} strains including zero strain."
        )
    _, _, LC, lag_strain_list, _ = symmetry_analysis(
        structure=structure,
        num_of_point=5,
        eps_range=max(abs(e) for e in strains),
    )
    eta_dict = _get_eta_matrix(
        Lag_strain_list=lag_strain_list, epss=np.array(strains), sqrt_eta=True
    )
    md_kwargs = {
        "potential_dataframe": potential_dataframe,
        "sample_every": sample_every,
        "timestep": timestep,
        "tdamp": tdamp,
        "tchain": tchain,
    }
    elastic_matrix = np.zeros((len(temperatures), 6, 6))
    elastic_matrix_err = np.zeros((len(temperatures), 6, 6))
    strain_stress_lst, pressure = [], []
    for i, (temperature, volume) in enumerate(
        zip(temperatures, volumes_array, strict=True)
    ):
        supercell = _calc_molecular_dynamics_stress_with_lammpslib(
            structure=_scale_to_volume(structure=structure, volume=volume).repeat(
                repeat
            ),
            temperature=temperature,
            n_steps=0,
            n_equil=n_equil_supercell,
            seed=seed,
            **md_kwargs,
        )["structure"]
        reference = _calc_molecular_dynamics_stress_with_lammpslib(
            structure=supercell,
            temperature=temperature,
            n_steps=n_steps,
            n_equil=n_equil,
            create_velocities=False,
            **md_kwargs,
        )["stress"]
        pressure.append(-np.mean(reference[:, :3]))
        _check_residual_pressure(
            pressure=pressure[-1],
            temperature=temperature,
            tolerance=pressure_tolerance,
        )
        stress_series: dict[str, list[tuple[float, np.ndarray]]] = {}
        for key in lag_strain_list:
            stress_series[key] = [(0.0, reference)]
            for eps in strains:
                strained = supercell.copy()
                strained.set_cell(
                    np.dot(
                        supercell.get_cell(),
                        np.eye(3) + eta_dict[_subjob_name(i=key, eps=float(eps))],
                    ),
                    scale_atoms=True,
                )
                stress_series[key].append(
                    (
                        float(eps),
                        _calc_molecular_dynamics_stress_with_lammpslib(
                            structure=strained,
                            temperature=temperature,
                            n_steps=n_steps,
                            n_equil=n_equil,
                            create_velocities=False,
                            **md_kwargs,
                        )["stress"],
                    )
                )
        per_block = np.array(
            [
                get_elastic_matrix_from_stress_strain(
                    strain_stress={
                        key: [
                            (eps, np.array_split(series, n_blocks)[block].mean(axis=0))
                            for eps, series in data
                        ]
                        for key, data in stress_series.items()
                    },
                    LC=LC,
                    fit_order=fit_order,
                )
                for block in range(n_blocks)
            ]
        )
        elastic_matrix[i] = per_block.mean(axis=0)
        elastic_matrix_err[i] = per_block.std(axis=0) / np.sqrt(n_blocks - 1)
        strain_stress_lst.append(
            {
                key: [(eps, series.mean(axis=0)) for eps, series in data]
                for key, data in stress_series.items()
            }
        )
    return {
        "method": "deformation",
        "temperatures": temperatures,
        "volumes": volumes_array,
        "elastic_matrix": elastic_matrix,
        "elastic_matrix_err": elastic_matrix_err,
        "strain_stress": strain_stress_lst,
        "LC": LC,
        "pressure": np.array(pressure),
    }
