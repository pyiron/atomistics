"""
Analysis functions for finite-temperature (isothermal) elastic constants from molecular dynamics.

Two molecular dynamics approaches are supported, both returning 6x6 elastic matrices in GPa in Voigt
notation (xx, yy, zz, yz, xz, xy):

* Stress fluctuation: Eq. (21) of M. Krief and Y. Ashkenazy, Phys. Rev. E 103, 063307 (2021),
  the Born term minus the stress fluctuations plus the kinetic term, from a single NVT run.
* Explicit deformation: the slope of the averaged NVT stress versus the applied Lagrangian strain,
  fitted with the symmetry-allowed form of the elastic matrix.

The functions in this module are independent of the simulation code. The LAMMPS drivers are
implemented in :mod:`atomistics.calculators.lammps.elastic`.
"""

import numpy as np
import scipy.constants

from atomistics.workflows.elastic.symmetry import (
    Ls_Dic,
    get_C_from_A2,
    get_LAG_Strain_List,
)

EV_A3_TO_GPA = (
    1e21 / scipy.constants.physical_constants["joule-electron volt relationship"][0]
)
KB = scipy.constants.physical_constants["Boltzmann constant in eV/K"][0]
VOIGT_INDICES = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))


def voigt_to_tensor(voigt: np.ndarray) -> np.ndarray:
    """
    Convert a symmetric second-rank tensor from Voigt notation to a 3x3 matrix.

    Args:
        voigt (np.ndarray): Six components in the order xx, yy, zz, yz, xz, xy.

    Returns:
        np.ndarray: Symmetric 3x3 matrix.
    """
    tensor = np.zeros((3, 3))
    for value, (i, j) in zip(voigt, VOIGT_INDICES, strict=True):
        tensor[i, j] = tensor[j, i] = value
    return tensor


def tensor_to_voigt(tensor: np.ndarray) -> np.ndarray:
    """
    Convert a symmetric 3x3 matrix to Voigt notation.

    Args:
        tensor (np.ndarray): Symmetric 3x3 matrix.

    Returns:
        np.ndarray: Six components in the order xx, yy, zz, yz, xz, xy.
    """
    return np.array([tensor[i, j] for i, j in VOIGT_INDICES])


def _symmetric_matrix(matrix: np.ndarray) -> np.ndarray:
    """Copy the upper triangle of a 6x6 matrix to the lower triangle."""
    matrix = np.array(matrix, dtype=float)
    for i in range(5):
        for j in range(i + 1, 6):
            matrix[j, i] = matrix[i, j]
    return matrix


def _get_laue_basis(LC: str) -> list[np.ndarray]:
    """
    Basis of the symmetry-allowed elastic matrices of a Laue class.

    ``get_C_from_A2`` is linear in the strain-energy coefficients A2, so evaluating it on unit
    vectors yields a basis of all elastic matrices compatible with the Laue class.

    Args:
        LC (str): Laue class as returned by :func:`symmetry_analysis`.

    Returns:
        list[np.ndarray]: One symmetric 6x6 matrix per independent parameter.
    """
    n_parameters = len(get_LAG_Strain_List(LC=LC))
    return [
        _symmetric_matrix(matrix=get_C_from_A2(np.eye(n_parameters)[k], LC))
        for k in range(n_parameters)
    ]


def project_elastic_matrix_to_laue_class(
    elastic_matrix: np.ndarray, LC: str
) -> np.ndarray:
    """
    Least-squares projection of a 6x6 matrix onto the symmetry-allowed form of a Laue class.

    For cubic crystals this averages the symmetry-equivalent entries (C11, C22 and C33, for example)
    and sets the entries that vanish by symmetry to zero.

    Args:
        elastic_matrix (np.ndarray): 6x6 elastic matrix.
        LC (str): Laue class as returned by :func:`symmetry_analysis`.

    Returns:
        np.ndarray: Projected 6x6 elastic matrix.
    """
    basis = _get_laue_basis(LC=LC)
    coefficients = np.linalg.lstsq(
        np.array([b.ravel() for b in basis]).T,
        np.asarray(elastic_matrix, dtype=float).ravel(),
        rcond=None,
    )[0]
    return sum(c * b for c, b in zip(coefficients, basis, strict=True))


def get_elastic_matrix_from_stress_fluctuations(
    born_matrix: np.ndarray,
    stress: np.ndarray,
    volume: float,
    temperature: float,
    number_of_atoms: int,
) -> dict[str, np.ndarray]:
    """
    Isothermal elastic matrix from the stress-fluctuation formula.

    Eq. (21) of M. Krief and Y. Ashkenazy, Phys. Rev. E 103, 063307 (2021):

        C_ijkl = <C^B_ijkl> - V / (k_B T) (<s_ij s_kl> - <s_ij><s_kl>) + N k_B T / V (d_ik d_jl + d_il d_jk)

    Args:
        born_matrix (np.ndarray): Born matrix per MD sample, shape (n_samples, 6, 6), in GPa, i.e. the
            second strain derivative of the potential energy divided by the volume.
        stress (np.ndarray): Virial (configurational) stress per MD sample, shape (n_samples, 6), in GPa
            in Voigt notation. The sign convention does not matter, only the covariance enters.
        volume (float): Volume of the simulation cell in Angstrom^3.
        temperature (float): Temperature in K.
        number_of_atoms (int): Number of atoms in the simulation cell.

    Returns:
        dict[str, np.ndarray]: 6x6 matrices in GPa: the ``"born"``, ``"fluctuation"`` and ``"kinetic"``
            contributions and their sum ``"total"``.
    """
    c_born = np.mean(np.asarray(born_matrix), axis=0)
    c_fluctuation = (
        -volume
        / (KB * temperature)
        * np.cov(np.asarray(stress), rowvar=False, ddof=0)
        / EV_A3_TO_GPA
    )
    c_kinetic = (
        number_of_atoms
        * KB
        * temperature
        / volume
        * EV_A3_TO_GPA
        * np.diag([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
    )
    return {
        "total": c_born + c_fluctuation + c_kinetic,
        "born": c_born,
        "fluctuation": c_fluctuation,
        "kinetic": c_kinetic,
    }


def get_elastic_matrix_from_stress_fluctuations_with_error(
    born_matrix: np.ndarray,
    stress: np.ndarray,
    volume: float,
    temperature: float,
    number_of_atoms: int,
    n_blocks: int = 10,
    LC: str | None = None,
) -> dict[str, np.ndarray]:
    """
    Stress-fluctuation elastic matrix with jackknife (leave-one-block-out) standard errors.

    The elastic matrix is the estimate from the full time series. A mean of per-block estimates
    would be biased, as each block subtracts its own mean stress, which underestimates the
    fluctuation term for correlated data.

    Args:
        born_matrix (np.ndarray): Born matrix per MD sample, shape (n_samples, 6, 6), in GPa.
        stress (np.ndarray): Virial stress per MD sample, shape (n_samples, 6), in GPa.
        volume (float): Volume of the simulation cell in Angstrom^3.
        temperature (float): Temperature in K.
        number_of_atoms (int): Number of atoms in the simulation cell.
        n_blocks (int): Number of contiguous blocks for the jackknife. Defaults to 10.
        LC (str | None): If given, project the elastic matrix and the jackknife samples onto the
            symmetry-allowed form of this Laue class. Defaults to None.

    Returns:
        dict[str, np.ndarray]: The contributions of :func:`get_elastic_matrix_from_stress_fluctuations`
            (unprojected), plus ``"elastic_matrix"`` and ``"elastic_matrix_err"`` (6x6, GPa).
    """
    born_matrix, stress = np.asarray(born_matrix), np.asarray(stress)
    if n_blocks < 2:
        raise ValueError("The jackknife error estimate requires n_blocks >= 2.")
    contributions = get_elastic_matrix_from_stress_fluctuations(
        born_matrix=born_matrix,
        stress=stress,
        volume=volume,
        temperature=temperature,
        number_of_atoms=number_of_atoms,
    )
    samples = np.array(
        [
            get_elastic_matrix_from_stress_fluctuations(
                born_matrix=np.delete(born_matrix, block, axis=0),
                stress=np.delete(stress, block, axis=0),
                volume=volume,
                temperature=temperature,
                number_of_atoms=number_of_atoms,
            )["total"]
            for block in np.array_split(np.arange(len(born_matrix)), n_blocks)
        ]
    )
    elastic_matrix = contributions["total"]
    if LC is not None:
        elastic_matrix = project_elastic_matrix_to_laue_class(
            elastic_matrix=elastic_matrix, LC=LC
        )
        samples = np.array(
            [
                project_elastic_matrix_to_laue_class(elastic_matrix=s, LC=LC)
                for s in samples
            ]
        )
    error = np.sqrt(
        (n_blocks - 1)
        / n_blocks
        * np.sum((samples - samples.mean(axis=0)) ** 2, axis=0)
    )
    return {
        **contributions,
        "elastic_matrix": elastic_matrix,
        "elastic_matrix_err": error,
    }


def get_elastic_matrix_from_stress_strain(
    strain_stress: dict[str, list[tuple[float, np.ndarray]]],
    LC: str,
    fit_order: int = 3,
) -> np.ndarray:
    """
    Elastic matrix from stress-strain data for Lagrangian strains of any Laue class.

    For each Lagrangian strain type the slope d(stress)/d(strain) at zero strain is the linear
    coefficient of a polynomial fit of order ``fit_order``. The symmetry-allowed elastic matrix of
    the Laue class is then fitted by least squares to all six stress components of all strain
    types (slope_k = C . L_k). A linear fit over +-1% strain is biased by higher-order elasticity
    (about +2 GPa on C11 and C12 of Cu), a cubic fit reduces this bias.

    Args:
        strain_stress (dict): Maps each Lagrangian strain key (see ``Ls_Dic``) to a list of
            ``(strain, stress)`` pairs, with the stress in Voigt notation (GPa).
        LC (str): Laue class as returned by :func:`symmetry_analysis`.
        fit_order (int): Order of the polynomial stress-strain fit. Defaults to 3.

    Returns:
        np.ndarray: 6x6 elastic matrix in the units of the stress.
    """
    basis = _get_laue_basis(LC=LC)
    design, target = [], []
    for key, data in strain_stress.items():
        if len(data) <= fit_order:
            raise ValueError(
                f"A fit of order {fit_order} needs more than {fit_order} strains, got {len(data)} for {key}."
            )
        strains = np.array([eps for eps, _ in data])
        stresses = np.array([sigma for _, sigma in data])
        slope = np.polyfit(strains, stresses, fit_order)[fit_order - 1]
        lagrangian_strain = np.array(Ls_Dic[key])
        design += [[(b @ lagrangian_strain)[c] for b in basis] for c in range(6)]
        target += list(slope)
    coefficients = np.linalg.lstsq(np.array(design), np.array(target), rcond=None)[0]
    return sum(c * b for c, b in zip(coefficients, basis, strict=True))
