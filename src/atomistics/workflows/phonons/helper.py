from typing import Any, Optional

import numpy as np
import scipy.constants
import structuretoolkit
from ase.atoms import Atoms
from phonopy import Phonopy

from atomistics.shared.output import OutputPhonons, OutputThermodynamic
from atomistics.workflows.phonons.units import kJ_mol_to_eV


class PhonopyProperties:
    def __init__(
        self,
        phonopy_instance: Phonopy,
        dos_mesh: int,
        shift: np.ndarray | None = None,
        is_time_reversal: bool = True,
        is_mesh_symmetry: bool = True,
        with_eigenvectors: bool = False,
        with_group_velocities: bool = False,
        is_gamma_center: bool = False,
        number_of_snapshots: int | None = None,
        sigma: float | None = None,
        freq_min: float | None = None,
        freq_max: float | None = None,
        freq_pitch: float | None = None,
        use_tetrahedron_method: bool = True,
        npoints: int = 101,
    ):
        """
        Initialize the PhonopyProperties object.

        Args:
            phonopy_instance (Phonopy): The Phonopy instance.
            dos_mesh (np.ndarray): The mesh for density of states calculations.
            shift (np.ndarray, optional): The shift for mesh calculations. Defaults to None.
            is_time_reversal (bool, optional): Whether to use time reversal symmetry. Defaults to True.
            is_mesh_symmetry (bool, optional): Whether to use mesh symmetry. Defaults to True.
            with_eigenvectors (bool, optional): Whether to calculate eigenvectors. Defaults to False.
            with_group_velocities (bool, optional): Whether to calculate group velocities. Defaults to False.
            is_gamma_center (bool, optional): Whether to use gamma center. Defaults to False.
            number_of_snapshots (int, optional): The number of snapshots. Defaults to None.
            sigma (float, optional): The sigma value for total DOS calculations. Defaults to None.
            freq_min (float, optional): The minimum frequency for total DOS calculations. Defaults to None.
            freq_max (float, optional): The maximum frequency for total DOS calculations. Defaults to None.
            freq_pitch (float, optional): The frequency pitch for total DOS calculations. Defaults to None.
            use_tetrahedron_method (bool, optional): Whether to use the tetrahedron method for DOS calculations. Defaults to True.
            npoints (int, optional): The number of points for band structure calculations. Defaults to 101.
        """
        self._phonopy = phonopy_instance
        self._sigma = sigma
        self._freq_min = freq_min
        self._freq_max = freq_max
        self._freq_pitch = freq_pitch
        self._use_tetrahedron_method = use_tetrahedron_method
        self._npoints = npoints
        self._with_eigenvectors = with_eigenvectors
        self._with_group_velocities = with_group_velocities
        self._dos_mesh = dos_mesh
        self._shift = shift
        self._is_time_reversal = is_time_reversal
        self._is_mesh_symmetry = is_mesh_symmetry
        self._with_eigenvectors = with_eigenvectors
        self._with_group_velocities = with_group_velocities
        self._is_gamma_center = is_gamma_center
        self._number_of_snapshots = number_of_snapshots
        self._total_dos: dict[str, Any] | None = None
        self._band_structure_dict: dict[str, Any] | None = None
        self._mesh_dict: dict[str, Any] | None = None
        self._force_constants: np.ndarray | None = None

    def _calc_band_structure(self):
        """
        Calculate the band structure.
        """
        self._phonopy.auto_band_structure(
            npoints=self._npoints,
            with_eigenvectors=self._with_eigenvectors,
            with_group_velocities=self._with_group_velocities,
        )
        bs = self._phonopy.band_structure
        if bs is None:
            raise ValueError(
                "Phonopy band structure calculation did not produce a result."
            )
        self._band_structure_dict = {
            "qpoints": bs.qpoints,
            "distances": bs.distances,
            "frequencies": bs.frequencies,
            "eigenvectors": bs.eigenvectors,
            "group_velocities": bs.group_velocities,
        }

    def _calc_force_constants(self):
        """
        Calculate the force constants.
        """
        self._phonopy.produce_force_constants(
            fc_calculator=None if self._number_of_snapshots is None else "alm"
        )
        self._force_constants = self._phonopy.force_constants

    def mesh_dict(self) -> dict:
        """
        Get the mesh dictionary.

        Returns:
            dict: The mesh dictionary.
        """
        if self._force_constants is None:
            self._calc_force_constants()
        if self._mesh_dict is None:
            self._phonopy.run_mesh(
                mesh=[self._dos_mesh] * 3,
                shift=self._shift,
                is_time_reversal=self._is_time_reversal,
                is_mesh_symmetry=self._is_mesh_symmetry,
                with_eigenvectors=self._with_eigenvectors,
                with_group_velocities=self._with_group_velocities,
                is_gamma_center=self._is_gamma_center,
            )
            mesh = self._phonopy.mesh
            if mesh is None:
                raise ValueError(
                    "Phonopy mesh calculation did not produce a mesh dictionary."
                )
            self._mesh_dict = {
                "qpoints": mesh.qpoints,
                "weights": mesh.weights,
                "frequencies": mesh.frequencies,
                "eigenvectors": mesh.eigenvectors,
                "group_velocities": mesh.group_velocities,
            }
        if self._mesh_dict is None:
            raise ValueError(
                "Phonopy mesh calculation did not produce a mesh dictionary."
            )
        return self._mesh_dict

    def band_structure_dict(self) -> dict:
        """
        Get the band structure dictionary.

        Returns:
            dict: The band structure dictionary.
        """
        if self._band_structure_dict is None:
            self._calc_band_structure()
        if self._band_structure_dict is None:
            raise ValueError(
                "Phonopy band structure calculation did not produce a dictionary."
            )
        return self._band_structure_dict

    def total_dos_dict(self) -> dict:
        """
        Get the total DOS dictionary.

        Returns:
            dict: The total DOS dictionary.
        """
        if self._total_dos is None:
            self._phonopy.run_total_dos(
                sigma=self._sigma,
                freq_min=self._freq_min,
                freq_max=self._freq_max,
                freq_pitch=self._freq_pitch,
                use_tetrahedron_method=self._use_tetrahedron_method,
            )
            self._total_dos = self._phonopy.get_total_dos_dict()
        if self._total_dos is None:
            raise ValueError(
                "Phonopy total DOS calculation did not produce a dictionary."
            )
        return self._total_dos

    def dynamical_matrix(self) -> np.ndarray:
        """
        Get the dynamical matrix.

        Returns:
            np.ndarray: The dynamical matrix.
        """
        if self._band_structure_dict is None:
            self._calc_band_structure()
        dynamical_matrix = self._phonopy.dynamical_matrix
        if dynamical_matrix is None or dynamical_matrix.dynamical_matrix is None:
            raise ValueError("Phonopy did not produce a dynamical matrix.")
        return dynamical_matrix.dynamical_matrix

    def force_constants(self) -> np.ndarray:
        """
        Get the force constants.

        Returns:
            np.ndarray: The force constants.
        """
        if self._force_constants is None:
            self._calc_force_constants()
        if self._force_constants is None:
            raise ValueError("Phonopy did not produce force constants.")
        return self._force_constants


class PhonopyThermalProperties:
    def __init__(self, phonopy_instance: Phonopy):
        """
        Initialize the PhonopyThermalProperties object.

        Args:
            phonopy_instance (Phonopy): The Phonopy instance.
        """
        self._phonopy = phonopy_instance
        thermal_props = phonopy_instance.thermal_properties
        if thermal_props is None:
            raise RuntimeError(
                "run_thermal_properties has to be done before getting thermal properties."
            )
        tp = thermal_props.thermal_properties
        if tp is None:
            raise RuntimeError(
                "Thermal properties are not available. Run run_thermal_properties first."
            )
        self._thermal_properties = {
            "temperatures": tp[0],
            "free_energy": tp[1],
            "entropy": tp[2],
            "heat_capacity": tp[3],
        }

    def free_energy(self) -> np.ndarray:
        """
        Get the free energy.

        Returns:
            np.ndarray: The free energy.
        """
        return self._thermal_properties["free_energy"] * kJ_mol_to_eV

    def temperatures(self) -> np.ndarray:
        """
        Get the temperatures.

        Returns:
            np.ndarray: The temperatures.
        """
        return self._thermal_properties["temperatures"]

    def entropy(self) -> np.ndarray:
        """
        Get the entropy.

        Returns:
            np.ndarray: The entropy.
        """
        return self._thermal_properties["entropy"]

    def heat_capacity(self) -> np.ndarray:
        """
        Get the heat capacity.

        Returns:
            np.ndarray: The heat capacity.
        """
        return self._thermal_properties["heat_capacity"]

    def volumes(self) -> np.ndarray:
        """
        Get the volumes.

        Returns:
            np.ndarray: The volumes.
        """
        return np.array(
            [self._phonopy.unitcell.volume]
            * len(self._thermal_properties["temperatures"])
        )

    def cells(self) -> np.ndarray:
        """
        Get the cells. In the harmonic approximation the cell is fixed, so the
        unit cell is repeated for every temperature.

        Returns:
            np.ndarray: The cells with shape (n_temperatures, 3, 3).
        """
        return np.array(
            [self._phonopy.unitcell.cell]
            * len(self._thermal_properties["temperatures"])
        )


def restore_magmoms(
    structure_with_magmoms: Atoms,
    structure: Atoms,
    interaction_range: float,
    cell: np.ndarray,
) -> Atoms:
    """
    Restore the magnetic moments to the structure.

    Args:
        structure_with_magmoms (ase.atoms.Atoms): The input structure with magnetic moments.
        structure (ase.atoms.Atoms): The input structure without magnetic moments.
        interaction_range (float): The interaction range.
        cell (np.ndarray): The cell.

    Returns:
        ase.atoms.Atoms: The output structure with magnetic moments.
    """
    if structure_with_magmoms.has("initial_magmoms"):
        magmoms = structure_with_magmoms.get_initial_magnetic_moments()
        magmoms = np.tile(
            magmoms,
            np.prod(
                np.diagonal(
                    get_supercell_matrix(
                        interaction_range=interaction_range,
                        cell=cell,
                    )
                )
            ).astype(int),
        )
        structure.set_initial_magnetic_moments(magmoms)
    return structure


def get_tasks_for_harmonic_approximation(
    structure: Atoms,
    primitive_matrix: np.ndarray | None = None,
    displacement: float = 0.01,
    number_of_snapshots: int | None = None,
    interaction_range: float = 10.0,
) -> tuple[dict[str, dict[int, Atoms]], Phonopy]:
    """
    Generate structures with displacements for phonon calculations.

    Args:
        structure (ase.atoms.Atoms): The input structure.
        primitive_matrix (np.ndarray, optional): The primitive matrix. Defaults to None.
        displacement (float, optional): The displacement distance. Defaults to 0.01.
        number_of_snapshots (int, optional): The number of snapshots. Defaults to None.
        interaction_range (float, optional): The interaction range. Defaults to 10.0.

    Returns:
        Tuple[Dict[int, Atoms], Phonopy]: The Phonopy object and the dictionary of structures.
    """
    unitcell = structuretoolkit.common.atoms_to_phonopy(structure)
    phonopy_obj = Phonopy(
        unitcell=unitcell,
        supercell_matrix=get_supercell_matrix(
            interaction_range=interaction_range,
            cell=unitcell.cell,
        ),
        primitive_matrix="P" if primitive_matrix is None else primitive_matrix,
    )
    phonopy_obj.generate_displacements(
        distance=displacement,
        number_of_snapshots=number_of_snapshots,
    )
    supercells = phonopy_obj.supercells_with_displacements
    if supercells is None:
        raise ValueError("Phonopy did not generate displaced supercells.")
    structure_dict = {
        ind: restore_magmoms(
            structure_with_magmoms=structure,
            structure=structuretoolkit.common.phonopy_to_atoms(sc),
            interaction_range=interaction_range,
            cell=unitcell.cell,
        )
        for ind, sc in enumerate(supercells)
    }
    return {"calc_forces": structure_dict}, phonopy_obj


def analyse_results_for_harmonic_approximation(
    phonopy: Phonopy,
    output_dict: dict,
    dos_mesh: int = 20,
    number_of_snapshots: int | None = None,
    output_keys: tuple[str, ...] = OutputPhonons.keys(),
) -> dict:
    """
    Analyze structures and calculate phonon properties.

    Args:
        phonopy (Phonopy): The Phonopy object.
        output_dict (dict): The output dictionary.
        dos_mesh (int, optional): The DOS mesh. Defaults to 20.
        number_of_snapshots (int, optional): The number of snapshots. Defaults to None.
        output_keys (tuple[str], optional): The output keys. Defaults to OutputPhonons.keys().

    Returns:
        dict: The calculated phonon properties.
    """
    if "forces" in output_dict:
        output_dict = output_dict["forces"]
    forces_lst = [output_dict[k] for k in sorted(output_dict.keys())]
    phonopy.forces = forces_lst
    phono = PhonopyProperties(
        phonopy_instance=phonopy,
        dos_mesh=dos_mesh,
        shift=None,
        is_time_reversal=True,
        is_mesh_symmetry=True,
        with_eigenvectors=False,
        with_group_velocities=False,
        is_gamma_center=False,
        number_of_snapshots=number_of_snapshots,
        sigma=None,
        freq_min=None,
        freq_max=None,
        freq_pitch=None,
        use_tetrahedron_method=True,
        npoints=101,
    )
    return OutputPhonons(**{k: getattr(phono, k) for k in OutputPhonons.keys()}).get(
        output_keys=output_keys
    )


def get_thermal_properties_for_harmonic_approximation(
    phonopy: Phonopy,
    t_min: float = 1.0,
    t_max: float = 1500.0,
    t_step: float = 50.0,
    temperatures: np.ndarray | None = None,
    cutoff_frequency: float | None = None,
    pretend_real: bool = False,
    band_indices: np.ndarray | None = None,
    is_projection: bool = False,
    output_keys: tuple[str, ...] = OutputThermodynamic.keys(),
) -> dict:
    """
    Returns thermal properties at constant volume in the given temperature range. Can only be called after job
    successfully ran.

    Args:
        phonopy (Phonopy): The Phonopy object.
        t_min (float): The minimum sample temperature.
        t_max (float): The maximum sample temperature.
        t_step (float): The temperature sample interval.
        temperatures (np.ndarray, optional): Custom array of temperature samples. If given, t_min, t_max, and t_step are ignored.
        cutoff_frequency (float, optional): The cutoff frequency.
        pretend_real (bool, optional): Whether to pretend the calculation is real.
        band_indices (np.ndarray, optional): The band indices.
        is_projection (bool, optional): Whether to use projection.
        output_keys (tuple[str], optional): The output keys.

    Returns:
        dict: The thermal properties as returned by Phonopy.
    """
    if is_projection:
        raise ValueError(
            "is_projection=True is no longer supported as phonopy removed this parameter from run_thermal_properties()."
        )
    phonopy.run_thermal_properties(
        t_step=t_step,
        t_max=t_max,
        t_min=t_min,
        temperatures=temperatures,
        cutoff_frequency=cutoff_frequency,
        pretend_real=pretend_real,
        band_indices=band_indices,
    )
    phono = PhonopyThermalProperties(phonopy_instance=phonopy)
    return OutputThermodynamic(
        **{k: getattr(phono, k) for k in OutputThermodynamic.keys()}
    ).get(output_keys=output_keys)


def get_supercell_matrix(interaction_range: float, cell: np.ndarray) -> np.ndarray:
    """
    Calculate the supercell matrix based on the interaction range and cell.

    Args:
        interaction_range (float): The interaction range.
        cell (np.ndarray): The cell.

    Returns:
        np.ndarray: The supercell matrix.
    """
    supercell_range = np.ceil(
        interaction_range / np.array([np.linalg.norm(vec) for vec in cell])
    )
    return np.eye(3) * supercell_range


def get_hesse_matrix(phonopy: Phonopy) -> np.ndarray:
    """
    Calculate the Hesse matrix from the force constants.

    Args:
        phonopy (Phonopy): The Phonopy object.

    Returns:
        np.ndarray: The Hesse matrix.
    """
    unit_conversion = (
        scipy.constants.physical_constants["Hartree energy in eV"][0]
        / scipy.constants.physical_constants["Bohr radius"][0] ** 2
        * scipy.constants.angstrom**2
    )
    force_constants = phonopy.force_constants
    if force_constants is None:
        raise ValueError("Phonopy force constants are not available.")
    force_shape = np.shape(force_constants)
    force_reshape = force_shape[0] * force_shape[2]
    return (
        np.transpose(force_constants, (0, 2, 1, 3)).reshape(
            (force_reshape, force_reshape)
        )
        / unit_conversion
    )


def plot_dos(
    phonopy_dict: dict,
    *args,
    axis: Any | None = None,
    **kwargs,
):
    """
    Plot the DOS.

    If "label" is present in `kwargs` a legend is added to the plot automatically.

    Args:
        phonopy_dict (dict): The calculated phonon properties.
        axis (optional): matplotlib axis to use, if None create a new one
        *args: passed to `axis.plot`
        **kwargs: passed to `axis.plot`

    Returns:
        matplotlib.axes._subplots.AxesSubplot: axis with the plot
    """
    import matplotlib.pyplot as plt

    dos_energies = phonopy_dict["total_dos_dict"]["frequency_points"]
    dos_total = phonopy_dict["total_dos_dict"]["total_dos"]
    if axis is None:
        _, axis = plt.subplots(1, 1)
    axis.plot(dos_energies, dos_total, *args, **kwargs)
    axis.set_xlabel("Frequency [THz]")
    axis.set_ylabel("DOS")
    axis.set_title("Phonon DOS vs Energy")
    if "label" in kwargs:
        axis.legend()
    return axis


def get_band_structure(
    phonopy: Phonopy,
    npoints: int = 101,
    with_eigenvectors: bool = False,
    with_group_velocities: bool = False,
) -> dict:
    """
    Calculate band structure with automatic path through reciprocal space.

    Can only be called after job is finished.

    Args:
        phonopy (Phonopy): The Phonopy object.
        npoints (int, optional): Number of sample points between high symmetry points. Defaults to 101.
        with_eigenvectors (bool, optional): Calculate eigenvectors, too. Defaults to False.
        with_group_velocities (bool, optional): Calculate group velocities, too. Defaults to False.

    Returns:
        dict: The results from Phonopy under the following keys:
            - 'qpoints': list of (npoints, 3), samples paths in reciprocal space
            - 'distances': list of (npoints,), distance along the paths in reciprocal space
            - 'frequencies': list of (npoints, band), phonon frequencies
            - 'eigenvectors': list of (npoints, band, band//3, 3), phonon eigenvectors
            - 'group_velocities': list of (npoints, band), group velocities
        where band is the number of bands (number of atoms * 3). Each entry is a list of arrays, and each array
        corresponds to one path between two high-symmetry points automatically picked by Phonopy and may be of
        different length than other paths. As compared to the phonopy output this method also reshapes the
        eigenvectors so that they directly have the same shape as the underlying structure.

    Raises:
        ValueError: Method is called on a job that is not finished or aborted.
    """
    phonopy.auto_band_structure(
        npoints,
        with_eigenvectors=with_eigenvectors,
        with_group_velocities=with_group_velocities,
    )
    bs = phonopy.band_structure
    if bs is None:
        raise ValueError("Phonopy band structure calculation did not produce a result.")
    results = {
        "qpoints": bs.qpoints,
        "distances": bs.distances,
        "frequencies": bs.frequencies,
        "eigenvectors": bs.eigenvectors,
        "group_velocities": bs.group_velocities,
    }
    if results["eigenvectors"] is not None:
        # see https://phonopy.github.io/phonopy/phonopy-module.html#eigenvectors for the way phonopy stores the
        # eigenvectors
        results["eigenvectors"] = [
            e.transpose(0, 2, 1).reshape(*e.shape[:2], -1, 3)
            for e in results["eigenvectors"]
        ]
    return results


def plot_band_structure(
    phonopy: Phonopy,
    axis: Any | None = None,
    *args,
    label: str | None = None,
    **kwargs,
):
    """
    Plot bandstructure calculated with :meth:`.get_bandstructure`.

    If :meth:`.get_bandstructure` hasn't been called before, it is automatically called with the default arguments.

    If `label` is passed a legend is added automatically.

    Args:
        phonopy (Phonopy): The Phonopy object.
        axis (matplotlib.axes._subplots.AxesSubplot, optional): Plot to this axis, if not given a new one is created.
        *args: Passed through to matplotlib.pyplot.plot when plotting the dispersion.
        label (str, optional): Label for dispersion line.
        **kwargs: Passed through to matplotlib.pyplot.plot when plotting the dispersion.

    Returns:
        matplotlib.axes._subplots.AxesSubplot: The axis the figure has been drawn to, if axis is given the same object is returned.
    """
    import matplotlib.pyplot as plt

    band_structure = phonopy.band_structure
    if band_structure is None:
        raise ValueError("Phonopy band structure is not available.")
    path_connections = band_structure.path_connections
    labels = band_structure.labels
    if axis is None:
        _, axis = plt.subplots(1, 1)

    distances = band_structure.distances
    frequencies = band_structure.frequencies

    if "color" not in kwargs:
        kwargs["color"] = "black"

    offset = 0.0
    tick_positions = [distances[0][0]]
    for di, fi, ci in zip(distances, frequencies, path_connections, strict=False):
        axis.axvline(tick_positions[-1], color="black", linestyle="dotted", alpha=0.5)
        line, *_ = axis.plot(offset + di, fi, *args, **kwargs)
        tick_positions.append(di[-1] + offset)
        if not ci:
            offset += 0.05
            axis.axvline(
                tick_positions[-1], color="black", linestyle="dotted", alpha=0.5
            )
            tick_positions.append(di[-1] + offset)
    if label is not None:
        line.set_label(label)
        axis.legend()
    axis.set_xticks(tick_positions[:-1])
    axis.set_xticklabels(labels)
    axis.set_xlabel("Bandpath")
    axis.set_ylabel("Frequency [THz]")
    axis.set_title("Bandstructure")
    return axis


def get_dynamical_matrix(phonopy: Phonopy, npoints: int = 101) -> np.ndarray:
    """
    Get the dynamical matrix.

    Args:
        phonopy (Phonopy): The Phonopy object.
        npoints (int, optional): The number of points. Defaults to 101.

    Returns:
        np.ndarray: The dynamical matrix.
    """
    phonopy.auto_band_structure(
        npoints=npoints,
        with_eigenvectors=False,
        with_group_velocities=False,
        plot=False,
        write_yaml=False,
        filename="band.yaml",
    )
    dynamical_matrix = phonopy.dynamical_matrix
    if dynamical_matrix is None or dynamical_matrix.dynamical_matrix is None:
        raise ValueError("Phonopy did not produce a dynamical matrix.")
    return np.real_if_close(dynamical_matrix.dynamical_matrix)
