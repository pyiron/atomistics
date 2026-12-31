import numpy as np
import spglib
from ase.atoms import Atoms


def ase_to_spglib(structure: Atoms) -> tuple:
    """
    Translate ASE to spglib cell. The format is a tuple of
    (basis vectors, atomic points, types). The implementation here follows
    the doc from this page: https://github.com/spglib/spglib/pull/386/files

    spglib expects the lattice vectors as rows of the cell matrix, which is
    the same convention as used by ASE, so the cell must not be transposed.

    TODO: Optional vectors should be available.
    """
    return (
        np.array(structure.get_cell()[:], dtype="double", order="C"),
        np.array(structure.get_scaled_positions(), dtype="double", order="C"),
        np.array(structure.get_atomic_numbers(), dtype="intc"),
    )


def find_symmetry_group_number(struct: Atoms) -> int:
    """
    Find the symmetry group number (SGN) of a given structure.

    Parameters:
    struct (tuple): The structure in the format of (basis vectors, atomic points, types).

    Returns:
    int: The symmetry group number (SGN) of the structure.
    """
    dataset = spglib.get_symmetry_dataset(cell=ase_to_spglib(struct))
    if dataset is None:
        raise ValueError("Unable to determine symmetry dataset.")
    SGN = dataset.number
    return SGN


def get_symmetry_rotations(struct: Atoms) -> np.ndarray:
    """
    Get the rotational parts of the symmetry operations in the Cartesian frame of the structure.

    The operations are those of the space group in its standard setting, rotated to the
    orientation of the structure. In contrast to the operations of the input cell, they are
    complete even if the shape of the (super)cell is not compatible with all of them.

    Args:
        struct (Atoms): The atomic structure.

    Returns:
        np.ndarray: Orthogonal matrices, shape (number of operations, 3, 3).
    """
    dataset = spglib.get_symmetry_dataset(cell=ase_to_spglib(struct))
    if dataset is None:
        raise ValueError("Unable to determine symmetry dataset.")
    rotations = np.unique(
        spglib.get_symmetry_from_database(dataset.hall_number)["rotations"], axis=0
    )
    # std_rotation_matrix rotates the structure to the frame of std_lattice
    to_cartesian = dataset.std_rotation_matrix.T @ dataset.std_lattice.T
    return to_cartesian @ rotations @ np.linalg.inv(to_cartesian)


# Ref. Com. Phys. Comm. 184 (2013) 1861-1873
# and ElaStic source code
# for more details
# http://exciting-code.org/elastic
Ls_Dic = {
    "01": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    "02": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "03": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    "04": [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    "05": [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
    "06": [0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
    "07": [0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
    "08": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    "09": [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    "10": [1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
    "11": [1.0, 0.0, 0.0, 0.0, 2.0, 0.0],
    "12": [1.0, 0.0, 0.0, 0.0, 0.0, 2.0],
    "13": [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
    "14": [0.0, 1.0, 0.0, 2.0, 0.0, 0.0],
    "15": [0.0, 1.0, 0.0, 0.0, 2.0, 0.0],
    "16": [0.0, 1.0, 0.0, 0.0, 0.0, 2.0],
    "17": [0.0, 0.0, 1.0, 2.0, 0.0, 0.0],
    "18": [0.0, 0.0, 1.0, 0.0, 2.0, 0.0],
    "19": [0.0, 0.0, 1.0, 0.0, 0.0, 2.0],
    "20": [0.0, 0.0, 0.0, 2.0, 2.0, 0.0],
    "21": [0.0, 0.0, 0.0, 2.0, 0.0, 2.0],
    "22": [0.0, 0.0, 0.0, 0.0, 2.0, 2.0],
    "23": [0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
    "24": [-1.0, 0.5, 0.5, 0.0, 0.0, 0.0],
    "25": [0.5, -1.0, 0.5, 0.0, 0.0, 0.0],
    "26": [0.5, 0.5, -1.0, 0.0, 0.0, 0.0],
    "27": [1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
    "28": [1.0, -1.0, 0.0, 0.0, 0.0, 2.0],
    "29": [0.0, 1.0, -1.0, 0.0, 0.0, 2.0],
    "30": [0.5, 0.5, -1.0, 0.0, 0.0, 2.0],
    "31": [1.0, 0.0, 0.0, 2.0, 2.0, 0.0],
    "32": [1.0, 1.0, -1.0, 0.0, 0.0, 0.0],
    "33": [1.0, 1.0, 1.0, -2.0, -2.0, -2.0],
    "34": [0.5, 0.5, -1.0, 2.0, 2.0, 2.0],
    "35": [0.0, 0.0, 0.0, 2.0, 2.0, 4.0],
    "36": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    "37": [-2.0, 1.0, 4.0, -3.0, 6.0, -5.0],
    "38": [3.0, -5.0, -1.0, 6.0, 2.0, -4.0],
    "39": [-4.0, -6.0, 5.0, 1.0, -3.0, 2.0],
    "40": [5.0, 4.0, 6.0, -2.0, -1.0, -3.0],
    "41": [-6.0, 3.0, -2.0, 5.0, -4.0, 1.0],
}


def get_symmetry_family_from_SGN(SGN: int) -> str:
    """
    Get the symmetry family (LC) from the symmetry group number (SGN).

    Parameters:
    SGN (int): The symmetry group number.

    Returns:
    str: The symmetry family (LC).
    """
    if 1 <= SGN <= 2:  # Triclinic
        LC = "N"
    elif 3 <= SGN <= 15:  # Monoclinic
        LC = "M"
    elif 16 <= SGN <= 74:  # Orthorhombic
        LC = "O"
    elif 75 <= SGN <= 88:  # Tetragonal II
        LC = "TII"
    elif 89 <= SGN <= 142:  # Tetragonal I
        LC = "TI"
    elif 143 <= SGN <= 148:  # Rhombohedral II
        LC = "RII"
    elif 149 <= SGN <= 167:  # Rhombohedral I
        LC = "RI"
    elif 168 <= SGN <= 176:  # Hexagonal II
        LC = "HII"
    elif 177 <= SGN <= 194:  # Hexagonal I
        LC = "HI"
    elif 195 <= SGN <= 206:  # Cubic II
        LC = "CII"
    elif 207 <= SGN <= 230:  # Cubic I
        LC = "CI"
    else:
        raise ValueError("SGN should be 1 <= SGN <= 230")
    return LC


def get_LAG_Strain_List(LC: str) -> list[str]:
    """
    Get the Lag_strain_list based on the symmetry family (LC).

    Parameters:
    LC (str): The symmetry family.

    Returns:
    list[str]: The Lag_strain_list.
    """
    if LC in ("CI", "CII"):
        Lag_strain_list = ["01", "08", "23"]
    elif LC in ("HI", "HII"):
        Lag_strain_list = ["01", "26", "04", "03", "17"]
    elif LC == "RI":
        Lag_strain_list = ["01", "08", "04", "02", "05", "10"]
    elif LC == "RII":
        Lag_strain_list = ["01", "08", "04", "02", "05", "10", "11"]
    elif LC == "TI":
        Lag_strain_list = ["01", "26", "27", "04", "05", "07"]
    elif LC == "TII":
        Lag_strain_list = ["01", "26", "27", "28", "04", "05", "07"]
    elif LC == "O":
        Lag_strain_list = ["01", "26", "25", "27", "03", "04", "05", "06", "07"]
    elif LC == "M":
        Lag_strain_list = [
            "01",
            "25",
            "24",
            "28",
            "29",
            "27",
            "20",
            "12",
            "03",
            "04",
            "05",
            "06",
            "07",
        ]
    else:  # (LC == 'N'):
        Lag_strain_list = [
            "02",
            "03",
            "04",
            "05",
            "06",
            "07",
            "08",
            "09",
            "10",
            "11",
            "12",
            "13",
            "14",
            "15",
            "16",
            "17",
            "18",
            "19",
            "20",
            "21",
            "22",
        ]
    return Lag_strain_list


def get_C_from_A2(A2: np.ndarray, LC: str) -> np.ndarray:
    C = np.zeros((6, 6))

    # %!%!%--- Cubic structures ---%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%
    if LC in ("CI", "CII"):
        C[0, 0] = -2.0 * (A2[0] - 3.0 * A2[1]) / 3.0
        C[1, 1] = C[0, 0]
        C[2, 2] = C[0, 0]
        C[3, 3] = A2[2] / 6.0
        C[4, 4] = C[3, 3]
        C[5, 5] = C[3, 3]
        C[0, 1] = (2.0 * A2[0] - 3.0 * A2[1]) / 3.0
        C[0, 2] = C[0, 1]
        C[1, 2] = C[0, 1]
    # --------------------------------------------------------------------------------------------------

    # %!%!%--- Hexagonal structures ---%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%
    if LC in ("HI", "HII"):
        C[0, 0] = 2.0 * A2[3]
        C[0, 1] = 2.0 / 3.0 * A2[0] + 4.0 / 3.0 * A2[1] - 2.0 * A2[2] - 2.0 * A2[3]
        C[0, 2] = 1.0 / 6.0 * A2[0] - 2.0 / 3.0 * A2[1] + 0.5 * A2[2]
        C[1, 1] = C[0, 0]
        C[1, 2] = C[0, 2]
        C[2, 2] = 2.0 * A2[2]
        C[3, 3] = -0.5 * A2[2] + 0.5 * A2[4]
        C[4, 4] = C[3, 3]
        C[5, 5] = 0.5 * (C[0, 0] - C[0, 1])
    # --------------------------------------------------------------------------------------------------

    # %!%!%--- Rhombohedral I structures ---%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!
    if LC == "RI":
        C[0, 0] = 2.0 * A2[3]
        C[0, 1] = A2[1] - 2.0 * A2[3]
        C[0, 2] = 0.5 * (A2[0] - A2[1] - A2[2])
        C[0, 3] = 0.5 * (-A2[3] - A2[4] + A2[5])
        C[1, 1] = C[0, 0]
        C[1, 2] = C[0, 2]
        C[1, 3] = -C[0, 3]
        C[2, 2] = 2.0 * A2[2]
        C[3, 3] = 0.5 * A2[4]
        C[4, 4] = C[3, 3]
        C[4, 5] = C[0, 3]
        C[5, 5] = 0.5 * (C[0, 0] - C[0, 1])
    # --------------------------------------------------------------------------------------------------

    # %!%!%--- Rhombohedral II structures ---%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%
    if LC == "RII":
        C[0, 0] = 2.0 * A2[3]
        C[0, 1] = A2[1] - 2.0 * A2[3]
        C[0, 2] = 0.5 * (A2[0] - A2[1] - A2[2])
        C[0, 3] = 0.5 * (-A2[3] - A2[4] + A2[5])
        C[0, 4] = 0.5 * (-A2[3] - A2[4] + A2[6])
        C[1, 1] = C[0, 0]
        C[1, 2] = C[0, 2]
        C[1, 3] = -C[0, 3]
        C[1, 4] = -C[0, 4]
        C[2, 2] = 2.0 * A2[2]
        C[3, 3] = 0.5 * A2[4]
        C[3, 5] = -C[0, 4]
        C[4, 4] = C[3, 3]
        C[4, 5] = C[0, 3]
        C[5, 5] = 0.5 * (C[0, 0] - C[0, 1])
    # --------------------------------------------------------------------------------------------------

    # %!%!%--- Tetragonal I structures ---%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!
    if LC == "TI":
        C[0, 0] = (A2[0] + 2.0 * A2[1]) / 3.0 + 0.5 * A2[2] - A2[3]
        C[0, 1] = (A2[0] + 2.0 * A2[1]) / 3.0 - 0.5 * A2[2] - A2[3]
        C[0, 2] = A2[0] / 6.0 - 2.0 * A2[1] / 3.0 + 0.5 * A2[3]
        C[1, 1] = C[0, 0]
        C[1, 2] = C[0, 2]
        C[2, 2] = 2.0 * A2[3]
        C[3, 3] = 0.5 * A2[4]
        C[4, 4] = C[3, 3]
        C[5, 5] = 0.5 * A2[5]
    # --------------------------------------------------------------------------------------------------

    # %!%!%--- Tetragonal II structures ---%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%
    if LC == "TII":
        C[0, 0] = (A2[0] + 2.0 * A2[1]) / 3.0 + 0.5 * A2[2] - A2[4]
        C[1, 1] = C[0, 0]
        C[0, 1] = (A2[0] + 2.0 * A2[1]) / 3.0 - 0.5 * A2[2] - A2[4]
        C[0, 2] = A2[0] / 6.0 - (2.0 / 3.0) * A2[1] + 0.5 * A2[4]
        C[0, 5] = (-A2[2] + A2[3] - A2[6]) / 4.0
        C[1, 2] = C[0, 2]
        C[1, 5] = -C[0, 5]
        C[2, 2] = 2.0 * A2[4]
        C[3, 3] = 0.5 * A2[5]
        C[4, 4] = C[3, 3]
        C[5, 5] = 0.5 * A2[6]
    # --------------------------------------------------------------------------------------------------

    # %!%!%--- Orthorhombic structures ---%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!
    if LC == "O":
        C[0, 0] = (
            2.0 * A2[0] / 3.0 + 4.0 * A2[1] / 3.0 + A2[3] - 2.0 * A2[4] - 2.0 * A2[5]
        )
        C[0, 1] = 1.0 * A2[0] / 3.0 + 2.0 * A2[1] / 3.0 - 0.5 * A2[3] - A2[5]
        C[0, 2] = (
            1.0 * A2[0] / 3.0
            - 2.0 * A2[1] / 3.0
            + 4.0 * A2[2] / 3.0
            - 0.5 * A2[3]
            - A2[4]
        )
        C[1, 1] = 2.0 * A2[4]
        C[1, 2] = -2.0 * A2[1] / 3.0 - 4.0 * A2[2] / 3.0 + 0.5 * A2[3] + A2[4] + A2[5]
        C[2, 2] = 2.0 * A2[5]
        C[3, 3] = 0.5 * A2[6]
        C[4, 4] = 0.5 * A2[7]
        C[5, 5] = 0.5 * A2[8]
    # --------------------------------------------------------------------------------------------------

    # %!%!%--- Monoclinic structures ---%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!
    if LC == "M":
        C[0, 0] = (
            2.0 * A2[0] / 3.0
            + 8.0 * (A2[1] + A2[2]) / 3.0
            - 2.0 * (A2[5] + A2[8] + A2[9])
        )
        C[0, 1] = A2[0] / 3.0 + 4.0 * (A2[1] + A2[2]) / 3.0 - 2.0 * A2[5] - A2[9]
        C[0, 2] = (A2[0] - 4.0 * A2[2]) / 3.0 + A2[5] - A2[8]
        C[0, 5] = (
            -1.0 * A2[0] / 6.0
            - 2.0 * (A2[1] + A2[2]) / 3.0
            + 0.5 * (A2[5] + A2[7] + A2[8] + A2[9] - A2[12])
        )
        C[1, 1] = 2.0 * A2[8]
        C[1, 2] = -4.0 * (2.0 * A2[1] + A2[2]) / 3.0 + 2.0 * A2[5] + A2[8] + A2[9]
        C[1, 5] = (
            -1.0 * A2[0] / 6.0
            - 2.0 * (A2[1] + A2[2]) / 3.0
            - 0.5 * A2[3]
            + A2[5]
            + 0.5 * (A2[7] + A2[8] + A2[9])
        )
        C[2, 2] = 2.0 * A2[9]
        C[2, 5] = (
            -1.0 * A2[0] / 6.0
            + 2.0 * A2[1] / 3.0
            - 0.5 * (A2[3] + A2[4] - A2[7] - A2[8] - A2[9] - A2[12])
        )
        C[3, 3] = 0.5 * A2[10]
        C[3, 4] = 0.25 * (A2[6] - A2[10] - A2[11])
        C[4, 4] = 0.5 * A2[11]
        C[5, 5] = 0.5 * A2[12]
    # --------------------------------------------------------------------------------------------------

    # %!%!%--- Triclinic structures ---%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%!%
    if LC == "N":
        C[0, 0] = 2.0 * A2[0]
        C[0, 1] = 1.0 * (-A2[0] - A2[1] + A2[6])
        C[0, 2] = 1.0 * (-A2[0] - A2[2] + A2[7])
        C[0, 3] = 0.5 * (-A2[0] - A2[3] + A2[8])
        C[0, 4] = 0.5 * (-A2[0] + A2[9] - A2[4])
        C[0, 5] = 0.5 * (-A2[0] + A2[10] - A2[5])
        C[1, 1] = 2.0 * A2[1]
        C[1, 2] = 1.0 * (A2[11] - A2[1] - A2[2])
        C[1, 3] = 0.5 * (A2[12] - A2[1] - A2[3])
        C[1, 4] = 0.5 * (A2[13] - A2[1] - A2[4])
        C[1, 5] = 0.5 * (A2[14] - A2[1] - A2[5])
        C[2, 2] = 2.0 * A2[2]
        C[2, 3] = 0.5 * (A2[15] - A2[2] - A2[3])
        C[2, 4] = 0.5 * (A2[16] - A2[2] - A2[4])
        C[2, 5] = 0.5 * (A2[17] - A2[2] - A2[5])
        C[3, 3] = 0.5 * A2[3]
        C[3, 4] = 0.25 * (A2[18] - A2[3] - A2[4])
        C[3, 5] = 0.25 * (A2[19] - A2[3] - A2[5])
        C[4, 4] = 0.5 * A2[4]
        C[4, 5] = 0.25 * (A2[20] - A2[4] - A2[5])
        C[5, 5] = 0.5 * A2[5]
    return C


def _get_strain_rotation_matrix(rotation: np.ndarray) -> np.ndarray:
    """
    Get the 6x6 matrix which rotates a strain in Voigt notation (xx, yy, zz, 2yz, 2xz, 2xy).

    Args:
        rotation (np.ndarray): Orthogonal 3x3 matrix.

    Returns:
        np.ndarray: The 6x6 matrix M, an elastic matrix C is invariant if M^T C M = C.
    """
    voigt_indices = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
    matrix = np.zeros((6, 6))
    for column, (i, j) in enumerate(voigt_indices):
        strain = np.zeros((3, 3))
        strain[i, j] += 0.5
        strain[j, i] += 0.5
        rotated = rotation @ strain @ rotation.T
        matrix[:, column] = [
            rotated[k, m] * (1.0 if k == m else 2.0) for k, m in voigt_indices
        ]
    return matrix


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


def get_symmetry_family_for_orientation(
    LC: str, rotations: np.ndarray, tolerance: float = 1e-3
) -> str:
    """
    Get the symmetry family whose strains determine all elastic constants of an oriented crystal.

    The strains and the form of the elastic matrix of each symmetry family are defined for one
    orientation of the crystal, for example the cubic axes along x, y and z or the unique axis
    of a monoclinic crystal along z. In a different orientation the elastic matrix has a different
    form. Then the symmetry family with the smallest number of strains which covers this form is
    returned, at the latest the triclinic one, which covers every elastic matrix.

    Args:
        LC (str): The symmetry family of the crystal.
        rotations (np.ndarray): The symmetry operations in the Cartesian frame of the structure.
        tolerance (float): Tolerance for the comparison of the elastic matrices, which corresponds
            roughly to the tolerated misorientation in rad. Defaults to 1e-3.

    Returns:
        str: LC if the crystal is in the orientation LC is defined for, else the symmetry family to use.
    """
    strain_rotations = np.array([_get_strain_rotation_matrix(r) for r in rotations])
    # Average over the symmetry operations = projection to the matrices the crystal can have
    allowed = np.array(
        [
            np.mean(strain_rotations.transpose(0, 2, 1) @ C @ strain_rotations, axis=0)
            for C in _get_laue_basis(LC="N")
        ]
    ).reshape(-1, 36)
    candidates = sorted(
        ["CI", "HI", "RI", "TI", "RII", "TII", "O", "M"],
        key=lambda family: len(get_LAG_Strain_List(family)),
    )
    for family in [LC, *candidates]:
        basis = np.array(_get_laue_basis(LC=family)).reshape(-1, 36)
        covered = allowed @ np.linalg.pinv(basis) @ basis
        if np.allclose(covered, allowed, rtol=0.0, atol=tolerance):
            return family
    return "N"


def symmetry_analysis(
    structure: Atoms, eps_range: float, num_of_point: int
) -> tuple[int, float, str, list[str], np.ndarray]:
    """
    Perform symmetry analysis on a given atomic structure.

    The symmetry family depends on the orientation of the structure, see
    :func:`get_symmetry_family_for_orientation`.

    Parameters:
        structure (Atoms): The atomic structure.
        eps_range (float): The range of epsilon values.
        num_of_point (int): The number of points to evaluate.

    Returns:
        Tuple[int, float, str, List[str], np.ndarray]: The symmetry group number, volume, symmetry family,
        list of Lagrangian strain types, and array of epsilon values.
    """
    SGN = find_symmetry_group_number(structure)
    v0 = structure.get_volume()
    LC = get_symmetry_family_for_orientation(
        LC=get_symmetry_family_from_SGN(SGN),
        rotations=get_symmetry_rotations(structure),
    )
    Lag_strain_list = get_LAG_Strain_List(LC)
    epss = np.linspace(-eps_range, eps_range, num_of_point)
    return SGN, v0, LC, Lag_strain_list, epss
