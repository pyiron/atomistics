import unittest

import numpy as np
import spglib
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.geometry import cellpar_to_cell
from ase.spacegroup import crystal
from scipy.spatial.transform import Rotation

from atomistics.calculators import evaluate_with_ase
from atomistics.workflows import (
    analyse_results_for_elastic_matrix,
    get_tasks_for_elastic_matrix,
)
from atomistics.workflows.elastic.symmetry import (
    Ls_Dic,
    ase_to_spglib,
    find_symmetry_group_number,
    get_C_from_A2,
    get_LAG_Strain_List,
    get_symmetry_family_from_SGN,
    get_symmetry_rotations,
    symmetry_analysis,
)


def _uniaxial(C: np.ndarray):
    C[1, 1] = C[0, 0]
    C[4, 4] = C[3, 3]
    C[1, 2] = C[0, 2]


def _cubic(C: np.ndarray):
    C[1, 1] = C[2, 2] = C[0, 0]
    C[4, 4] = C[5, 5] = C[3, 3]
    C[0, 2] = C[1, 2] = C[0, 1]


def _hexagonal_rhombohedral(C: np.ndarray):
    _uniaxial(C)
    C[5, 5] = 0.5 * (C[0, 0] - C[0, 1])
    C[1, 3] = -C[0, 3]
    C[4, 5] = C[0, 3]
    C[1, 4] = -C[0, 4]
    C[3, 5] = -C[0, 4]


def _tetragonal(C: np.ndarray):
    _uniaxial(C)
    C[1, 5] = -C[0, 5]


# Independent off-diagonal elements (upper triangle) for each Laue class
_INDEPENDENT_OFF_DIAGONAL = {
    "CI": [(0, 1)],
    "CII": [(0, 1)],
    "HI": [(0, 1), (0, 2)],
    "HII": [(0, 1), (0, 2)],
    "RI": [(0, 1), (0, 2), (0, 3)],
    "RII": [(0, 1), (0, 2), (0, 3), (0, 4)],
    "TI": [(0, 1), (0, 2)],
    "TII": [(0, 1), (0, 2), (0, 5)],
    "O": [(0, 1), (0, 2), (1, 2)],
    "M": [(0, 1), (0, 2), (1, 2), (0, 5), (1, 5), (2, 5), (3, 4)],  # unique axis c
    "N": [(i, j) for i in range(6) for j in range(i + 1, 6)],
}

# Relations between the elements imposed by the symmetry of each Laue class
_CONSTRAINTS = {
    "CI": _cubic,
    "CII": _cubic,
    "HI": _hexagonal_rhombohedral,
    "HII": _hexagonal_rhombohedral,
    "RI": _hexagonal_rhombohedral,
    "RII": _hexagonal_rhombohedral,
    "TI": _tetragonal,
    "TII": _tetragonal,
}


def _random_elastic_tensor(LC: str, rng: np.random.Generator) -> np.ndarray:
    """
    Generate a random elastic tensor (Voigt notation) with the form required by
    the Laue class LC in the standard (ElaStic / IEEE) orientation.
    """
    C = np.zeros((6, 6))
    for i in range(6):
        C[i, i] = rng.uniform(50.0, 200.0)
    for i, j in _INDEPENDENT_OFF_DIAGONAL[LC]:
        C[i, j] = rng.uniform(-30.0, 30.0)
    if LC in _CONSTRAINTS:
        _CONSTRAINTS[LC](C)
    return np.triu(C) + np.triu(C, 1).T


def _get_A2(C: np.ndarray, LC: str) -> np.ndarray:
    """Second order coefficients A2 = 1/2 eta^T C eta for the strains of LC."""
    return np.array(
        [
            0.5 * np.array(Ls_Dic[k]) @ C @ np.array(Ls_Dic[k])
            for k in get_LAG_Strain_List(LC)
        ]
    )


def _a_along_x(atoms):
    """Same lattice in the standard orientation a || x, b in the xy plane."""
    atoms = atoms.copy()
    atoms.set_cell(cellpar_to_cell(atoms.cell.cellpar()), scale_atoms=True)
    return atoms


def _spglib_number(atoms):
    return spglib.get_symmetry_dataset(
        (atoms.cell[:], atoms.get_scaled_positions(), atoms.numbers)
    ).number


class TestGetCFromA2RoundTrip(unittest.TestCase):
    """
    For every Laue class the elastic tensor must be recovered exactly from the
    second order coefficients A2 = 1/2 eta^T C eta of the corresponding strains.
    This checks every formula in get_C_from_A2() independent of any calculator.
    """

    def test_round_trip_all_laue_classes(self):
        rng = np.random.default_rng(seed=42)
        for LC in ["CI", "CII", "HI", "HII", "RI", "RII", "TI", "TII", "O", "M", "N"]:
            for _ in range(5):
                with self.subTest(LC=LC):
                    C = _random_elastic_tensor(LC=LC, rng=rng)
                    C_fit = get_C_from_A2(A2=_get_A2(C=C, LC=LC), LC=LC)
                    C_fit = np.triu(C_fit) + np.triu(C_fit, 1).T
                    self.assertTrue(
                        np.allclose(C_fit, C, rtol=0.0, atol=1e-10),
                        msg=f"Laue class {LC}: max error {np.max(np.abs(C_fit - C))}",
                    )

    def test_monoclinic_C23_independent_of_C66(self):
        rng = np.random.default_rng(seed=0)
        C = _random_elastic_tensor(LC="M", rng=rng)
        for c66 in [10.0, 100.0, 500.0]:
            C[5, 5] = c66
            C_fit = get_C_from_A2(A2=_get_A2(C=C, LC="M"), LC="M")
            self.assertAlmostEqual(C_fit[1, 2], C[1, 2])


class TestSymmetryDetection(unittest.TestCase):
    def test_ase_to_spglib_cell_not_transposed(self):
        atoms = bulk("Mg", "hcp", a=3.21, c=5.21)
        lattice, positions, numbers = ase_to_spglib(atoms)
        self.assertTrue(np.allclose(lattice, atoms.cell[:]))
        self.assertTrue(np.allclose(positions, atoms.get_scaled_positions()))
        self.assertTrue(np.array_equal(numbers, atoms.numbers))

    def test_non_symmetric_cells(self):
        structures = {
            "hcp Mg": (bulk("Mg", "hcp", a=3.21, c=5.21), 194),
            "fcc Al primitive a||x": (_a_along_x(bulk("Al", "fcc", a=4.05)), 225),
            "diamond Si primitive a||x": (
                _a_along_x(bulk("Si", "diamond", a=5.43)),
                227,
            ),
            "bcc Fe primitive a||x": (_a_along_x(bulk("Fe", "bcc", a=2.87)), 229),
        }
        for name, (atoms, sgn) in structures.items():
            with self.subTest(structure=name):
                # make sure the cell matrix really is non-symmetric, otherwise
                # a transposed cell would not be detected by this test
                self.assertFalse(np.allclose(atoms.cell[:], atoms.cell[:].T))
                self.assertEqual(_spglib_number(atoms), sgn)
                self.assertEqual(find_symmetry_group_number(atoms), sgn)

    def test_rotation_invariance(self):
        rng = np.random.default_rng(seed=1)
        structures = {
            "hcp Mg": bulk("Mg", "hcp", a=3.21, c=5.21),
            "fcc Al": bulk("Al", "fcc", a=4.05),
            "fcc Cu cubic": bulk("Cu", "fcc", a=3.61, cubic=True),
            "diamond Si": bulk("Si", "diamond", a=5.43),
            "bct In": bulk("In", "bct", a=3.25, c=4.95),
        }
        for name, atoms in structures.items():
            sgn = find_symmetry_group_number(atoms)
            for seed in rng.integers(0, 10000, size=3):
                rotated = atoms.copy()
                rot = Rotation.random(random_state=int(seed)).as_matrix()
                rotated.set_cell(atoms.cell[:] @ rot.T, scale_atoms=True)
                with self.subTest(structure=name, seed=int(seed)):
                    self.assertEqual(find_symmetry_group_number(rotated), sgn)

    def test_laue_class_hcp(self):
        atoms = bulk("Mg", "hcp", a=3.21, c=5.21)
        self.assertEqual(
            get_symmetry_family_from_SGN(find_symmetry_group_number(atoms)), "HI"
        )


def _rotate(atoms, rotation):
    rotated = atoms.copy()
    rotated.set_cell(atoms.cell[:] @ rotation.T, scale_atoms=True)
    return rotated


# Rows are the directions of the cubic crystal along x, y and z, z is parallel to [111]
_ROTATION_111 = np.array(
    [
        [1.0, -1.0, 0.0] / np.sqrt(2.0),
        [1.0, 1.0, -2.0] / np.sqrt(6.0),
        [1.0, 1.0, 1.0] / np.sqrt(3.0),
    ]
)
_ROTATION_45 = Rotation.from_euler("z", 45, degrees=True).as_matrix()
_ROTATION_X_TO_Z = Rotation.from_euler("y", 90, degrees=True).as_matrix()
_ROTATION_GENERAL = Rotation.from_euler("xyz", [10, 20, 30], degrees=True).as_matrix()


class TestOrientation(unittest.TestCase):
    """
    The strains of a Laue class are only valid for one orientation of the crystal,
    see https://github.com/pyiron/atomistics/issues/528
    """

    def _assert_family(self, atoms, family):
        _, _, LC, strains, _ = symmetry_analysis(
            structure=atoms, eps_range=0.01, num_of_point=3
        )
        self.assertEqual(LC, family)
        self.assertEqual(strains, get_LAG_Strain_List(family))

    def test_standard_orientation(self):
        structures = {
            "CI": bulk("Cu", cubic=True).repeat((3, 1, 1)),
            "HI": bulk("Mg", orthorhombic=True),
            "TI": bulk("In", "bct", a=3.25, c=4.95),
            "RI": crystal(
                ["Al", "O"],
                [(0, 0, 0.352), (0.306, 0, 0.25)],
                spacegroup=167,
                cellpar=[4.76, 4.76, 12.99, 90, 90, 120],
            ),
        }
        for family, atoms in structures.items():
            with self.subTest(family=family):
                self._assert_family(atoms, family)

    def test_other_orientation(self):
        copper = bulk("Cu", cubic=True)
        magnesium = bulk("Mg")
        for name, atoms, rotation, family in [
            ("cubic, 90 degrees", copper, _ROTATION_X_TO_Z, "CI"),
            ("cubic, 45 degrees", copper, _ROTATION_45, "TI"),
            ("cubic, [111] along z", copper, _ROTATION_111, "RI"),
            ("cubic, general", copper, _ROTATION_GENERAL, "N"),
            ("hexagonal, rotated around c", magnesium, _ROTATION_45, "HI"),
            ("hexagonal, c along x", magnesium, _ROTATION_X_TO_Z, "O"),
        ]:
            with self.subTest(name=name):
                self._assert_family(_rotate(atoms, rotation), family)

    def test_monoclinic_unique_axis_b(self):
        # usual setting in CIF files, the form of the class "M" is the one for unique axis c
        atoms = crystal(
            ["Cu", "Au"],
            [(0.1, 0, 0.2), (0.4, 0.5, 0.3)],
            spacegroup=5,
            cellpar=[6, 4, 5, 90, 105, 90],
        )
        self.assertEqual(
            get_symmetry_family_from_SGN(find_symmetry_group_number(atoms)), "M"
        )
        self._assert_family(atoms, "N")

    def test_symmetry_rotations(self):
        for atoms in [bulk("Mg", orthorhombic=True), bulk("Cu")]:
            rotated = _rotate(atoms, _ROTATION_GENERAL)
            rotations = get_symmetry_rotations(rotated)
            self.assertEqual(
                len(rotations), {"Mg": 24, "Cu": 48}[atoms.get_chemical_symbols()[0]]
            )
            self.assertTrue(
                np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3))
            )

    def test_elastic_matrix_of_rotated_crystal(self):
        def get_elastic_matrix(atoms):
            task_dict, sym_dict = get_tasks_for_elastic_matrix(
                structure=atoms, eps_range=0.005, num_of_point=5
            )
            return analyse_results_for_elastic_matrix(
                output_dict=evaluate_with_ase(
                    task_dict=task_dict, ase_calculator=EMT()
                ),
                sym_dict=sym_dict,
            )[0]["elastic_matrix"]

        copper = bulk("Cu", a=3.6, cubic=True)
        C = get_elastic_matrix(copper)
        C11, C12, C44 = C[0, 0], C[0, 1], C[3, 3]
        A = C11 - C12 - 2 * C44
        # C_ijkl = C12 d_ij d_kl + C44 (d_ik d_jl + d_il d_jk) + A sum_n R_in R_jn R_kn R_ln
        voigt = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
        d = np.eye(3)
        for R in [_ROTATION_45, _ROTATION_111, _ROTATION_GENERAL]:
            expected = np.array(
                [
                    [
                        C12 * d[i, j] * d[k, m]
                        + C44 * (d[i, k] * d[j, m] + d[i, m] * d[j, k])
                        + A * np.sum(R[i] * R[j] * R[k] * R[m])
                        for k, m in voigt
                    ]
                    for i, j in voigt
                ]
            )
            result = get_elastic_matrix(_rotate(copper, R))
            self.assertLess(np.max(np.abs(result - expected)), 0.2)


if __name__ == "__main__":
    unittest.main()
