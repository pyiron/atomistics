from collections.abc import Iterable

import numpy as np

from atomistics.shared.output import OutputThermalExpansion


class ThermalExpansionProperties:
    def __init__(
        self,
        temperatures_lst: np.ndarray,
        volumes_lst: np.ndarray,
        cells_lst: np.ndarray,
    ):
        """
        Initialize the ThermalExpansionProperties class.

        Parameters:
        temperatures_lst (np.ndarray): Array of temperatures.
        volumes_lst (np.ndarray): Array of volumes.
        cells_lst (np.ndarray): Array of simulation cells with shape (n_temperatures, 3, 3).
        """
        self._temperatures_lst = temperatures_lst
        self._volumes_lst = volumes_lst
        self._cells_lst = cells_lst

    def cells(self) -> np.ndarray:
        """
        Get the array of simulation cells.

        Returns:
        np.ndarray: Array of simulation cells with shape (n_temperatures, 3, 3).
        """
        return self._cells_lst

    def volumes(self) -> np.ndarray:
        """
        Get the array of volumes.

        Returns:
        np.ndarray: Array of volumes.
        """
        return self._volumes_lst

    def temperatures(self) -> np.ndarray:
        """
        Get the array of temperatures.

        Returns:
        np.ndarray: Array of temperatures.
        """
        return self._temperatures_lst


def get_thermal_expansion_output(
    temperatures_lst: np.ndarray,
    volumes_lst: np.ndarray,
    cells_lst: np.ndarray,
    output_keys: Iterable[str],
) -> dict:
    """
    Get the thermal expansion output.

    Parameters:
    temperatures_lst (np.ndarray): Array of temperatures.
    volumes_lst (np.ndarray): Array of volumes.
    cells_lst (np.ndarray): Array of simulation cells with shape (n_temperatures, 3, 3).
    output_keys (tuple[str]): Tuple of output keys.

    Returns:
    dict: Dictionary containing the thermal expansion output.
    """
    thermal = ThermalExpansionProperties(
        temperatures_lst=temperatures_lst,
        volumes_lst=volumes_lst,
        cells_lst=cells_lst,
    )
    return OutputThermalExpansion(
        **{k: getattr(thermal, k) for k in OutputThermalExpansion.keys()}
    ).get(output_keys=output_keys)
