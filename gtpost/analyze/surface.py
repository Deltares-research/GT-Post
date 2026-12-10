import numpy as np


def slope(array: np.ndarray, x_axis: int = 0, y_axis: int = 1):
    """
    Calculate the slope of a given array.

    Parameters
    ----------
    array : np.ndarray
        Input array for which the slope is to be calculated.

    Returns
    -------
    np.ndarray
        Array representing the slope.
    """
    slopex = np.gradient(array, axis=x_axis)
    slopey = np.gradient(array, axis=y_axis)
    slope = np.abs(slopex * slopey)
    return slope
