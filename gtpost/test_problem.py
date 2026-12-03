import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from numpy.testing import assert_array_almost_equal


ds = xr.open_dataset(
    r"c:\data\Delft3DFM_local\BH_020\postprocess\BH_020 - medium-sand_sed_and_obj_data.nc"
)
ds._repr_html_()

dataset = xr.open_dataset(r"C:\data\Pro_117\trim-medium-sand.nc")


h = np.array([10, 9.8, 9.7, 9.4, 9.6, 9.45])
displayed_mean = np.array([200, 250, 366.7, 266.7, 316.6, 223.8])
expected_sed_input = np.array([300, 600, 200, np.nan, 100])


def calc_current_d50(
    bottom_depth: np.ndarray,
    subsidence: np.ndarray,
    mean_gs: np.ndarray,
    tlt: float = 0.2,
    time_axis: int = 0,
) -> np.ndarray:
    """
    Calculate the actual D50 of deposited sediment based on Delft3D DXX-values. DXX-values
    are D-numbers describing grain sizes in the transport layer, which is a mix of existing
    transport layer sediment and incoming sediment. This function reconstructs the latter.

    Parameters
    ----------
    bottom_depth : np.ndarray
        Array of bottom depths over time. This is the DPS parameter in D3D.
    subsidence : np.ndarray
        Array of subsidence values over time. This represents the vertical land movement.
    mean_gs : np.ndarray
        Array of mean grain sizes over time. This is the DXX parameter in D3D.
    tlt : float, optional
        Transport layer thickness, by default 0.2
    time_axis : int, optional
        Axis corresponding to time in the input arrays, by default 0

    Returns
    -------
    np.ndarray
        Calculated D50 of deposited sediment for each time step. Calculated D50 is nan if
        no bed level change or erosion has occurred.
    """
    # h_dep = height of deposited sediment (=bed level change corrected for subsidence)
    h_dep = -np.diff(bottom_depth, axis=time_axis) + subsidence[1:, ...]
    gs_now = mean_gs[1:]
    gs_prev = mean_gs[:-1]

    # Calculate the grain size of incoming sediment based on the height of deposited
    # sediment and the mean grain sizes.
    gs_incoming = np.where(
        h_dep <= 1e-5,
        np.nan,
        gs_now * ((tlt + h_dep) / h_dep) - gs_prev * (tlt / h_dep),
    )

    # If the height of deposited sediment is less than or equal to the incoming grain
    # things dont make sense anymore, so set it to nan.
    gs_incoming = np.where(h_dep <= gs_incoming, np.nan, gs_incoming)

    return gs_incoming


calculated_sediment_input = calc_current_d50(h, np.zeros_like(h), displayed_mean)
print(f"Calculated: {calculated_sediment_input}")
print(f"Expected: {expected_sed_input}")


# Apply the calculation to every adjacent pair along the time axis (axis 0).
current_d50 = calc_current_d50(
    dataset["DPS"].values, dataset["SDU"].values, dataset["DXX04"].values
)
current_d50 = np.pad(current_d50, ((1, 0), (0, 0), (0, 0)), mode="edge")
dataset["d50"] = (("time", "y", "x"), current_d50)

# plt.imshow(current_d50[300, :, :], vmin=0.0001, vmax=0.0012)
plt.imshow(dataset["DXX04"].values[200, :, :], vmin=0.0001, vmax=0.0007)
plt.savefig("output.png")
plt.close()
plt.imshow(dataset["d50"].values[200, :, :], vmin=0.0001, vmax=0.0007)
plt.savefig("output_d50.png")
print(1)

difference = dataset["d50"][1, :, :].values - dataset["DXX04"][1, :, :].values
