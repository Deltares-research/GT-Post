import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

if __name__ == "__main__":
    ds = xr.open_dataset(
        r"c:\data\Delft3DFM_local\BH_041\postprocess\BH_041 - medium-sand_sed_and_obj_data.nc"
    )

    new_array = np.zeros_like(ds["deposit_height"])
    for t in range(ds["time"].size - 1):
        cut_index = (
            np.cumsum(ds["deposit_height"][: t + 1, :, :].values[::-1], axis=0) > 0.1
        )
        mask = np.tile((np.sum(cut_index, axis=0) == 0), (cut_index.shape[0], 1, 1))
        cut_index = (t - 1) - np.argmax(cut_index, axis=0)

        time_index = np.arange(t + 1)[:, None, None]
        time_mask = time_index > cut_index
        diameter_first_meter = ds["diameter"][: t + 1, :, :].where(
            time_mask & (ds["deposit_height"][: t + 1, :, :] > 0)
        )
        diameter_average = diameter_first_meter.where(
            (diameter_first_meter != 0) & diameter_first_meter.notnull() & ~mask
        ).mean(dim=diameter_first_meter.dims[0])
        new_array[t + 1, :, :] = diameter_average

        plt.imshow(diameter_average, vmin=0, vmax=1)
        plt.colorbar()
        plt.savefig(f"test_out/test_{t + 1}.png")
        plt.close()
