import numpy as np

from gtpost.analyze import classifications


def get_stats_per_archel(
    archels: np.ndarray,
    preserved_thickness: np.ndarray,
    d50: np.ndarray,
    fractions: np.ndarray,
    sorting: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Derive statistics per architectural element

    Parameters
    ----------
    archels : np.ndarray
        Architectural elements
    preserved_thickness : np.ndarray
        Calculated preserved thickness
    d50 : np.ndarray
        Sediment d50
    fractions : np.ndarray
        Sand fraction array
    sorting : np.ndarray
        Sorting array

    Returns
    -------
    float, np.ndarray, np.ndarray, np.ndarray, np.ndarray
        Total delta volume (float)
        Volume per AE (np.ndarray)
        Weighted average d50 per AE (np.ndarray)
        Weighted average sand fraction per AE (np.ndarray)
        Weighted average sorting per AE (np.ndarray)
    """
    statistics = {}
    total_volume = np.sum(preserved_thickness)
    for ae_label, ae_code in [(ae.label, ae.code) for ae in classifications.ArchEl]:
        idxs = ((preserved_thickness > 0) & (archels == ae_code)).ravel()
        statistics[ae_label] = {}
        preserved_thickness_sel = preserved_thickness.ravel()[idxs]
        if len(preserved_thickness_sel) != 0:
            statistics[ae_label]["volume"] = np.sum(preserved_thickness_sel)
            statistics[ae_label]["volume_fraction"] = (
                statistics[ae_label]["volume"] / total_volume
            )
            d50_sel = d50.ravel()[idxs]
            statistics[ae_label]["average_d50"] = np.average(
                d50_sel, weights=preserved_thickness_sel
            )
            statistics[ae_label]["d50_distribution"] = (
                classifications.fraction_classifier(
                    d50_sel, return_bincount=True, relative_bincount=True
                ),
            )
            sorting_sel = sorting.ravel()[idxs]
            statistics[ae_label]["average_sorting"] = np.nanmean(sorting_sel)
            statistics[ae_label]["sorting_distribution"] = (
                classifications.sorting_classifier(
                    sorting_sel, return_bincount=True, relative_bincount=True
                )
            )

        else:
            statistics[ae_label]["volume"] = 0
            statistics[ae_label]["volume_fraction"] = 0
            statistics[ae_label]["average_d50"] = 0
            statistics[ae_label]["average_sorting"] = 0

    return statistics


def get_diameter_distributions(
    archels: np.array,
    preserved_thickness: np.ndarray,
    d50: np.ndarray,
) -> tuple[list, list]:
    """
    Get distribution of grain size classes per architectural element

    Parameters
    ----------
    archels : np.ndarray
        Architectural elements
    preserved_thickness : np.ndarray
        Preserved thickness of the deposits
    d50 : np.ndarray
        Grain size data

    Returns
    -------
    dict[str, np.ndarray], dict[str, np.ndarray]
        Distribution of grain size classes
        Weights (for weighted histograms)

        Keys are the labels of the architectural elements and "total" for the overall distribution.
    """
    d50_distributions = {}
    d50_distribution_weights = {}
    for ae_label, ae_code in [(ae.label, ae.code) for ae in classifications.ArchEl]:
        idxs = ((preserved_thickness > 0) & (archels == ae_code)).ravel()
        d50_distr = d50.ravel()[idxs]
        d50_distr_weights = preserved_thickness.ravel()[idxs]
        d50_distributions[ae_label] = d50_distr
        d50_distribution_weights[ae_label] = d50_distr_weights

    idxs_total = (preserved_thickness > 0).ravel()
    d50_total = d50.ravel()[idxs_total]
    d50_total_weights = preserved_thickness.ravel()[idxs_total]
    d50_distributions["total"] = d50_total
    d50_distribution_weights["total"] = d50_total_weights

    return d50_distributions, d50_distribution_weights


def volume_stats(volumes: np.array) -> tuple[np.array, np.array]:
    total_deposited_volume = np.sum(volumes)
    volume_percentages = (volumes / total_deposited_volume) * 100
    return total_deposited_volume, volume_percentages
