from enum import Enum

import numpy as np


class ElementsBase:
    def __init__(self, code, color, label, description):
        self._code = code
        self._color = color
        self._label = label
        self._description = description

    @property
    def code(self):
        return self._code

    @property
    def color(self):
        return self._color

    @property
    def label(self):
        return self._label

    @property
    def description(self):
        return self._description


class SubEnv(ElementsBase, Enum):
    undefined = (0, "white", "N/A", "Undefined")
    deltatop = (1, "yellowgreen", "DT", "Generic delta top area")
    deltafront = (2, "paleturquoise", "DF", "Delta front")
    prodelta = (3, "mediumblue", "PD", "Prodelta")


class ArchEl(ElementsBase, Enum):
    undefined = (0, "white", "N/A", "Undefined")
    dtundef = (1, "yellowgreen", "DT", "Generic delta top area")
    dtbayfill = (2, "mediumseagreen", "BF", "Bay fill")
    dchannel = (3, "deepskyblue", "DC", "Distributary channels")
    tchannel = (4, "coral", "TC", "Tidal channel")
    mouthbar = (5, "orange", "MB", "Mouth bars")
    deltafront = (6, "paleturquoise", "DF", "Delta front")
    prodelta = (7, "mediumblue", "PD", "Prodelta")
    ushoreface = (8, "khaki", "US", "Upper shoreface")
    lshoreface = (9, "darkkhaki", "LS", "Lower shoreface")
    offshore = (10, "mediumblue", "OS", "Offshore")
    beachridge = (11, "gold", "BR", "Beach ridges")
    beach = (12, "yellow", "B", "Beaches")
    tinlet = (13, "blue", "TI", "Tidal inlets")
    tidalflat = (14, "thistle", "TF", "Tidal flats")
    backbarrier = (15, "slategray", "BB", "Back barriers")


ae_to_subenvironment = {
    0: SubEnv.undefined.code,
    1: SubEnv.deltatop.code,
    2: SubEnv.deltatop.code,
    3: SubEnv.deltatop.code,
    4: SubEnv.deltatop.code,
    5: SubEnv.deltatop.code,
    6: SubEnv.deltafront.code,
    7: SubEnv.prodelta.code,
    8: SubEnv.deltafront.code,
    9: SubEnv.prodelta.code,
    10: SubEnv.prodelta.code,
    11: SubEnv.deltatop.code,
    12: SubEnv.deltatop.code,
    13: SubEnv.deltatop.code,
    14: SubEnv.deltatop.code,
    15: SubEnv.deltatop.code,
}


class Classifier:
    def __init__(self, bounds: list | np.ndarray, labels: list | np.ndarray):
        """
        Class to create custom classifiers used for labelling values.

        Parameters
        ----------
        bounds : list | np.ndarray
            Array of bounding values for classes. e.g. [0, 1, 2, 3].
        labels : list | np.ndarray
            Associated labels. e.g. [label1, label2, label3].
        """
        self.bounds = np.array(bounds)
        self.labels = np.array(labels)

        if not len(self.bounds) - len(self.labels) == 1:
            raise ValueError(
                "Lenght of bounds array must be one position longer than labels array"
                + "e.g. bounds = [0, 1, 2, 3] and labels = [label1, label2, label3]."
            )

    @property
    def max_value(self):
        return self.bounds[-1]

    @property
    def min_value(self):
        return self.bounds[0]

    def classify(self, value: np.ndarray) -> np.ndarray:
        """
        Classify values to labels.

        Parameters
        ----------
        value : np.ndarray
            Array of values to be labelled.

        Returns
        -------
        np.ndarray
            Array of labelled data.

        Raises
        ------
        ValueError
            If a value was outside of the bounds range was queried.
        """
        value = np.array([value]).squeeze()
        if all(value < self.max_value) and all(value > self.min_value):
            return self.labels[np.digitize(value, self.bounds) - 1]
        else:
            return np.full(value.shape, np.nan, dtype=object)


def fraction_classifier(
    values: list | np.ndarray,
    return_bincount: bool = False,
    relative_bincount: bool = False,
) -> np.ndarray:
    """
    Classifier for sediment fractions. Labels and bounds are:

    s/c (0 - 63 mu)     : Silt/clay
    vf (63 - 125 mu)    : Very fine sand
    f (125 - 250 mu)    : Fine sand
    m (250 - 500 mu)    : Medium sand
    c (500 - 1000 mu)   : Coarse sand
    vc (1000 - 2000 mu) : Very coarse sand

    Parameters
    ----------
    values : list | np.ndarray
        Grain size values to classify into sediment classes.

    Returns
    -------
    np.ndarray
        Classified result.
    """
    values = values[np.isfinite(values)]
    fraction_labels = ["s/c", "vf", "f", "m", "c", "vc"]
    fraction_classes = Classifier(
        [-1, 0.063, 0.125, 0.25, 0.5, 1, 2], [0, 1, 2, 3, 4, 5]
    )
    classified = fraction_classes.classify(values)
    if return_bincount:
        present_labels = np.unique(classified)
        bincount = np.bincount(classified)
        if relative_bincount:
            bincount = bincount / bincount.sum()
        bincount = {fraction_labels[i]: bincount[i] for i in present_labels}
        return bincount
    else:
        classified = np.asarray(fraction_labels)[classified]
        return classified


def sorting_classifier(
    values: list | np.ndarray,
    return_bincount: bool = False,
    relative_bincount: bool = False,
) -> np.ndarray:
    """
    Classifier for the Folks (1968) sorting parameter. Labels and bounds are:

    Very well (0 - 0.35)
    Well (0.35 - 0.5)
    Moderately well (0.5 - 0.71)
    Moderate (0.71 - 1)
    Poor (1 - 2)
    Very poor (2 - 4)
    Extremely poor (> 4)

    Parameters
    ----------
    values : list | np.ndarray
        Folks sorting values to classify into sorting classes.

    Returns
    -------
    np.ndarray
        Classified result.
    """
    values = values[np.isfinite(values)]
    sorting_labels = [
        "Very well",
        "Well",
        "Moderately well",
        "Moderate",
        "Poor",
        "Very poor",
        "Extremely poor",
    ]
    sorting_classes = Classifier(
        [-1, 0.35, 0.5, 0.71, 1, 2, 4, 999], [0, 1, 2, 3, 4, 5, 6]
    )
    classified = sorting_classes.classify(values)
    if return_bincount:
        present_classes = np.unique(classified)
        bincount = np.bincount(classified)
        if relative_bincount:
            bincount = bincount / bincount.sum()
        bincount = {sorting_labels[c]: bincount[c] for c in present_classes}
        return bincount
    else:
        classified = np.asarray(sorting_labels)[classified]
        return classified
