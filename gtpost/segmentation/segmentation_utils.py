from pathlib import Path
from typing import List

import numpy as np
from ultralytics import settings

from gtpost.segmentation.prediction_parameters import PredictionParams


def update_ultralytics_dirs():
    settings.update(
        {
            "datasets_dir": str(
                Path(__file__).parent.joinpath(r"training_dataset/images_for_masking")
            ),
            "weights_dir": str(Path(__file__).parent.joinpath(r"trained_yolo_models")),
            "runs_dir": str(Path(__file__).parent.joinpath(r"runs")),
        }
    )


def predict_units(
    images: list[str],
    prediction_parameters: list[PredictionParams],
    imgsz: int,
):
    """
    Generates a final segmentation mask by predicting and combining masks
    from multiple instance segmentation models and parameters.

    Parameters
    ----------
    images : list[str]
        A list of file paths to the input images to be processed.
    prediction_parameters : list[PredictionParams]
        A list of PredictionParams objects, each containing a trained model
        and associated parameters for prediction.
    imgsz : int
        The size to which the input images should be resized for prediction.

    Returns
    -------
    numpy.ndarray
        A 3D array representing the final combined segmentation mask. The
        array dimensions correspond to the number of images and their
        corrected spatial dimensions.

    Notes
    -----
    - The function uses the ultralytics YOLO `predict` method of the trained models to
      generate masks for each image.
    - Masks are combined by stacking and flipping them, followed by taking
      the maximum value along the stacking axis.
    - Corrections are applied to align the final masks such that they correctly fit the
      Delft3D model grid.
    """
    mask_arrays = []
    for pp in prediction_parameters:
        results = pp.trained_model.predict(
            images,
            save=True,
            imgsz=3 * imgsz,
            iou=1.0,
            conf=pp.min_confidence,
            max_det=pp.max_instances,
            visualize=True,
            show_conf=True,
            show_boxes=False,
            line_width=1,
            show_labels=True,
            retina_masks=True,
            augment=True,
            agnostic_nms=False,
            device="cpu",
            name=pp.string_code,
        )
        mask_array = np.zeros(
            [len(results)] + list(results[0].orig_shape), dtype=np.uint8
        )
        for i, result in enumerate(results):
            if result.masks is not None:
                array = result.masks.data.max(axis=0).values
                mask_array[i, :, :][array == 1] = pp.encoding
        mask_arrays.append(mask_array)
    stacked_arrays = np.stack(mask_arrays)
    result = np.flip(stacked_arrays, axis=0)
    final_array = np.max(result, axis=0)
    x_idx_correction = final_array.shape[1] - results[0].orig_img.shape[0]
    y_idx_correction = final_array.shape[2] - results[0].orig_img.shape[1]
    return final_array[
        :,
        int(x_idx_correction / 2) : results[0].orig_img.shape[0]
        + int(x_idx_correction / 2),
        y_idx_correction:,
    ]


def arrays_to_8bit_rgb(
    variables: List[np.ndarray],
    left_values: List[float],
    right_values: List[float],
    center_values: List[float],
    log_strength: list[float],
    adjusted_normalized_center: bool = False,
) -> np.ndarray:
    """
    Convert a list of arrays into an 8-bit RGB image by normalizing each array
    to the range [0, 255] based on provided minimum and maximum values.
    Optionally, apply logarithmic normalization if log_norm is True.

    Parameters
    ----------
    variables : List[np.ndarray]
        A list of 2D arrays representing the input variables to be normalized.
    left_values : List[float]
        A list of left values for normalization, one for each variable.
    right_values : List[float]
        A list of right values for normalization, one for each variable.
    center_values : List[float]
        A list of center values for normalization, one for each variable.
    log_strength : list[float]
        A list of logarithmic strengths for normalization, one for each variable.
    adjusted_normalized_center : bool, optional
        Whether to adjust the normalized center, by default False.

    Returns
    -------
    np.ndarray
        A 3D array representing the RGB image, where each channel corresponds
        to a normalized input variable.

    Notes
    -----
    - The input variables must be 2D arrays of the same shape.
    - The number of variables, min_values, and max_values must match.
    - Values outside the specified range are clipped to the range [min_value, max_value].
    - If log_norm is True, the normalization is applied in the logarithmic scale.
    """
    normalized_variables = []
    for variable, left_value, right_value, center_value, log_k in zip(
        variables, left_values, right_values, center_values, log_strength
    ):
        variable_normalized = centered_log_normalization(
            array=variable,
            left_value=left_value,
            right_value=right_value,
            center=center_value,
            k=log_k,
            adjusted_normalized_center=adjusted_normalized_center,
        )
        normalized_variables.append(variable_normalized.astype(np.uint8))
    rgb_image = np.stack(normalized_variables, axis=2)
    return rgb_image


def centered_log_normalization(
    array: np.ndarray,
    left_value: int | float,
    right_value: int | float,
    center: int | float = 0.0,
    k: float = 1.0,
    adjusted_normalized_center: bool = False,
) -> np.ndarray:
    """
    Apply centered logarithmic normalization to an array.

    Parameters
    ----------
    array : np.ndarray
        The input array to be normalized.
    left_value : int | float
        The minimum value for clipping.
    right_value : int | float
        The maximum value for clipping.
    center : int | float, optional
        The center value around which the normalization is applied, by default 0.0.
    k : float, optional
        The scaling factor for the logarithmic normalization, by default 1.0. Higher
        values increase the effect of the logarithmic scaling.
    adjusted_normalized_center : bool, optional
        Whether to adjust the normalized center. For example when you scale data between
        2 and -8 with a center value of 0, the range between 2 and 0 will be mapped to
        integers between 0 and 51, whereas the range between 0 and -8 will be mapped to
        integers between 52 and 255 instead of mapping symmetrically (0-127, 128-255),
        by default False.

    Returns
    -------
    np.ndarray
        The normalized array.
    """
    array = array.copy()
    array = np.clip(array, left_value, right_value)
    d = array - center
    left_side_mask = d < 0
    right_side_mask = d >= 0
    left_range = np.abs(np.nanmin(d))
    right_range = np.abs(np.nanmax(d))

    scaled = np.where(
        d >= 0,
        d / right_range if right_range > 0 else 0,
        d / left_range if left_range > 0 else 0,
    )

    transformed = np.zeros_like(array, dtype=np.float32)

    log_normalized_right = np.log1p(k * scaled[right_side_mask]) / np.log1p(k)
    log_normalized_left = np.log1p(k * -scaled[left_side_mask]) / np.log1p(k)

    if adjusted_normalized_center:
        rng_left = 255 - np.floor(
            255 * ((right_value - center) / (right_value - left_value))
        )
        rng_right = 255 - rng_left
    else:
        rng_right, rng_left = 127, 128

    transformed[right_side_mask] = np.round(
        rng_left + (log_normalized_right * rng_right)
    )
    transformed[left_side_mask] = np.round(rng_left - (log_normalized_left * rng_left))

    return transformed.astype(np.uint8)


def merge_arrays_in_order(list_of_arrays: list[np.ndarray]) -> np.ndarray:
    """
    Merge a list of arrays in order, prioritizing non-zero values from later arrays.
    This is used to combine segmentation masks in order. (e.g. a channel detection
    overwrites a deltya top detection etc.)

    Parameters
    ----------
    list_of_arrays : list of numpy.ndarray
        A list of 2D or 3D arrays of the same shape. Each array is merged in order,
        with non-zero values from later arrays overwriting values in earlier arrays.

    Returns
    -------
    numpy.ndarray
        A single array of the same shape as the input arrays, where non-zero values
        from later arrays in the list overwrite values in earlier arrays.

    Examples
    --------
    >>> import numpy as np
    >>> arr1 = np.array([[1, 0], [0, 2]])
    >>> arr2 = np.array([[0, 3], [4, 0]])
    >>> arr3 = np.array([[0, 0], [5, 0]])
    >>> merge_arrays_in_order([arr1, arr2, arr3])
    array([[1, 3],
           [5, 2]])
    """

    result = list_of_arrays[0].copy()
    for next_layer in list_of_arrays[1:]:
        result[next_layer != 0] = next_layer[next_layer != 0]
    return result


def export_image():
    pass
