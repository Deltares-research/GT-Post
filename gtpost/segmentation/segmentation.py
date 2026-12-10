from pathlib import Path, WindowsPath

import torch
import ultralytics
import yaml
from ultralytics import YOLO

from gtpost.segmentation.segmentation_utils import update_ultralytics_dirs

default_yolo_model = Path(__file__).parent.joinpath(
    "pretrained_yolo_models/yolo26l-seg.pt"
)

CUDA_AVAILABLE = torch.cuda.is_available()

# Common and non-tuneable parameters shared by train() and tune().
common_params = dict(
    batch=8,
    workers=2,  # Workers for data loading, is low because our image dataset is quite small
    cache=True,  # Cache dataset in RAM for faster access, suitable for small datasets
    optimizer="AdamW",
    device=0 if CUDA_AVAILABLE else "cpu",
    cos_lr=True,
    hsv_h=0.0,
    degrees=0.0,  # No rotation applied to the images, makes no sense in our case
    shear=0.0,  # No shear transformation applied to the images, makes no sense in our case
    perspective=0.0,  # No perspective transformation applied to the images, makes no sense in our case
    flipud=0,  # We never vertically flip our output images, so do not make the model robust for this transformation
    bgr=0.0,  # Don't shuffle bgr channels, keeps the color order consistent
    mask_ratio=2,  # Lower than default downsampling to keep more detail in the masks
    mixup=0.0,  # Mixup augmentation probability, creates unrealistic deltas so never use this!
    cutmix=0.0,  # Cutmix augmentation probability, creates unrealistic deltas so never use this!
    copy_paste=0.0,  # Copy-paste augmentation probability, creates unrealistic deltas so never use this!
)

# Tuneable hyperparameters used by train(); tune() uses them for everything not in its
# search space. Default values were based on tuning.
default_hyperparams = dict(
    lr0=0.00026,
    lrf=0.001,
    momentum=0.839,
    weight_decay=0.0,
    warmup_epochs=0,
    warmup_momentum=0.97,
    box=13.2,
    cls=2,
    cls_pw=0.0,
    dfl=8.87,
    hsv_s=0.58,
    hsv_v=0.58,  # Use only this color space augmentation (hue and saturation (hsv_h, hsv_s) distort the depth to color scale)
    translate=0.0,  # Apply small translations to the images to simulate slight shifts in architectural elements
    scale=0.5,  # Adjust the scale of images to get some variability in architectural element sizes
    fliplr=0.4,  # Flipping horizontally is useful, for example if wave-induced longshore drift goes the opposite direction in a model scenario
    mosaic=0.8,  # Apply mosaic augmentation with a probability of 0.2
    close_mosaic=50,  # Iterations before max epochs to stop mosaic augmentation, although this point is probably never reached.
)


def tune(
    yolo_dataset: str | WindowsPath,
    imgsz: int,
    pretrained_yolo_model: str | WindowsPath = default_yolo_model,
    per_class: bool = False,
    search_space: dict[str, tuple[float, float]] | None = None,
    iterations: int = 200,
    epochs: int = 120,
):
    """
    Tune hyperparameters with the Ultralytics genetic algorithm. Only searches
    hyperparameters: copy the best values (best_hyperparameters.yaml in the run
    directory) into default_hyperparams / train().

    Parameters
    ----------
    yolo_dataset : str | WindowsPath
        Path to YOLO dataset.yaml file
    imgsz : int
        Input image size
    pretrained_yolo_model : str | WindowsPath, optional
        Path to pre-trained YOLO model (.pt file), by default yolo26l-seg.pt is used.
    per_class : bool, optional
        Whether to tune per class, by default False.
    search_space : dict[str, tuple[float, float]], optional
        Hyperparameters to tune as {name: (min, max)}, e.g. {"lr0": (1e-4, 1e-2)}.
        By default the Ultralytics default search space is used. Parameters in
        common_params cannot be tuned.
    iterations : int, optional
        Number of tuning iterations, by default 200.
    epochs : int, optional
        Number of epochs per iteration, by default 120.

    Returns
    -------
    dict | None
        Tuning results per class name if per_class, otherwise the tuning results.
    """
    if search_space is not None:
        forbidden = set(search_space) & set(common_params)
        if forbidden:
            raise ValueError(f"These parameters may not be tuned: {sorted(forbidden)}")

    # Load class information if tuning per class
    if per_class:
        with open(yolo_dataset, "r") as f:
            data = yaml.safe_load(f)
        classes = [int(k) for k in data["names"].keys()]
        class_names = list(data["names"].values())

    hyperparams = {
        k: v for k, v in default_hyperparams.items() if k not in (search_space or {})
    }

    model = YOLO(pretrained_yolo_model)
    for class_name, class_id in (
        zip(class_names, classes) if per_class else [(None, None)]
    ):
        model.tune(
            data=yolo_dataset,
            epochs=epochs,
            iterations=iterations,
            space=search_space,
            plots=False,
            save=False,
            val=False,
            patience=30,
            imgsz=imgsz,
            classes=[class_id] if per_class else None,
            name=f"tune_{class_name}" if per_class else "tune",
            **common_params,
            **hyperparams,
        )


def train(
    yolo_dataset: str | WindowsPath,
    imgsz: int,
    pretrained_yolo_model: str | WindowsPath = default_yolo_model,
    per_class: bool = False,
):
    """
    Main function to train a model

    Parameters
    ----------
    yolo_dataset : str | WindowsPath
        Path to YOLO dataset.yaml file
    imgsz : int
        Input image size
    pretrained_yolo_model : str | WindowsPath, optional
        Path to pre-trained YOLO model (.pt file), by default yolo26l-seg.pt is used.
    per_class : bool, optional
        Whether to train per class, by default False.

    Returns
    -------
    dict
        Training results
    """
    # Load class information if training per class
    if per_class:
        with open(yolo_dataset, "r") as f:
            data = yaml.safe_load(f)
        classes = [int(k) for k in data["names"].keys()]
        class_names = list(data["names"].values())

    # Start training
    model = YOLO(pretrained_yolo_model)
    for class_name, class_id in (
        zip(class_names, classes) if per_class else [(None, None)]
    ):
        model.train(
            data=yolo_dataset,
            epochs=800,
            patience=100,
            imgsz=3 * imgsz,  # Internal upscaling makes masks more accurate
            classes=[class_id] if per_class else None,
            name=f"train_{class_name}" if per_class else "train",
            **common_params,
            **default_hyperparams,
        )


if __name__ == "__main__":
    update_ultralytics_dirs()

    tune(
        Path(__file__).parent.joinpath(
            r"training_dataset/images_for_masking/YOLODataset/dataset.yaml"
        ),
        282,
        search_space={
            "lr0": (1e-4, 1e-3),
            "lrf": (5e-3, 1e-2),
            "weight_decay": (0.0, 0.001),
            "momentum": (0.8, 0.97),
            "box": (5.0, 20.0),
            "cls": (1, 3.0),
            "dfl": (0.4, 12),
            "warmup_epochs": (0, 20),
            "warmup_momentum": (0.5, 0.97),
            "hsv_s": (0.2, 0.8),
            "hsv_v": (0.2, 0.8),
            "mosaic": (0.0, 1.0),
            "scale": (0.3, 1.0),
            "translate": (0.0, 0.5),
            "fliplr": (0.0, 0.6),
        },
        per_class=True,
    )

    # train(
    #     Path(__file__).parent.joinpath(
    #         r"training_dataset/images_for_masking/YOLODataset/dataset.yaml"
    #     ),
    #     282,
    #     per_class=False,
    # )

    # train(
    #     Path(__file__).parent.joinpath(
    #         r"training_dataset/images_for_masking/YOLODataset/dataset.yaml"
    #     ),
    #     282,
    #     per_class=True,
    # )
