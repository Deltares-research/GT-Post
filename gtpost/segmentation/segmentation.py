import json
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


# Common and non-tuneable parameters shared by train() and tune(); loaded from JSON.
with open(Path(__file__).parent / "yolo_params.json", "r") as f:
    _yolo_params = json.load(f)

common_params = {
    **_yolo_params["common_params"],
    "device": _yolo_params["common_params"]["device"]
    if _yolo_params["common_params"]["device"] != "auto"
    else 0
    if CUDA_AVAILABLE
    else "cpu",
}

# Tuneable hyperparameters used by train(); tune() uses them for everything not in its
# search space. Default values were based on tuning.
hyperparams = _yolo_params["hyperparams"]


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

    hps = {
        k: v for k, v in hyperparams["default"].items() if k not in (search_space or {})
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
            **hps,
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
            patience=120,
            imgsz=3 * imgsz,  # Internal upscaling makes masks more accurate
            classes=[class_id] if per_class else None,
            name=f"train_{class_name}" if per_class else "train",
            **common_params,
            **hyperparams[class_name] if per_class else hyperparams["default"],
        )


if __name__ == "__main__":
    update_ultralytics_dirs()

    # tune(
    #     Path(__file__).parent.joinpath(
    #         r"training_dataset/images_for_masking/YOLODataset/dataset.yaml"
    #     ),
    #     282,
    #     search_space={
    #         "lr0": (1e-4, 1e-3),
    #         "lrf": (5e-3, 1e-2),
    #         "weight_decay": (0.0, 0.001),
    #         "momentum": (0.8, 0.97),
    #         "box": (5.0, 20.0),
    #         "cls": (1, 3.0),
    #         "dfl": (0.4, 12),
    #         "warmup_epochs": (0, 20),
    #         "warmup_momentum": (0.5, 0.97),
    #         "hsv_s": (0.2, 0.8),
    #         "hsv_v": (0.2, 0.8),
    #         "mosaic": (0.0, 1.0),
    #         "scale": (0.3, 1.0),
    #         "translate": (0.0, 0.5),
    #         "fliplr": (0.0, 0.6),
    #     },
    #     per_class=True,
    # )

    train(
        Path(__file__).parent.joinpath(
            r"training_dataset/images_for_masking/YOLODataset/dataset.yaml"
        ),
        282,
        per_class=True,
    )
