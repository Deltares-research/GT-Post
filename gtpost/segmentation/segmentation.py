from pathlib import Path, WindowsPath

import yaml
from ultralytics import YOLO

from gtpost.segmentation.segmentation_utils import update_ultralytics_dirs

default_yolo_model = Path(__file__).parent.joinpath(
    "pretrained_yolo_models/yolo26l-seg.pt"
)


def tune():
    pass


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
        results = model.train(
            data=yolo_dataset,
            epochs=500,
            imgsz=imgsz,
            device="cpu",
            classes=[class_id] if per_class else None,
            name=f"train_{class_name}" if per_class else "train",
            lr0=0.00659,
            lrf=0.01089,
            momentum=0.82058,
            weight_decay=0.00062,
            warmup_epochs=4.07926,
            warmup_momentum=0.71553,
            box=6.19376,
            cls=0.57219,
            dfl=2.23532,
            hsv_h=0.01087,
            hsv_s=0.3918,
            hsv_v=0.45941,
            degrees=0.0,
            translate=0.08485,
            scale=0.52358,
            shear=0.0,
            perspective=0.0,
            flipud=0.2,
            fliplr=0.45541,
            bgr=0.0,
            mosaic=0.97736,
            mixup=0.4,
            cutmix=0.0,
            copy_paste=0.0,
            patience=50,
        )
    return results


if __name__ == "__main__":
    update_ultralytics_dirs()
    results = train(
        Path(__file__).parent.joinpath(
            r"training_dataset\images_for_masking\YOLODataset\dataset.yaml"
        ),
        282,
        per_class=True,
    )
