import subprocess
from pathlib import Path

if __name__ == "__main__":
    # Run labelme2yolo in the command line to convert to a YOLO dataset
    subprocess.run(
        [
            "labelme2yolo",
            "--json_dir",
            str(Path(__file__).parent.joinpath("training_dataset/images_for_masking")),
            "--output_format",
            "polygon",
        ],
        check=True,
    )
