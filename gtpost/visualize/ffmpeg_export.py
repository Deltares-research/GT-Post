import subprocess
from pathlib import Path

FFMPEG_EXE = (
    r"c:\Users\onselen\Downloads\ffmpeg-n9.0-latest-win64-gpl-9.0\bin\ffmpeg.exe"
)
FOLDER = r"c:\data\Delft3DFM_local\BH_041\postprocess"


def find_unique_files(folder: str | Path, suffix: str = ".png") -> list[str]:
    """Return unique filename patterns, with the numeric field replaced by `fmt`.

    E.g. frame_0001.png and frame_0002.png both give "frame_%04d.png".
    """
    unique_filenames = []
    for file in Path(folder).iterdir():
        if file.suffix != suffix:
            continue
        filename_base = "_".join(str(file).split("_")[:-1])
        if filename_base not in unique_filenames:
            unique_filenames.append(filename_base)

    return unique_filenames


if __name__ == "__main__":
    unique_filenames = find_unique_files(FOLDER)
    for unique_filename in unique_filenames:
        subprocess.run(
            [
                FFMPEG_EXE,
                "-framerate",
                "18",
                "-i",
                str(Path(FOLDER) / (unique_filename + "_%04d.png")),
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-preset",
                "slow",
                "-pix_fmt",
                "yuv420p",
                str(Path(FOLDER) / (unique_filename + ".mp4")),
            ]
        )
