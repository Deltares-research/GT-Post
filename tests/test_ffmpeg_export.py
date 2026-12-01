from gtpost.visualize.ffmpeg_export import find_unique_files


def test_find_unique_files(tmp_path):
    for name in ["frame_0001.png", "frame_0002.png", "other_0001.png", "skip.txt"]:
        (tmp_path / name).touch()
    assert find_unique_files(tmp_path) == ["frame_%04d.png", "other_%04d.png"]
