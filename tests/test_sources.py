from sources import expand_sources


def make_videos(folder, names):
    for name in names:
        (folder / name).write_bytes(b"")


def test_webcam_index():
    assert expand_sources(["0"]) == [0]


def test_star_pattern(tmp_path):
    make_videos(tmp_path, ["video2.mp4", "video1.mp4"])
    assert expand_sources([str(tmp_path / "*.mp4")]) == [str(tmp_path / "video1.mp4"), str(tmp_path / "video2.mp4")]


def test_bracket_pattern(tmp_path):
    make_videos(tmp_path, ["video1.mp4", "video2.mp4", "video3.mp4"])
    assert expand_sources([str(tmp_path / "video[2-3].mp4")]) == [str(tmp_path / "video2.mp4"), str(tmp_path / "video3.mp4")]


def test_folder_keeps_only_videos(tmp_path):
    make_videos(tmp_path, ["b.mp4", "a.mov", "notes.txt"])
    assert expand_sources([str(tmp_path)]) == [str(tmp_path / "a.mov"), str(tmp_path / "b.mp4")]


def test_plain_file_and_pattern_in_order(tmp_path):
    make_videos(tmp_path, ["demo.mp4", "video2.mp4"])
    demo = str(tmp_path / "demo.mp4")
    assert expand_sources([demo, str(tmp_path / "video[2-6].mp4")]) == [demo, str(tmp_path / "video2.mp4")]
