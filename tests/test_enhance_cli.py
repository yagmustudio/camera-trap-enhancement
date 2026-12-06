import cv2
import numpy as np
import pytest

import enhance
from src.enhancement import apply_clahe, enhance_color

DEFAULT_PARAMS = {"he": {}, "clahe": {"clip_limit": 2.0, "tile_grid": (8, 8)}, "gamma": {"gamma": 0.5}}


def write_images(folder, images):
    folder.mkdir(parents=True, exist_ok=True)
    for name, img in images.items():
        assert cv2.imwrite(str(folder / name), img)


def run(input_dir, output_dir, *args):
    return enhance.main(["--input-dir", str(input_dir), "--output-dir", str(output_dir), *args])


@pytest.fixture
def three_images(dark_image):
    return {"a.png": dark_image, "b.png": dark_image[::-1].copy(), "c.png": dark_image[:, ::-1].copy()}


@pytest.mark.parametrize("method", ["he", "clahe", "gamma"])
def test_writes_one_output_per_valid_input(tmp_path, three_images, capsys, method):
    write_images(tmp_path / "in", three_images)

    assert run(tmp_path / "in", tmp_path / "out", "--method", method) == 0

    outputs = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert outputs == [f"{stem}_{method}.png" for stem in ("a", "b", "c")]
    for name, img in three_images.items():
        written = cv2.imread(str(tmp_path / "out" / f"{name[:-4]}_{method}.png"), cv2.IMREAD_UNCHANGED)
        np.testing.assert_array_equal(written, enhance_color(img, method, **DEFAULT_PARAMS[method]))
    assert "Processed 3 image(s), skipped 0 file(s)" in capsys.readouterr().out


def test_unreadable_files_are_reported_and_skipped(tmp_path, three_images, capsys):
    write_images(tmp_path / "in", three_images)
    (tmp_path / "in" / "broken.jpg").write_text("this is not a JPEG")
    (tmp_path / "in" / "notes.txt").write_text("hello")

    assert run(tmp_path / "in", tmp_path / "out") == 0

    captured = capsys.readouterr()
    assert "Warning: skipping broken.jpg" in captured.err
    assert "Warning: skipping notes.txt" in captured.err
    assert "Processed 3 image(s), skipped 2 file(s)" in captured.out
    assert len(list((tmp_path / "out").iterdir())) == 3


def test_hidden_files_and_subfolders_are_ignored(tmp_path, dark_image, capsys):
    write_images(tmp_path / "in", {"a.png": dark_image})
    (tmp_path / "in" / ".DS_Store").write_bytes(b"\x00\x01")
    write_images(tmp_path / "in" / "nested", {"b.png": dark_image})

    assert run(tmp_path / "in", tmp_path / "out") == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    assert "Processed 1 image(s), skipped 0 file(s)" in captured.out
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["a_he.png"]


def test_same_stem_is_not_overwritten(tmp_path, dark_image, capsys):
    write_images(tmp_path / "in", {"a.jpg": dark_image, "a.png": dark_image[::-1].copy()})

    assert run(tmp_path / "in", tmp_path / "out") == 0

    captured = capsys.readouterr()
    assert "Warning: skipping a.png: output a_he.png is already used by a.jpg" in captured.err
    assert "Processed 1 image(s), skipped 1 file(s)" in captured.out
    written = cv2.imread(str(tmp_path / "out" / "a_he.png"), cv2.IMREAD_UNCHANGED)
    jpeg = cv2.imread(str(tmp_path / "in" / "a.jpg"), cv2.IMREAD_GRAYSCALE)
    np.testing.assert_array_equal(written, enhance_color(jpeg, "he"))


def test_color_option_keeps_colors(tmp_path, dark_color_image):
    write_images(tmp_path / "in", {"color.png": dark_color_image})

    assert run(tmp_path / "in", tmp_path / "color_out", "--color") == 0
    assert run(tmp_path / "in", tmp_path / "gray_out") == 0

    color = cv2.imread(str(tmp_path / "color_out" / "color_he.png"), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(color, enhance_color(dark_color_image, "he"))
    gray = cv2.imread(str(tmp_path / "gray_out" / "color_he.png"), cv2.IMREAD_UNCHANGED)
    assert gray.ndim == 2


def test_method_parameters_are_used(tmp_path, dark_image):
    write_images(tmp_path / "in", {"a.png": dark_image})

    assert run(tmp_path / "in", tmp_path / "out", "--method", "clahe",
               "--clip-limit", "4", "--tile-grid", "2", "3") == 0

    written = cv2.imread(str(tmp_path / "out" / "a_clahe.png"), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(written, apply_clahe(dark_image, clip_limit=4.0, tile_grid=(2, 3)))


def test_output_folder_is_created_with_parents(tmp_path, dark_image):
    write_images(tmp_path / "in", {"a.png": dark_image})
    assert run(tmp_path / "in", tmp_path / "deep" / "er" / "out") == 0
    assert (tmp_path / "deep" / "er" / "out" / "a_he.png").is_file()


@pytest.mark.parametrize("args", [
    ["--method", "clahe", "--clip-limit", "0"],
    ["--method", "clahe", "--clip-limit", "nan"],
    ["--method", "clahe", "--tile-grid", "0", "8"],
    ["--method", "gamma", "--gamma", "0"],
    ["--method", "gamma", "--gamma", "-1"],
    ["--method", "he", "--gamma", "inf"],
])
def test_invalid_parameters_exit_before_any_output(tmp_path, three_images, capsys, args):
    write_images(tmp_path / "in", three_images)

    assert run(tmp_path / "in", tmp_path / "out", *args) == 1

    captured = capsys.readouterr()
    assert captured.err.startswith("Error: ")
    assert "Warning" not in captured.err
    assert not (tmp_path / "out").exists()


def test_missing_input_folder_exits_with_error(tmp_path, capsys):
    assert run(tmp_path / "missing", tmp_path / "out") == 1
    assert "Error: Input directory not found" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_input_that_is_a_file_exits_with_error(tmp_path, dark_image, capsys):
    write_images(tmp_path, {"a.png": dark_image})
    assert run(tmp_path / "a.png", tmp_path / "out") == 1
    assert "Error:" in capsys.readouterr().err


def test_output_folder_equal_to_input_folder_is_rejected(tmp_path, three_images, capsys):
    write_images(tmp_path / "in", three_images)
    before = sorted(p.name for p in (tmp_path / "in").iterdir())

    assert run(tmp_path / "in", tmp_path / "in" / ".." / "in") == 1

    assert "must differ" in capsys.readouterr().err
    assert sorted(p.name for p in (tmp_path / "in").iterdir()) == before


def test_output_path_that_is_a_file_is_rejected(tmp_path, three_images, capsys):
    write_images(tmp_path / "in", three_images)
    (tmp_path / "out").write_text("a file")
    assert run(tmp_path / "in", tmp_path / "out") == 1
    assert "not a directory" in capsys.readouterr().err


def test_folder_without_readable_images_exits_with_error(tmp_path, capsys):
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "broken.jpg").write_text("this is not a JPEG")

    assert run(tmp_path / "in", tmp_path / "out") == 1

    captured = capsys.readouterr()
    assert "Warning: skipping broken.jpg" in captured.err
    assert "Error: no readable images" in captured.err
    assert not (tmp_path / "out").exists()
