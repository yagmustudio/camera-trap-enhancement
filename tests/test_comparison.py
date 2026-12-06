import csv

import cv2
import numpy as np
import pytest

from scripts import compare_methods
from src.comparison import (COMPARED_METHODS, MetricRow, compare_image, compare_images, method_averages,
                            write_csv, write_markdown)
from src.enhancement import enhance_color
from src.metrics import compute_metrics

PARAMS = {"he": {}, "clahe": {"clip_limit": 2.0, "tile_grid": (8, 8)}, "gamma": {"gamma": 0.5}}


def test_compare_image_has_one_row_per_method(dark_image):
    rows = compare_image("night.png", dark_image, PARAMS)

    assert [row.method for row in rows] == list(COMPARED_METHODS)
    assert all(row.image == "night.png" and row.image_count == 1 for row in rows)
    expected = {"original": dark_image, **{m: enhance_color(dark_image, m, **PARAMS[m]) for m in PARAMS}}
    for row in rows:
        m = compute_metrics(expected[row.method])
        assert (row.mean, row.std, row.entropy) == (m["mean"], m["std"], m["entropy"])


def test_color_images_are_measured_on_luminance(dark_color_image):
    original = compare_image("c.png", dark_color_image, PARAMS)[0]
    y = cv2.cvtColor(dark_color_image, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    assert original.mean == pytest.approx(y.mean())
    assert original.std == pytest.approx(y.std())


def test_compare_images_has_one_row_per_image_and_method_sorted(dark_image):
    images = [("c.png", dark_image), ("a.png", dark_image[::-1].copy()), ("b.png", dark_image.T.copy())]
    rows = compare_images(iter(images), PARAMS)

    assert len(rows) == len(images) * len(COMPARED_METHODS)
    pairs = [(row.image, row.method) for row in rows]
    assert len(set(pairs)) == len(pairs)
    assert pairs == [(name, method) for name in ("a.png", "b.png", "c.png") for method in COMPARED_METHODS]


def make_rows():
    """Two images with hand-picked metric values."""
    values = {"x.png": (10.0, 1.0, 2.0), "y.png": (30.0, 3.0, 5.0)}
    return [MetricRow(image, method, mean + offset, std + offset, entropy)
            for image, (mean, std, entropy) in values.items()
            for offset, method in enumerate(COMPARED_METHODS)]


def test_method_averages_are_per_method_means():
    averages = method_averages(make_rows())

    assert [row.method for row in averages] == list(COMPARED_METHODS)
    for offset, row in enumerate(averages):
        assert row.image == "all"
        assert row.image_count == 2
        assert row.mean == pytest.approx(20.0 + offset)
        assert row.std == pytest.approx(2.0 + offset)
        assert row.entropy == pytest.approx(3.5)


def test_method_averages_of_real_comparison(dark_image):
    rows = compare_images([("a.png", dark_image), ("b.png", np.full((20, 30), 50, np.uint8))], PARAMS)
    he = method_averages(rows)[1]
    he_a = compute_metrics(enhance_color(dark_image, "he"))
    # A constant image is unchanged by global HE: mean 50, std 0, entropy 0.
    assert he.mean == pytest.approx((he_a["mean"] + 50.0) / 2)
    assert he.std == pytest.approx(he_a["std"] / 2)
    assert he.entropy == pytest.approx(he_a["entropy"] / 2)


def test_method_averages_of_nothing_is_an_error():
    with pytest.raises(ValueError, match="empty"):
        method_averages([])


def test_csv_has_image_rows_and_separate_average_rows(tmp_path):
    rows = make_rows()
    path = tmp_path / "report" / "comparison.csv"
    write_csv(rows, method_averages(rows), path)

    with open(path, newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    image_rows = [r for r in records if r["row_type"] == "image"]
    average_rows = [r for r in records if r["row_type"] == "average"]
    assert len(image_rows) == 2 * len(COMPARED_METHODS)
    assert len({(r["image"], r["method"]) for r in image_rows}) == len(image_rows)
    assert [r["method"] for r in average_rows] == list(COMPARED_METHODS)
    assert len(records) == len(image_rows) + len(average_rows)
    assert image_rows[1] == {"row_type": "image", "image": "x.png", "method": "he", "images": "1",
                             "mean": "11.000", "std": "2.000", "entropy": "2.000"}
    assert average_rows[0]["mean"] == "20.000" and average_rows[0]["images"] == "2"


def test_markdown_has_average_and_per_image_tables(tmp_path):
    rows = make_rows()
    path = tmp_path / "comparison.md"
    write_markdown(rows, method_averages(rows), path, ["Input: test"])

    text = path.read_text(encoding="utf-8")
    averages_part, per_image_part = text.split("## Per image")
    assert "Input: test" in averages_part
    assert "| clahe | 2 | 22.000 | 4.000 | 3.500 |" in averages_part
    table_rows = [line for line in per_image_part.splitlines() if line.startswith("| `")]
    assert len(table_rows) == 2 * len(COMPARED_METHODS)
    assert "| `y.png` | gamma | 33.000 | 6.000 | 5.000 |" in table_rows


# --- scripts/compare_methods.py ----------------------------------------------------

def run_script(input_dir, tmp_path, *args):
    return compare_methods.main(["--input-dir", str(input_dir), "--csv", str(tmp_path / "out.csv"),
                                 "--markdown", str(tmp_path / "out.md"), *args])


def test_script_compares_readable_images_and_skips_others(tmp_path, dark_image, dark_color_image, capsys):
    folder = tmp_path / "in"
    folder.mkdir()
    cv2.imwrite(str(folder / "b.png"), dark_image)
    cv2.imwrite(str(folder / "a.png"), dark_color_image)
    (folder / "broken.jpg").write_text("this is not a JPEG")

    assert run_script(folder, tmp_path, "--color") == 0

    captured = capsys.readouterr()
    assert "Warning: skipping broken.jpg" in captured.err
    assert "Compared 2 image(s), skipped 1 file(s)" in captured.out
    with open(tmp_path / "out.csv", newline="", encoding="utf-8") as handle:
        records = list(csv.DictReader(handle))
    assert [(r["image"], r["method"]) for r in records if r["row_type"] == "image"] == [
        (name, method) for name in ("a.png", "b.png") for method in COMPARED_METHODS]
    markdown = (tmp_path / "out.md").read_text(encoding="utf-8")
    assert "2 images (color, metrics on the Y channel); 1 unreadable files skipped" in markdown

    first_csv = (tmp_path / "out.csv").read_bytes()
    assert run_script(folder, tmp_path, "--color") == 0
    assert (tmp_path / "out.csv").read_bytes() == first_csv


@pytest.mark.parametrize("args", [["--gamma", "0"], ["--clip-limit", "nan"], ["--tile-grid", "8", "0"]])
def test_script_rejects_invalid_parameters_before_writing(tmp_path, dark_image, capsys, args):
    folder = tmp_path / "in"
    folder.mkdir()
    cv2.imwrite(str(folder / "a.png"), dark_image)

    assert run_script(folder, tmp_path, *args) == 1

    assert capsys.readouterr().err.startswith("Error: ")
    assert not (tmp_path / "out.csv").exists() and not (tmp_path / "out.md").exists()


@pytest.mark.parametrize("make_folder", ["missing", "empty", "unreadable"])
def test_script_without_images_exits_with_error(tmp_path, capsys, make_folder):
    folder = tmp_path / "in"
    if make_folder != "missing":
        folder.mkdir()
    if make_folder == "unreadable":
        (folder / "broken.jpg").write_text("this is not a JPEG")

    assert run_script(folder, tmp_path) == 1

    assert "Error:" in capsys.readouterr().err
    assert not (tmp_path / "out.csv").exists()
