import math

import cv2
import numpy as np
import pytest

import demo
from src.enhancement import apply_clahe, equalize_histogram, gamma_correction, load_grayscale

# The two Week 3 methods with typical parameters, for the shared input tests.
NEW_METHODS = {
    "clahe": lambda img: apply_clahe(img, clip_limit=2.0, tile_grid=(8, 8)),
    "gamma": lambda img: gamma_correction(img, 0.5),
}


@pytest.fixture(params=sorted(NEW_METHODS))
def enhance(request):
    return NEW_METHODS[request.param]


def test_output_has_same_shape_and_dtype(dark_image):
    result = equalize_histogram(dark_image)
    assert result.shape == dark_image.shape
    assert result.dtype == np.uint8


def test_dark_image_is_spread_over_full_range(dark_image):
    result = equalize_histogram(dark_image)
    assert result.max() == 255
    assert result.mean() > dark_image.mean() + 80
    assert int(result.max()) - int(result.min()) > 200


def test_input_is_not_modified(dark_image):
    original = dark_image.copy()
    equalize_histogram(dark_image)
    np.testing.assert_array_equal(dark_image, original)


@pytest.mark.parametrize("value", [0, 17, 255])
def test_constant_image_does_not_crash(value):
    flat = np.full((32, 32), value, dtype=np.uint8)
    result = equalize_histogram(flat)
    assert result.shape == flat.shape
    assert result.dtype == np.uint8
    assert np.unique(result).size == 1


def test_color_image_is_converted_to_grayscale(dark_image):
    bgr = cv2.cvtColor(dark_image, cv2.COLOR_GRAY2BGR)
    result = equalize_histogram(bgr)
    assert result.shape == dark_image.shape
    np.testing.assert_array_equal(result, equalize_histogram(dark_image))


def test_non_uint8_image_is_rejected():
    with pytest.raises(ValueError, match="uint8"):
        equalize_histogram(np.zeros((8, 8), dtype=np.float32))


def test_empty_image_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        equalize_histogram(np.zeros((0, 0), dtype=np.uint8))


def test_load_grayscale_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_grayscale(tmp_path / "does_not_exist.jpg")


def test_load_grayscale_undecodable_file_raises(tmp_path):
    fake = tmp_path / "not_an_image.jpg"
    fake.write_text("this is not a JPEG")
    with pytest.raises(ValueError, match="Could not decode"):
        load_grayscale(fake)


def test_load_grayscale_converts_color_file(tmp_path, dark_image):
    path = tmp_path / "color.png"
    cv2.imwrite(str(path), cv2.cvtColor(dark_image, cv2.COLOR_GRAY2BGR))
    loaded = load_grayscale(path)
    assert loaded.ndim == 2
    np.testing.assert_array_equal(loaded, dark_image)


def test_demo_writes_comparison_figure(tmp_path, dark_image):
    image_path = tmp_path / "night.png"
    output_path = tmp_path / "out" / "comparison.png"
    cv2.imwrite(str(image_path), dark_image)

    assert demo.main(["--input", str(image_path), "--output", str(output_path)]) == 0
    figure = cv2.imread(str(output_path))
    assert figure is not None and figure.size > 0


def test_demo_reports_missing_input(tmp_path, capsys):
    assert demo.main(["--input", str(tmp_path / "missing.jpg"), "--output", str(tmp_path / "x.png")]) == 1
    assert "not found" in capsys.readouterr().err


@pytest.mark.parametrize("args", [
    ["--gamma", "0"], ["--clip-limit", "0"], ["--tile-grid", "0", "8"],
    ["--denoise", "median", "--ksize", "4"],
    ["--denoise", "gaussian", "--sigma", "-1"],
    ["--denoise", "bilateral", "--diameter", "0"],
    ["--denoise", "bilateral", "--sigma-color", "nan"],
    ["--denoise", "bilateral", "--ksize", "5"],
    ["--ksize", "5"],
    ["--color", "--denoise", "median", "--ksize", "1"],
])
def test_demo_rejects_invalid_parameters(tmp_path, dark_image, capsys, args):
    image_path = tmp_path / "night.png"
    output_path = tmp_path / "comparison.png"
    cv2.imwrite(str(image_path), dark_image)

    assert demo.main(["--input", str(image_path), "--output", str(output_path), *args]) == 1
    assert capsys.readouterr().err.startswith("Error: ")
    assert not output_path.exists()


@pytest.mark.parametrize("args", [
    ["--color"],
    ["--color", "--denoise", "bilateral", "--sigma-color", "30"],
    ["--denoise", "median", "--ksize", "3"],
    ["--denoise", "gaussian", "--ksize", "7", "--sigma", "1.5"],
])
def test_demo_writes_figure_for_color_input_and_filters(tmp_path, dark_color_image, capsys, args):
    image_path = tmp_path / "night_color.png"
    output_path = tmp_path / "comparison.png"
    cv2.imwrite(str(image_path), dark_color_image)

    assert demo.main(["--input", str(image_path), "--output", str(output_path), *args]) == 0
    figure = cv2.imread(str(output_path))
    assert figure is not None and figure.size > 0
    out = capsys.readouterr().out
    assert "Global HE:" in out and "entropy=" in out


def test_demo_metrics_use_luminance_of_color_image(dark_color_image):
    luminance = cv2.cvtColor(dark_color_image, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    assert demo.describe(dark_color_image) == demo.describe(np.ascontiguousarray(luminance))


# --- Shared input handling of CLAHE and gamma correction ---------------------

def test_new_methods_keep_shape_and_dtype(enhance, dark_image):
    result = enhance(dark_image)
    assert result.shape == dark_image.shape
    assert result.dtype == np.uint8


def test_new_methods_do_not_modify_input(enhance, dark_image):
    for img in (dark_image, dark_image[:, :, None].copy()):
        original = img.copy()
        enhance(img)
        np.testing.assert_array_equal(img, original)


@pytest.mark.parametrize("value", [0, 17, 255])
def test_new_methods_handle_constant_image(enhance, value):
    flat = np.full((32, 32), value, dtype=np.uint8)
    result = enhance(flat)
    assert result.shape == flat.shape
    assert result.dtype == np.uint8
    assert np.unique(result).size == 1


@pytest.mark.parametrize("conversion", [cv2.COLOR_GRAY2BGR, cv2.COLOR_GRAY2BGRA])
def test_new_methods_convert_color_input_to_grayscale(enhance, dark_image, conversion):
    result = enhance(cv2.cvtColor(dark_image, conversion))
    np.testing.assert_array_equal(result, enhance(dark_image))


def test_new_methods_reject_invalid_images(enhance):
    with pytest.raises(TypeError):
        enhance([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="empty"):
        enhance(np.zeros((0, 0), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        enhance(np.zeros((8, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="channels"):
        enhance(np.zeros((8, 8, 2), dtype=np.uint8))


# --- Gamma correction ----------------------------------------------------------

def test_gamma_one_is_identity():
    every_level = np.arange(256, dtype=np.uint8).reshape(16, 16)
    np.testing.assert_array_equal(gamma_correction(every_level, 1.0), every_level)


@pytest.mark.parametrize("gamma, level, expected", [
    (0.5, 0, 0), (0.5, 255, 255),
    (0.5, 64, 128),   # 255 * sqrt(64 / 255) = 127.75
    (2.0, 128, 64),   # 255 * (128 / 255) ** 2 = 64.25
])
def test_gamma_lookup_table_values(gamma, level, expected):
    assert gamma_correction(np.array([[level]], dtype=np.uint8), gamma)[0, 0] == expected


def test_gamma_below_one_brightens_dark_image(dark_image):
    result = gamma_correction(dark_image, 0.5)
    assert np.all(result >= dark_image)
    assert result.mean() > dark_image.mean() + 20


def test_gamma_above_one_darkens_image(dark_image):
    result = gamma_correction(dark_image, 2.0)
    assert np.all(result <= dark_image)
    assert result.mean() < dark_image.mean()


@pytest.mark.parametrize("gamma", [0, -0.5, math.nan, math.inf, -math.inf, True, False, None, "0.5"])
def test_gamma_rejects_invalid_values(dark_image, gamma):
    with pytest.raises(ValueError, match="gamma"):
        gamma_correction(dark_image, gamma)


# --- CLAHE ---------------------------------------------------------------------

def test_clahe_with_tiny_clip_limit_changes_image_less_than_global_he(dark_image):
    def mean_abs_change(result):
        return np.abs(result.astype(np.int16) - dark_image.astype(np.int16)).mean()

    clahe_change = mean_abs_change(apply_clahe(dark_image, clip_limit=0.01))
    he_change = mean_abs_change(equalize_histogram(dark_image))
    assert clahe_change < he_change / 2


def test_clahe_accepts_non_square_tile_grid(dark_image):
    assert apply_clahe(dark_image, tile_grid=(4, 2)).shape == dark_image.shape


@pytest.mark.parametrize("clip_limit", [0, -1.0, math.nan, math.inf, True, None, "2"])
def test_clahe_rejects_invalid_clip_limit(dark_image, clip_limit):
    with pytest.raises(ValueError, match="clip_limit"):
        apply_clahe(dark_image, clip_limit=clip_limit)


@pytest.mark.parametrize("tile_grid", [(0, 8), (8, 0), (-1, 8), (8,), (8, 8, 8), [8, 8], (8.0, 8), (True, 8), None])
def test_clahe_rejects_invalid_tile_grid(dark_image, tile_grid):
    with pytest.raises(ValueError, match="tile_grid"):
        apply_clahe(dark_image, tile_grid=tile_grid)
