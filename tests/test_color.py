import math

import cv2
import numpy as np
import pytest

from src.enhancement import (apply_clahe, enhance_color, equalize_histogram, gamma_correction,
                             load_color, luminance)

# method name -> (parameters for enhance_color, matching grayscale function)
METHODS = {
    "he": ({}, equalize_histogram),
    "clahe": ({"clip_limit": 2.0, "tile_grid": (8, 8)},
              lambda img: apply_clahe(img, clip_limit=2.0, tile_grid=(8, 8))),
    "gamma": ({"gamma": 0.5}, lambda img: gamma_correction(img, 0.5)),
}


@pytest.fixture(params=sorted(METHODS))
def method(request):
    return request.param


def color(img, method):
    return enhance_color(img, method, **METHODS[method][0])


def gray(img, method):
    return METHODS[method][1](img)


def in_gamut_mask(y, cr, cb):
    """Pixels whose YCrCb -> BGR conversion needs no clipping.

    Uses the OpenCV YCrCb -> RGB formulas with a 1-level margin, so pixels
    close to 0 or 255 are excluded instead of depending on rounding details.
    """
    y, cr, cb = (np.asarray(c, dtype=np.float64) for c in (y, cr - 128.0, cb - 128.0))
    red = y + 1.403 * cr
    green = y - 0.714 * cr - 0.344 * cb
    blue = y + 1.773 * cb
    channels = np.stack([blue, green, red])
    return np.all((channels >= 1) & (channels <= 254), axis=0)


def test_output_is_three_channel_uint8(dark_color_image, method):
    result = color(dark_color_image, method)
    assert result.shape == dark_color_image.shape
    assert result.dtype == np.uint8


def test_luminance_is_enhanced_and_chroma_is_kept(dark_color_image, method):
    """Cr/Cb stay exactly the same wherever the result fits into 0-255.

    For pixels whose new luminance pushes R, G or B outside 0-255, OpenCV
    clips that channel, which moves Cr/Cb. Those pixels are excluded, and the
    test checks that the image really contains some, so the mask is not
    hiding a general chroma change.
    """
    before = cv2.cvtColor(dark_color_image, cv2.COLOR_BGR2YCrCb).astype(np.int16)
    expected_y = gray(np.ascontiguousarray(before[:, :, 0].astype(np.uint8)), method)
    after = cv2.cvtColor(color(dark_color_image, method), cv2.COLOR_BGR2YCrCb).astype(np.int16)

    fits = in_gamut_mask(expected_y, before[:, :, 1], before[:, :, 2])
    assert fits.mean() > 0.5
    for channel in (1, 2):
        np.testing.assert_array_equal(after[:, :, channel][fits], before[:, :, channel][fits])
    np.testing.assert_array_equal(after[:, :, 0][fits], expected_y[fits])


def test_global_he_clips_some_saturated_pixels(dark_color_image):
    # Documents the limitation: very bright, saturated pixels do not fit.
    before = cv2.cvtColor(dark_color_image, cv2.COLOR_BGR2YCrCb).astype(np.int16)
    expected_y = equalize_histogram(np.ascontiguousarray(before[:, :, 0].astype(np.uint8)))
    assert not in_gamut_mask(expected_y, before[:, :, 1], before[:, :, 2]).all()


def test_gray_image_in_bgr_matches_grayscale_result(dark_image, method):
    bgr = cv2.cvtColor(dark_image, cv2.COLOR_GRAY2BGR)
    result = color(bgr, method)
    expected = gray(dark_image, method)
    for channel in range(3):
        np.testing.assert_array_equal(result[:, :, channel], expected)


@pytest.mark.parametrize("make_input", [lambda img: img, lambda img: img[:, :, None].copy()],
                         ids=["2d", "single_channel"])
def test_grayscale_input_returns_grayscale_result(dark_image, method, make_input):
    result = color(make_input(dark_image), method)
    np.testing.assert_array_equal(result, gray(dark_image, method))


def test_alpha_channel_is_kept(dark_color_image, method):
    alpha = np.random.default_rng(2).integers(0, 256, size=dark_color_image.shape[:2], dtype=np.uint8)
    bgra = np.dstack([dark_color_image, alpha])
    result = color(bgra, method)
    assert result.shape == bgra.shape
    np.testing.assert_array_equal(result[:, :, 3], alpha)
    np.testing.assert_array_equal(result[:, :, :3], color(dark_color_image, method))


def test_input_is_not_modified(dark_color_image, method):
    bgra = np.dstack([dark_color_image, np.full(dark_color_image.shape[:2], 200, np.uint8)])
    for img in (dark_color_image, bgra):
        original = img.copy()
        color(img, method)
        np.testing.assert_array_equal(img, original)


def test_constant_color_image_does_not_crash(method):
    flat = np.full((32, 32, 3), (20, 40, 60), dtype=np.uint8)
    result = color(flat, method)
    assert result.shape == flat.shape
    assert result.dtype == np.uint8
    assert np.unique(result.reshape(-1, 3), axis=0).shape[0] == 1


def test_invalid_images_are_rejected():
    with pytest.raises(TypeError):
        enhance_color([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="empty"):
        enhance_color(np.zeros((0, 0, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        enhance_color(np.zeros((8, 8, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="channels"):
        enhance_color(np.zeros((8, 8, 2), dtype=np.uint8))


@pytest.mark.parametrize("method_name", ["equalize", "", "HE", None, 1])
def test_unknown_method_is_rejected(dark_color_image, method_name):
    with pytest.raises(ValueError, match="method"):
        enhance_color(dark_color_image, method_name)


@pytest.mark.parametrize("method_name, params, name", [
    ("he", {"gamma": 0.5}, "gamma"),
    ("gamma", {"gamma": 0.5, "clip_limit": 2.0}, "clip_limit"),
    ("clahe", {"ksize": 3}, "ksize"),
    ("gamma", {}, "gamma"),
    ("gamma", {"gamma": 0}, "gamma"),
    ("gamma", {"gamma": math.nan}, "gamma"),
    ("clahe", {"clip_limit": 0}, "clip_limit"),
    ("clahe", {"tile_grid": (0, 8)}, "tile_grid"),
])
def test_invalid_parameters_are_rejected(dark_color_image, method_name, params, name):
    with pytest.raises(ValueError, match=name):
        enhance_color(dark_color_image, method_name, **params)


def test_load_color_keeps_colors(tmp_path, dark_color_image):
    path = tmp_path / "color.png"
    cv2.imwrite(str(path), dark_color_image)
    np.testing.assert_array_equal(load_color(path), dark_color_image)


def test_load_color_returns_three_channels_for_grayscale_file(tmp_path, dark_image):
    path = tmp_path / "gray.png"
    cv2.imwrite(str(path), dark_image)
    loaded = load_color(path)
    assert loaded.shape == dark_image.shape + (3,)
    for channel in range(3):
        np.testing.assert_array_equal(loaded[:, :, channel], dark_image)


def test_load_color_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        load_color(tmp_path / "does_not_exist.jpg")


def test_load_color_undecodable_file_raises(tmp_path):
    fake = tmp_path / "not_an_image.jpg"
    fake.write_text("this is not a JPEG")
    with pytest.raises(ValueError, match="Could not decode"):
        load_color(fake)


def test_luminance_of_color_image_is_the_y_channel(dark_color_image):
    y = luminance(dark_color_image)
    assert y.shape == dark_color_image.shape[:2] and y.dtype == np.uint8
    np.testing.assert_array_equal(y, cv2.cvtColor(dark_color_image, cv2.COLOR_BGR2YCrCb)[:, :, 0])


def test_luminance_of_grayscale_and_bgra_input(dark_image, dark_color_image):
    assert luminance(dark_image) is dark_image
    np.testing.assert_array_equal(luminance(dark_image[:, :, None].copy()), dark_image)
    bgra = np.dstack([dark_color_image, np.zeros(dark_image.shape, np.uint8)])
    np.testing.assert_array_equal(luminance(bgra), luminance(dark_color_image))


def test_luminance_rejects_invalid_images():
    with pytest.raises(TypeError):
        luminance([[1, 2]])
    with pytest.raises(ValueError, match="channels"):
        luminance(np.zeros((4, 4, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        luminance(np.zeros((4, 4), dtype=np.float64))
