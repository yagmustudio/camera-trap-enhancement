import cv2
import numpy as np
import pytest

from src import ui_helpers as helpers
from src.enhancement import denoise, enhance_color, load_color, luminance
from src.metrics import compute_metrics

PARAMS = {"he": {}, "clahe": {"clip_limit": 3.0, "tile_grid": (4, 6)}, "gamma": {"gamma": 0.6}}
FILTER_PARAMS = {"gaussian": {"ksize": 7, "sigma": 1.5}, "median": {"ksize": 3},
                 "bilateral": {"d": 5, "sigma_color": 40.0, "sigma_space": 20.0}}


def encode(img, ext):
    ok, buffer = cv2.imencode(ext, img)
    assert ok
    return buffer.tobytes()


# --- decode_image -----------------------------------------------------------------

def test_decode_png_returns_the_exact_pixels(dark_color_image):
    np.testing.assert_array_equal(helpers.decode_image(encode(dark_color_image, ".png")), dark_color_image)


def test_decode_jpg_matches_load_color(tmp_path, dark_color_image):
    path = tmp_path / "photo.jpg"
    cv2.imwrite(str(path), dark_color_image)
    np.testing.assert_array_equal(helpers.decode_image(path.read_bytes()), load_color(path))


def test_decode_grayscale_and_bgra_like_load_color(dark_image, dark_color_image):
    gray = helpers.decode_image(encode(dark_image, ".png"))
    assert gray.shape == dark_image.shape + (3,)
    for channel in range(3):
        np.testing.assert_array_equal(gray[:, :, channel], dark_image)
    bgra = np.dstack([dark_color_image, np.full(dark_image.shape, 128, np.uint8)])
    np.testing.assert_array_equal(helpers.decode_image(encode(bgra, ".png")), dark_color_image)


def test_decode_empty_bytes_raises():
    with pytest.raises(ValueError, match="empty"):
        helpers.decode_image(b"")


@pytest.mark.parametrize("data", [b"this is not a JPEG", b"\x89PNG\r\n\x1a\n" + b"\x00" * 40])
def test_decode_non_image_bytes_raises(data):
    with pytest.raises(ValueError, match="Could not decode"):
        helpers.decode_image(data)


def test_decode_truncated_png_raises(dark_color_image):
    data = encode(dark_color_image, ".png")
    with pytest.raises(ValueError, match="Could not decode"):
        helpers.decode_image(data[: len(data) // 3])


# --- run_pipeline ------------------------------------------------------------------

@pytest.mark.parametrize("method", ["he", "clahe", "gamma"])
def test_pipeline_without_filter_equals_enhance_color(dark_color_image, method):
    result = helpers.run_pipeline(dark_color_image, method, PARAMS[method])
    np.testing.assert_array_equal(result, enhance_color(dark_color_image, method, **PARAMS[method]))


@pytest.mark.parametrize("denoise_method", ["gaussian", "median", "bilateral"])
@pytest.mark.parametrize("method", ["he", "clahe", "gamma"])
def test_pipeline_with_filter_denoises_first(dark_color_image, method, denoise_method):
    result = helpers.run_pipeline(dark_color_image, method, PARAMS[method],
                                  denoise_method, FILTER_PARAMS[denoise_method])
    expected = enhance_color(denoise(dark_color_image, denoise_method, **FILTER_PARAMS[denoise_method]),
                             method, **PARAMS[method])
    np.testing.assert_array_equal(result, expected)


def test_pipeline_does_not_modify_the_input(dark_color_image):
    original = dark_color_image.copy()
    helpers.run_pipeline(dark_color_image, "clahe", PARAMS["clahe"], "bilateral", FILTER_PARAMS["bilateral"])
    np.testing.assert_array_equal(dark_color_image, original)


@pytest.mark.parametrize("method, params, denoise_method, denoise_params, match", [
    ("clahe", {"tile_grid": [8, 8]}, "none", None, "tile_grid"),
    ("gamma", {"gamma": 0.0}, "none", None, "gamma"),
    ("he", {}, "median", {"ksize": 4}, "ksize"),
    ("he", {}, "box", None, "denoise method"),
])
def test_pipeline_rejects_invalid_settings(dark_color_image, method, params, denoise_method, denoise_params,
                                           match):
    with pytest.raises(ValueError, match=match):
        helpers.run_pipeline(dark_color_image, method, params, denoise_method, denoise_params)


# --- metrics, histogram ------------------------------------------------------------

def test_image_metrics_are_computed_on_luminance(dark_color_image):
    enhanced = enhance_color(dark_color_image, "he")
    assert helpers.image_metrics(enhanced) == compute_metrics(luminance(enhanced))


def test_metric_changes_are_after_minus_before():
    changes = helpers.metric_changes({"mean": 10.0, "std": 5.0, "entropy": 4.0},
                                     {"mean": 30.5, "std": 4.0, "entropy": 4.25})
    assert changes == pytest.approx({"mean": 20.5, "std": -1.0, "entropy": 0.25})


def test_luminance_histogram_counts_every_pixel(dark_color_image):
    counts = helpers.luminance_histogram(dark_color_image)
    assert counts.shape == (256,)
    assert counts.sum() == dark_color_image.shape[0] * dark_color_image.shape[1]
    np.testing.assert_array_equal(counts, np.bincount(luminance(dark_color_image).ravel(), minlength=256))


# --- PNG download --------------------------------------------------------------------

def test_png_round_trip_keeps_the_pixels(dark_color_image):
    enhanced = helpers.run_pipeline(dark_color_image, "clahe", PARAMS["clahe"])
    data = helpers.encode_png(enhanced)
    assert data.startswith(b"\x89PNG")
    restored = helpers.decode_image(data)
    np.testing.assert_array_equal(restored, enhanced)
    assert helpers.image_metrics(restored) == helpers.image_metrics(enhanced)


@pytest.mark.parametrize("source, method, expected", [
    ("coyote.jpg", "clahe", "coyote_clahe.png"),
    ("night.deer.PNG", "he", "night.deer_he.png"),
    (".jpg", "gamma", ".jpg_gamma.png"),
    ("", "gamma", "image_gamma.png"),
])
def test_output_filename(source, method, expected):
    assert helpers.output_filename(source, method) == expected


def test_image_info_reports_width_height_channels(dark_color_image, dark_image):
    assert helpers.image_info(dark_color_image) == (160, 120, 3)
    assert helpers.image_info(dark_image) == (160, 120, 1)


# --- sample images -------------------------------------------------------------------

def test_list_sample_images_filters_and_sorts(tmp_path, dark_image):
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir()
    second.mkdir()
    for name in ("z.png", "b.JPG", "a.jpeg"):
        cv2.imwrite(str(first / name), dark_image)
    (first / "notes.txt").write_text("x")
    (first / ".hidden.png").write_bytes(b"x")
    cv2.imwrite(str(second / "c.png"), dark_image)

    found = helpers.list_sample_images([first, tmp_path / "missing", second])
    assert [p.name for p in found] == ["a.jpeg", "b.JPG", "z.png", "c.png"]


def test_dataset_credit_names_the_rights_holder():
    credit = helpers.dataset_credit("5995af6f-23d2-11e8-a6a3-ec086b02610b.jpg")
    assert "rights holder Erin Boydston" in credit and "CDLA-Permissive-1.0" in credit
    assert "rights holder Justin Brown" in helpers.dataset_credit("59180948-23d2-11e8-a6a3-ec086b02610b.jpg")
    assert helpers.dataset_credit("my_photo.jpg") is None
