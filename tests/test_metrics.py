import math

import numpy as np
import pytest

from scripts.make_sample import make_night_scene
from src.enhancement import equalize_histogram
from src.metrics import compute_metrics, contrast_std, histogram_entropy, mean_brightness, noise_std


@pytest.mark.parametrize("value", [0, 17, 255])
def test_constant_image_has_zero_std_and_entropy(value):
    flat = np.full((10, 12), value, dtype=np.uint8)
    assert mean_brightness(flat) == pytest.approx(value)
    assert contrast_std(flat) == 0.0
    assert histogram_entropy(flat) == 0.0


def test_two_equally_frequent_values():
    # Half of the pixels are 10, half are 200.
    img = np.array([[10, 200], [200, 10]], dtype=np.uint8)
    assert mean_brightness(img) == pytest.approx(105.0)
    assert contrast_std(img) == pytest.approx(95.0)
    assert histogram_entropy(img) == pytest.approx(1.0)


def test_unequal_frequencies():
    # p = (3/4, 1/4): H = 0.75*log2(4/3) + 0.25*log2(4) = 0.811278... bits.
    img = np.array([[0, 0, 0, 4]], dtype=np.uint8)
    assert mean_brightness(img) == pytest.approx(1.0)
    assert contrast_std(img) == pytest.approx(np.sqrt(3.0))
    assert histogram_entropy(img) == pytest.approx(0.8112781244591328)


def test_uniform_histogram_has_maximum_entropy_of_8_bits():
    img = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert histogram_entropy(img) == pytest.approx(8.0)


@pytest.mark.parametrize("func", [mean_brightness, contrast_std, histogram_entropy])
def test_invalid_inputs_are_rejected(func):
    with pytest.raises(TypeError):
        func([[1, 2], [3, 4]])
    with pytest.raises(ValueError, match="empty"):
        func(np.zeros((0, 5), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        func(np.zeros((4, 4), dtype=np.float64))
    with pytest.raises(ValueError, match="2-D"):
        func(np.zeros((4, 4, 3), dtype=np.uint8))


@pytest.fixture(params=["dark_image", "night_scene"])
def dark_input(request) -> np.ndarray:
    if request.param == "night_scene":
        return make_night_scene()
    return request.getfixturevalue("dark_image")


def test_equalization_raises_mean_and_std_of_dark_images(dark_input):
    before = compute_metrics(dark_input)
    after = compute_metrics(equalize_histogram(dark_input))
    assert after["mean"] > before["mean"]
    assert after["std"] > before["std"]


def test_equalization_does_not_increase_entropy_of_dark_images(dark_input):
    before = histogram_entropy(dark_input)
    after = histogram_entropy(equalize_histogram(dark_input))
    assert after <= before + 1e-9


@pytest.mark.parametrize("seed, low, high", [(1, 0, 256), (2, 100, 130), (3, 200, 256), (4, 0, 8)])
def test_equalization_never_increases_entropy(seed, low, high):
    # Each input level maps to one output level, so bins can only be kept or merged.
    rng = np.random.default_rng(seed)
    img = np.clip(rng.normal((low + high) / 2, (high - low) / 4, size=(64, 64)), low, high - 1)
    img = img.astype(np.uint8)
    assert histogram_entropy(equalize_histogram(img)) <= histogram_entropy(img) + 1e-9


# --- noise_std -------------------------------------------------------------------

def gaussian_noise(shape, std, seed=0, mean=100.0):
    rng = np.random.default_rng(seed)
    return np.clip(np.rint(mean + rng.normal(0, std, size=shape)), 0, 255).astype(np.uint8)


def test_noise_std_of_constant_image_is_zero():
    # The blur runs in float32, whose rounding at 77 is about 77 * 2**-24 ~ 5e-6;
    # how much of it remains depends on the OpenCV build (seen: 1.5e-6 with
    # opencv-python-headless on arm64).
    assert noise_std(np.full((40, 50), 77, dtype=np.uint8)) == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("std", [2.0, 10.0])
def test_noise_std_measures_white_noise(std):
    # The blur keeps a small part of the noise, so the result is slightly below std.
    measured = noise_std(gaussian_noise((200, 200), std))
    assert 0.9 * std < measured < 1.02 * std


def test_noise_std_ignores_a_smooth_brightness_gradient():
    ramp = np.tile(np.arange(100, dtype=np.uint8), (60, 1))
    interior = (slice(15, 45), slice(15, 85))
    assert noise_std(ramp, interior) < 0.1


def test_noise_std_region_selects_rows_and_columns():
    img = np.full((100, 120), 100, dtype=np.uint8)
    img[:50] = gaussian_noise((50, 120), 10.0)
    noisy_top = noise_std(img, (slice(0, 40), slice(None)))
    quiet_bottom = noise_std(img, (slice(60, 100), slice(None)))
    assert noisy_top > 8.0
    assert quiet_bottom < 0.5
    assert noise_std(img, (slice(None), slice(0, 60))) == pytest.approx(
        noise_std(img, (slice(None), slice(60, 120))), rel=0.1)


@pytest.mark.parametrize("region", [[slice(0, 5), slice(None)], (slice(0, 5),), (0, 5), "top"])
def test_noise_std_rejects_invalid_region(region):
    with pytest.raises(ValueError, match="region"):
        noise_std(np.zeros((10, 10), dtype=np.uint8), region)


def test_noise_std_rejects_empty_region():
    with pytest.raises(ValueError, match="region"):
        noise_std(np.zeros((10, 10), dtype=np.uint8), (slice(5, 5), slice(None)))


@pytest.mark.parametrize("sigma", [0, -1.0, math.nan, math.inf, True, "3"])
def test_noise_std_rejects_invalid_sigma(sigma):
    with pytest.raises(ValueError, match="sigma"):
        noise_std(np.zeros((10, 10), dtype=np.uint8), sigma=sigma)


def test_noise_std_accepts_only_grayscale_uint8():
    with pytest.raises(ValueError, match="2-D"):
        noise_std(np.zeros((10, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        noise_std(np.zeros((10, 10), dtype=np.float32))


def test_equalization_amplifies_noise_of_a_dark_flat_region():
    dark_sky = gaussian_noise((120, 160), 1.0, mean=6.0)
    assert noise_std(equalize_histogram(dark_sky)) > 5 * noise_std(dark_sky)
