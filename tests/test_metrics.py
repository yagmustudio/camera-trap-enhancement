import numpy as np
import pytest

from scripts.make_sample import make_night_scene
from src.enhancement import equalize_histogram
from src.metrics import compute_metrics, contrast_std, histogram_entropy, mean_brightness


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
