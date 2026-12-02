import math

import numpy as np
import pytest

from src.enhancement import denoise
from src.metrics import noise_std

FILTERS = ["gaussian", "median", "bilateral"]


@pytest.fixture
def noisy_flat() -> np.ndarray:
    """Flat gray region (value 100) with Gaussian noise of std 10."""
    rng = np.random.default_rng(3)
    return np.clip(np.rint(100 + rng.normal(0, 10, size=(120, 160))), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("method", FILTERS)
def test_filter_reduces_noise_in_flat_region(noisy_flat, method):
    result = denoise(noisy_flat, method)
    assert result.std() < noisy_flat.std() / 2
    assert noise_std(result) < noise_std(noisy_flat) / 2
    assert abs(result.mean() - noisy_flat.mean()) < 1.0


@pytest.mark.parametrize("method", FILTERS)
def test_filter_reduces_noise_in_every_color_channel(noisy_flat, method):
    bgr = np.dstack([noisy_flat, noisy_flat[::-1], noisy_flat[:, ::-1]])
    result = denoise(bgr, method)
    for channel in range(3):
        assert result[:, :, channel].std() < bgr[:, :, channel].std() / 2


@pytest.mark.parametrize("method", FILTERS)
@pytest.mark.parametrize("shape", [(40, 50), (40, 50, 1), (40, 50, 3), (40, 50, 4)])
def test_filter_keeps_shape_and_dtype(method, shape):
    img = np.random.default_rng(4).integers(0, 256, size=shape, dtype=np.uint8)
    result = denoise(img, method)
    assert result.shape == img.shape
    assert result.dtype == np.uint8


@pytest.mark.parametrize("method", FILTERS)
def test_filter_keeps_alpha_and_does_not_modify_input(method):
    bgra = np.random.default_rng(5).integers(0, 256, size=(40, 50, 4), dtype=np.uint8)
    original = bgra.copy()
    result = denoise(bgra, method)
    np.testing.assert_array_equal(bgra, original)
    np.testing.assert_array_equal(result[:, :, 3], bgra[:, :, 3])
    np.testing.assert_array_equal(result[:, :, :3], denoise(np.ascontiguousarray(bgra[:, :, :3]), method))


@pytest.mark.parametrize("method", ["median", "bilateral"])
def test_edge_preserving_filters_keep_a_step_edge_sharper_than_gaussian(method):
    step = np.zeros((40, 40), dtype=np.uint8)
    step[:, 20:] = 200

    def edge_jump(img):
        return int(img[20, 20]) - int(img[20, 19])

    assert edge_jump(denoise(step, method)) > edge_jump(denoise(step, "gaussian"))


def test_gaussian_accepts_explicit_sigma_and_unit_kernel(noisy_flat):
    assert denoise(noisy_flat, "gaussian", ksize=7, sigma=2.0).shape == noisy_flat.shape
    np.testing.assert_array_equal(denoise(noisy_flat, "gaussian", ksize=1), noisy_flat)


@pytest.mark.parametrize("method, params, name", [
    ("gaussian", {"ksize": 4}, "ksize"),
    ("gaussian", {"ksize": 0}, "ksize"),
    ("gaussian", {"ksize": -3}, "ksize"),
    ("gaussian", {"ksize": 5.0}, "ksize"),
    ("gaussian", {"ksize": True}, "ksize"),
    ("gaussian", {"sigma": -1.0}, "sigma"),
    ("gaussian", {"sigma": math.nan}, "sigma"),
    ("gaussian", {"sigma": math.inf}, "sigma"),
    ("gaussian", {"sigma": "1"}, "sigma"),
    ("median", {"ksize": 1}, "ksize"),
    ("median", {"ksize": 6}, "ksize"),
    ("bilateral", {"d": 0}, "d must"),
    ("bilateral", {"d": 9.0}, "d must"),
    ("bilateral", {"sigma_color": 0}, "sigma_color"),
    ("bilateral", {"sigma_color": math.nan}, "sigma_color"),
    ("bilateral", {"sigma_space": -5}, "sigma_space"),
    ("bilateral", {"sigma_space": math.inf}, "sigma_space"),
    ("bilateral", {"ksize": 5}, "ksize"),
    ("median", {"sigma": 1.0}, "sigma"),
])
def test_invalid_parameters_are_rejected(noisy_flat, method, params, name):
    with pytest.raises(ValueError, match=name):
        denoise(noisy_flat, method, **params)


@pytest.mark.parametrize("method", ["box", "", "Gaussian", None])
def test_unknown_filter_is_rejected(noisy_flat, method):
    with pytest.raises(ValueError, match="method"):
        denoise(noisy_flat, method)


def test_invalid_images_are_rejected():
    with pytest.raises(TypeError):
        denoise([[1, 2], [3, 4]], "median")
    with pytest.raises(ValueError, match="empty"):
        denoise(np.zeros((0, 0), dtype=np.uint8), "median")
    with pytest.raises(ValueError, match="uint8"):
        denoise(np.zeros((8, 8), dtype=np.float32), "median")
    with pytest.raises(ValueError, match="channels"):
        denoise(np.zeros((8, 8, 2), dtype=np.uint8), "median")
