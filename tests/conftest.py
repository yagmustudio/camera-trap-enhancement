import numpy as np
import pytest


@pytest.fixture
def dark_image() -> np.ndarray:
    """Underexposed night-like image: all pixels between 0 and 40."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 41, size=(120, 160), dtype=np.uint8)


@pytest.fixture
def dark_color_image() -> np.ndarray:
    """Dark BGR image with different values in B, G and R (real chroma)."""
    rng = np.random.default_rng(1)
    blue = rng.integers(0, 41, size=(120, 160))
    green = rng.integers(10, 51, size=(120, 160))
    red = rng.integers(0, 61, size=(120, 160))
    return np.dstack([blue, green, red]).astype(np.uint8)
