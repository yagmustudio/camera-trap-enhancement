import numpy as np
import pytest


@pytest.fixture
def dark_image() -> np.ndarray:
    """Underexposed night-like image: all pixels between 0 and 40."""
    rng = np.random.default_rng(0)
    return rng.integers(0, 41, size=(120, 160), dtype=np.uint8)
