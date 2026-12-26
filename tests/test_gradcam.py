import numpy as np

from src.gradcam_utils import explain_gradcam


def test_grid_ignores_padding() -> None:
    cam = np.zeros((90, 90))
    cam[0:30, :] = 1.0  # heat on the top padding, outside the photo
    cam[30:40, 0:30] = 1.0  # heat in the photo's upper-left
    text, grid = explain_gradcam(cam, "happy", content_box=(0, 30, 90, 60))
    assert grid[0, 0] == 100
    assert "upper-left" in text
