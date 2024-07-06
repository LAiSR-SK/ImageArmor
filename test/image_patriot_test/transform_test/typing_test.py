# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""These tests aim to ensure that all `image_patriot.transform.typing` transforms work correctly."""

from typing import List

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image
from pytest_lazyfixture import lazy_fixture

from image_patriot.transform import as_ndarray, as_pillow, as_tensor


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_as_tensor(images: List[Image.Image]) -> None:
    _images: NDArray = as_ndarray(images)
    assert np.isclose(_images, as_ndarray(as_tensor(_images))).all()


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_as_pillow(images: List[Image.Image]) -> None:
    _images: NDArray = as_ndarray(images)
    assert np.isclose(_images, as_ndarray(as_pillow(_images))).all()


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_as_ndarray(images: List[Image.Image]) -> None:
    _images: NDArray = as_ndarray(images)
    assert np.isclose(_images, as_ndarray(as_pillow(as_tensor(_images)))).all()
