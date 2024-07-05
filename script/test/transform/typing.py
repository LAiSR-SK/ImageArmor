# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""These tests aim to ensure that all `image_patriot.transform.typing` transforms work correctly."""

from os import PathLike
from typing import List

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from image_patriot.transform import as_ndarray, as_pillow, as_tensor


def test_as_tensor(images: List[Image.Image]) -> None:
    _images: NDArray = as_ndarray(images)
    assert np.isclose(_images, as_ndarray(as_tensor(_images))).all()


def test_as_pillow(images: List[Image.Image]) -> None:
    _images: NDArray = as_ndarray(images)
    assert np.isclose(_images, as_ndarray(as_pillow(_images))).all()


def test_as_ndarray(images: List[Image.Image]) -> None:
    _images: NDArray = as_ndarray(images)
    assert np.isclose(_images, as_ndarray(as_pillow(as_tensor(_images)))).all()
