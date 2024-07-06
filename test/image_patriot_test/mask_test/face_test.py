# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""These tests aim to ensure the `image_patriot.mask.face` module works properly with all images."""

from typing import Final, List

import pytest
from PIL import Image
from pytest_lazyfixture import lazy_fixture
from torch import Tensor

from image_patriot.mask import face_bounding_box_mask
from image_patriot.transform import as_pillow


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_face_bounding_box_mask(
    images: List[Image.Image], fixture_show: bool
) -> None:
    for image in images:
        mask: Final[Tensor] = face_bounding_box_mask(image)[0]

        if fixture_show:
            as_pillow(mask)[0].show()
