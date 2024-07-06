# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""These tests aim to ensure that the `image_patriot.mask.segmentation` module works properly."""

from typing import Dict, Final, List

import pytest
from PIL import Image
from pytest_lazyfixture import lazy_fixture
from torch import Tensor

from image_patriot.mask.segmentation import segmentation_masks
from image_patriot.transform import as_pillow


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_segmentation_masks(
    images: List[Image.Image], fixture_show: bool
) -> None:
    for image in images:
        masks: Final[Dict[str, Tensor]] = segmentation_masks(image)

        if fixture_show:
            for mask in masks["masks"]:
                as_pillow(mask)[0].show()
