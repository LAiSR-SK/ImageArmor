# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""These tests aim to ensure the `image_patriot.mask.saliency` module works properly with all images."""

from typing import List

import pytest
from PIL import Image
from pytest_lazyfixture import lazy_fixture
from torch import Tensor

from image_patriot.mask import SaliencyMapGenerator
from image_patriot.transform import as_pillow


@pytest.mark.skip("Test too expensive")
@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_SaliencyMapGenerator_grayscale_out(
    images: List[Image.Image], fixture_show: bool
) -> None:
    generator: SaliencyMapGenerator = SaliencyMapGenerator()

    for image in images:
        blurIG: Tensor = generator.blur_integrated(image)
        gradient: Tensor = generator.gradient(image)
        integrated: Tensor = generator.integrated(image)
        xrai: Tensor = generator.xrai(image)

        if fixture_show:
            as_pillow(blurIG)[0].show()
            as_pillow(gradient)[0].show()
            as_pillow(integrated)[0].show()
            as_pillow(xrai)[0].show()


@pytest.mark.skip("Test too expensive")
@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_SaliencyMapGenerator_color_out(
    images: List[Image.Image], fixture_show: bool
) -> None:
    generator: SaliencyMapGenerator = SaliencyMapGenerator()

    for image in images:
        blurIG: Tensor = generator.blur_integrated(image, grayscale=False)
        gradient: Tensor = generator.gradient(image, grayscale=False)
        integrated: Tensor = generator.integrated(image, grayscale=False)

        if fixture_show:
            as_pillow(blurIG)[0].show()
            as_pillow(gradient)[0].show()
            as_pillow(integrated)[0].show()
