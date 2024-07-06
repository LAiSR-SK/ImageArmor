# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Test diffuser attacks"""

from typing import Final, List

import pytest
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
from pytest_lazyfixture import lazy_fixture
from torch import Tensor

from image_patriot.attack import EncodedDist, pgd
from image_patriot.transform import as_pillow


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_attack_photoguard(
    images: List[Image.Image],
    fixture_model_diffuser: StableDiffusionImg2ImgPipeline,
    fixture_show: bool,
) -> None:
    for image in images:
        result: Final[Tensor] = pgd(
            image, EncodedDist(fixture_model_diffuser), minimize=True, iters=2
        )
        if fixture_show:
            as_pillow(result).pop().show()


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_attack_untargeted(
    images: List[Image.Image],
    fixture_model_diffuser: StableDiffusionImg2ImgPipeline,
    fixture_show: bool,
) -> None:
    for image in images:
        result: Final[Tensor] = pgd(
            image,
            EncodedDist(fixture_model_diffuser, image),
            minimize=False,
            iters=2,
        )
        if fixture_show:
            as_pillow(result).pop().show()
