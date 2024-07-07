# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Test diffuser attacks"""

from typing import Final, List

import pytest
import torch
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image
from pytest_lazyfixture import lazy_fixture
from torch import Tensor

from image_patriot.attack import EncodedDist, pgd
from image_patriot.transform import as_pillow, as_tensor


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
    metric: Final[EncodedDist] = EncodedDist(fixture_model_diffuser)
    result: Final[Tensor] = pgd(
        images, metric, minimize=True, iters=2
    )

    if fixture_show:
        for img in as_pillow(result):
            img.show()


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
    result: Final[Tensor] = pgd(
        images,
        EncodedDist(fixture_model_diffuser, images),
        minimize=False,
        iters=2,
    )

    if fixture_show:
        for img in as_pillow(result):
            img.show()
