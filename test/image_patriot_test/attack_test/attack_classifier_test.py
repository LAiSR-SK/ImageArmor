# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Test classifier attacks"""

from typing import Final, List

import pytest
from PIL import Image
from pytest_lazyfixture import lazy_fixture
from torch import Tensor
from torch.nn import Module

from image_patriot.attack.classifier import fool_x, target_x
from image_patriot.transform import as_pillow, as_tensor


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_fool_x(
    images: List[Image.Image],
    fixture_model_classifier: Module,
    fixture_show: bool,
) -> None:
    for image in images:
        output: Final[Tensor] = fool_x(
            image, fixture_model_classifier, max_iter=2
        )
        if fixture_show:
            as_pillow(output).pop().show()


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_fool_x_exception(
    images: List[Image.Image], fixture_model_classifier: Module
) -> None:
    if len(images) == 1:
        return

    _images: Final[Tensor] = as_tensor(images)
    with pytest.raises(RuntimeError):
        fool_x(_images, fixture_model_classifier, 0)


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_target_x(
    images: List[Image.Image],
    fixture_model_classifier: Module,
    fixture_show: bool,
) -> None:
    for image in images:
        output: Final[Tensor] = target_x(
            image, fixture_model_classifier, 0, max_iter=2
        )
        if fixture_show:
            as_pillow(output).pop().show()


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_target_x_exception(
    images: List[Image.Image], fixture_model_classifier: Module
) -> None:
    if len(images) == 1:
        return

    _images: Final[Tensor] = as_tensor(images)
    with pytest.raises(RuntimeError):
        target_x(_images, fixture_model_classifier, 0)
