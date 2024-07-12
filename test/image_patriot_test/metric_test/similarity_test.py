# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""These tests aim to ensure that all `image_patriot.metric.similarity` metrics work correctly."""

from typing import Final, List

import pytest
from PIL import Image
from pytest_lazyfixture import lazy_fixture
from torch import Tensor

from image_patriot.metric import (
    dss,
    fid,
    gsmd,
    haarpsi,
    psnr,
    srsim,
    vifs,
    vsi,
)


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_dss(images: List[Image.Image]) -> None:
    scores: Final[Tensor] = dss(images, images)

    assert scores.max().item() == pytest.approx(1, rel=0.001)
    assert scores.min().item() == pytest.approx(1, rel=0.001)


@pytest.mark.skip("Requires URLLib to download Inceptionv3")
@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_fid(images: List[Image.Image]) -> None:
    for image in images:
        fid(image, image)


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_gsmd(images: List[Image.Image]) -> None:
    scores: Final[Tensor] = gsmd(images, images)

    assert scores.max().item() == pytest.approx(0)
    assert scores.min().item() == pytest.approx(0)


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_haarpsi(images: List[Image.Image]) -> None:
    scores: Final[Tensor] = haarpsi(images, images)

    assert scores.max().item() == pytest.approx(1, 0.001)
    assert scores.min().item() == pytest.approx(1, 0.001)


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_psnr(images: List[Image.Image]) -> None:
    psnr(images, images)


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_srsim(images: List[Image.Image]) -> None:
    scores: Final[Tensor] = srsim(images, images)

    assert scores.max().item() == pytest.approx(1)
    assert scores.min().item() == pytest.approx(1)


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_vifs(images: List[Image.Image]) -> None:
    scores: Final[Tensor] = vifs(images, images)

    assert scores.max().item() == pytest.approx(1)
    assert scores.min().item() == pytest.approx(1)


@pytest.mark.parametrize(
    "images",
    [
        lazy_fixture("fixture_color_images"),
        lazy_fixture("fixture_grayscale_images"),
    ],
)
def test_vsi(images: List[Image.Image]) -> None:
    scores: Final[Tensor] = vsi(images, images)

    assert scores.max().item() == pytest.approx(1)
    assert scores.min().item() == pytest.approx(1)
