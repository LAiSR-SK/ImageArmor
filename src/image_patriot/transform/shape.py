# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Spatial transforms for torch Tensors."""

import math
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module, Sequential
from torchvision import transforms
from torchvision.transforms import Compose, Grayscale, ToPILImage, ToTensor

from image_patriot.typing import ImageSeriesLike


def square_crop(images: Tensor, size: int) -> Tensor:
    """Centers and crops `images` to shape `size x size`.

    :param images: the images to crop as a Tensor.
    :param size: the size to crop `images` to.

    :returns: the cropped images.

    :raises TypeError: `image` must be a torch Tensor.
    """
    if not isinstance(images, Tensor):
        raise TypeError(
            f"util.square_crop() received images of invalid type {type(images)}"
        )

    transform: Final[Module] = Sequential(
        transforms.Resize(size), transforms.CenterCrop(size)
    )

    return transform(images)


def downsample(x: Tensor, resolution: int = 256) -> Tensor:
    """Downsamples `x` tensor to a target resolution.

    :param x: input tensor of shape (N, C, H, W).
    :param resolution: the target resolution R. Defaults to 256.

    :returns: the downsampled tensor of shape (N, C, H/f, W/f), where f = floor(min(H, W) / R).
    """
    _, _, H, W = x.shape

    factor: Final[int] = math.floor(min(H, W) / resolution)

    if factor > 1:
        return F.avg_pool2d(x, kernel_size=factor, ceil_mode=True)
    else:
        return x
