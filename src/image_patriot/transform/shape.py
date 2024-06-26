# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Spatial transforms for torch Tensors."""

import math
from typing import Final

import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module, Sequential
from torchvision import transforms


def square_crop(image: Tensor, size: int) -> Tensor:
    """Centers and crops `image` to shape `size x size`.

    :param image: the image to crop as a Tensor.
    :param size: the size to crop `image` to.

    :returns: the cropped image.

    :raises TypeError: `image` must be a torch Tensor.
    """
    if not isinstance(image, Tensor):
        raise TypeError(
            f"util::square_crop() received image of invalid type {type(image)}"
        )

    transform: Final[Module] = Sequential(
        transforms.Resize(size), transforms.CenterCrop(size)
    )

    return transform(image)

def _downsample(x: Tensor, resolution: int = 256) -> Tensor:
    """Downsamples an input tensor to a target resolution.
    
    :param x: Input tensor of shape (N, C, H, W).
    :param resolution: The target resolution R. Defaults to 256.
    
    :returns: The downsampled tensor of shape (N, C, H/f, W/f), where f = floor(min(H, W) / R).
    """
    N, C, H, W = x.shape

    factor: int = math.floor(min(H, W) / resolution)

    if factor > 1:
        return F.avg_pool2d(x, kernel_size=factor, ceil_mode=True)
    else:
        return x