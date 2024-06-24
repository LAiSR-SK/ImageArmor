# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Spatial transforms for torch Tensors."""

from typing import Final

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
