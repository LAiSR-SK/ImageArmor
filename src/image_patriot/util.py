# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Miscellaneous utilities for manipulating Tensors"""

from typing import Optional

import torch
from torch import Tensor

from image_patriot.transform.conv import color_conv


def reduce_tensor(x: Tensor, reduction: Optional[str] = "mean") -> Tensor:
    """Returns `reduction` of `x`.

    :param x: A tensor.
    :param reduction: Specifies the reduction type: `mean`, `sum`, or `None`. Defaults to `mean`.

    :return `reduction` of `x`.
    """

    if reduction == "mean":
        return x.mean()
    elif reduction == "sum":
        return x.sum()

    return x

def l2_norm(
    x: torch.Tensor,
    dim: int,
    keepdim: bool = False,
) -> torch.Tensor:
    """Computes the L2 norm of the input tensor.
    
    :param x: An input tensor of arbitrary shape (*,).
    :param dim: The dimension along which to calculate the norm.
    :param keepdim: Whether the output tensor has `dim` retained or not. Defaults to False.
    
    :returns: The tensor resulting from the L2 normalization.
    """
    x = x.square()
    x = x.sum(dim=dim, keepdim=keepdim)
    x = x.sqrt()

    return x

def xyz_to_lab(x: Tensor) -> Tensor:
    """Converts from (CIE) XYZ to (CIE) LAB color space.
    
    :param x: An input tensor.
    
    :returns: The tensor resulting from the conversion from (CIE) XYZ to (CIE) LAB color space.
    """
    illuminants: Tensor = torch.tensor([0.964212, 1.0, 0.825188])  # D50
    delta: float = 6 / 29

    x = color_conv(x, torch.diag(illuminants.to(x)))
    x = torch.where(
        x > delta ** 3,
        x ** (1 / 3),
        x / (3 * delta ** 2) + 4 / 29,
    )

    weight: Tensor = torch.tensor([
        [0.0, 116.0, 0.0],
        [500.0, -500.0, 0.0],
        [0.0, 200.0, -200.0],
    ])

    bias: Tensor = torch.tensor([-16.0, 0.0, 0.0])

    return color_conv(x, weight.to(x), bias.to(x))

def rgb_to_xyz(x: Tensor, value_range: float = 1.0) -> Tensor:
    """Converts from sRGB to (CIE) XYZ <https://wikipedia.org/wiki/SRGB>_.

        :param x: a tensor
        :param value_range: The value range :math:`L` of the inputs (usually 1 or 255).

        :return the results of converting sRGB
    """

    x = x / value_range
    x = torch.where(
        x <= 0.04045,
        x / 12.92,
        ((x + 0.055) / 1.055) ** 2.4,
    )

    weight = torch.tensor([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])

    return color_conv(x, weight.to(x))