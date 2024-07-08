# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Miscellaneous utilities for manipulating Tensors"""

from typing import Optional

import torch
from torch import Tensor


def reduce_tensor(
    x: Tensor, reduction: Optional[str] = "mean", dim: int = 0
) -> Tensor:
    """Returns `reduction` of `x`.

    :param x: a tensor.
    :param reduction: specifies the reduction type: `mean`, `sum`, or `None`. Defaults to `mean`.
    :param dim: the dimension to perform the reduction along. Defaults to `0`.

    :return `reduction` of `x`.
    """

    if reduction == "mean":
        return x.mean(dim=dim)
    elif reduction == "sum":
        return x.sum(dim=dim)
    elif reduction == "none":
        return x
    else:
        raise ValueError(
            f"image_patriot.util.reduction_tensor received invalid reduction {reduction}. Expected one of {'none', 'mean', 'sum'}"
        )

