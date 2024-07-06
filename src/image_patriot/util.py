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
    else:
        return x


def l2_norm(  # TODO(Aibak): why not torch.linalg.matrix_norm?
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
