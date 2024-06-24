# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Miscellaneous utilities for manipulating Tensors"""

from typing import Optional

from torch import Tensor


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
