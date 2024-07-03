# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Utilties for classifier algorithms."""

from typing import Iterable, Union

from torch import Tensor


def zero_gradients(x: Union[Iterable, Tensor]):
    """Recursively zero `x` and all attached tensor's gradients."""
    if isinstance(x, Tensor):
        if x.grad is not None:
            x.grad.detach_()
            x.grad.zero_()
    elif isinstance(x, Iterable):
        for elem in x:
            zero_gradients(elem)
