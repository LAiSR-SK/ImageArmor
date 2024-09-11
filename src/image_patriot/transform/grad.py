# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Gradient transforms for Tensors."""

import torch
from torch import Tensor


def gradient_kernel(kernel: Tensor) -> Tensor:
    """Returns `kernel` concatenated with its gradient.

    :param kernel: A convolution kernel, ;math:`(K, K)`.

    :returns: The gradient kernel with shape `(2, 1, K, K)`.
    """

    return torch.stack((kernel, kernel.t())).unsqueeze(1)
