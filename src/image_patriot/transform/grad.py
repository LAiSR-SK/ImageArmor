# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Gradient transforms for Tensors."""

import torch
from torch import Tensor


def gradient_kernel(kernel: Tensor) -> Tensor:
    """To get a `kernel` transformed into a gradient.

    :param kernel: A convolution kernel, ;math:`(K, K)`.

    :return The gradient kernel, :math:`(2, 1, K, K)`.
    """

    return torch.stack((kernel, kernel.t())).unsqueeze(1)


