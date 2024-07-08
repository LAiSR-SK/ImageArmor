# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from typing import Final, List

import torch
import torch.nn.functional as F
from torch import Tensor

from image_patriot.transform import (
    ColorConv,
    as_tensor,
    channel_conv,
    gradient_kernel,
)
from image_patriot.typing import ImageSeriesLike
from image_patriot.util import reduce_tensor


def haarpsi(
    x: ImageSeriesLike,
    y: ImageSeriesLike,
    chromatic: bool = True,
    downsample: bool = True,
    reduction: str = "mean",
) -> Tensor:  # TODO(Aibak): finish Docstrings
    """Computes the ``A Haar Wavelet-Based Perceptual Similarity Index <https://arxiv.org/abs/1607.06140>`__ (HaarPsi).
    Implementation taken from https://github.com/francois-rozet/piqa/blob/master/piqa/haarpsi.py
    
    :param x: a set of input images. Can be a torch Tensor, List of Pillow Images, or NDArray.
    :param y: a set of input images. Can be a torch Tensor, List of Pillow Images, or NDArray.
    :param chromatic: If True, converts the color space of the input images to 'YIQ'. If False, converts to 'Y'.
    :param downsample: If True, downsamples the input images.
    :param reduction: Determines the reduction operation to be applied to the output tensor. Could be 'mean', 'sum', etc.

    :returns: the FID between two images.
    """

    _x: Tensor = as_tensor(x)
    _y: Tensor = as_tensor(y)

    # Convert the color space of the input images
    convert: Final[ColorConv] = ColorConv("RGB", "YIQ" if chromatic else "Y")

    # Downsample the input images if required
    if downsample:
        _x = F.avg_pool2d(_x, 2, ceil_mode=True)
        _y = F.avg_pool2d(_y, 2, ceil_mode=True)

    # Convert the color space of the input images
    _x = convert(_x)
    _y = convert(_y)

    # Constants for the calculation
    n_kernels: Final[int] = 3
    c: float = 30 / 255**2  # Constant for the gradient similarity calculation
    alpha: Final[float] = 4.2  # Constant for the sigmoid function

    # Separate the Y channel from the input images
    y_x, y_y = _x[:, :1], _y[:, :1]

    # List to store the gradient similarities
    gs: List[Tensor] = []

    # Loop over the number of kernels
    for j in range(1, n_kernels + 1):
        kernel_size: Final[int] = int(2**j)  # Size of the kernel

        # Calculate the Haar wavelet kernel
        haar_kernel: Final[Tensor] = torch.outer(
            torch.ones(kernel_size) / kernel_size,
            torch.tensor([1.0, -1.0]).repeat_interleave(kernel_size // 2),
        )

        # Apply the gradient to the Haar wavelet kernel
        kernel: Tensor = gradient_kernel(haar_kernel).to(_x.device)

        # Apply the Haar filter (gradient)
        pad: Final[int] = kernel_size // 2
        g_x: Final[Tensor] = channel_conv(y_x, kernel, padding=pad)[
            ..., 1:, 1:
        ].abs()
        g_y: Final[Tensor] = channel_conv(y_y, kernel, padding=pad)[
            ..., 1:, 1:
        ].abs()

        if j < n_kernels:
            gs.append((2 * g_x * g_y + c) / (g_x**2 + g_y**2 + c))
        else:
            gs.append(g_x)
            gs.append(g_y)

    # Calculate the local similarities
    ls: Tensor = torch.stack(gs[:-2], dim=-1).mean(dim=-1)

    # Calculate the weights
    w: Tensor = torch.maximum(gs[-2], gs[-1])

    # If the input images have 3 channels (RGB)
    if _x.shape[1] == 3:
        # Separate the IQ channels from the input images
        iq_x, iq_y = _x[:, 1:], _y[:, 1:]

        # Apply the mean filter to the IQ channels
        m_x: Final[Tensor] = F.avg_pool2d(iq_x, 2, stride=1, padding=1)[
            ..., 1:, 1:
        ].abs()
        m_y: Final[Tensor] = F.avg_pool2d(iq_y, 2, stride=1, padding=1)[
            ..., 1:, 1:
        ].abs()

        # Calculate the chromatic similarities
        cs: Final[Tensor] = (2 * m_x * m_y + c) / (m_x**2 + m_y**2 + c)

        # Calculate the local similarities
        ls = torch.cat((ls, cs.mean(dim=1, keepdim=True)), dim=1)

        w = torch.cat((w, w.mean(dim=1, keepdim=True)), dim=1)

    hs: Final[Tensor] = torch.sigmoid(ls * alpha)

    hpsi: Final[Tensor] = (hs * w).sum(dim=(-1, -2, -3)) / w.sum(
        dim=(-1, -2, -3)
    )
    hpsi_l: Final[Tensor] = (torch.logit(hpsi) / alpha) ** 2

    return reduce_tensor(hpsi_l, reduction).detach()
