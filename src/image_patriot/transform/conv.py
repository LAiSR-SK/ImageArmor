# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Convolving transforms for torch Tensors."""

from typing import Dict, Final, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn import Module


def color_conv(
    x: Tensor,
    weight: Tensor,
    bias: Optional[Tensor] = None,
) -> Tensor:
    """To get color convolution of :math:`x` with the kernel `weight`.

    :param x: A tensor, :math:`(N, C, *)`.
    :param weight: A weight kernel, :math:`(C', C)`.
    :param bias: A bias vector, :math:`(C',)`.

    :return color convolution
    """

    return F.linear(x.movedim(1, -1), weight, bias).movedim(-1, 1)


RGB_TO_YIQ: Final[Tensor] = torch.tensor(
    [
        [0.299, 0.587, 0.114],
        [0.5969, -0.2746, -0.3213],
        [0.2115, -0.5227, 0.3112],
    ]
)

RGB_TO_LHM: Final[Tensor] = torch.tensor(
    [
        [0.2989, 0.5870, 0.1140],
        [0.3, 0.04, -0.35],
        [0.34, -0.6, 0.17],
    ]
)

RGB_TO_LMN: Final[Tensor] = torch.tensor(
    [
        [0.06, 0.63, 0.27],
        [0.30, 0.04, -0.35],
        [0.34, -0.6, 0.17],
    ]
)
_WEIGHTS: Dict[Tuple[str, str], Tensor] = {
    ("RGB", "YIQ"): RGB_TO_YIQ,  # HaarPSI
    ("RGB", "Y"): RGB_TO_YIQ[:1],  # GMSD
    ("RGB", "LHM"): RGB_TO_LHM,  # MDSI
    ("RGB", "LMN"): RGB_TO_LMN,  # VSI
    ("RGB", "L"): RGB_TO_LMN[:1],  # VSI
}


class ColorConv(Module):
    """To get Color convolution module.

    :param src: The source color space (e.g. `'RGB'`).
    :param dst: The destination color space (e.g. `'YIQ'`).

    :return Color convolution module.
    """

    def __init__(self, src: str, dst: str):
        super().__init__()

        assert (src, dst) in _WEIGHTS, f"Unknown {src} to {dst} conversion"

        self.register_buffer("weight", _WEIGHTS[(src, dst)])

    def forward(self, x: Tensor) -> Tensor:
        return color_conv(x, self.weight)


def channel_conv(
    x: Tensor,
    kernel: Tensor,
    padding: int = 0,
) -> Tensor:
    """To get the channel-wise convolution of :math:`x` with the kernel `kernel`.

    :param x: A tensor, :math:`(N, C, *)`.
    :param kernel: A kernel, :math:`(C', 1, *)`.
    :param padding: The implicit paddings on both sides of the input dimensions.

    :return the channel-wise convolution
    """

    D = kernel.dim() - 2
    assert D <= 3, "PyTorch only supports 1D, 2D or 3D convolutions."

    if D == 3:
        return F.conv3d(x, kernel, padding=padding, groups=x.shape[-4])
    elif D == 2:
        return F.conv2d(x, kernel, padding=padding, groups=x.shape[-3])
    elif D == 1:
        return F.conv1d(x, kernel, padding=padding, groups=x.shape[-2])
    else:
        return F.linear(x, kernel.expand(x.shape[-1]))
