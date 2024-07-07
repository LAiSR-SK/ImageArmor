# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from typing import Final, Optional

import torch
from torch import Tensor

import image_patriot.transform
from image_patriot.transform import (
    ColorConv,
    as_tensor,
    channel_conv,
    gradient_kernel,
    sdsp,
    sdsp_filter,
)
from image_patriot.typing import ImageSeriesLike
from image_patriot.util import reduce_tensor


def vsi(
    x: ImageSeriesLike,
    y: ImageSeriesLike,
    chromatic: bool = True,
    downsample: bool = True,
    kernel: Optional[Tensor] = None,
    reduction: str = "mean",
) -> Tensor:
    """Computes the Visual Saliency-based Index https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=8515201`__ (VSI) for image quality assessment.

    :param x: input images. Can be a
    :param y: target image tensor.
    :param chromatic: flag to indicate if chromatic conversion is needed. Defaults to `True`.
    :param downsample: boolean flag to indicate if downsampling is needed. Defaults to `True`.
    :param kernel: optional kernel tensor. If None, the gradient of the `Scharr kernel <https://wikipedia.org/wiki/Scharr_operator>`__ is used.
    :param reduction: specifies the reduction to apply to the output. Defaults to 'mean'.

    :returns: The VSI indices of similarity between `x` and `y`.
    """
    if kernel is None:
        # The Scharr kernel <https://wikipedia.org/wiki/Scharr_operator>_.
        scharr_kernel = torch.outer(
            torch.tensor([3.0, 10.0, 3.0]) / 16,
            torch.tensor([1.0, 0.0, -1.0]),
        )
        kernel = gradient_kernel(scharr_kernel)

    convert: ColorConv = ColorConv("RGB", "LMN" if chromatic else "L")

    _x: Tensor = as_tensor(x)
    _y: Tensor = as_tensor(y)

    # Downsample
    if downsample:
        _x = image_patriot.transform.downsample(_x, 256)
        _y = image_patriot.transform.downsample(_y, 256)

    # Visual saliency
    filter: Final[Tensor] = sdsp_filter(_x)

    vs_x: Final[Tensor] = sdsp(_x, filter, 1.0)
    vs_y: Final[Tensor] = sdsp(_y, filter, 1.0)

    # RGB to L(MN)
    x = convert(_x)
    y = convert(_y)

    # VSI
    c1: Final[float] = 1.27
    c2: Final[float] = 386 / 255**2
    c3: Final[float] = 130 / 255**2
    alpha: Final[float] = 0.4
    beta: Final[float] = 0.02

    l_x, l_y = _x[:, :1], _y[:, :1]

    vs_m: Final[Tensor] = torch.max(vs_x, vs_y)
    s_vs: Tensor = (2 * vs_x * vs_y + c1) / (vs_x**2 + vs_y**2 + c1)

    pad: Final[int] = kernel.shape[-1] // 2

    g_x: Final[Tensor] = torch.linalg.norm(
        channel_conv(l_x, kernel, padding=pad), dim=1, ord=2
    )
    g_y: Final[Tensor] = torch.linalg.norm(
        channel_conv(l_y, kernel, padding=pad), dim=1, ord=2
    )

    s_g: Final[Tensor] = (2 * g_x * g_y + c2) / (g_x**2 + g_y**2 + c2)

    # Chrominance similarity
    if _x.shape[1] == 3:
        mn_x, mn_y = _x[:, 1:], _y[:, 1:]

        s_c: Tensor = (2 * mn_x * mn_y + c3) / (mn_x**2 + mn_y**2 + c3)
        s_c = s_c.prod(dim=1)

        s_c = torch.complex(s_c, torch.zeros_like(s_c))
        s_c_beta = (s_c**beta).real

        s_vs *= s_c_beta

    # Visual Saliency-based Index
    s: Final[Tensor] = s_vs * s_g**alpha
    vsi: Final[Tensor] = (s * vs_m).sum(dim=(-1, -2)) / vs_m.sum(dim=(-1, -2))
    return reduce_tensor(vsi, reduction).detach()
