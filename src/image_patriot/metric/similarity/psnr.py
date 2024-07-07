# This code is licensed under the MIT license (see LICENSE.md for details)
# (c) 2024 LAiSR-SK
from typing import Final

import torch
from torch import Tensor

from image_patriot.transform import as_tensor
from image_patriot.typing import ImageSeriesLike
from image_patriot.util import reduce_tensor


def psnr(
    x: ImageSeriesLike,
    y: ImageSeriesLike,
    reduction: str = "mean",
    convert_to_greyscale: bool = False,
) -> Tensor:
    """Computes the `Peak Signal-to-Noise Ratio <https://en.wikipedia.org/wiki/Peak_signal-to-noise_ratio/>`__ (PSNR).
    Supports both greyscale and color images with RGB channel order.
    Implementation taken from `piq <https://github.com/photosynthesis-team/piq/blob/master/piq/psnr.py/>`__.

    :param x: a set of input images. Can be a torch Tensor, List of Pillow Images, or NDArray.
    :param y: a set of target images. Can be a torch Tensor, List of Pillow Images, or NDArray.
    :param reduction: Specifies the reduction type:
        ``'none'`` | ``'mean'`` | ``'sum'``. Default:``'mean'``
    :param convert_to_greyscale: Convert RGB image to YIQ format and computes PSNR only on luminance channel if `True`. Compute on all 3 channels otherwise.

    :returns: the PSNR indices of similarity between `x` and `y`.
    """
    # Convert inputs to PyTorch tensors if they're not already
    _x: Tensor = as_tensor(x)
    _y: Tensor = as_tensor(y)

    # Constant for numerical stability
    EPS: Final[float] = 1e-8

    if (_x.size(1) == 3) and convert_to_greyscale:
        # Convert RGB image to YIQ and take luminance: Y = 0.299 R + 0.587 G + 0.114 B
        rgb_to_grey: Final[Tensor] = torch.tensor([0.299, 0.587, 0.114]).view(
            1, -1, 1, 1
        )
        _x: Tensor = torch.sum(_x * rgb_to_grey, dim=1, keepdim=True)
        _y: Tensor = torch.sum(_y * rgb_to_grey, dim=1, keepdim=True)

    mse: Final[Tensor] = torch.mean((_x - _y) ** 2, dim=[1, 2, 3])
    score: Final[Tensor] = -10 * torch.log10(mse + EPS)

    return reduce_tensor(score, reduction).detach()
