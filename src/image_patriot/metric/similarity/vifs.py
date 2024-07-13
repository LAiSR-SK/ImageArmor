# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from typing import Final

import torch
from torch import Tensor
from torch.nn import functional as F

from image_patriot.transform import as_tensor
from image_patriot.transform.filter import fspecial_gauss
from image_patriot.typing import ImageSeriesLike


def vifs(
    img1: ImageSeriesLike, img2: ImageSeriesLike, channels: int = 3
) -> Tensor:
    """Compute `Visual Information Fidelity <https://ieeexplore.ieee.org/abstract/document/1576816/>`__ (VIFs).
    Supports both greyscale and color images with RGB channel order.
    Implementation taken from `IQA-optimization <https://github.com/dingkeyan93/IQA-optimization/blob/master/IQA_pytorch/VIFs.py>`__.

    :param img1: an set of input images. Can be a torch Tensor, List of Pillow Images, or NDArray.
    :param img2: a set of target images. Can be a torch Tensor, List of Pillow Images, or NDArray.
    :param channels: the number of channels.

    :returns: the VIFs similarities between two image sets.
    """
    eps: Final[float] = 1e-10
    sigma_nsq: int = 2

    _img1: Tensor = as_tensor(img1)
    _img2: Tensor = as_tensor(img2)

    if _img1.shape != _img2.shape:
        raise ValueError(
            f"img1 and img2 are of different shapes: {_img1.shape} and {_img2.shape}"
        )

    num: Tensor = torch.zeros(_img1.shape[0], device=_img1.device)
    den: Tensor = torch.zeros(_img1.shape[0], device=_img1.device)

    _img1 = _img1 * 255
    _img2 = _img2 * 255

    for scale in range(1, 5):
        N: int = 2 ** (4 - scale + 1) + 1
        win: Tensor = fspecial_gauss(N, N / 5, channels).to(_img1.device)

        if scale > 1:
            _img1 = F.conv2d(_img1, win, padding=0, groups=channels)
            _img2 = F.conv2d(_img2, win, padding=0, groups=channels)
            _img1 = _img1[:, :, 0::2, 0::2]
            _img2 = _img2[:, :, 0::2, 0::2]

        mu1: Final[Tensor] = F.conv2d(_img1, win, padding=0, groups=channels)
        mu2: Final[Tensor] = F.conv2d(_img2, win, padding=0, groups=channels)
        mu1_sq: Final[Tensor] = mu1 * mu1
        mu2_sq: Final[Tensor] = mu2 * mu2
        mu1_mu2: Final[Tensor] = mu1 * mu2
        sigma1_sq: Tensor = (
            F.conv2d(_img1 * _img1, win, padding=0, groups=channels) - mu1_sq
        )
        sigma2_sq: Tensor = (
            F.conv2d(_img2 * _img2, win, padding=0, groups=channels) - mu2_sq
        )
        sigma12: Tensor = (
            F.conv2d(_img1 * _img2, win, padding=0, groups=channels) - mu1_mu2
        )

        sigma1_sq = F.relu(sigma1_sq)
        sigma2_sq = F.relu(sigma2_sq)

        g: Tensor = sigma12 / (sigma1_sq + eps)
        sv_sq: Tensor = sigma2_sq - g * sigma12
        sigma1_sq = F.relu(sigma1_sq - eps)

        g = g.masked_fill(sigma2_sq < eps, 0)
        sv_sq = sv_sq.masked_fill(sigma2_sq < eps, 0)

        sv_sq[g < 0] = sigma2_sq[g < 0]
        g = F.relu(g)
        sv_sq = sv_sq.masked_fill(sv_sq < eps, eps)

        x = g**2 * sigma1_sq / (sv_sq + sigma_nsq) + 1
        y = sigma1_sq / sigma_nsq + 1
        num += torch.sum(torch.log10(x), dim=[1, 2, 3])
        den += torch.sum(torch.log10(y), dim=[1, 2, 3])

    score: Final[Tensor] = num / (den + 1e-12)
    return score
