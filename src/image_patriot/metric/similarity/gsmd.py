# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from typing import Final

import torch
from torch import Tensor
from torch.nn import functional as F

from image_patriot.transform import as_tensor
from image_patriot.typing import DeviceLike, ImageSeriesLike


def gsmd(
    reference: ImageSeriesLike, distortion: ImageSeriesLike, t: int = 170
) -> Tensor:
    """Gives the `Gradient Magnitude Similarity Deviation <https://arxiv.org/pdf/1308.3052/>`__ (GSMD) between a reference image and a distortion.
    Implementation taken from `IQA-Optimization <https://github.com/dingkeyan93/IQA-optimization/blob/master/IQA_pytorch/GMSD.py/>`__ and `IQA-torch <https://github.com/chaofengc/IQA-PyTorch/blob/main/pyiqa/archs/gmsd_arch.py>`_.

    :param reference: the reference images to compare to. Can be a list of Pillow images, torch Tensor, or NDArray.
    :param distortion: the distortion images to compare. Can be a list of Pillow images, torch Tensor, or NDArray.
    :param t: a numerical stability constant.

    :return: the GSMD scores between `reference` and `distortion`.
    """
    _reference: Final[Tensor] = as_tensor(reference) * 255
    _distortion: Final[Tensor] = as_tensor(distortion) * 255

    _dtype: Final[torch.dtype] = _distortion.dtype
    _device: Final[DeviceLike] = _distortion.device

    n_channels: Final[int] = _distortion.shape[1]

    dx: Tensor = (Tensor([[1, 0, -1], [1, 0, -1], [1, 0, -1]]) / 3.0).to(
        dtype=_dtype, device=_device
    )
    dy: Tensor = (Tensor([[1, 1, 1], [0, 0, 0], [-1, -1, -1]]) / 3.0).to(
        dtype=_dtype, device=_device
    )

    dx = dx.unsqueeze(0).unsqueeze(0).repeat(n_channels, 1, 1, 1)
    dy = dy.unsqueeze(0).unsqueeze(0).repeat(n_channels, 1, 1, 1)

    avg_kernel: Final[Tensor] = (
        torch.ones(n_channels, 1, 2, 2, requires_grad=False).to(
            dtype=_dtype, device=_device
        )
        / 4.0
    )

    Y1: Final[Tensor] = F.conv2d(
        _distortion, avg_kernel, stride=2, padding=0, groups=n_channels
    )
    Y2: Final[Tensor] = F.conv2d(
        _reference, avg_kernel, stride=2, padding=0, groups=n_channels
    )

    IxY1: Final[Tensor] = F.conv2d(
        Y1, dx, stride=1, padding=1, groups=n_channels
    )
    IyY1: Final[Tensor] = F.conv2d(
        Y1, dy, stride=1, padding=1, groups=n_channels
    )
    gradientMap1: Final[Tensor] = torch.sqrt(IxY1**2 + IyY1**2 + 1e-12)

    IxY2: Final[Tensor] = F.conv2d(
        Y2, dx, stride=1, padding=1, groups=n_channels
    )
    IyY2: Final[Tensor] = F.conv2d(
        Y2, dy, stride=1, padding=1, groups=n_channels
    )
    gradientMap2: Final[Tensor] = torch.sqrt(IxY2**2 + IyY2**2 + 1e-12)

    quality_map: Final[Tensor] = (2 * gradientMap1 * gradientMap2 + t) / (
        gradientMap1**2 + gradientMap2**2 + t
    )
    scores: Final[Tensor] = torch.std(
        quality_map.reshape(quality_map.shape[0], -1), dim=1
    )

    return scores.detach()
