# 2024 Steven Chiacchira, Aibak Aljadaya
"""Code for comparing the similarity between two images.

Currently implements the following measures using `skimage`:
- `Structural Similarity <https://ieeexplore.ieee.org/document/1284395>`_ (SR).
- `Gradient Magnitude Similarity Deviation <https://arxiv.org/pdf/1308.3052>`_ (GSMD).
"""
import torch
from torch.nn import functional as F
from torch import Tensor
from lib.typing import DeviceLike, ImageLike
from lib.util import as_ndarray, as_tensor
from typing import Final
from numpy.typing import NDArray
from skimage.metrics import structural_similarity


def sr_similarity(image1: ImageLike, image2: ImageLike) -> float:
    """Gives the `Structural Similarity <https://ieeexplore.ieee.org/document/1284395/>`_ (SR) between two images. Implemented used `skimage`.

    :param image1: the first image to compare. Can be a Pillow image, torch Tensor, or NDArray.
    :param image2: the second image to compare. Can be a Pillow image, torch Tensor, or NDArray.

    :returns: the structural similarity between `image1` and `image2`.
    """
    _image1: Final[NDArray] = as_ndarray(image1)
    _image2: Final[NDArray] = as_ndarray(image2)

    return structural_similarity(
        _image1, _image2, data_range=1.0, channel_axis=0
    ).item()


def gsmd_similarity(reference: ImageLike, distortion: ImageLike, t: int = 170) -> float:
    """Gives the `Gradient Magnitude Similarity Deviation <https://arxiv.org/pdf/1308.3052>`_ (GSMD) between a reference image and a distortion.
    Implementation taken from `IQA-Optimization<https://github.com/dingkeyan93/IQA-optimization/blob/master/IQA_pytorch/GMSD.py>`_ and `IQA-torch <https://github.com/chaofengc/IQA-PyTorch/blob/main/pyiqa/archs/gmsd_arch.py>`_.
    
    :param reference: The reference image to compare. Can be a PIllow image, torch Tensor, or NDArray. 
    :param distortion: The distortion image to compare. Can be a Pillow image, torch Tensor, or NDArray.
    :param t: numerical stability constant.

    :return: The GSMD score between `reference` and `distortion`.
    """
    _reference: Tensor = as_tensor(reference, batched=True) * 255
    _distortion: Tensor = as_tensor(distortion, batched=True) * 255

    _dtype: torch.dtype = _distortion.dtype
    _device: DeviceLike = _distortion.device

    n_channels: Final[int] = _distortion.shape[1]

    dx: Tensor = (Tensor([[1, 0, -1], [1, 0, -1], [1, 0, -1]]) / 3.0).to(dtype=_dtype, device=_device)
    dy: Tensor = (Tensor([[1, 1, 1], [0, 0, 0], [-1, -1, -1]]) / 3.0).to(dtype=_dtype, device=_device)
    
    dx = dx.unsqueeze(0).unsqueeze(0).repeat(n_channels, 1, 1, 1)
    dy = dy.unsqueeze(0).unsqueeze(0).repeat(n_channels, 1, 1, 1)

    avg_kernel: Final[Tensor] = torch.ones(n_channels, 1, 2, 2).to(dtype=_dtype, device=_device) / 4.0

    Y1: Final[Tensor] = F.conv2d(_distortion, avg_kernel, stride=2, padding=0, groups=n_channels)
    Y2: Final[Tensor] = F.conv2d(_reference, avg_kernel, stride=2, padding=0, groups=n_channels)

    IxY1: Final[Tensor] = F.conv2d(Y1, dx, stride=1, padding=1, groups=n_channels)
    IyY1: Final[Tensor] = F.conv2d(Y1, dy, stride=1, padding=1, groups=n_channels)
    gradientMap1: Final[Tensor] = torch.sqrt(IxY1**2 + IyY1**2 + 1e-12)

    IxY2: Final[Tensor] = F.conv2d(Y2, dx, stride=1, padding=1, groups=n_channels)
    IyY2: Final[Tensor] = F.conv2d(Y2, dy, stride=1, padding=1, groups=n_channels)
    gradientMap2: Final[Tensor] = torch.sqrt(IxY2**2 + IyY2**2 + 1e-12)

    quality_map: Final[Tensor] = (2 * gradientMap1 * gradientMap2 + t) / (gradientMap1**2 + gradientMap2**2 + t)
    score: Final[Tensor] = torch.std(quality_map.view(quality_map.shape[0], -1), dim=1)

    return score.item()