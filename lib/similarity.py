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
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image import VisualInformationFidelity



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



def psnr_similarity(x: ImageLike, 
         y: ImageLike, 
         reduction: str = 'mean', 
         convert_to_greyscale: bool = False) -> torch.Tensor:
    """Compute `Peak Signal-to-Noise Ratio <https://en.wikipedia.org/wiki/Peak_signal-to-noise_ratio>`_ (PSNR).
    Supports both greyscale and color images with RGB channel order.
    Implementation taken from `piq<https://github.com/photosynthesis-team/piq/blob/master/piq/psnr.py>`_.

    :param x An input image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param y A target image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param reduction Specifies the reduction type:
        ``'none'`` | ``'mean'`` | ``'sum'``. Default:``'mean'``
    :param convert_to_greyscale Convert RGB image to YIQ format and computes PSNR
        only on luminance channel if `True`. Compute on all 3 channels otherwise.

    :return PSNR Index of similarity between two images.
    """
    # Convert inputs to PyTorch tensors if they're not already
    _x: Tensor = as_tensor(x, batched=True)
    _y: Tensor = as_tensor(y, batched=True)
      
    # Constant for numerical stability
    EPS: Final[float] = 1e-8

    if (_x.size(1) == 3) and convert_to_greyscale:
        # Convert RGB image to YIQ and take luminance: Y = 0.299 R + 0.587 G + 0.114 B
        rgb_to_grey: Final[Tensor] = torch.tensor([0.299, 0.587, 0.114]).view(1, -1, 1, 1)
        _x: Tensor = torch.sum(_x * rgb_to_grey, dim=1, keepdim=True)
        _y: Tensor = torch.sum(_y * rgb_to_grey, dim=1, keepdim=True)

    mse: Final[Tensor] = torch.mean((_x - _y) ** 2, dim=[1, 2, 3])
    score: Final[Tensor] = - 10 * torch.log10(mse + EPS)
    if reduction == 'none':
        return score
    elif reduction == 'mean':
        return score.mean(dim=0)
    elif reduction == 'sum':
        return score.sum(dim=0)
    else:
        raise ValueError(f"lib::similarity::psnr_similarity received invalid reduction {reduction}. Expected one of {'none', 'mean', 'sum'}")



def fid_similarity(fake:ImageLike,
                 real:ImageLike) -> float:
    """Compute `Fréchet inception distance <https://arxiv.org/pdf/1706.08500.pdf>`_ (FID).
    Supports both greyscale and color images with RGB channel order.
    Implementation taken from `torcheval<https://pytorch.org/torcheval/main/generated/torcheval.metrics.FrechetInceptionDistance.html>`_.

    :param fake An input batch of images. Can be a torch Tensor, Pillow Image, or NDArray.
    :param real A target batch of images. Can be a torch Tensor, Pillow Image, or NDArray.


    :return FID Index of similarity between two images.
    """
    _fake = as_tensor(fake)
    _real = as_tensor(real)
    
    # Check if images are grayscale (i.e., have one channel)
    if _fake.shape[1] == 1:
        _fake = _fake.repeat(1, 3, 1, 1)
    if _real.shape[1] == 1:
        _real = _real.repeat(1, 3, 1, 1)

  
    fid = FrechetInceptionDistance(64)
    
    # Update FID with images
    fid.update((_fake * 255).to(torch.uint8), real=False)
    fid.update((_real * 255).to(torch.uint8), real=True)

    fid_score = fid.compute()

    return fid_score


def vif_similarity(image1:ImageLike,
                  image2:ImageLike) -> float:
    """Compute `Visual Information Fidelity <https://ieeexplore.ieee.org/abstract/document/1576816>`_ (VIF).
    Supports both greyscale and color images with RGB channel order.
    Implementation taken from `torchmetrics<https://lightning.ai/docs/torchmetrics/stable/image/visual_information_fidelity.html>`_.

    :param image1 An input image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param image2 A target image. Can be a torch Tensor, Pillow Image, or NDArray.


    :return VIF Index of similarity between two images.
    """
    vif = VisualInformationFidelity()
    _image1 = as_tensor(image1)
    _image2 = as_tensor(image2)
    score = vif(_image1, _image2)

    return score