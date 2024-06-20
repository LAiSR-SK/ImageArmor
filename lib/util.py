# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Miscellaneous utilities for manipulating Tensors, NDArrays, and Pillow Images."""

from typing import Final, Optional, Type

import numpy as np
import torch
from torch import nn
import torchvision.transforms as transforms
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor
from torch.nn import Module, Sequential
import torch.fft as fft
from lib.typing import DeviceLike, ImageLike
from typing import Tuple
from typing import List
import torch.nn.functional as F
import math
def as_ndarray(
    image: ImageLike,
    batched: bool = False,
    dtype: Type = np.float64,
) -> NDArray:
    """Converts `image` to an ndarray in the range [0, 1] and dimensions (H, W), (C, H, W) or (B, C, H, W).

    Converts `image` (an NDArray, Tensor, or PIL Image) to an NDArray in the range [0, 1] and dimensions (H, W), (C, H, W) or (B, C, H, W). Allocates new memory for the output with datatype `dtype`.

    :param image: the image to convert to an NDArray.
    :param batched: `True` for (B, C, H, W) or (B, H, W) dimensions and `False` for (C, H, W) or (H, W) dimensions. Defaults to `False`.
    :param dtype: the dtype to use for the new array. Defaults to `np.float64`.

    :returns: a new numpy array representing `image`.

    :raises TypeError: `image` must be an NDArray, torch Tensor, or Pillow Image.
    """
    if isinstance(image, Image.Image):
        _image_pil: Image.Image = image.copy().convert("RGB")
        _image: NDArray = np.array(_image_pil)
    elif isinstance(image, np.ndarray):
        _image: NDArray = np.copy(image)
    elif isinstance(image, Tensor):
        _image: NDArray = image.clone().detach().to(device="cpu").numpy()
    else:
        raise TypeError(
            f"util::as_ndarray received image of invalid type {type(image)}"
        )

    _image = _image.astype(dtype)

    if _image.max() >= 1.1:  # if in [0, 1], move to [0, 255]
        _image /= 255  #! is it best to heuristically assume this is the range?

    if len(_image.shape) == 4:  # if batched, make unbatched
        _image = np.squeeze(_image, 0)
    elif len(_image.shape) == 2:  # if 2d grayscale, add channel dimension
        _image = np.expand_dims(_image, 0)


    # if channels are not in (C, W, H)
    if len(_image.shape) == 3 and _image.shape[0] not in {1, 3}:
        _image = np.transpose(_image, (2, 0, 1))

    if batched:
        _image = np.expand_dims(_image, 0)

    return _image


def as_tensor(
    image: ImageLike,
    batched: bool = False,
    dtype: Optional[torch.dtype] = None,
    device: Optional[DeviceLike] = None,
    requires_grad: bool = False,
) -> Tensor:
    """Converts `image` to a Tensor in the range [0, 1] and dimensions (H, W), (C, H, W) or (B, C, H, W).

    Converts `image` (an NDArray, Tensor, or PIL Image) to a Tensor in the range [0, 1] and dimensions (H, W), (C, H, W) or (B, C, H, W). Allocates new memory for the output and attaches it to `device` with datatype `dtype`.

    :param image: the image to convert to a Tensor.
    :param batched: `True` for (B, C, H, W) or (B, H, W) dimensions and `False` for (C, H, W) or (H, W) dimensions. Defaults to `False`.
    :param dtype: the dtype to use for the new tensor. Defaults to torch's default dtype.
    :param device: the device to use for the new tensor. Defaults to torch's default device.
    :param requires_grad: `True` to make the resulting Tensor require gradient, `False` otherwise. Defaults to `False`.

    :returns: a new torch Tensor representing `image`.

    :raises TypeError: `image` must be an NDArray, torch Tensor, or Pillow Image.
    """
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.get_default_device()

    if not isinstance(image, (Image.Image, np.ndarray, Tensor)):
        raise TypeError(
            f"util::as_tensor() received image of invalid type {type(image)}"
        )

    _image_array: Final[NDArray] = as_ndarray(image, batched=batched)
    _image: Final[Tensor] = torch.from_numpy(_image_array).to(device=device, dtype=dtype).requires_grad_(requires_grad)

    return _image


def as_pillow(image: ImageLike) -> Image.Image:
    """Converts `image` to a Pillow RGB image.

    :param image: the image to convert to a Pillow image.

    :returns: a new pillow image representing `image`.

    :raises TypeError: `image` must be an NDArray, torch Tensor, or Pillow Image.
    """
    if not isinstance(image, (Image.Image, np.ndarray, Tensor)):
        raise TypeError(
            f"util::as_pillow() received image of invalid type {type(image)}"
        )

    _image: NDArray = as_ndarray(image)
    _image *= 255

    _image = _image.astype(np.uint8)

    if len(_image.shape) == 3:  # if non-grayscale, reorder channels
        _image = np.transpose(_image, (1, 2, 0))

    return Image.fromarray(_image)


def square_crop(image: Tensor, size: int) -> Tensor:
    """Centers and crops `image` to shape `size x size`.

    :param image: the image to crop as a Tensor.
    :param size: the size to crop `image` to.

    :returns: the cropped image.

    :raises TypeError: `image` must be a torch Tensor.
    """
    if not isinstance(image, Tensor):
        raise TypeError(
            f"util::square_crop() received image of invalid type {type(image)}"
        )

    transform: Final[Module] = Sequential(
        transforms.Resize(size), transforms.CenterCrop(size)
    )

    return transform(image)


def rgb_to_yiq(x: torch.Tensor) -> torch.Tensor:
    """Converts a batch of RGB images to a batch of YIQ images.

    :param x Batch of images with shape (N, 3, H, W) in RGB colour space.
        
    :returns: Batch of images with shape (N, 3, H, W) in YIQ colour space.
    """
    yiq_weights: Final[Tensor] = torch.tensor([
        [0.299, 0.587, 0.114],
        [0.5959, -0.2746, -0.3213],
        [0.2115, -0.5227, 0.3112]], dtype=x.dtype, device=x.device).t()
    return torch.matmul(x.permute(0, 2, 3, 1), yiq_weights).permute(0, 3, 1, 2)

RGB_TO_YIQ = torch.tensor([
    [0.299, 0.587, 0.114],
    [0.5969, -0.2746, -0.3213],
    [0.2115, -0.5227, 0.3112],
])

RGB_TO_LHM = torch.tensor([
    [0.2989, 0.5870, 0.1140],
    [0.3, 0.04, -0.35],
    [0.34, -0.6, 0.17],
])

RGB_TO_LMN = torch.tensor([
    [0.06, 0.63, 0.27],
    [0.30, 0.04, -0.35],
    [0.34, -0.6, 0.17],
])
_WEIGHTS = {
    ('RGB', 'YIQ'): RGB_TO_YIQ,  # HaarPSI
    ('RGB', 'Y'): RGB_TO_YIQ[:1],  # GMSD
    ('RGB', 'LHM'): RGB_TO_LHM,  # MDSI
    ('RGB', 'LMN'): RGB_TO_LMN,  # VSI
    ('RGB', 'L'): RGB_TO_LMN[:1],  # VSI
}

def gradient_kernel(kernel: Tensor) -> Tensor:
    """ To get a `kernel` transformed into a gradient.

    :param kernel: A convolution kernel, ;math:`(K, K)`.
    
    :return The gradient kernel, :math:`(2, 1, K, K)`.
    """

    return torch.stack((kernel, kernel.t())).unsqueeze(1)


def filter_grid(x: Tensor) -> Tuple[Tensor, Tensor]:
    """To get the (quadrant-shifted) frequency grid for :math:`x`.

        :param x: A tensor, :math:`(*, H, W)`.
    
        :return The radius and phase tensors, both :math:`(H, W)`.
    """

    H, W = x.shape[-2:]

    u = (torch.arange(H).to(x) - H // 2) / (H - H % 2)
    v = (torch.arange(W).to(x) - W // 2) / (W - W % 2)

    u = fft.ifftshift(u)[:, None]
    v = fft.ifftshift(v)[None, :]

    r = torch.sqrt(u ** 2 + v ** 2)
    phi = torch.atan2(-v, u)

    return r, phi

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

def channel_convs(
    x: Tensor,
    kernels: List[Tensor],
    padding: int = 0,
) -> Tensor:
    """To get the channel-wise convolution of :math:`x` with the series of
    kernel `kernels`.

        :param x: A tensor, :math:`(N, C, *)`.
        :param kernels: A list of kernels, each :math:`(C', 1, *)`.
        :param padding: The implicit paddings on both sides of the input dimensions.

        :return channel-wise convolution
    """

    if padding > 0:
        pad = (padding,) * (2 * x.dim() - 4)
        x = F.pad(x, pad=pad)

    for k in kernels:
        x = channel_conv(x, k)

    return x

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

class ColorConv(nn.Module):
    """To get Color convolution module.

        :param src: The source color space (e.g. `'RGB'`).
        :param dst: The destination color space (e.g. `'YIQ'`).

        :return Color convolution module.
    """

    def __init__(self, src: str, dst: str):
        super().__init__()

        assert (src, dst) in _WEIGHTS, f"Unknown {src} to {dst} conversion"

        self.register_buffer('weight', _WEIGHTS[(src, dst)])

    def forward(self, x: Tensor) -> Tensor:
        return color_conv(x, self.weight)


def rgb_to_xyz(x: Tensor, value_range: float = 1.0) -> Tensor:
    """Converts from sRGB to (CIE) XYZ <https://wikipedia.org/wiki/SRGB>_.

        :param x: a tensor
        :param value_range: The value range :math:`L` of the inputs (usually 1 or 255).

        :return the results of converting sRGB 
    """

    x = x / value_range
    x = torch.where(
        x <= 0.04045,
        x / 12.92,
        ((x + 0.055) / 1.055) ** 2.4,
    )

    weight = torch.tensor([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])

    return color_conv(x, weight.to(x))


def xyz_to_lab(x: Tensor) -> Tensor:
    """Converts from (CIE) XYZ to (CIE) LAB <https://wikipedia.org/wiki/CIELAB_color_space>_.
    
    :param x: a tensor

    return the results of converting (CIE) XYZ
    """

    illuminants = torch.tensor([0.964212, 1.0, 0.825188])  # D50
    delta = 6 / 29

    x = color_conv(x, torch.diag(illuminants.to(x)))
    x = torch.where(
        x > delta ** 3,
        x ** (1 / 3),
        x / (3 * delta ** 2) + 4 / 29,
    )

    weight = torch.tensor([
        [0.0, 116.0, 0.0],
        [500.0, -500.0, 0.0],
        [0.0, 200.0, -200.0],
    ])

    bias = torch.tensor([-16.0, 0.0, 0.0])

    return color_conv(x, weight.to(x), bias.to(x))

def scharr_kernel() -> Tensor:
    """To get the Scharr kernel <https://wikipedia.org/wiki/Scharr_operator>_.
        
        :return The kernel, :math:`(3, 3)`.
    """
    return torch.outer(
        torch.tensor([3.0, 10.0, 3.0]) / 16,
        torch.tensor([1.0, 0.0, -1.0]),
    )

def log_gabor(f: Tensor, f_0: float, sigma_f: float) -> Tensor:
    """To get the log-Gabor filter of :math:`f` <https://wikipedia.org/wiki/Log_Gabor_filter>_.

        :param f: A frequency tensor, :math:`(*,)`.
        :param f_0: The center frequency :math:`f_0`.
        :param sigma_f: The bandwidth (log-)deviation :math:`\sigma_f`.

        :return The filter tensor, :math:`(*,)`.
    """
    return torch.exp(-(f / f_0).log() ** 2 / (2 * sigma_f ** 2))

def l2_norm(
    x: torch.Tensor,
    dim: int,
    keepdim: bool = False,
) -> torch.Tensor:
    """To get the :math:`L_2` norm of :math:`x` <https://wikipedia.org/wiki/Norm_(mathematics)>_.
        
        :param x: A tensor, :math:`(*,)`.
        :param dim: The dimension along which to calculate the norm.
        :param keepdim: Whether the output tensor has `dim` retained or not.
        
        :return the results of L2 normalize
    """

    x = x.square()
    x = x.sum(dim=dim, keepdim=keepdim)
    x = x.sqrt()

    return x

def downsample(x: Tensor, resolution: int = 256):
    """To downsample :math:`x` to a target resolution.

        :param x: A tensor, :math:`(N, C, H, W)`.
        :param resolution: The target resolution :math:`R`.

        :return The downsampled tensor, :math:`(N, C, H / f, W / f)` where :math:`f = \lfloor
        \frac{\min(H, W)}{R} \rfloor`.
    """

    N, C, H, W = x.shape

    factor = math.floor(min(H, W) / resolution)

    if factor > 1:
        return F.avg_pool2d(x, kernel_size=factor, ceil_mode=True)
    else:
        return x

def reduce_tensor(x: Tensor, reduction: str = 'mean') -> Tensor:
    """To get the reduction of :math:`x`.

        :param x: A tensor, :math:`(*,)`.
        :param reduction: Specifies the reduction type:
            `'none'`, `'mean'` or `'sum'`.
        
        :return the reduction of x
    """

    if reduction == 'mean':
        return x.mean()
    elif reduction == 'sum':
        return x.sum()

    return x