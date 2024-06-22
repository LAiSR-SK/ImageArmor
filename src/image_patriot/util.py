# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Miscellaneous utilities for manipulating Tensors, NDArrays, and Pillow Images."""

from typing import Final, Optional, Type

import numpy as np
import torch
import torchvision.transforms as transforms
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor
from torch.nn import Module, Sequential
from image_patriot.typing import DeviceLike, ImageLike
from torch import nn
import torch.nn.functional as F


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
    _image: Final[Tensor] = (
        torch.from_numpy(_image_array)
        .to(device=device, dtype=dtype)
        .requires_grad_(requires_grad)
    )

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
    yiq_weights: Final[Tensor] = torch.tensor(
        [
            [0.299, 0.587, 0.114],
            [0.5959, -0.2746, -0.3213],
            [0.2115, -0.5227, 0.3112],
        ],
        dtype=x.dtype,
        device=x.device,
    ).t()
    return torch.matmul(x.permute(0, 2, 3, 1), yiq_weights).permute(0, 3, 1, 2)


class ColorConv(nn.Module):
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


def gradient_kernel(kernel: Tensor) -> Tensor:
    """To get a `kernel` transformed into a gradient.

    :param kernel: A convolution kernel, ;math:`(K, K)`.

    :return The gradient kernel, :math:`(2, 1, K, K)`.
    """

    return torch.stack((kernel, kernel.t())).unsqueeze(1)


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


RGB_TO_YIQ = torch.tensor(
    [
        [0.299, 0.587, 0.114],
        [0.5969, -0.2746, -0.3213],
        [0.2115, -0.5227, 0.3112],
    ]
)

RGB_TO_LHM = torch.tensor(
    [
        [0.2989, 0.5870, 0.1140],
        [0.3, 0.04, -0.35],
        [0.34, -0.6, 0.17],
    ]
)

RGB_TO_LMN = torch.tensor(
    [
        [0.06, 0.63, 0.27],
        [0.30, 0.04, -0.35],
        [0.34, -0.6, 0.17],
    ]
)
_WEIGHTS = {
    ("RGB", "YIQ"): RGB_TO_YIQ,  # HaarPSI
    ("RGB", "Y"): RGB_TO_YIQ[:1],  # GMSD
    ("RGB", "LHM"): RGB_TO_LHM,  # MDSI
    ("RGB", "LMN"): RGB_TO_LMN,  # VSI
    ("RGB", "L"): RGB_TO_LMN[:1],  # VSI
}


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


def reduce_tensor(x: Tensor, reduction: str = "mean") -> Tensor:
    """To get the reduction of :math:`x`.

    :param x: A tensor, :math:`(*,)`.
    :param reduction: Specifies the reduction type:
        `'none'`, `'mean'` or `'sum'`.

    :return the reduction of x
    """

    if reduction == "mean":
        return x.mean()
    elif reduction == "sum":
        return x.sum()

    return x
