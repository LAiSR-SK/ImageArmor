# 2024 Steven Chiacchira
"""Miscellaneous utilities for manipulating Tensors, NDArrays, and Pillow Images."""

from typing import Final, Optional, Union

import numpy as np
import torch
import torchvision.transforms as transforms
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor
from torch.nn import Module, Sequential


def as_ndarray(
    image: Union[NDArray, Tensor, Image.Image],
    batched: bool = False,
    dtype: np.dtype = np.float64,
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
        _image: Image.Image = image.copy().convert("RGB")
        _image: NDArray = np.array(_image)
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

    if _image.shape[0] == 1:  # if batched, make unbatched
        _image = np.squeeze(_image, 0)

    # if channels are not in (C, W, H)
    if len(_image.shape) == 3 and _image.shape[0] not in {1, 3}:
        _image = np.transpose(_image, (2, 0, 1))

    if batched:
        _image = np.expand_dims(_image, 0)

    return _image


def as_tensor(
    image: Union[NDArray, Tensor, Image.Image],
    batched: bool = False,
    dtype: Optional[torch.dtype] = None,
    device: Union[torch.device, str, None] = None,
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
        device = torch.get_default_dtype()

    if not isinstance(image, (Image.Image, np.ndarray, Tensor)):
        raise TypeError(
            f"util::as_tensor() received image of invalid type {type(image)}"
        )

    _image: NDArray = as_ndarray(image, batched=batched)
    _image: Tensor = torch.from_numpy(_image).to(device=device, dtype=dtype)
    _image = _image.requires_grad_(requires_grad)

    return _image


def as_pillow(image: Union[NDArray, Tensor, Image.Image]) -> Image.Image:
    """Converts `image` to a Pillow RGB image.

    :param image: the image to convert to a Pillow image.

    :returns: a new pillow image representing `iamge`.

    :raises TypeError: `image` must be an NDArray, torch Tensor, or Pillow Image.
    """
    if not isinstance(image, (Image.Image, np.ndarray, Tensor)):
        raise TypeError(
            f"util::as_pillow() received image of invalid type {type(image)}"
        )

    _image: NDArray = as_ndarray(image)
    _image *= 255

    _image = np.uint8(_image)

    if len(_image.shape) == 3:  # if non-greyscale, reorder channels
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
