# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Transforms between Tensors, NDArrays, and Pillow Images."""

from typing import Final, List, Optional, Type, Union

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor

from image_patriot.transform.conv import color_conv
from image_patriot.typing import DeviceLike, ImageLike, ImageSeriesLike


def as_ndarray(
    image: Union[ImageLike, ImageSeriesLike],
    dtype: Type = np.float64,
) -> NDArray:
    """Converts `image` to an ndarray in the range [0, 1] and dimensions (B, C, H, W).

    Converts `image` (an NDArray, Tensor, or PIL Image) to an NDArray in the range [0, 1] and dimensions (B, C, H, W). Allocates new memory for the output with datatype `dtype`.

    :param image: the image to convert to an NDArray.
    :param dtype: the dtype to use for the new array. Defaults to `np.float64`.

    :returns: a new numpy array representing `image`.

    :raises TypeError: `image` must be an NDArray, torch Tensor, Pillow Image or List of Pillow Images.
    """
    if isinstance(image, List):
        if len(image) == 0:
            return np.empty(0)
        _image_pil_list: List[NDArray] = [
            np.array(img.copy().convert("RGB")) for img in image
        ]
        _image: NDArray = np.asarray(_image_pil_list)
    elif isinstance(image, Image.Image):
        _image_pil: Image.Image = image.copy().convert("RGB")
        _image: NDArray = np.expand_dims(np.array(_image_pil), 0)
    elif isinstance(image, np.ndarray):
        _image: NDArray = np.copy(image)
    elif isinstance(image, Tensor):
        _image: NDArray = image.clone().detach().to(device="cpu").numpy()
    else:
        raise TypeError(
            f"image_patriot.typing.as_ndarray received image of invalid type {type(image)}"
        )

    _image = _image.astype(dtype)
    if _image.min() <= -2.0:  # if in [-1, 1], move to [0, 1]. There is a lot of variability introduced by dtypes, so 2.0 is deemed a "safe" threshold
        _image += 1
        _image /= 2
    if _image.max() >= 2.0:  # if in [0, 255], move to [0, 1]
        _image /= 255  #! is it best to heuristically assume this is the range?

    while len(_image.shape) < 4:
        _image = np.expand_dims(_image, 0)

    # if channels are not in (B, C, W, H)
    if _image.shape[1] not in {1, 3}:
        _image = np.transpose(_image, (0, 3, 1, 2))

    _image = _image.clip(0, 1)

    return _image


def as_tensor(
    image: Union[ImageLike, ImageSeriesLike],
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

    :raises TypeError: `image` must be an NDArray, torch Tensor, Pillow Image, or list of Pillow Images.
    """
    if dtype is None:
        dtype = torch.get_default_dtype()
    if device is None:
        device = torch.get_default_device()

    if not isinstance(image, (Image.Image, np.ndarray, Tensor, List)):
        raise TypeError(
            f"image_patriot.transform.typing.as_tensor() received image of invalid type {type(image)}"
        )

    _image_array: Final[NDArray] = as_ndarray(image)
    _image: Final[Tensor] = (
        torch.from_numpy(_image_array)
        .to(device=device, dtype=dtype)
        .requires_grad_(requires_grad)
    )

    return _image


def as_pillow(image: Union[ImageLike, ImageSeriesLike]) -> List[Image.Image]:
    """Converts `image` to a list of Pillow RGB images.

    :param image: the image to convert to a list of Pillow images.

    :returns: a new list of pillow images representing `image`.

    :raises TypeError: `image` must be an NDArray, torch Tensor, Pillow Image or list of Pillow Images.
    """
    if not isinstance(image, (Image.Image, np.ndarray, Tensor, List)):
        raise TypeError(f"received image of invalid type {type(image)}")

    _image: NDArray = as_ndarray(image)
    # TODO(Ezuharad): this is a big hack; we should find the root cause of these weird numbers
    while _image.max() < 2.0 and _image.max() != 0:
        print(_image.max())
        _image *= 255

    _image = np.clip(_image, 0, 255)
    _image = np.transpose(_image, (0, 2, 3, 1))

    # grayscale case
    if _image.shape[3] == 1:
        _image = np.tile(_image, (1, 1, 1, 3))

    _image = _image.astype(np.uint8)

    return [Image.fromarray(_image[i]) for i in range(_image.shape[0])]
