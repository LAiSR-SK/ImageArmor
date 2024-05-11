# 2024 Steven Chiacchira
from typing import Final

import numpy as np
import torchvision.transforms as transforms
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor
from torch.nn import Module, Sequential


def pillow_to_array(img: Image.Image, batched: bool = False) -> NDArray:
    _img: Image.Image = img.convert("RGB")
    arr: NDArray = np.array(_img) / 255
    arr = np.transpose(arr, (2, 0, 1))

    if batched:
        arr = np.expand_dims(arr, 0)

    return arr


def array_to_pillow(arr: NDArray) -> Image.Image:
    if len(arr) == 4:
        _arr: NDArray = np.squeeze(arr, 0)
    else:
        _arr = arr
    _arr = np.transpose(_arr, (1, 2, 0))
    _arr *= 255
    _arr = np.uint8(_arr)

    return Image.fromarray(_arr)


def crop_tensor(tensor: Tensor, size: int) -> Tensor:
    transform: Final[Module] = Sequential(
        transforms.Resize(size), transforms.CenterCrop(size)
    )

    return transform(tensor)
