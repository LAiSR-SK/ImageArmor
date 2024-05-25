# 2024 Steven Chiacchira
"""Types common to library code.

Implements the following types:
- `DeviceLike` for types usable as torch devices (`str` and `torch.device`).
- `ImageLike` for types which can be read as images (`PIL.Image.Image`, `torch.Tensor`, and `numpy.typing.NDArray`).
"""

from typing import Union
from numpy.typing import NDArray
from PIL.Image import Image
from torch import Tensor, device

DeviceLike = Union[str, device]
ImageLike = Union[Tensor, Image, NDArray]
