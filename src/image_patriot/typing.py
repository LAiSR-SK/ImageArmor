# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Types common to ImagePatriot code.

Implements the following types:
- `DeviceLike` for types usable as torch devices (`str` and `torch.device`).
- `ImageLike` for types which can be read as images (`PIL.Image.Image`, `torch.Tensor`, and `numpy.typing.NDArray`).
- `MetricLike` for types which can be read as a metric (`float` or `str`).
"""

from typing import Union

from numpy.typing import NDArray
from PIL.Image import Image
from torch import Tensor, device

DeviceLike = Union[str, device]
ImageLike = Union[Tensor, Image, NDArray]
MetricLike = Union[float, str]
