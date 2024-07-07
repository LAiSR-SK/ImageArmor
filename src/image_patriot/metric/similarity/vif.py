# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from typing import Final

from torch import Tensor
from torchmetrics.image.vif import VisualInformationFidelity

from image_patriot.transform import as_tensor
from image_patriot.typing import ImageSeriesLike


def vif(image1: ImageSeriesLike, image2: ImageSeriesLike) -> Tensor:
    """Compute `Visual Information Fidelity <https://ieeexplore.ieee.org/abstract/document/1576816/>`__ (VIF).
    Supports both greyscale and color images with RGB channel order.
    Implementation taken from `torchmetrics <https://lightning.ai/docs/torchmetrics/stable/image/visual_information_fidelity.html/>`__.

    :param image1: an set of input images. Can be a torch Tensor, List of Pillow Images, or NDArray.
    :param image2: a set of target images. Can be a torch Tensor, List of Pillow Images, or NDArray.

    :returns: the VIF similarities between two image sets.
    """
    _image1: Final[Tensor] = as_tensor(image1)
    _image2: Final[Tensor] = as_tensor(image2)
    return VisualInformationFidelity()(_image1, _image2).detach()
