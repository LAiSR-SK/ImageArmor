# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from typing import Final

import torch
import torchmetrics
from torch import Tensor
from torchmetrics.image.fid import FrechetInceptionDistance

from image_patriot.transform import as_tensor
from image_patriot.typing import ImageLike


def fid(fake: ImageLike, real: ImageLike, feature: int = 64) -> float:
    """Computes the `Fréchet inception distance <https://arxiv.org/pdf/1706.08500.pdf/>`__ (FID).
    Supports both greyscale and color images with RGB channel order.
    Implementation taken from `torcheval <https://pytorch.org/torcheval/main/generated/torcheval.metrics.FrechetInceptionDistance.html>`__.

    :param fake: an input image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param real: a target image. Can be a torch Tensor, Pillow Image, or NDArray.
    :param feature: the layer of the `inceptionv3 <https://en.wikipedia.org/wiki/Inceptionv3/>`__ model to use for extraction. Can be any of {64, 192, 768, 2048}. Defaults to `64`.

    :returns: the FID between two images.
    """
    # TODO(Ezuharad): vectorize
    _fake: Tensor = as_tensor(fake).squeeze(0)
    _real: Tensor = as_tensor(real).squeeze(0)

    # Check if images are grayscale (i.e., have one channel)
    if _fake.shape[1] == 1:
        _fake = _fake.repeat(1, 3, 1, 1)
    if _real.shape[1] == 1:
        _real = _real.repeat(1, 3, 1, 1)

    fid: Final[torchmetrics.Metric] = FrechetInceptionDistance(feature)

    # Update FID with images
    fid.update((_fake * 255).to(torch.uint8), real=False)
    fid.update((_real * 255).to(torch.uint8), real=True)

    fid_score: Final[Tensor] = fid.compute()

    return fid_score.item()
