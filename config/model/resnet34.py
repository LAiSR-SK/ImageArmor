# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from torch.nn import Module
from torchvision.models import resnet34

from image_patriot.typing import DeviceLike


def img_classifier(device: DeviceLike) -> Module:
    return resnet34().to(device)
