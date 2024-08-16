# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from torch.nn import Module
from torchvision.models import resnet34


def img_classifier() -> Module:
    return resnet34()
