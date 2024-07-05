# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""These tests aim to ensure the `image_patriot.mask.face` module works properly with all images."""
from typing import Final, List

from PIL import Image
from torch import Tensor
from torchvision.transforms import ToPILImage

from image_patriot.transform import as_pillow
from image_patriot.mask import face_bounding_box_mask

def test_face_bounding_box_mask(images: List[Image.Image]) -> None:
  for image in images:
    mask: Final[Tensor] = face_bounding_box_mask(image)[0]

    print((mask * 255).max())

    # ToPILImage()(mask * 255).show()

