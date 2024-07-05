# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""These tests aim to ensure the `image_patriot.mask.saliency` module works properly with all images."""

from typing import List

from PIL import Image

from image_patriot.mask import SaliencyMapGenerator
from image_patriot.transform import as_pillow


def test_SaliencyMapGenerator(images: List[Image.Image]) -> None:
    generator: SaliencyMapGenerator = SaliencyMapGenerator()

    for image in images:
        as_pillow(generator.blur_integrated(image))
        as_pillow(generator.gradient(image))
        as_pillow(generator.integrated(image))
        as_pillow(generator.xrai(image))
