# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""These tests aim to ensure the `SaliencyMapGenerator` module works properly with all images."""

from typing import List

from PIL import Image

from image_patriot.mask import SaliencyMapGenerator


def test_SaliencyMapGenerator(images: List[Image.Image]) -> None:
    generator: SaliencyMapGenerator = SaliencyMapGenerator()

    generator.blur_integrated(images)
    generator.gradient(images)
    generator.integrated(images)
    generator.xrai(images)
