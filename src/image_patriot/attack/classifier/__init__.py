# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Code for attacking classifier models. Currently implemented algorithms include:
- `Fool-X`
- `Target-X <https://ieeexplore.ieee.org/document/10197071>`__
"""

from image_patriot.attack.classifier.fool_x import fool_x
from image_patriot.attack.classifier.target_x import target_x

__all__ = ["fool_x", "target_x"]
