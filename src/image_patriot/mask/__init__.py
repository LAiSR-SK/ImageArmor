# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Module including a set of functions and objects for computing masks from images.

Implements methods for computing masks from images using saliency maps, bounding boxes, and object segmentation methods.

Currently supported saliency maps include:
- `Vanilla <https://scholar.google.com/scholar?q=Visualizing+higher-layer+features+of+a+deep+network&btnG=&hl=en&as_sdt=0%2C22>` gradients.
- `SmoothGrad <https://arxiv.org/abs/1706.03825>`.
- `Integrated Gradients <https://arxiv.org/abs/1703.01365>`_.
- `XRAI <https://arxiv.org/abs/1906.02825>`_.
- `Blur Integrated Gradients <https://arxiv.org/abs/2004.03383>`_
and are implemented by the PAIR code `saliency` module.

Object segmentation is supported by `Mask-R CNN`.
"""

from image_patriot.mask.face import face_bounding_box_mask
from image_patriot.mask.SaliencyMapGenerator import SaliencyMapGenerator
from image_patriot.mask.segmentation import segmentation_masks
from image_patriot.mask.util import mask_from_percentile, random_mask

__all__ = [
    "face_bounding_box_mask",
    "SaliencyMapGenerator",
    "segmentation_masks",
    "mask_from_percentile",
    "random_mask",
]
