# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Functions for drawing masks from bounding boxes of detected faces in images. Uses the `face_recognition` module."""

from typing import Final, List, Optional, Tuple

import face_recognition
import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor
from torchvision.utils import draw_bounding_boxes

from image_patriot.transform import as_pillow
from image_patriot.typing import DeviceLike, ImageLike


def face_bounding_box_mask(
    image: ImageLike,
    device: Optional[DeviceLike] = None,
    dtype: Optional[torch.dtype] = None,
) -> Tensor:
    """Creates masks allowing operation on regions containing human faces in `image`.

    :param image: the image to create a mask from.
    :param device: the device to put the result onto. Defaults to torch's default device.
    :param dtype: the dtype to be used for the output. Defaults to torch's default dtype.

    :returns: a mask allowing operation on regions containing human faces in `image`.

    :raises RuntimeError: `image` must represent exactly 1 image.
    """
    if device is None:
        device = torch.get_default_device()
    if dtype is None:
        dtype = torch.get_default_dtype()

    _image_pillows: List[Image.Image] = as_pillow(image)
    if len(_image_pillows) != 1:  # TODO(Ezuhrad): could this be vectorized?
        raise RuntimeError(
            f"Received image with multiple images ({len(_image_pillows)}). Consider using a for loop"
        )
    _image: NDArray = np.array(  # face_recognition does this weird
        _image_pillows.pop()
    )

    face_locations: List[Tuple[int, int, int, int]] = (
        face_recognition.face_locations(_image)
    )

    image_result: Tensor = torch.zeros(
        torch.Size([1]) + _image.shape[:2], dtype=torch.uint8
    )

    for loc in face_locations:
        _loc: List[int] = [  # convert to mX, mY, MX, MY format
            loc[3],
            loc[0],
            loc[1],
            loc[2],
        ]
        box: Final[Tensor] = torch.tensor(_loc).unsqueeze(0)

        image_result = draw_bounding_boxes(
            image_result, box, width=0, colors="white", fill=True
        )

    image_result = (  # rescale down from 100 to 1
        image_result.to(dtype=torch.float64) / 100
    ).to(dtype=dtype, device=device)
    return image_result
