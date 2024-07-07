# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
from typing import Any, Dict, Final, Optional

import torch
import torchvision
from torch import Tensor
from torch.nn import Module

from image_patriot.transform import as_tensor
from image_patriot.typing import DeviceLike, ImageLike


def segmentation_masks(
    image: ImageLike,
    threshold: float = 0.5,
    model: Module = (
        torchvision.models.detection.maskrcnn_resnet50_fpn(
            weights=torchvision.models.detection.MaskRCNN_ResNet50_FPN_Weights.COCO_V1,
            progress=True,
            num_classes=91,
        )
    ),
    device: Optional[DeviceLike] = None,
    dtype: Optional[torch.dtype] = None,
) -> Dict[str, Tensor]:
    """Generates a set of segmentation masks and their respective labels using `maskrcnn_resnet50_fpn`.

    Generates segmentation masks and their labels in `image` using `model`. `threshold` indicates the minimum certainty value needed for keeping the mask (defaults to 0.5).

    :param image: the image to segment using the model. Should be an NDArray, Tensor, or Pillow image.
    :param threshold: minimum certainty needed for identifying a mask. Defaults to `0.5`. Should be in the range [0, 1].
    :param model: the RCNN model to use for predicting the masks. Ensure that predictions are given as a dictionary. Defaults to 'torchvision.models.detection.maskrcnn_resnet50_fpn`. See the `Mask R-CNN <https://arxiv.org/abs/1703.06870>`_ paper for details on the model and `coco dataset <https://cocodataset.org/>`_ for details on the training data.
    :param device: the device to use for running `model`. The output will be returned on device `device`. Defaults to torch's default device.
    :param dtype: the dtype to use for running `model`. The output will be returned as type `dtype`. Defaults to torch's default dtype.

    :returns: a dictionary with the following key value pairs:
        - "boxes": a tensor of the shape (B, 4), representing bounding boxes. The elements along the 0th axis are the four coordinates defining the top left and bottom right box corners respectively:

        __Diagram__
        ```
        ([0][0], [0][1])-+
        | BOUNDING BOX   |
        |                |
        |                |
        |                |
        |                |
        +-([1][0], [1][1])
        ```

        - "labels": the predicted label of each object instance batched along the 0th axis.
        - "scores": the prediction confidence of each object instance batched along the 0th axis. Will be greater than or equal to `threshold`.
        - "masks" : the masks for each object instance batched along the 0th axis.

    :raises RuntimeError: `image` must represent exactly 1 image.
    """
    if device is None:
        device = torch.get_default_device()
    if dtype is None:
        dtype = torch.get_default_dtype()

    model = model.to(device=device, dtype=dtype).eval()

    _image: Final[Tensor] = as_tensor(
        image,
        dtype=dtype,
        device=device,
    )

    if _image.shape[0] != 1:  # TODO(Ezuhrad): could this be vectorized?
        raise RuntimeError(
            f"Received image with multiple images ({_image.shape}). Consider using a for loop"
        )

    with torch.no_grad():
        outputs: Final[Dict[str, Any]] = model(_image)[0]

    kept_indices: Final[int] = (
        (outputs["scores"] >= threshold).nonzero().shape[0]
    )

    for key in outputs.keys():
        outputs[key] = outputs[key][0:kept_indices]

    boxes: Final[Tensor] = outputs["boxes"]
    new_boxes: Final[Tensor] = torch.zeros((boxes.shape[0], 2, 2))

    for idx, box in enumerate(boxes):
        new_boxes[idx][0][0] = box[0]
        new_boxes[idx][0][1] = box[1]
        new_boxes[idx][1][0] = box[2]
        new_boxes[idx][1][1] = box[3]

    outputs["boxes"] = new_boxes

    return outputs
