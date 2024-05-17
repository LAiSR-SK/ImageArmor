# 2024 Steven Chiacchira
from typing import Final, List, Tuple, Union

import numpy as np
import torch
import torchvision
from numpy.typing import NDArray
from PIL import Image
from torch import Tensor
from torch.nn import Module

from lib.utils import as_tensor

_coco_instance_category_names: Final[List[str]] = [
    "__background__",
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "N/A",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "N/A",
    "backpack",
    "umbrella",
    "N/A",
    "N/A",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "N/A",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "N/A",
    "dining table",
    "N/A",
    "N/A",
    "toilet",
    "N/A",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "N/A",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]

_model: Module = (
    torchvision.models.detection.maskrcnn_resnet50_fpn(
        pretrained=True, progress=True, num_classes=91
    )
    .to("cuda")
    .eval()
)


def segmentation_masks(
    image: Union[Image.Image, NDArray, Tensor],
    threshold: float = 0.5,
) -> Tuple[List[str], NDArray]:
    """Generates a set of segmentation masks and their respective labels using `maskrcnn_resnet50_fpn`.

    Generates segmentation masks and their labels in `image` using `maskrcnn_resnet50_fpn` from `torchvision.models`. `threshold` indicates the minimum certainty value needed for keeping the mask (defaults to 0.5).

    See the `Mask R-CNN <https://arxiv.org/abs/1703.06870>`_ paper for details on the model and `coco dataset <https://cocodataset.org/>`_ for details on the training data.

    :param image: the image to segment using the model. Should be an NDArray, Tensor, or Pillow image.
    :param threshold: minimum certainty needed for identifying a mask. Should be in the range [0, 1].

    :returns: a tuple containg a list of string labels and an NDArray containing the masks batched along the first dimension.
    """
    _image: Final[Tensor] = as_tensor(
        image, batched=True, dtype=torch.float, device="cuda"
    )
    with torch.no_grad():
        outputs: Final[Tensor] = _model(_image)

    masks: NDArray = (
        (outputs[0]["masks"] > threshold).squeeze().detach().cpu().numpy()
    )

    labels: Final[List[str]] = [
        _coco_instance_category_names[i] for i in outputs[0]["labels"]
    ]

    return labels, masks.astype(np.float64)
