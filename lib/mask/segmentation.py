# 2024 Steven Chiacchira
from typing import Final, List, Tuple, Union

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

_model: Module = torchvision.models.detection.maskrcnn_resnet50_fpn(
    pretrained=True, progress=True, num_classes=91
)


def segmentation_masks(
    image: Union[Image.Image, NDArray, Tensor], threshold: float = 0.5
) -> Tuple[List[str], NDArray]:  # TODO(Ezuharad): test, add documentation
    _image: Final[Tensor] = as_tensor(image, batched=True, device="cuda")
    with torch.no_grad():
        outputs: Final[Tensor] = _model(image)

    scores: Final[NDArray] = outputs[0]["scores"].detach().cpu().numpy()

    thresholded_preds_indices: Final[Tuple] = (scores > threshold).nonzero()[0]
    thresholded_preds_count: Final[int] = thresholded_preds_indices.shape[0]

    masks: NDArray = (
        (outputs[0]["masks"] > 0.5).squeeze().detach().cpu().numpy()
    )

    labels: Final[List[str]] = [
        _coco_instance_category_names[i] for i in outputs[0]["labels"]
    ]

    return labels, masks
