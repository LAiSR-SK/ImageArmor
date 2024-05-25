# 2024 Steven Chiacchira
"""Code for comparing the similarity between two images.

Currently implements the following measures using `skimage`:
- `Structural Similarity <https://ieeexplore.ieee.org/document/1284395>`_.
"""
from IQA_pytorch import GSMD
from PIL import Image
import torch
from lib.typing import ImageLike
from lib.util import as_ndarray
from typing import Final
from numpy.typing import NDArray
from skimage.metrics import structural_similarity


def sr_similarity(image1: ImageLike, image2: ImageLike) -> float:
    """Gives the `Structural Similarity https://ieeexplore.ieee.org/document/6678238/`_ between two images.

    :param image1: the first image to compare. Can be a Pillow image, torch Tensor, or NDArray.
    :param image2: the second image to compare. Can be a Pillow image, torch Tensor, or NDArray.

    :returns: the structural similarity between `image1` and `image2`.
    """
    _image1: Final[NDArray] = as_ndarray(image1)
    _image2: Final[NDArray] = as_ndarray(image2)

    return structural_similarity(
        _image1, _image2, data_range=1.0, channel_axis=0
    )


def calculate_GSMD(image1_path: str, image2_path: str) -> float:
    """
    Code for comparing the similarity between two images using the Gradient Magnitude Similarity Deviation (GSMD).
    This function implements the GSMD measure using the `IQA_pytorch` library.
    
    :param image1_path: The path to the first image to compare. 
    :param image2_path: The path to the second image to compare.
    :return: The GSMD score between `image1` and `image2`.
    """
    # Load your images
    image1 = Image.open(image1_path)
    image2 = Image.open(image2_path)

    # Convert your images to tensors
    tensor1 = torch.Tensor(image1).permute(2, 0, 1).unsqueeze(0) / 255.0
    tensor2 = torch.Tensor(image2).permute(2, 0, 1).unsqueeze(0) / 255.0

    # Initialize the GSMD function
    D = GSMD()

    # Calculate the GSMD score
    score = D(tensor1, tensor2, as_loss=False)

    return score.item()

# Example usage:
print('GSMD score:', calculate_GSMD('path_to_image1.jpg', 'path_to_image2.jpg'))