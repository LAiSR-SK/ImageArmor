# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Implementation of the `Fool-X` algorithm."""

import copy
from typing import Final, Optional, Union

import torch
from torch import Tensor
from torch.autograd import Variable
from torch.nn import Module
from tqdm import tqdm

from image_patriot.attack.classifier.util import zero_gradients
from image_patriot.transform import as_tensor
from image_patriot.typing import ImageLike


def fool_x(
    image: ImageLike,
    net: Module,
    eps: float = 0.05,
    n_classes: int = 10,
    overshoot: float = 0.02,
    max_iter: int = 50,
) -> Tensor:
    """Returns a perturbed image based on `image` using the Fool-X algorithm

    :param image: an image as a Tensor.
    :param net: a torch classifier which outputs logits from an image.
    :param eps: epsilon value for the guidance vector.
    :param n_classes: the number of classes to consider for perturbation. Defaults to 10.
    :param overshoot: value used as a termination criterion to prevent vanishing updates. Defaults to 0.02.
    :param max_iter: the maximum number of iterations for Fool-X. Defaults to 50.

    :returns: a new perturbed image using the Fool-X method.

    :raises RuntimeError: `image` must represent exactly 1 image.
    """
    _image: Final[Tensor] = Variable(
        as_tensor(
            image,
            requires_grad=True,
        )
    )
    if _image.shape[0] != 1:
        raise RuntimeError(
            f"Received x with multiple images ({_image.shape}). Consider using a for loop"
        )

    _perturbed_image: Tensor = Variable(
        copy.deepcopy(_image), requires_grad=True
    )

    _labels: Final[Tensor] = (
        net.forward(_image).flatten().argsort(descending=True)[:n_classes]
    )
    _original_idx: Final[int] = int(_labels[0].item())

    _total_r: Tensor = torch.zeros(_image.shape)

    for _ in tqdm(range(max_iter), desc="Fool-X"):
        _perturbed_logits: Final[Tensor] = net.forward(
            _perturbed_image
        ).squeeze(0)
        if torch.argmax(_perturbed_logits.ravel(), dim=0) != _original_idx:
            break

        _perturbed_logits[_original_idx].backward(retain_graph=True)
        _original_grad: Final[Tensor] = _perturbed_image.grad.clone()  # type: ignore
        zero_gradients(_perturbed_image)

        _max_projection: Union[Tensor, int] = -1
        _max_perturbation: Optional[Tensor] = None
        for _curr_idx in range(1, n_classes):
            _curr_label: Final[int] = int(_labels[_curr_idx].item())

            _perturbed_logits[_curr_label].backward(retain_graph=True)
            _curr_grad: Final[Tensor] = _perturbed_image.grad.clone()  # type: ignore
            zero_gradients(_perturbed_image)

            _curr_perturbation: Final[Tensor] = _curr_grad - _original_grad
            _curr_projection: Tensor = (
                _perturbed_logits[_curr_label]
                - _perturbed_logits[_original_idx]
            ).detach()
            _curr_projection = torch.abs(_curr_projection) / torch.linalg.norm(
                _curr_perturbation.ravel(), ord=1
            )

            if _curr_projection > _max_projection:
                _max_projection = _curr_projection
                _max_perturbation = _curr_perturbation

        _curr_r: Final[Tensor] = (
            _max_projection  # type: ignore
            * _max_perturbation
            / torch.linalg.norm(_max_perturbation.ravel(), ord=1)
        )
        _total_r += _curr_r + (eps * _curr_grad.sign())  # type: ignore

        _perturbed_image = _image + (1 + overshoot) * _total_r
        _perturbed_image = torch.clamp(
            _perturbed_image, 0.0, 1.0
        )  #! original algorithm did not clamp the image
        _perturbed_image.requires_grad_()

    return _perturbed_image.detach()
