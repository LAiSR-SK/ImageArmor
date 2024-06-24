# (c) 2024 LAiSR-SK
# This code is licensed under the MIT license (see LICENSE.md for details)
"""Module containing implementations for the `Fool-X` and `Target-X` algorithms."""

import copy
from typing import Final, Iterable, Optional, Union

import torch
from torch import Tensor
from torch.autograd import Variable
from torch.nn import Module
from tqdm import tqdm

from image_patriot.transform import as_tensor


def zero_gradients(x: Union[Iterable, Tensor]):
    """Recursively zero `x` and all attached tensor's gradients."""
    if isinstance(x, Tensor):
        if x.grad is not None:
            x.grad.detach_()
            x.grad.zero_()
    elif isinstance(x, Iterable):
        for elem in x:
            zero_gradients(elem)


def fool_x(
    image: Tensor,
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
    """
    _image: Final[Tensor] = Variable(
        as_tensor(
            image,
            batched=True,
            device=image.device,
            dtype=image.dtype,
            requires_grad=True,
        )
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


def target_x(
    image: Tensor,
    net: Module,
    target_label: int,
    eps: float = 0.05,
    overshoot: float = 0.02,
    max_iter: int = 50,
) -> Tensor:
    """Returns a perturbed image based on `image`.

    Uses the `Target-X algorithm <https://ieeexplore.ieee.org/stamp/stamp.jsp?tp=&arnumber=10197071>`_ to compute an adversarial example:

    Inputs:
    - original image x (`image`)
    - DNN model F (`net`)
    - target label y_t (`target_label`)
    - number of iterations N (`max_iter`)
    - epsilon value E (`eps`)

    Outputs the adversarial image x'

    initialize x' <- x
    initialize I_x <- F(x)                          # logits given by F from x I_x
    initialize w <- 0                               # perturbation vector w

    initialize y_o <- argmax I_x[0]                 # original label y_o
    initialize n <- 0                               # counter for the number of iterations
    while y_o != y_t && n <= N:
    |  g_{y_o} <- ∇F_{y_o}(x')                      # gradient of the original logit y_o with respect to x'
    |  g_{y_t} <- ∇F_{y_t}(x')                      # gradient of the target logit y_t with respect to x'
    |  D <- F(x')[y_t] - F(x')[y_o]                 # difference between target and original logits
    |  R <- g_{y_t} - g_{y_o}                       # difference between target gradient and original gradient
    |  P <- abs(D) / abs(R)_1 * abs(R) / abs(R)_1   # leap vector
    |  K <- sign(g_{y_t}) * E                       # FGSM-like guidance vector
    |  w <- w + P + K
    |  x' <- x' + w
    |  n <- n + 1
    end

    return x'

    :param image: an image as a Tensor.
    :param net: a torch classifier which outputs logits from an image.
    :param target_label: the target label to be used for the attack. Does not guarantee the returned image is predicted as `target_label`.
    :param eps: epsilon value for the guidance vector.
    :param overshoot: value used as a termination criterion to prevent vanishing updates. Defaults to 0.02.
    :param max_iter: the maximum number of iterations for Target-X. Defaults to 50.

    :returns: a new perturbed image using the Target-X algorithm.
    """
    _image: Final[Tensor] = Variable(
        as_tensor(
            image,
            batched=True,
            device=image.device,
            dtype=image.dtype,
            requires_grad=True,
        )
    )
    _perturbed_image: Tensor = Variable(
        copy.deepcopy(_image), requires_grad=True
    )

    # I_x <- F(x)
    _labels: Final[Tensor] = (
        net.forward(_image).flatten().argsort(descending=True)
    )

    # y_o <- I_x[0]
    _original_idx: Final[int] = int(_labels[0].item())
    # y_t
    _target_idx: int = int(
        (_labels == int(target_label)).nonzero()[0, 0].item()
    )
    _target_idx = int(_labels[_target_idx].item())

    # preallocation of w
    _perturbation: Tensor = torch.zeros(_image.shape, device=image.device)

    # while n <= N
    for _ in tqdm(range(max_iter), desc="Target-X"):
        _perturbed_logits: Final[Tensor] = net.forward(
            _perturbed_image
        ).squeeze(0)
        # & y_i != y_o
        if torch.argmax(_perturbed_logits.ravel(), dim=0) != _original_idx:
            break

        # g_{y_o} <- ∇F(y_o, F(x'))
        _perturbed_logits[_original_idx].backward(retain_graph=True)
        _original_grad: Final[Tensor] = _perturbed_image.grad.clone()  # type: ignore
        zero_gradients(_perturbed_image)

        # g_{y_t} <- ∇F(y_t, F(x'))
        _perturbed_logits[_target_idx].backward(retain_graph=True)
        _target_grad: Tensor = _perturbed_image.grad.clone()  # type: ignore
        zero_gradients(_perturbed_image)

        # D <- F(x')[y_t] - F(x')[y_o]
        _logit_diff: Final[Tensor] = (
            _perturbed_logits[_target_idx] - _perturbed_logits[_original_idx]
        )
        # R <- g_{y_t} - g_{y_o}
        _leap_vector: Final[Tensor] = _target_grad - _original_grad

        # P <- |D| / ||R||_1 * |R| / ||R||_1
        _projection: Tensor = torch.abs(_logit_diff) / torch.linalg.norm(
            _leap_vector.ravel(), ord=1
        )
        _projection = (
            _projection
            * _leap_vector
            / torch.linalg.norm(_leap_vector.ravel(), ord=1)
        )
        # w <- w + P + K
        _perturbation = (
            _perturbation + _projection + (eps * _target_grad.sign())
        )
        # x' <- x' + w
        _perturbed_image = _image + (1 + overshoot) * _perturbation

        _perturbed_image = torch.clamp(
            _perturbed_image, 0.0, 1.0
        )  #! original algorithm did not clamp the image
        _perturbed_image.retain_grad()

    return _perturbed_image.detach()
