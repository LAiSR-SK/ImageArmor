# 2024 Steven Chiacchira
from typing import Callable, Final, Optional, Tuple

import torch
from torch import Tensor
from torch.nn import Module

from lib.attack.metric import distance
from lib.typing import MetricLike


def EncodedTargetDist(
    model: Module, target: Optional[Tensor] = None, metric: MetricLike = 2.0
) -> Callable:
    """Generates a new Callable from latent diffusion model `model` which takes an input `X` and returns the gradient of encoded `X`'s mean's distance from `target` with respect to `X`.

    Given latent diffusion model `model`, this objective function gives the l-`p` distance between the encoding of `X` given by the LDM's encoder and `target`.

    :param model: a latent diffusion model. The distance of its encoder's mean to `target` is the objective function which is differentiated to find the gradient.
    :param target: an encoded vector of the same shape as `X`'s encoding. Defaults to the zero vector.
    :param metric: either the p-norm to use to measure the distance between encoded `X`'s mean and `target` or a string type distance. Metrics are defined in the `lib::attack::metric::MetricEnum` enum. Defaults to `2.0` (l-2 metric).

    :returns: a Callable which takes in tensor `X` and returns a tuple containing the gradient of the objective with respect to `X` and the objective value.
    """
    def returnable(X: Tensor) -> Tuple[Tensor, Tensor]:
        X.requires_grad_(True)
        encoded: Final[Tensor] = model.vae.encode(X).latent_dist.mean
        if target is None:
            _target: Tensor = torch.zeros(
                encoded.shape, dtype=encoded.dtype, device=X.device
            )
        else:
            _target: Tensor = target

        loss: Final[Tensor] = Tensor(distance(encoded, _target, metric, output_tensor=True))

        (grad,) = torch.autograd.grad(loss, [X])

        return grad.detach(), loss

    return returnable


def DecodedTargetDist(
    model: Module,
    target: Optional[Tensor] = None,
    metric: MetricLike = 2.0,
    output_mask: Optional[Tensor] = None,
) -> Callable:
    """Generates a new Callable from latent diffusion model `model` which takes an input `X` and returns the gradient of the autoencoded input's mean's distance from `target` with respect to `X`.

    Given latent diffusion model `model`, this objective function gives the l-`p` distance between the autoencoded `X` given by the LDM's encoder-decoder pair and `target`. Note that this objective does not consider any diffusion steps.

    :param model: a latent diffusion model. The distance of its autoencoder's sampled output to `target` is the objective function which is differentiated to find the gradient.
    :param target: an output vector of the same shape as `X`. Defaults to the zero vector.
    :param metric: either the p-norm to use to measure the distance between the output of `Model` and `target` or a string type distance. Metrics are defined in the `lib::attack::metric::Metric` enum. Defaults to `2.0` (l-2 metric).
    :param output_mask: a batched mask which is applied to the autoencoder's output before calculating the distance.

    :returns: a Callable which takes in tensor `X` and returns a tuple containing the gradient of the objective with respect to `X` and the objective value.
    """

    def returnable(X: Tensor) -> Tuple[Tensor, Tensor]:
        X.requires_grad_(True)
        decoded: Tensor = model.vae(X).sample
        if target is None:
            _target: Tensor = torch.zeros(
                decoded.shape, dtype=decoded.dtype, device=X.device
            )
        else:
            _target: Tensor = target.unsqueeze(0)

        nonlocal output_mask
        if output_mask is not None and output_mask.shape[0] != 1:
            output_mask = output_mask.unsqueeze(0)

        if output_mask is not None:
            decoded = decoded * output_mask
            _target = _target * output_mask

        loss: Final[Tensor] = Tensor(distance(decoded, _target, metric, output_tensor=True))

        (grad,) = torch.autograd.grad(loss, [X])

        return grad.detach(), loss

    return returnable
