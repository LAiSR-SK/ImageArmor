# 2025 Steven Chiacchira
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Final, Optional
from PIL import Image
import torch
from torch.nn.functional import cosine_similarity
from torchvision.transforms import Compose, PILToTensor, ToPILImage
from diffusers import (
    EulerAncestralDiscreteScheduler,
    StableDiffusionInstructPix2PixPipeline,
)

from tqdm import tqdm


def parse_args() -> Namespace:
    parser: ArgumentParser = ArgumentParser("perturb_l2")
    parser.add_argument("image", type=Path)
    parser.add_argument("--out", "-o", type=Path, default="./a.png")
    parser.add_argument("--mask", "-k", type=Path, default=None)

    return parser.parse_args()


def img_to_img_diffuser(
    device: torch.device | str,
) -> StableDiffusionInstructPix2PixPipeline:
    diffuser = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        # "stabilityai/stable-diffusion-xl-base-1.0",
        "timbrooks/instruct-pix2pix",  # newer model
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)
    diffuser.scheduler = EulerAncestralDiscreteScheduler.from_config(
        diffuser.scheduler.config
    )
    return diffuser.to(device)


def immunize_min_H(
    img: torch.Tensor,
    diffuser: Any,
    steps: int,
    step_size: float,
    epsilon: float,
    kappa: float = 1,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if mask is None:
        mask = torch.ones(img.shape)

    perturbation: torch.Tensor = (
        0.5
        - torch.rand(img.shape, dtype=torch.half, requires_grad=True).to(
            "cuda"
        )
    ) * epsilon * mask

    kept_perturbation: torch.Tensor = perturbation
    kept_loss: float = torch.inf

    encoder: Any = diffuser.vae

    original_distr = diffuser.vae.encode(img).latent_dist
    original_mean: torch.Tensor = original_distr.mean

    progress: tqdm = tqdm(range(steps))
    for step in progress:
        curr_distr: torch.Tensor = encoder.encode(
            img + perturbation
        ).latent_dist
        curr_mean: torch.Tensor = curr_distr.mean
        curr_var: torch.Tensor = curr_distr.var
        curr_logvar: torch.Tensor = curr_distr.logvar

        # D_KL ~ CE here, so we use this derivation https://stanford.edu/~jduchi/projects/general_notes.pdf
        # Note we want the "true distribution" to be unit, so we have P2 with var I, mu

        # we take the sum of logs for numerical stability
        # and ignore the unit distribution here because it is going to be 0
        quotient: torch.Tensor = -torch.sum(torch.log(curr_logvar).ravel())

        # trace can be viewed as the Hadamar product sum, which simplifies to this
        cov_trace: torch.Tensor = kappa * torch.sum(torch.ravel(curr_var))

        mean_diff: torch.Tensor = original_mean - curr_mean
        mal_norm: torch.Tensor = (1 / kappa) * torch.sum(mean_diff * mean_diff)

        loss: torch.Tensor = quotient + cov_trace + mal_norm

        progress.set_description(f"H: {loss.item()} | L: {loss.item()}")

        grad: torch.Tensor = torch.autograd.grad(loss, perturbation)[0]

        if step < steps * 0.25:
            adj_step_size = step_size * 8
        if step < steps * 0.5:
            adj_step_size = step_size * 4
        elif step > steps * 0.75:
            adj_step_size = step_size * 2
        else:
            adj_step_size = step_size

        perturbation -= grad.sign() * adj_step_size * mask
        perturbation = torch.clamp(perturbation, -epsilon, epsilon)

        perturbation = perturbation
        perturbation.grad = None
        mask.grad = None

        if kept_loss >= loss:
            kept_perturbation = perturbation

    return torch.clamp(img + (kept_perturbation), 0, 1)


def immunize_max_ce(
    img: torch.Tensor,
    diffuser: Any,
    steps: int,
    step_size: float,
    epsilon: float,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if mask is None:
        mask = torch.ones(img.shape)
    perturbation: torch.Tensor = (
        0.5
        - torch.rand(img.shape, dtype=torch.half, requires_grad=True).to(
            "cuda"
        )
    ) * epsilon * mask

    kept_perturbation: torch.Tensor = perturbation
    kept_loss: float = torch.inf

    encoder: Any = diffuser.vae

    original_distr = diffuser.vae.encode(img).latent_dist
    original_mean: torch.Tensor = original_distr.mean
    original_var: torch.Tensor = original_distr.var

    progress: tqdm = tqdm(range(steps))
    for step in progress:
        curr_distr: torch.Tensor = encoder.encode(
            img + perturbation
        ).latent_dist
        curr_mean: torch.Tensor = curr_distr.mean
        curr_var: torch.Tensor = curr_distr.var
        curr_logvar: torch.Tensor = curr_distr.logvar

        # D_KL ~ CE here, so we use this derivation https://stanford.edu/~jduchi/projects/general_notes.pdf
        # Note we want the "true distribution" to be unit, so we have P2 with var I, mu

        # we take the sum of logs for numerical stability
        # and ignore the unit distribution here because it is going to be 0
        quotient: torch.Tensor = -torch.sum(torch.log(curr_logvar).ravel())

        # trace can be viewed as the Hadamar product sum, which simplifies to this

        # for delta-maximizing
        cov_trace_del_max: torch.Tensor = torch.sum(curr_var * original_var)

        # last component is effectively the u2's square length

        # for delta-maximizing
        mean_diff: torch.Tensor = original_mean - curr_mean
        mal_norm: torch.Tensor = torch.sum(
            mean_diff * (1 / original_var) * mean_diff
        )

        loss: torch.Tensor = quotient + cov_trace_del_max + mal_norm

        progress.set_description(f"H: {loss.item()} | L: {loss.item()}")

        grad: torch.Tensor = torch.autograd.grad(loss, perturbation)[0]

        if step < steps * 0.25:
            adj_step_size = step_size * 8
        if step < steps * 0.5:
            adj_step_size = step_size * 4
        elif step > steps * 0.75:
            adj_step_size = step_size * 2
        else:
            adj_step_size = step_size

        perturbation -= grad.sign() * adj_step_size
        perturbation = torch.clamp(perturbation, -epsilon, epsilon)

        perturbation = perturbation * mask
        perturbation.grad = None
        mask.grad = None

        if kept_loss >= loss:
            kept_perturbation = perturbation * mask

    return torch.clamp(img + kept_perturbation, 0, 1)


def load_image_tensor(path: Path) -> torch.Tensor:
    img: Image.Image | torch.Tensor = Image.open(path).convert("RGB")
    img = PILToTensor()(img) / 255.0

    return img.unsqueeze(0).to("cuda").to(torch.half)


def main() -> None:
    img = load_image_tensor(args.image)
    mask: Optional[torch.Tensor] = (
        load_image_tensor(args.mask) if args.mask is not None else None
    )
    model = img_to_img_diffuser("cuda")

    print(torch.bincount(mask.to(torch.uint8).ravel()))

    to_transform = Compose([ToPILImage()])
    immunized = to_transform(
        (immunize_min_H(img, model, 100, 1 / 255.0, 16 / 255, 1, mask) * 255)
        .squeeze(0)
        .to(torch.uint8)
    )

    immunized.save(args.out)


if __name__ == "__main__":
    args = parse_args()
    main()
