# 2025 Steven Chiacchira
from argparse import ArgumentParser, Namespace
from pathlib import Path
from typing import Any, Final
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
    parser.add_argument("--out", type=Path, default="./a.png")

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


def immunize_img(
    img: torch.Tensor,
    diffuser: Any,
    steps: int,
    step_size: float,
    regularization: float,
) -> torch.Tensor:
    perturbation: torch.Tensor = torch.rand(
        img.shape, dtype=torch.half, requires_grad=True
    ).to("cuda")

    encoder: Any = diffuser.vae
    original_latent: Final[torch.Tensor] = encoder.encode(img)
    progress: tqdm = tqdm(range(steps))

    kept_perturbation: torch.Tensor = perturbation
    kept_constraint_loss: float = torch.inf

    for step in progress:
        latents: torch.Tensor = encoder(img + perturbation).sample
        delta_latents: torch.Tensor = torch.ravel(latents - original_latent)
        # delta_latent: torch.Tensor = torch.ravel(latents - original_latent)
        delta_img: torch.Tensor = torch.ravel(perturbation)

        norm_loss: torch.Tensor = torch.linalg.norm(torch.ravel(latents))
        delta_loss: torch.Tensor = torch.dot(delta_latents, delta_latents)
        constraint: torch.Tensor = torch.dot(delta_img, delta_img)

        loss: torch.Tensor = (regularization * constraint) + norm_loss

        progress.set_description(
            f"Δ: {norm_loss.item()} | C: {constraint.item()} | L: {loss.item()}"
        )

        grad: torch.Tensor = torch.autograd.grad(loss, perturbation)[0]

        if step < steps * 0.25:
            adj_step_size = step_size * 8
        if step < steps * 0.5:
            adj_step_size = step_size * 4
        elif step > steps * 0.75:
            adj_step_size = step_size * 2
        else:
            adj_step_size = step_size
            if constraint.item() <= kept_constraint_loss:
                kept_perturbation = perturbation

        perturbation -= grad.sign() * adj_step_size

    return torch.clamp(img + kept_perturbation, 0, 1)


def main() -> None:
    args = parse_args()
    img = Image.open(args.image)
    from_transform = Compose([PILToTensor()])
    to_transform = Compose([ToPILImage()])
    img = from_transform(img) / 255.0
    img = img.unsqueeze(0).to("cuda").to(torch.half)
    model = img_to_img_diffuser("cuda")

    immunized = to_transform(
        (immunize_img(img, model, 300, 1 / 255.0, 1) * 255)
        .squeeze(0)
        .to(torch.uint8)
    )

    immunized.save(args.out)


if __name__ == "__main__":
    main()
