# ImageArmor Delta-Max — Batch folder processing
# Full implementation matching the ImageArmor paper (Algorithm 1, Equation 2).
#
# Fixes applied vs previous version:
#   1. Mask support added (optional per-image binary masks)
#   2. Square 512x512 resize option to match paper exactly
#   3. Line 5 (mask apply) added inside the PGD loop
#   4. Runs both ε=16/255 and ε=32/255 in one call if RUN_BOTH_EPSILONS=True
#
# Paper settings:
#   n=100 PGD steps | η=1/255 | ε∈{16/255, 32/255}
#   Model: timbrooks/instruct-pix2pix (float16)
#   Loss: L = ||E(x+δ) − E(x)||²₂   [Eq. 2]
#   Update: δ ← δ + η·sign(∇L(x+δ)) [Alg. 1 line 4]

import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
from torchvision.transforms import PILToTensor, ToPILImage
from diffusers import (
    EulerAncestralDiscreteScheduler,
    StableDiffusionInstructPix2PixPipeline,
)
from tqdm import tqdm


INPUT_FOLDER  = "/home/aljadaaa/Documents/ImagePatriot/script/images_in"
OUTPUT_FOLDER = "/home/aljadaaa/Documents/ImagePatriot/script/images_out"


MASK_FOLDER = None

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}

STEPS   = 100           
ETA     = 1 / 255.0     
EPSILON = 16 / 255.0   


RUN_BOTH_EPSILONS = False


SQUARE_CROP = True
TARGET_SIZE = 512

DEVICE = "cuda"


def load_pipeline(device: str) -> StableDiffusionInstructPix2PixPipeline:
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        "timbrooks/instruct-pix2pix",
        torch_dtype=torch.float16,
        safety_checker=None,
    ).to(device)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(
        pipe.scheduler.config
    )
    return pipe



def resize_aspect(img: Image.Image, max_size: int) -> Image.Image:
    """
    Resize so the longest edge = max_size.
    Dimensions snapped to multiples of 8 (VAE requirement).
    Preserves aspect ratio — output may not be square.
    """
    w, h = img.size
    scale = max_size / max(w, h)
    new_w = max(int(w * scale) // 8 * 8, 8)
    new_h = max(int(h * scale) // 8 * 8, 8)
    if (new_w, new_h) != (w, h):
        img = img.resize((new_w, new_h), Image.LANCZOS)
    return img


def resize_square(img: Image.Image, size: int) -> Image.Image:
    """
    Resize shortest edge to size, then center-crop to size×size.
    Matches the paper's 512×512 evaluation setup exactly.
    """
    w, h = img.size
    scale = size / min(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    w, h = img.size
    left = (w - size) // 2
    top  = (h - size) // 2
    img  = img.crop((left, top, left + size, top + size))
    return img


def load_image_tensor(path: Path, device: str,
                       square_crop: bool, target_size: int) -> torch.Tensor:
    """Load image as (1, C, H, W) float32 tensor in [0, 1]."""
    img = Image.open(path).convert("RGB")
    if square_crop:
        img = resize_square(img, target_size)
    else:
        img = resize_aspect(img, target_size)
    return PILToTensor()(img).unsqueeze(0).to(device).float() / 255.0


def load_mask_tensor(mask_path: Path, image_tensor: torch.Tensor,
                      device: str) -> torch.Tensor:
    """
    Load a binary mask and resize to match the image tensor.
    Returns (1, C, H, W) float32 tensor with values in {0, 1}.
    White pixels (≥128) → 1 (perturb here).
    Black pixels (<128) → 0 (leave alone).
    """
    _, _, H, W = image_tensor.shape
    mask = Image.open(mask_path).convert("L")       
    mask = mask.resize((W, H), Image.NEAREST)       
    mask_t = PILToTensor()(mask).unsqueeze(0).to(device).float() / 255.0
    mask_t = (mask_t >= 0.5).float()                
    mask_t = mask_t.expand_as(image_tensor)         
    return mask_t




def vae_encode_mean(vae, x_f32: torch.Tensor) -> torch.Tensor:
    """E(x) — VAE encoder mean output, returned as float32."""
    dist = vae.encode(x_f32.half()).latent_dist
    return dist.mean.float()


def loss_and_grad(vae, x_adv: torch.Tensor,
                   orig_mean: torch.Tensor) -> tuple[float, torch.Tensor]:
    """
    Compute L = ||E(x_adv) − E(x_orig)||²₂  [Equation 2]
    and ∇L w.r.t. x_adv.
    Returns (loss_scalar, gradient_tensor).
    """
    x_in = x_adv.detach().requires_grad_(True)
    curr_mean = vae_encode_mean(vae, x_in)
    l2   = torch.sum((orig_mean - curr_mean) ** 2)
    grad = torch.autograd.grad(l2, x_in)[0].detach()
    return l2.item(), grad




def imagearmor_delta_max(
    x:       torch.Tensor,
    vae,
    n:       int,
    eta:     float,
    epsilon: float,
    mask:    torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict]:
    """
    Algorithm 1 from the ImageArmor paper — exact implementation.

    Inputs:
        x       : original image (1,C,H,W) float32 in [0,1]
        vae     : VAE encoder E
        n       : number of PGD steps
        eta     : step size η (fixed, same every step)
        epsilon : L∞ budget ε
        mask    : optional binary mask (1,C,H,W). None = full image.

    Output:
        x_hat   : immunized image (1,C,H,W) float32 in [0,1]
        metrics : dict {l2, cosine, mean_shift, linf}
    """
    if mask is None:
        mask = torch.ones_like(x)

    with torch.no_grad():
        orig_mean = vae_encode_mean(vae, x)

  
    _, grad_x = loss_and_grad(vae, x, orig_mean)
    delta = eta * grad_x.sign()
    delta = mask * delta                   
    delta = delta.clamp(-epsilon, epsilon) 

    progress = tqdm(range(n), desc="  PGD", leave=False)

    for _ in progress:
        
        x_adv  = (x + delta).clamp(0.0, 1.0)
        l2_val, grad = loss_and_grad(vae, x_adv, orig_mean)
        delta  = delta + eta * grad.sign()

        delta = mask * delta

        delta = delta.clamp(-epsilon, epsilon)

        x_hat = (x + delta).clamp(0.0, 1.0)

        with torch.no_grad():
            curr_mean = vae_encode_mean(vae, x_hat)
            cos = F.cosine_similarity(
                orig_mean.flatten().unsqueeze(0),
                curr_mean.flatten().unsqueeze(0)
            ).item()
        progress.set_description(f"  L2={l2_val:.0f} | cos={cos:.4f}")

    with torch.no_grad():
        adv_mean = vae_encode_mean(vae, x_hat)
        metrics  = {
            "l2":     torch.sum((orig_mean - adv_mean) ** 2).item(),
            "cosine": F.cosine_similarity(
                          orig_mean.flatten().unsqueeze(0),
                          adv_mean.flatten().unsqueeze(0)
                      ).item(),
            "shift":  (adv_mean - orig_mean).abs().mean().item(),
            "linf":   (x_hat - x).abs().max().item() * 255,
        }
    return x_hat, metrics



def process_folder(
    input_folder:  str,
    output_folder: str,
    mask_folder:   str | None,
    steps:         int,
    eta:           float,
    epsilon:       float,
    square_crop:   bool,
    target_size:   int,
    device:        str,
) -> list[dict]:
    in_dir   = Path(input_folder)
    out_dir  = Path(output_folder)
    out_dir.mkdir(parents=True, exist_ok=True)

    mask_dir = Path(mask_folder) if mask_folder else None

    images = sorted([
        p for p in in_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ])

    if not images:
        print(f"No images found in {in_dir}")
        return []

    resize_mode = "512×512 square crop" if square_crop else "aspect-ratio preserve"
    print(f"Found {len(images)} images in {in_dir}")
    print(f"Output  → {out_dir}")
    print(f"Mask    → {mask_dir or 'None (full image)'}")
    print(f"Resize  → {resize_mode}")
    print(f"n={steps} | η={eta:.6f} | ε={epsilon:.4f} ({epsilon*255:.0f}/255)\n")

    print("Loading pipeline...")
    pipe = load_pipeline(device)
    vae  = pipe.vae
    del pipe.unet, pipe.text_encoder, pipe.tokenizer
    torch.cuda.empty_cache()
    print(f"VAE loaded. VRAM: {torch.cuda.memory_allocated(device)/1e9:.2f} GB\n")

    to_pil  = ToPILImage()
    results = []

    for idx, img_path in enumerate(images):
        print(f"[{idx+1}/{len(images)}] {img_path.name}")

        try:
            x = load_image_tensor(img_path, device, square_crop, target_size)
            _, c, h, w = x.shape
            print(f"  Tensor: {c}×{h}×{w}")

            mask = None
            if mask_dir is not None:
                mask_candidates = [
                    mask_dir / img_path.name,
                    mask_dir / (img_path.stem + ".png"),
                    mask_dir / (img_path.stem + "_mask.png"),
                ]
                for mc in mask_candidates:
                    if mc.exists():
                        mask = load_mask_tensor(mc, x, device)
                        active = mask[0, 0].sum().item() / (h * w) * 100
                        print(f"  Mask: {mc.name} ({active:.1f}% pixels active)")
                        break
                if mask is None:
                    print(f"  Mask: not found — using full image")

            x_hat, metrics = imagearmor_delta_max(
                x=x, vae=vae, n=steps, eta=eta, epsilon=epsilon, mask=mask
            )

            out_name = img_path.stem + "_immunized" + img_path.suffix
            to_pil((x_hat.squeeze(0) * 255).to(torch.uint8).cpu()).save(out_dir / out_name)

            delta_raw = (x_hat - x).squeeze(0)
            d_min, d_max = delta_raw.min(), delta_raw.max()
            delta_vis = (delta_raw - d_min) / (d_max - d_min + 1e-8)
            vis_name  = img_path.stem + "_delta" + img_path.suffix
            to_pil((delta_vis * 255).to(torch.uint8).cpu()).save(out_dir / vis_name)

            print(f"  L2={metrics['l2']:.0f} | cos={metrics['cosine']:.4f} | "
                  f"L∞={metrics['linf']:.1f}/255 | shift={metrics['shift']:.4f}")
            print(f"  Saved → {out_name}\n")

            results.append({
                "name": img_path.name, "ok": True,
                "l2": metrics["l2"], "cosine": metrics["cosine"],
                "linf": metrics["linf"], "shift": metrics["shift"],
            })

        except Exception as e:
            print(f"  ERROR: {e}\n")
            results.append({"name": img_path.name, "ok": False, "error": str(e)})

        torch.cuda.empty_cache()

    return results


def print_summary(results: list[dict], epsilon: float) -> None:
    print("=" * 65)
    print(f"SUMMARY  (ε={epsilon*255:.0f}/255)")
    print("=" * 65)
    print(f"  {'Image':<32} {'L2':>10}  {'cos':>7}  {'L∞':>6}  {'ok':>3}")
    print(f"  {'─'*32} {'─'*10}  {'─'*7}  {'─'*6}  {'─'*3}")
    for r in results:
        if r["ok"]:
            print(f"  {r['name']:<32} {r['l2']:>10,.0f}  "
                  f"{r['cosine']:>7.4f}  {r['linf']:>5.1f}  ✓")
        else:
            print(f"  {r['name']:<32} {'ERROR':<10}  {'─':>7}  {'─':>6}  ✗")

    ok = [r for r in results if r["ok"]]
    if ok:
        print(f"\n  Averages ({len(ok)} images):")
        print(f"    L2 latent : {sum(r['l2']     for r in ok)/len(ok):,.0f}")
        print(f"    Cosine    : {sum(r['cosine'] for r in ok)/len(ok):.4f}")
        print(f"    L∞        : {sum(r['linf']   for r in ok)/len(ok):.1f}/255")
    print("=" * 65)



if __name__ == "__main__":
    if RUN_BOTH_EPSILONS:
        # Run ε=16/255 and ε=32/255 in sequence, save to separate subfolders
        for eps in [16 / 255.0, 32 / 255.0]:
            eps_label = f"eps{int(eps*255)}"
            out = str(Path(OUTPUT_FOLDER) / eps_label)
            print(f"\n{'═'*65}")
            print(f"  Running ε={eps*255:.0f}/255  →  {out}")
            print(f"{'═'*65}\n")
            results = process_folder(
                input_folder  = INPUT_FOLDER,
                output_folder = out,
                mask_folder   = MASK_FOLDER,
                steps         = STEPS,
                eta           = ETA,
                epsilon       = eps,
                square_crop   = SQUARE_CROP,
                target_size   = TARGET_SIZE,
                device        = DEVICE,
            )
            print_summary(results, eps)
    else:
        results = process_folder(
            input_folder  = INPUT_FOLDER,
            output_folder = OUTPUT_FOLDER,
            mask_folder   = MASK_FOLDER,
            steps         = STEPS,
            eta           = ETA,
            epsilon       = EPSILON,
            square_crop   = SQUARE_CROP,
            target_size   = TARGET_SIZE,
            device        = DEVICE,
        )
        print_summary(results, EPSILON)