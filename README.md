# ImageArmor

Implementation of the **∆max encoder attack** from the ImageArmor paper — an image immunization method that protects images from AI-based malicious editing by disrupting the latent space representation of a diffusion model's VAE encoder.

> **Paper:** *ImageArmor: Towards Robust Image-Protecting Perturbations for Diffusion-Based Inpainting and Editing*

---

## How it works

Latent diffusion models (e.g. Stable Diffusion, InstructPix2Pix) use a VAE encoder `E` to compress an image into a latent vector before editing. ImageArmor adds an imperceptible perturbation `δ` to the image such that the encoder produces a completely different latent vector — making any AI edit produce distorted or semantically irrelevant output.

**The optimization problem (Equation 2):**

```
max   ||E(x + δ) − E(x)||²₂
||δ||∞ ≤ ε
```

This is solved using **Projected Gradient Descent (PGD)** following Algorithm 1 from the paper.

---

## Repository structure

```
ImagePatriot/
├── script/
│   ├── delat_max_experiment.py     ← main experiment script
│   ├── images_in/              ← put your input images here
│   ├── images_out/             ← immunized images saved here
│   └── masks/                  ← optional: pre-computed binary masks
```

---

## Installation

```bash
# Clone the repo
git clone https://github.com/YOUR_USERNAME/ImagePatriot.git
cd ImagePatriot

# Create conda environment
conda create -n imagepatriot python=3.10
conda activate imagepatriot

# Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install diffusers transformers accelerate Pillow tqdm
```

**Requirements:**
- Python 3.10+
- CUDA GPU with ≥ 8 GB VRAM (tested on 24 GB)
- PyTorch ≥ 2.0

---

## Quick start

1. Place your images in `script/images_in/`
2. Run the batch script:

```bash
python script/delat_max_experiment.py
```

3. Find immunized images in `script/images_out/`

---

## Configuration

All settings are at the top of `delat_max_experiment.py`. No command-line arguments needed.

```python
# ─── Paths ────────────────────────────────────────────────────────────
INPUT_FOLDER  = "/path/to/your/images_in"
OUTPUT_FOLDER = "/path/to/your/images_out"
MASK_FOLDER   = None          # set to mask folder path if using masking

# ─── Algorithm 1 hyperparameters (paper settings) ─────────────────────
STEPS   = 100                 # n — number of PGD iterations
ETA     = 1 / 255.0           # η — fixed step size
EPSILON = 16 / 255.0          # ε — L∞ perturbation budget

# ─── Run both ε=16/255 and ε=32/255 automatically ─────────────────────
RUN_BOTH_EPSILONS = False     # set True to run both in one call

# ─── Image resizing ───────────────────────────────────────────────────
SQUARE_CROP = False           # False = preserve aspect ratio
                              # True  = 512×512 center crop (paper exact)
TARGET_SIZE = 512
```

---

## Reproducing the paper experiments

### Experiment 1 — No mask, ε = 16/255

```python
MASK_FOLDER       = None
EPSILON           = 16 / 255.0
RUN_BOTH_EPSILONS = False
SQUARE_CROP       = True      # paper uses 512×512
```

```bash
python script/delat_max_experiment.py
```

### Experiment 2 — No mask, ε = 32/255

```python
MASK_FOLDER       = None
EPSILON           = 32 / 255.0
RUN_BOTH_EPSILONS = False
SQUARE_CROP       = True
```

### Experiment 3 — Both ε values in one run (saves to eps16/ and eps32/ subfolders)

```python
RUN_BOTH_EPSILONS = True
SQUARE_CROP       = True
```

```bash
python script/delat_max_experiment.py
```

### Experiment 4 — With pixel masking

```python
MASK_FOLDER = "/path/to/masks"   # one PNG per image, same filename
EPSILON     = 16 / 255.0
```

> **Note:** The paper evaluates three mask types. Masks must be generated separately (see [Generating masks](#generating-masks)) and placed in `MASK_FOLDER` as binary PNG files with the same filename as the corresponding input image.

---

## Generating masks

The paper uses three masking strategies. Each produces a binary mask image (white = perturb, black = leave alone) saved as a PNG with the same filename as the input image.

### 1. Saliency map mask (Blur Integrated Gradients, threshold t = 0.001)

```python
# pip install captum torchvision
from captum.attr import IntegratedGradients
from torchvision.models import resnet50
import torch
from PIL import Image
from torchvision.transforms import ToTensor, ToPILImage

model = resnet50(pretrained=True).eval().cuda()
ig    = IntegratedGradients(model)

img   = ToTensor()(Image.open("image.jpg").convert("RGB")).unsqueeze(0).cuda()
attr  = ig.attribute(img, target=img.argmax())
sal   = attr.abs().mean(dim=1).squeeze()
sal   = (sal - sal.min()) / (sal.max() - sal.min())

# Binarize at threshold t=0.001
mask  = (sal >= 0.001).float()
ToPILImage()(mask.unsqueeze(0)).save("masks/image.png")
```

### 2. Face bounding box mask (Face-Recognition API)

```bash
pip install face_recognition
```

```python
import face_recognition
import numpy as np
from PIL import Image, ImageDraw

img        = Image.open("image.jpg").convert("RGB")
img_array  = np.array(img)
locations  = face_recognition.face_locations(img_array)

mask = Image.new("L", img.size, 0)           # black = no perturbation
draw = ImageDraw.Draw(mask)
for (top, right, bottom, left) in locations:
    draw.rectangle([left, top, right, bottom], fill=255)   # white = perturb

mask.save("masks/image.png")
```

> **Paper note:** Face mask is NOT used with ε = 32/255 because the perturbation would be concentrated in a small region and become perceptible.

### 3. Segmentation mask (Mask R-CNN)

```bash
pip install torchvision
```

```python
import torchvision
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor, to_pil_image

model = torchvision.models.detection.maskrcnn_resnet50_fpn(pretrained=True).eval().cuda()
img   = Image.open("image.jpg").convert("RGB")
inp   = [to_tensor(img).cuda()]

with torch.no_grad():
    out = model(inp)[0]

# Use the highest-scoring segment
best_mask = out["masks"][out["scores"].argmax()][0]  # (H, W) float
binary    = (best_mask >= 0.5).float()
to_pil_image(binary).save("masks/image.png")
```

---

## Algorithm 1 — implementation reference

The core attack loop in `imagearmor_delta_max()` implements Algorithm 1 exactly:

```
Input:  x (image), m (mask), ε (budget), η (step size), n (steps)
Output: x̂ (immunized image)

1.  δ ← −η · sign(∇L(x))                    # initialize from gradient at x
2.  m ← GetPixelMask(x)                      # optional binary mask
3.  for i < n:
4.      δ ← δ − η · sign(∇L(x + δ))         # update using gradient at x+δ
5.      δ ← m ⊙ δ                            # apply mask
6.      δ ← clamp(δ, −ε, ε)                  # L∞ projection
7.      x̂ ← x + δ
8.      x̂ ← clamp(x̂, 0, 1)                  # pixel range
9.  return x̂
```

**Loss function (Equation 2):**

```
L = ||E(x + δ) − E(x)||²₂
```

where `E(·)` is the VAE encoder mean output.

---

## Output files

For each input image `photo.jpg`, the script saves:

| File | Description |
|---|---|
| `photo_immunized.jpg` | The immunized image — visually identical to the original |
| `photo_delta.jpg` | The perturbation δ, normalized for visualization |

When running both ε values (`RUN_BOTH_EPSILONS = True`):

```
images_out/
├── eps16/
│   ├── photo_immunized.jpg
│   └── photo_delta.jpg
└── eps32/
    ├── photo_immunized.jpg
    └── photo_delta.jpg
```

---

## Metrics reported

After processing all images the script prints a summary table:

```
=================================================================
SUMMARY  (ε=16/255)
=================================================================
  Image                              L2          cos    L∞   ok
  ────────────────────────────────── ──────────  ─────  ───  ──
  photo1.jpg                         466,041    0.6027  16.0  ✓
  photo2.jpg                         451,189    0.5913  16.0  ✓

  Averages (2 images):
    L2 latent : 458,615
    Cosine    : 0.5970
    L∞        : 16.0/255
=================================================================
```

| Metric | Meaning | Target |
|---|---|---|
| L2 latent | `\|\|E(x̂)−E(x)\|\|²₂` — how far the latent moved | Higher = stronger attack |
| Cosine sim | Direction similarity of latent vectors | Lower = more disrupted |
| L∞ | Max pixel change in absolute value | Should equal ε×255 |

---

## Paper experiment settings

| Setting | Value |
|---|---|
| Model | `timbrooks/instruct-pix2pix` (float16) |
| PGD steps | 100 |
| Step size η | 1/255 (fixed, same every step) |
| ε (experiment 1) | 16/255 |
| ε (experiment 2) | 32/255 |
| Image size | 512×512 |
| Dataset | 60 images: 32 human, 14 animal, 14 objects |
| Editing strength | 0.5 |
| Guidance scale | 7.5 |
| Inference steps | 100 |
| Random seed | Fixed (same for all edits) |

---

## Baselines compared in the paper

| Method | Type | Open source |
|---|---|---|
| **ImageArmor (ours)** | ∆max — maximise latent distance | ✓ this repo |
| PhotoGuard | Minimize distance to zero vector | ✓ |
| Glaze | Style-based protection | ✗ closed source |
| NightShade | Data poisoning | ✗ closed source |

---

## Citation

If you use this code, please cite the ImageArmor paper:

```bibtex
@article{imagearmor2025,
  title   = {ImageArmor: Towards Robust Image-Protecting Perturbations
             for Diffusion-Based Inpainting and Editing},
  author  = {...},
  journal = {...},
  year    = {2025}
}
```

---

## License

This implementation is provided for research purposes.
