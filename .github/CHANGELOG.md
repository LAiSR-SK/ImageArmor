# ImagePatriot Changelog
## Version 0.4
With this release the `util.experiment` submodule was removed and replaced with shell-friendly scripts present in the `script/` directory. Additionally, configuration files in `config/model/` are now completely different and specify models via functions.

> TLDR: any code using the original experiments module and configuration files is now deprecated.

### Added `script/..`
Included items are:
- `compare.py`: compares two directories of images and gives their similarities.
- `crop.py`: crops a directory of images to a specified size.
- `diffuse.py`: diffuses a directory of images with a prompt and model.
- `gray.py`: transforms a directory of images to grayscale.
- `mask.py`: creates masks from directories of images.
- `perturb.py`: perturbs directories of images.
- `round.py`: rounds a directory of images with a given threshold.
- `segment.py`: segments a directory of images.

## Version 0.3
With this release the `util.experiment` submodule was added, with the `script/` directory now containing a command line tool for running experiments with configuration files.

> TLDR; no developer action is required.

### Added `util.experiment`
Experiments for ImagePatriot novel attacks are now live. Included items include:
- `attack.ClassifierTransferExperiment`: tests the transferability of classifier-based attacks.
- `attack.FaceAttackExperiment`: tests the viability of only targeting faces.
- `attack.SaliencyAttackExperment`: tests the use of a saliency map to target specific features of an image.
- `attack.UntargetedAttackExperiment`: tests a novel attack which pushes a latent vector away from its target encoding.

## Version 0.2
This release mostly involves adding our toolchain to the environment.

> TLDR; update your conda environment with the new `environment.yml`: 
>
> `conda activate <environment>`
>
> `conda env update --file environment.yml --prune`

Specifically added packages include:
```
- ruff (formatter and linter)
- pyright (Type checker)
```

## Version 0.1
This release contains a number of repo-wide changes, all of which are detailed here.

> TLDR; update your conda environment with the new `environment.yml`: 
>
> `conda activate <environment>`
>
> `conda env update --file environment.yml --prune`

### Added `CHANGELOG.md`
This file was added to better communicate large, project-wide changes that may impact code. There are no plans to keep this file updated of minor changes or additions; only pushes which may break existing code should be documented.

### Updated `pyproject.toml`
New details regarding the project version and pytest ([see below](#added-unit-tests)).

### Vectorized `image_patriot.transform.typing`
`as_tensor`, `as_pillow`, and `as_ndarray` now only return batched outputs (lists of Images in the case of `as_pillow`).

Code in `image_patriot.mask.saliency`, `image_patriot.mask.segmentation`, and `image_patriot.metric` was refactored to facilitate this change. The new type `image_patriot.typing.ImageSeriesLike` was also added to better document functions which take in multiple images at once.

### Added Unit Tests
Unit tests facilitated by `pytest` were added to the new `test/` repository folder. New folders were added to `data/X` and `config/` were also added with this change.

### Added `src.util` Directory
This new directory stores code which is not part of `image_patriot`, but rather necessary for running unit tests or experiments.

This code should __not__ be used for repository maintenance. For these purposes look towards the makefile.

### Refactored `image_patriot.metric.similarity`
What was originally a single python file has been split into 9 subfiles, each defining a single method for image similarity.

### Environment Changed
Added the following packages to the environment:
```
- pytest (facilitates unit tests)
- pytest-lazy-fixture (facilitates unit tests)
- Torch-fidelity (used by image_patriot.metric.similarity.fid)
```