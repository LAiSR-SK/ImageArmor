# Adversarial Diffusion
We seek to discover methods for immunizing images as discussed in [photoguard](https://arxiv.org/abs/2302.06588) and [Glaze](https://arxiv.org/pdf/2302.04222).
<p>We will adjust the image later, these just for try</p>

<table>
  <tr>
    <td>
      <img src="assets/repo/images/elon_1.jpg" alt="Image 1" width="400">
      <br>
      <figcaption>Tag for Image 1</figcaption>
    </td>
    <td>
      <img src="assets/repo/images/elon_2.jpg" alt="Image 2" width="400">
      <br>
      <figcaption>Tag for Image 2</figcaption>
    </td>
  </tr>
</table>

## Setup
We recommend running this project in a Linux environment, as all of the dependencies specified in [environment.yml](environment.yml) as well as all the makefile commands are written for a Linux system.

### Software Dependencies
To *clone* any large binary files (most of which are stored in the [papers](papers) and [assets](assets) directories) you will need [Git LFS](https://git-lfs.com/).

To *run* the project you will need [Conda](https://conda.io/projects/conda/en/latest/user-guide/getting-started.html) for constructing and managing the Python environment.

Additional software dependencies for contributors are listed in [CONTIRIBUTING.md](.github/CONTRIBUTING.md).

### Cloning the Project
To clone the project to your machine run `git clone` in the directory you want to clone the repository to:
```bash
git clone https://github.com/Ezuharad/AdversarialDiffusion.git
```

If you want to pull the [photoguard submodule](https://github.com/MadryLab/photoguard) in this repository, run `git submodule update` from inside the repository:
```bash
git submodule update --init --recursive
```
or use the `init_submodules` recipe in the [makefile](makefile).

### Creating an Environment
To build the environment used for this project, first create a new [conda environment](https://conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html#activating-an-environment) and activate it with:
```bash
conda env create --prefix .conda --file environment.yml
```
```bash
conda activate --prefix ./.conda
```
Note that although you are free to use any name for the environment, `.conda` is strongly recommended for environments stored in the repository as they will automatically ignored by `ruff` (see [pyproject.toml](pyproject.toml)).

Other environment managers such as [virtualenv](https://virtualenv.pypa.io/en/latest/) may work but have not been tested.

### Huggingface API Access
To run the diffusion models in this repository on your own machine you will need an API key from a [HuggingFace account](https://huggingface.co/login). Once you have your API key, run `huggingface-cli login`:
```bash
huggingface-cli login <YOUR_API_KEY>
```

## Contributing
If you are interested in contributing, see [Contributing.md](.github/CONTRIBUTING.md).
