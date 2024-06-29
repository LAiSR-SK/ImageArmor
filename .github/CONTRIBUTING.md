# Contributing Guidelines
## Software Dependencies
The following software packages are necessary for contributors in addition to the ones specified in the [README](../README.md):
- [Ruff](https://docs.astral.sh/ruff/) for formatting and linting code before committing.
- [Pyright](https://microsoft.github.io/pyright/#/) for type checking code before committing.
- [GNU make](https://www.gnu.org/software/make/) for running recipes in the [makefile](../makefile).
- [nbconvert](https://pypi.org/project/nbconvert/) for clearing jupyter notebooks before committing.
- [Sphinx](https://www.sphinx-doc.org/en/master/) for building the documentaiton. This should be included in the project [conda environment](../README.md#creating-an-environment).

This project is principally developed on Ubuntu Linux; all packages are available from the [Ubuntu repositories](https://packages.ubuntu.com/) or as a [snap](https://snapcraft.io/).

## Making Commits
The `main` branch is under protection which prevents code from being pushed to it directly. To commit new code, first create your own branch then submit a pull request.

Jupyter notebooks should be cleared of outputs before being committed. This will be done automatically by the filter included in [.gitconfig](../.gitconfig), which can automatically be added as a local configuration using the [project makefile](../makefile).

## Coding Style
### Linting and Formatting
All committed python code (including Jupyter notebooks) should be linted and formatted with `ruff`, with the exception of code in the [scripts](scripts) directory. The [project makefile](../makefile) contains a recipe for formatting code before committing. An additional pre-commit git hook is provided in the [.githooks](../.githooks/) directory, which can be added with `make init-hooks`.

### Documentation
Code should be documented with both docstrings using [reStructuredText](https://docutils.sourceforge.io/rst.html) and [type annotations](https://peps.python.org/pep-0484/), which are checked by Pyright. A pre-commit git hook is provided in the [.githooks](../.githooks/) directory, which can be added with `make init-hooks`.

In addition, if code requires additional explaining comments should be added. Below are examples of a Python function with varying degrees of adherence to this documentation style:

🔴 No docstrings, type annotations, or comments.
```Python
def as_ndarray(
    image,
    batched,
    dtype,
):
    if isinstance(image, Image.Image):
        _image = image.copy().convert("RGB")
        _image = np.array(_image)
    elif isinstance(image, np.ndarray):
        _image = np.copy(image)
    elif isinstance(image, Tensor):
        _image = image.detach().clone().to("cpu").numpy()
    else:
        raise TypeError(
            f"utils::as_ndarray received image of invalid type {type(image)}"
        )

    _image = _image.astype(dtype)

    if _image.max() >= 1.1:
        _image /= 255

    if _image.shape[0] == 1:
        _image = np.squeeze(_image, 0)

    if len(_image.shape) == 3 and _image.shape[0] not in {1, 3}:
        _image = np.transpose(_image, (2, 0, 1))

    if batched:
        _image = np.expand_dims(_image, 0)

    return _image
```

🟡 Has type annotation and docstrings. No comments and does not document error condition.
```Python
def as_ndarray(
    image: ImageType,
    batched: bool = False,
    dtype: np.dtype = np.float64,
) -> NDArray:
    """Converts `image` to an ndarray in the range [0, 1] and dimensions (H, W), (C, H, W) or (B, C, H, W).

    Converts `image` (an NDArray, Tensor, or PIL Image) to an NDArray in the range [0, 1] and dimensions (H, W), (C, H, W) or (B, C, H, W). Allocates new memory for the output.

    :param image: the image to convert to an NDArray.
    :param batched: `True` for (B, C, H, W) or (B, H, W) dimensions and `False` for (C, H, W) or (H, W) dimensions. Defaults to `False`.
    :param dtype: the dtype to use for the new array. Defaults to `np.float64`.

    :returns: a new numpy array representing `image`.
    """
    if isinstance(image, Image.Image):
        _image: Image.Image = image.copy().convert("RGB")
        _image: NDArray = np.array(_image)
    elif isinstance(image, np.ndarray):
        _image: NDArray = np.copy(image)
    elif isinstance(image, Tensor):
        _image: NDArray = image.detach().clone().to("cpu").numpy()
    else:
        raise TypeError(
            f"utils::as_ndarray received image of invalid type {type(image)}"
        )

    _image = _image.astype(dtype)

    if _image.max() >= 1.1:
        _image /= 255

    if _image.shape[0] == 1:
        _image = np.squeeze(_image, 0)

    if len(_image.shape) == 3 and _image.shape[0] not in {1, 3}:
        _image = np.transpose(_image, (2, 0, 1))

    if batched:
        _image = np.expand_dims(_image, 0)

    return _image
```

🟢 Everything looks good!
```Python
def as_ndarray(
    image: ImageType,
    batched: bool = False,
    dtype: np.dtype = np.float64,
) -> NDArray:
    """Converts `image` to an ndarray in the range [0, 1] and dimensions (H, W), (C, H, W) or (B, C, H, W).

    Converts `image` (an NDArray, Tensor, or PIL Image) to an NDArray in the range [0, 1] and dimensions (H, W), (C, H, W) or (B, C, H, W). Allocates new memory for the output.

    :param image: the image to convert to an NDArray.
    :param batched: `True` for (B, C, H, W) or (B, H, W) dimensions and `False` for (C, H, W) or (H, W) dimensions. Defaults to `False`.
    :param dtype: the dtype to use for the new array. Defaults to `np.float64`.

    :returns: a new numpy array representing `image`.

    :raises TypeError: `image` must be an NDArray, torch Tensor, or Pillow Image.
    """
    if isinstance(image, Image.Image):
        _image: Image.Image = image.copy().convert("RGB")
        _image: NDArray = np.array(_image)
    elif isinstance(image, np.ndarray):
        _image: NDArray = np.copy(image)
    elif isinstance(image, Tensor):
        _image: NDArray = image.detach().clone().to("cpu").numpy()
    else:
        raise TypeError(
            f"utils::as_ndarray received image of invalid type {type(image)}"
        )

    _image = _image.astype(dtype)

    if _image.max() >= 1.1:  # if in [0, 1], move to [0, 255]
        _image /= 255

    if _image.shape[0] == 1:  # if batched, make unbatched
        _image = np.squeeze(_image, 0)

    # if channels are not in (C, W, H)
    if len(_image.shape) == 3 and _image.shape[0] not in {1, 3}:
        _image = np.transpose(_image, (2, 0, 1))

    if batched:
        _image = np.expand_dims(_image, 0)

    return _image
```
