# makefile documentation from https://stackoverflow.com/questions/8889035/how-to-document-a-makefile

CONFIG_PATH=config/

DATA_PATH=data/

DATA_MASK_PATH=$(DATA_PATH)mask/
DATA_SALIENCY_MAP_PATH=$(DATA_PATH)saliency_map/
DATA_X_PATH=$(DATA_PATH)X/
DATA_X_ADV_PATH=$(DATA_PATH)X_adv/
DATA_Y_PATH=$(DATA_PATH)Y/

DOC_PATH=doc/

LOG_PATH=log/

SRC_PATH=src/

IMAGE_PATRIOT_PATH=$(SRC_PATH)image_patriot/

NOTEBOOK_PATH=notebook/

.PHONY: help format check doc clear-output init check-format check-types init_dirs init_hooks init_git_config init_links init_submodules

## User-facing recipes
help:  ## Show this help. See README.md for more details.
	@sed -ne '/@sed/!s/## //p' $(MAKEFILE_LIST)

format:  ## Format the project using ruff. References the pyproject.toml file in the project directory. Will require ruff run (see CONTRIBUTING.md).
	ruff check . --fix
	ruff format .

check:  ## Check the project formatting and types with ruff and pyright respectively. References the pyproject.toml in the project root directory. WIll require ruff and pyright to run (see CONTRIBUTING.md).
	$(MAKE) check-format
	$(MAKE) check-types

doc:  ## Build the project documentation and place it in doc/html and doc/rst. Requires the Sphinx package to run (see CONTRIBUTING.md).
	cd $(CURDIR) &&\
	SPHINX_APIDOC_OPTIONS=members,show-inheritance &&\
	sphinx-apidoc -o $(DOC_PATH)src $(IMAGE_PATRIOT_PATH) &&\
	sphinx-build -c $(DOC_PATH) $(DOC_PATH)src $(DOC_PATH)out

clear-output:  ## Clear outputs in the data/ directory. Removes all files in data/mask, data/saliency_maps, data/X_adv, and data/Y.
	rm $(DATA_MASK_PATH)* || true
	rm $(DATA_SALIENCY_MAP_PATH)* || true
	rm $(DATA_X_ADV_PATH)* || true
	rm $(DATA_Y_PATH)* || true
	rm $(DATABASE_PATH)* || true

init:  ## Run once if you want to contribute.
	$(MAKE) init_hooks
	$(MAKE) init_git_config
	$(MAKE) init_links
	$(MAKE) init_submodules

## ---
## Internal recipes
check-format:  ## Check the project formatting with ruff. References the pyproject.toml file in the project root directory. Will require ruff to run (see CONTRIBUTING.md).
	ruff check .

check-types:  ## Check the project types with pyright. References the pyproject.toml in the project root directory. WIll require pyright to run (see CONTRIBUTING.md).
	pyright .

init_hooks:  ## Initialize repository git hooks. Need only run once if you want to contribute.
	git config --local core.hooksPath ./.githooks/

init_git_config:  ## Initialize repository git configuration. Need only run once if you want to contribute.
	git config --local include.path ./.gitconfig

# TODO(Ezuharad): this recipe hardcodes lib and data directories
init_links:  ## Initialize repository softlinks in notebook/. Need only run once if you want to contribute.
	cd '$(CURDIR)/$(NOTEBOOK_PATH)' &&\
	if [ ! -e $(CONFIG_PATH) ]; then ln -s ../$(CONFIG_PATH) config; fi &&\
	if [ ! -e $(DATA_PATH) ]; then ln -s ../$(DATA_PATH) data; fi &&\
	if [ ! -e image_patriot ]; then ln -s ../$(IMAGE_PATRIOT_PATH) image_patriot; fi

init_submodules:  ## Initialize submodules of the repository. Need only run once if you want to contribute.
	git submodule update --init --recursive
