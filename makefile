# makefile documentation from https://stackoverflow.com/questions/8889035/how-to-document-a-makefile

DATA_PATH=data/

DATA_MASK_PATH=$(DATA_PATH)mask/
DATA_SALIENCY_MAP_PATH=$(DATA_PATH)saliency_map/
DATA_X_PATH=$(DATA_PATH)X/
DATA_X_ADV_PATH=$(DATA_PATH)X_adv/
DATA_Y_PATH=$(DATA_PATH)Y/

DOCS_PATH=docs/

## User-facing recipes
help:  ## Show this help. See README.md for more details.
	@sed -ne '/@sed/!s/## //p' $(MAKEFILE_LIST)

format:  ## Format the project using ruff. References the pyproject.toml file in the project directory. Will require ruff run (see CONTRIBUTING.md).
	ruff check . --fix

check:  ## Check the project type annotations and formatting with ruff and pyright respectively. References the pyproject.toml in the project root directory. WIll require ruff and pyright to run (see CONTRIBUTING.md).
	$(MAKE) check-format
	$(MAKE) check-type-annotations

documentation:  ## Build the project documentation and place it in docs/html and docs/rst. Requires the Sphinx package to run (see CONTRIBUTING.md).
	if [ ! -e $(DOCS_PATH) ]; then mkdir $(DOCS_PATH); fi &&\
	if [ ! -e $(DOCS_PATH)html ]; then mkdir $(DOCS_PATH)html; fi &&\
	if [ ! -e $(DOCS_PATH)rst ]; then mkdir $(DOCS_PATH)rst; fi &&\
	rm -r $(DOCS_PATH)html/* || true &&\
	rm -r $(DOCS_PATH)rst/* || true &&\
	sphinx-apidoc lib -o $(DOCS_PATH)rst &&\
	sphinx-apidoc . -o $(DOCS_PATH)rst &&\
	sphinx-build -c $(DOCS_PATH) $(DOCS_PATH)rst $(DOCS_PATH)html

clear-output:  ## Clear outputs in the data/ directory. Removes all files in data/mask, data/saliency_maps, data/X_adv, and data/Y.
	rm $(DATA_MASK_PATH)* || true
	rm $(DATA_SALIENCY_MAP_PATH)* || true
	rm $(DATA_X_ADV_PATH)* || true
	rm $(DATA_Y_PATH)* || true
	rm $(DATABASE_PATH)* || true

init:  ## Run once if you want to contribute.
	$(MAKE) init_dirs
	$(MAKE) init_hooks
	$(MAKE) init_git_config
	$(MAKE) init_links
	$(MAKE) init_submodules

## ---
## Internal recipes
check-format:  ## Check the project formatting with ruff. References the pyproject.toml file in the project root directory. Will require ruff to run (see CONTRIBUTING.md).
	ruff check .

check-type-annotations:  ## Check the project type annotations with pyright. References the pyproject.toml in the project root directory. WIll require pyright to run (see CONTRIBUTING.md).
	pyright .

init_dirs:  ## Initialize project directories not kept in the repositoru. Need only run once if you want to contribute.
	mkdir $(DATA_PATH) || true
	mkdir $(DATA_MASK_PATH) || true
	mkdir $(DATA_SALIENCY_MAP_PATH) || true
	mkdir $(DATA_X_ADV_PATH) || true
	mkdir $(DATA_Y_PATH) || true

init_hooks:  ## Initialize repository git hooks. Need only run once if you want to contribute.
	git config --local core.hooksPath ./.githooks/

init_git_config:  ## Initialize repository git configuration. Need only run once if you want to contribute.
	git config --local include.path ./.gitconfig

init_links:  ## Initialize repository softlinks in notebooks/ and tests/. Need only run once if you want to contribute.
	cd '$(CURDIR)/notebooks' &&\
	if [ ! -e data ]; then ln -s ../data data; fi &&\
	if [ ! -e lib ]; then ln -s ../lib lib; fi &&\
	cd .. &&\
	cd '$(CURDIR)/tools' &&\
	if [ ! -e data ]; then ln -s ../data data; fi &&\
	if [ ! -e lib ]; then ln -s ../lib lib; fi

init_submodules:  ## Initialize submodules of the repository. Need only run once if you want to contribute.
	git submodule update --init --recursive
