# makefile documentation from https://stackoverflow.com/questions/8889035/how-to-document-a-makefile
.PHONY: help format check doc clean init init_dirs init_hooks init_git_config init_links init_submodules

## User-facing recipes
help:  ## Show this help. See README.md for more details.
	@sed -ne '/@sed/!s/## //p' $(MAKEFILE_LIST)

format:  ## Format the project using ruff. References the pyproject.toml file in the project directory. Will require ruff run (see CONTRIBUTING.md).
	ruff check . --fix
	ruff format .

check:  ## Check the project formatting and types with ruff and pyright respectively. References the pyproject.toml in the project root directory. WIll require ruff and pyright to run (see CONTRIBUTING.md).
	ruff check .
	pyright .

doc:  ## Build the project documentation and place it in doc/html and doc/rst. Requires the Sphinx package to run (see CONTRIBUTING.md).
	cd $(CURDIR) &&\
	SPHINX_APIDOC_OPTIONS=members,show-inheritance &&\
	sphinx-apidoc -o doc/src src/image_patriot &&\
	sphinx-build -c doc/ doc/src doc/out

clean:  ## Clear outputs in the data/ directory. Removes all files in data/mask, data/saliency_maps, data/X_adv, and data/Y.
	rm -f data/mask/*.png data/mask/*.jpg data/mask/*.jpeg data/mask/*.tiff
	rm -f data/saliency_map/*.png data/saliency_map/*.jpg data/saliency_map/*.jpeg data/saliency_map/*.tiff
	rm -f data/X_adv/*.png data/X_adv/*.jpg data/X_adv/*.jpeg data/X_adv/*.tiff
	rm -f data/Y/*.png data/Y/*.jpg data/Y/*.jpeg data/Y/*.tiff
	rm -f log/*.log

init:  ## Run once if you want to contribute.
	$(MAKE) init_hooks
	$(MAKE) init_git_config
	$(MAKE) init_links
	$(MAKE) init_submodules

## ---
## Internal recipes
init_hooks:  ## Initialize repository git hooks. Need only run once if you want to contribute.
	git config --local core.hooksPath ./.githooks/

init_git_config:  ## Initialize repository git configuration. Need only run once if you want to contribute.
	git config --local include.path ./.gitconfig
	git config --local core.symlinks false

init_links:  ## Initialize repository softlinks in notebook/, script/, and test/. Need only run once if you want to contribute.
	$(foreach root_directory, 'notebook' 'script' 'test' , \
		cd '$(CURDIR)/$(root_directory)' &&\
		if [ ! -e config ]; then ln -s ../config config; fi &&\
		if [ ! -e data ]; then ln -s ../data data; fi &&\
		if [ ! -e log ]; then ln -s ../log log; fi &&\
		if [ ! -e image_patriot ]; then ln -s ../src/image_patriot image_patriot; fi &&\
		if [ ! -e util ]; then ln -s ../src/util util; fi; \
	)

init_submodules:  ## Initialize submodules of the repository. Need only run once if you want to contribute.
	git submodule update --init --recursive
