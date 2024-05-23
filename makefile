# makefile documentation from https://stackoverflow.com/questions/8889035/how-to-document-a-makefile

DATA_PATH=data/

DATA_MASK_PATH=$(DATA_PATH)mask/
DATA_SALIENCY_MAP_PATH=$(DATA_PATH)saliency_map/

DATA_X_PATH=$(DATA_PATH)X/
DATA_X_ADV_PATH=$(DATA_PATH)X_adv/

DATA_Y_PATH=$(DATA_PATH)Y/

help:     ## Show this help. See README.md for more details.
	@sed -ne '/@sed/!s/## //p' $(MAKEFILE_LIST)

format:  ## Format the project using isort then Black.
	isort .
	black .

check-format:  ## Check the project formatting using isort and Black. References the pyproject.toml file in the project directory.
	isort --check .
	black --check .

clear-output:  ## Clear outputs in the data/ directory. Removes all files in data/mask, data/saliency_maps, data/X_adv, and data/Y.
	rm $(DATA_MASK_PATH)* || true
	rm $(DATA_SALIENCY_MAP_PATH)* || true
	rm $(DATA_X_ADV_PATH)* || true
	rm $(DATA_Y_PATH)* || true

init_hooks:  ## Initialize repository git hooks. Need only run once if you want to contribute.
	git config --local core.hooksPath ./.githooks/

init_git_config:  ## Initialize repository git configuration. Need only run once if you want to contribute.
	git config --local include.path ./.gitconfig

init_links:  ## Initialize repository softlinks. Need only run once if you want to contribute.
	cd '$(CURDIR)/notebooks' &&\
	if [ ! -e data ]; then ln -s ../data data; fi &&\
	if [ ! -e lib ]; then ln -s ../lib lib; fi

init:  ## Run once if you want to contribute.
	$(MAKE) init_hooks
	$(MAKE) init_git_config
	$(MAKE) init_links
