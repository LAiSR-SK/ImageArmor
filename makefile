# makefile documentation from https://stackoverflow.com/questions/8889035/how-to-document-a-makefile
help:     ## Show this help. See README.md for more details.
	@sed -ne '/@sed/!s/## //p' $(MAKEFILE_LIST)

format:  ## Format the project.
	isort .
	black .

clear_outputs:  ## Clear outputs in the data/ directory. Removes all files in data/mask, data/saliency_maps, data/X, data/X_adv, and data/Y.
	rm data/mask*
	rm data/saliency_maps/*
	rm data/X/*
	rm data/X_adv/*
	rm data/Y/*
