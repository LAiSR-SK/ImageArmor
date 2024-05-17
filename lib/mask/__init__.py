# 2024 Steven Chiacchira
"""Module including a set of functions and objects for computing masks from images.

Implements methods for computing masks from images using saliency maps and object segmentation methods.
"""
from lib.mask.SaliencyMapGenerator import SaliencyMapGenerator
from lib.mask.segmentation import segmentation_masks
from lib.mask.utils import mask_from_percentile, random_mask
