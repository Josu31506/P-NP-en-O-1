"""Experimental meteorological and terrain interaction features.

Inputs are physical GFS values (RH %, T K, U/V m s-1); normalization is a
separate train-fold-only operation.
"""
from .dynamic_feature_sets import compute_dynamic_features, feature_names

__all__ = ["compute_dynamic_features", "feature_names"]
