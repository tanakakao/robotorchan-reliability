"""Optional surrogate integration. Importing this module requires only PyTorch."""

from .gaussian import BoTorchSurrogate, GaussianPrediction

__all__ = ["BoTorchSurrogate", "GaussianPrediction"]
