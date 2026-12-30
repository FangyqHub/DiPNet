"""DiPNet for single-frame infrared small target detection."""

from .model import DiPNet
from .projector import BackgroundProjector

__all__ = ["BackgroundProjector", "DiPNet"]
