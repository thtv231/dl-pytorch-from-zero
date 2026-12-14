"""torchwheel: the course's own mini trainer (reference version).

Learners rebuild it chapter by chapter; this full version produces every number
shown in the course (results/*.json).
"""
from .device import pick_device, seed_everything
from .trainer import Trainer, TrainConfig, run
from .stats import mean_ci

__all__ = ["pick_device", "seed_everything", "Trainer", "TrainConfig", "run", "mean_ci"]
__version__ = "0.1.0"
