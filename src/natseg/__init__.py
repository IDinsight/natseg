"""natseg: natural-boundary segmentation for survey sampling frames."""

from importlib.metadata import version

from natseg.config import NatsegConfig, load_config
from natseg.pipeline import Result, run

__version__ = version("natseg")

__all__ = ["NatsegConfig", "Result", "__version__", "load_config", "run"]
