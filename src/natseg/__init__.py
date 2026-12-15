"""natseg: natural-boundary segmentation for survey sampling frames."""

from importlib.metadata import version

from natseg.config import NatsegConfig, load_config

__version__ = version("natseg")

__all__ = ["NatsegConfig", "__version__", "load_config"]
