"""Smooth, blind self-righting for the Unitree Go2 on mixed terrain.

The package is an external task for Isaac Lab 3.1.  Launch it through the official
``train.py``/``play.py`` entry points with
``--external_callback go2_getup.external_callback.register``.
"""

from . import tasks  # noqa: F401

__all__ = ["tasks"]
__version__ = "1.0.0"
