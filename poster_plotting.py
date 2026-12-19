"""Deprecated compatibility import for shared poster plotting."""
from __future__ import annotations
import warnings
warnings.warn("poster_plotting is deprecated; use analysis.shared.plots.poster_plotting", DeprecationWarning, stacklevel=2)
from analysis.shared.plots.poster_plotting import *  # noqa: F401,F403
