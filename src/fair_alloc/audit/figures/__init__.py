"""
Figure module: exports all make_figure_* functions.

Each function is independently callable:
    from fair_alloc.audit.figures.figure_2A import make_figure_2A
    path = make_figure_2A(extracted, metrics, stats, output_dir)
"""

from .figure_2A import make_figure_2A
from .figure_2B import make_figure_2B
from .figure_2C import make_figure_2C
from .figure_2D import make_figure_2D
from .figure_3A import make_figure_3A
from .figure_3B import make_figure_3B
from .figure_3C import make_figure_3C
from .figure_3D import make_figure_3D
from .figure_3E import make_figure_3E
from .figure_3F import make_figure_3F
from .figure_4A import make_figure_4A
from .figure_4B import make_figure_4B
from .figure_4C import make_figure_4C
from .figure_4D import make_figure_4D
from .figure_5A import make_figure_5A
from .figure_5B import make_figure_5B
from .figure_5C import make_figure_5C
from .figure_5D import make_figure_5D
from .figure_5E import make_figure_5E
from .figure_appendix import make_figure_appendix


__all__ = [
    "make_figure_2A", "make_figure_2B", "make_figure_2C", "make_figure_2D",
    "make_figure_3A", "make_figure_3B", "make_figure_3C",
    "make_figure_3D", "make_figure_3E", "make_figure_3F",
    "make_figure_4A", "make_figure_4B", "make_figure_4C", "make_figure_4D",
    "make_figure_5A", "make_figure_5B", "make_figure_5C",
    "make_figure_5D", "make_figure_5E",
    "make_figure_appendix",
]
