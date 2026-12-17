"""
Table module: exports all make_table_* functions.

Each function is independently callable:
    from fair_alloc.audit.tables.table_1 import make_table_1
    df = make_table_1(extracted, metrics, stats, output_dir)
"""

from .table_1 import make_table_1
from .table_2 import make_table_2
from .table_E1 import make_table_E1
from .table_E2 import make_table_E2
from .table_E3 import make_table_E3
from .table_F1 import make_table_F1
from .table_F2 import make_table_F2
from .table_F3 import make_table_F3
from .table_G1 import make_table_G1
from .table_G2 import make_table_G2
from .table_G3 import make_table_G3
from .table_G4 import make_table_G4
from .table_H1 import make_table_H1
from .table_H2 import make_table_H2
from .table_I1 import make_table_I1
from .table_I2 import make_table_I2
from .table_fig_ready import make_figure_table_readiness


__all__ = [
    "make_table_1", "make_table_2",
    "make_table_E1", "make_table_E2", "make_table_E3",
    "make_table_F1", "make_table_F2", "make_table_F3",
    "make_table_G1", "make_table_G2", "make_table_G3", "make_table_G4",
    "make_table_H1", "make_table_H2",
    "make_table_I1", "make_table_I2",
    "make_figure_table_readiness",
]
