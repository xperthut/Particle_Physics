"""Shared figure style for plot_all.py and plot_result_2026.py.

One fixed colour per lattice spacing (same in every figure) and a default
colour cycle without red (Okabe-Ito based, colour-blind safe).
"""

import matplotlib as mpl
from cycler import cycler

A_LABEL = {9: '0.09', 12: '0.12', 15: '0.15'}               # FM -> lattice spacing a [fm]
A_COLORS = {9: '#2a78d6', 12: '#e69f00', 15: '#009e73'}     # blue, amber, green
NO_RED_CYCLE = ['#0072b2', '#e69f00', '#009e73', '#8a3ffc', '#56b4e9',
                '#7f7f7f', '#bcbd22', '#17becf', '#cc79a7', '#000000']
YLABEL_I = r'$\Delta\mathfrak{M}_g(\omega)$'


def a_label(fm):
    return f'$a$={A_LABEL[int(fm)]} fm'


def apply():
    """Set the no-red colour cycle as the matplotlib default."""
    mpl.rcParams['axes.prop_cycle'] = cycler(color=NO_RED_CYCLE)
