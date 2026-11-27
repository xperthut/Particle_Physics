"""Shared figure style for plot_all.py and plot_result_2026.py.

One fixed colour per lattice spacing (same in every figure) and a default
colour cycle without red (Okabe-Ito based, colour-blind safe).
"""

import re

import matplotlib as mpl
from cycler import cycler

A_LABEL = {9: '0.09', 12: '0.12', 15: '0.15'}               # FM -> lattice spacing a [fm]
ENSEMBLE = {9: 'a09m310', 12: 'a12m310', 15: 'a15m310'}     # FM -> ensemble name used in the paper
A_COLORS = {9: '#2a78d6', 12: '#e69f00', 15: '#009e73'}     # blue, amber, green
NO_RED_CYCLE = ['#0072b2', '#e69f00', '#009e73', '#8a3ffc', '#56b4e9',
                '#7f7f7f', '#bcbd22', '#17becf', '#cc79a7', '#000000']
# Paper notation: Ioffe time nu, momentum label P, RpITD M(nu, P), extrapolated Delta M_g(nu)
YLABEL_I = r'$\Delta\mathfrak{M}_g(\nu)$'
YLABEL_M = r'$\mathfrak{M}(\nu,P)$'
XLABEL_NU = r'Ioffe time $\nu$'
NU_MAX = 15.0            # figures show nu <= NU_MAX (the extrapolation itself runs to 20)
CONT_SYMBOL = r'\Delta\mathfrak{M}_g^{(0)}'                # continuum value, as in the paper


def a_label(fm):
    """Ensemble name for a lattice spacing FM (9, 12, 15), as in the paper."""
    return ENSEMBLE[int(fm)]


_PZ = re.compile(r'\$p_z\$\s*=')


def to_paper(text):
    """Rewrite figure text to the paper's notation: omega -> nu, '$p_z$=' -> '$P$='."""
    text = text.replace('\\omega', '\\nu').replace('\u03c9', '\u03bd')
    return _PZ.sub('$P$=', text)


def apply():
    """Set the no-red colour cycle as the matplotlib default."""
    mpl.rcParams['axes.prop_cycle'] = cycler(color=NO_RED_CYCLE)
