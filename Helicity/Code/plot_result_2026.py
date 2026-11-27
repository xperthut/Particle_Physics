"""Figures for Data/Result_2026, drawn only from the two CSVs in that folder.

Inputs (Data/Result_2026/):
    Real_data_projected_v2.csv   FM, P, W, Exp, M_RF, M_NN     (projected M per jackknife row)
    Projected_I_smooth.csv       FM, W, Exp, I_RF, I_NN        (smoothed I(omega) per jackknife row)

Errors: the Exp rows are already jackknife-adjusted, so sigma = plain std over Exp.
As in test_error.py / continuum_I_jackknife.py, non-RF models get the cumulative
error ERR_SCALE * sqrt(cumsum(sigma^2)) along omega (CUM_ERR).

Writes (Data/Result_2026/Images/):
    best_model_I_no_exp_{RF,NN}.png          smoothed I(omega), every FM on one axis
    I_omega_continuum_jk_{RF,NN}.png         a -> 0 with both I0 + c a^2 and I0 + c a
    I_omega_continuum_jk_RF_vs_NN.png        both models, both fits
    projected_I_no_exp_{9,12,15}.png         M(omega) per P (top) and I(omega) (bottom), RF | NN

Run from Helicity/Code:  python plot_result_2026.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator

from jackknife import jk_series_error
from plot_style import (A_COLORS, A_LABEL, CONT_SYMBOL, NU_MAX, XLABEL_NU, YLABEL_I, YLABEL_M,
                        a_label, apply as apply_style)

apply_style()            # no-red default colour cycle

DATA_DIR = '../Data/Result_2026'
REAL_CSV = '../Data/2026/All_p_w_m.csv'      # real lattice M (jackknife rows) for projected_I
IMG_DIR = os.path.join(DATA_DIR, 'Images')
MODELS = ['RF', 'NN']
MODEL_TITLES = {'RF': 'Random forest', 'NN': 'Neural network (MLP)'}
FM_TO_A = {9: 0.0888, 12: 0.1207, 15: 0.151}     # fm, used in the continuum fits
CUM_ERR = True          # cumulative error for non-RF models (test_error.py convention)
ERR_SCALE = 0.4
DPI = 330
FM_STYLES = ['-', '--', '-.']
MODEL_COLORS = {'RF': '0.05', 'NN': '#8a3ffc'}
FIT_STYLES = {2: '-', 1: '--'}
FIT_LABEL = {2: rf'${CONT_SYMBOL} + c\,a^{{2}}$', 1: rf'${CONT_SYMBOL} + c\,a$'}


def model_err(sigma, model):
    """Jackknife error, cumulated along omega for non-RF models."""
    if CUM_ERR and model != 'RF':
        return ERR_SCALE * np.sqrt(np.cumsum(sigma ** 2, axis=-1))
    return sigma


def style(ax):
    ax.grid(alpha=0.25, lw=0.5)
    ax.xaxis.set_minor_locator(MultipleLocator(1))
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)


def save(fig, name):
    os.makedirs(IMG_DIR, exist_ok=True)
    out = os.path.join(IMG_DIR, name)
    fig.savefig(out, dpi=DPI, bbox_inches='tight')
    plt.close(fig)
    print(f'plot -> {out}')


# --------------------------------------------------------------------------- data

def load_I():
    """{fm: (W, {model: (mean[n_W], sigma[n_W])})} from Projected_I_smooth.csv."""
    d = pd.read_csv(os.path.join(DATA_DIR, 'Projected_I_smooth.csv'))
    d['W'] = d.W.round(1)
    d = d[d.W <= NU_MAX]          # display range; values at nu <= NU_MAX are unchanged
    out = {}
    for fm, g in d.groupby('FM'):
        stats = {}
        W = None
        for m in MODELS:
            cube = g.pivot(index='Exp', columns='W', values=f'I_{m}').sort_index(axis=1)
            W = cube.columns.to_numpy()
            x = cube.to_numpy()
            stats[m] = (np.nanmean(x, axis=0), model_err(np.nanstd(x, axis=0), m))
        out[int(fm)] = (W, stats)
    return out


def load_M():
    """{fm: DataFrame P, W, Mean_M_<m>, Err_M_<m>} from Real_data_projected_v2.csv."""
    d = pd.read_csv(os.path.join(DATA_DIR, 'Real_data_projected_v2.csv'))
    d['W'] = d.W.round(1)
    d = d[d.W <= NU_MAX]          # display range; values at nu <= NU_MAX are unchanged
    out = {}
    for fm, g in d.groupby('FM'):
        parts = []
        for p, gp in g.groupby('P'):
            row = {'P': p}
            for m in MODELS:
                cube = gp.pivot(index='Exp', columns='W', values=f'M_{m}').sort_index(axis=1)
                x = cube.to_numpy()
                row['W'] = cube.columns.to_numpy()
                row[f'Mean_M_{m}'] = np.nanmean(x, axis=0)
                row[f'Err_M_{m}'] = model_err(np.nanstd(x, axis=0), m)
            parts.append(pd.DataFrame(row))
        out[int(fm)] = pd.concat(parts, ignore_index=True)
    return out


# --------------------------------------------------------------------------- continuum

def continuum(I_fm, model):
    """omega and, for power 2 (a^2) and 1 (a): (I0, sigma_stat) of I = I0 + c a^power.

    The FMs are independent ensembles and the fit is linear in I_FM, so
    sigma_stat^2 = sum_FM (dI0/dI_FM)^2 sigma_FM^2.
    """
    fms = sorted(I_fm)
    a = np.array([FM_TO_A[f] for f in fms])
    W = I_fm[fms[0]][0]
    I = np.stack([I_fm[f][1][model][0] for f in fms])
    s = np.stack([I_fm[f][1][model][1] for f in fms])
    fits = {}
    for power in (2, 1):
        S = np.linalg.pinv(np.column_stack([np.ones_like(a), a ** power]))
        fits[power] = (S[0] @ I, np.sqrt(((S[0][:, None] * s) ** 2).sum(axis=0)))
    return W, fits


def plot_continuum(I_fm, model):
    floor = lambda v: np.clip(v, 0.0, None)
    W, fits = continuum(I_fm, model)
    fig, ax = plt.subplots(figsize=(9, 6))
    for k, fm in enumerate(sorted(I_fm)):
        ax.plot(W, floor(I_fm[fm][1][model][0]), FM_STYLES[k], lw=1.2, alpha=0.85,
                color=A_COLORS[fm], label=a_label(fm))
    band = {2: ('0.25', 0.35), 1: ('0.6', 0.25)}     # a^2: dark gray, a: light gray
    line = {2: '0.05', 1: 'k'}
    for power in (2, 1):
        I0, s = fits[power]
        c, alpha = band[power]
        ax.fill_between(W, floor(I0 - s), floor(I0 + s), color=c, alpha=alpha, lw=0,
                        label=f'{FIT_LABEL[power]} statistical error')
        ax.plot(W, floor(I0), FIT_STYLES[power], lw=2.4 if power == 2 else 2.0,
                color=line[power], label=rf'continuum $a\to0$: {FIT_LABEL[power]}')
    ax.set_xlim(W.min(), W.max())
    ax.set_ylim(bottom=0)
    ax.set_xlabel(XLABEL_NU)
    ax.set_ylabel(YLABEL_I)
    ax.set_title(f'Continuum extrapolation of $\\Delta\\mathfrak{{M}}_g(\\nu)$, jackknife over configurations '
                 f'[{model}]', fontsize=10)
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, f'I_omega_continuum_jk_{model}.png')


def plot_continuum_vs(I_fm, model='RF', alt='NN'):
    floor = lambda v: np.clip(v, 0.0, None)
    fig, ax = plt.subplots(figsize=(9, 6))
    for m in (model, alt):
        W, fits = continuum(I_fm, m)
        c = MODEL_COLORS[m]
        for power in (2, 1):
            I0, s = fits[power]
            ax.fill_between(W, floor(I0 - s), floor(I0 + s), color=c,
                            alpha=0.22 if power == 2 else 0.10, lw=0)
            ax.plot(W, floor(I0), FIT_STYLES[power], lw=2.2 if power == 2 else 1.6, color=c,
                    label=f'{m}: {FIT_LABEL[power]}')
    ax.set_xlim(W.min(), W.max())
    ax.set_ylim(bottom=0)
    ax.set_xlabel(XLABEL_NU)
    ax.set_ylabel(YLABEL_I)
    ax.set_title(f'Continuum $\\Delta\\mathfrak{{M}}_g(\\nu)$, $a^2$ and $a$ fits: {model} vs {alt} '
                 f'(bands: jackknife statistical error)', fontsize=10)
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    save(fig, f'I_omega_continuum_jk_{model}_vs_{alt}.png')


# --------------------------------------------------------------------------- per-FM figures

def plot_best(I_fm, model):
    fig, ax = plt.subplots(figsize=(9, 6))
    for k, fm in enumerate(sorted(I_fm)):
        W, stats = I_fm[fm]
        y, e = stats[model]
        ax.fill_between(W, y - e, y + e, color=A_COLORS[fm], alpha=0.2, lw=0)
        ax.plot(W, y, FM_STYLES[k], lw=2, color=A_COLORS[fm], label=a_label(fm))
    ax.set_xlabel(r'$\nu$')
    ax.set_ylabel(YLABEL_I)
    ax.set_title(f'{MODEL_TITLES[model]}: smoothed $\\Delta\\mathfrak{{M}}_g(\\nu)$',
                 fontsize=10)
    style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, f'best_model_I_no_exp_{model}.png')


def load_real():
    """Real lattice M per (FM, P, W): mean and jackknife error over the Exp rows
    (the real rows are jackknife samples, so sigma_JK = sqrt(N-1) * std, as in Data/2026/Images)."""
    d = pd.read_csv(REAL_CSV, usecols=['FM', 'P', 'Exp', 'W', 'M'])
    d['W'] = d.W.round(1)
    d = d[d.W <= NU_MAX]          # display range; values at nu <= NU_MAX are unchanged
    g = d.groupby(['FM', 'P', 'W']).M
    return pd.DataFrame({'Mean_M': g.mean(), 'Err_M': g.agg(jk_series_error)}).reset_index()


def plot_projected(fm, df_ms, I_fm, real=None):
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    real_fm = real[real.FM == fm] if real is not None else None
    W_I, stats = I_fm[fm]
    fig, axes = plt.subplots(2, len(MODELS), figsize=(8 * len(MODELS), 18), squeeze=False,
                             sharey='row')
    for col, m in enumerate(MODELS):
        ax = axes[0, col]
        for k, (p, t) in enumerate(df_ms.groupby('P')):
            c = colors[k % len(colors)]
            mu, sd = t[f'Mean_M_{m}'], t[f'Err_M_{m}']
            ax.plot(t.W, mu, '-', lw=1.5, color=c, label=f'$P$={p}' if col == 0 else None)
            ax.fill_between(t.W, mu - sd, mu + sd, color=c, alpha=0.25, lw=0)
            if real_fm is not None:
                r = real_fm[real_fm.P == p].sort_values('W')
                ax.errorbar(r.W, r.Mean_M, yerr=r.Err_M, fmt='o', mfc='none', ms=6,
                            capsize=3, color=c,
                            label=r'lattice data $\pm\sigma_{JK}$' if col == 0 and k == 0 else None)
        ax.set_title(MODEL_TITLES[m])
        ax.set_xlabel(r'$\nu$')
        if col == 0:
            ax.set_ylabel(YLABEL_M)
            ax.legend()

        axI = axes[1, col]
        y, e = stats[m]
        axI.fill_between(W_I, y - e, y + e, color=colors[3], alpha=0.3, lw=0,
                         label=r'$\pm\sigma_{JK}$')
        axI.plot(W_I, y, '-', lw=2, color=colors[3], label='smoothed')
        axI.axhline(0, ls=':', lw=1, color='k')
        axI.set_xlabel(r'$\nu$')
        if col == 0:
            axI.set_ylabel(YLABEL_I)
            axI.legend()
    fig.suptitle(f'{a_label(fm)}:   $\\Delta\\mathfrak{{M}}_g(\\nu)$ from the momentum pair $(1,2)$')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, f'projected_I_no_exp_{fm}.png')


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    I_fm = load_I()
    for m in MODELS:
        plot_best(I_fm, m)
        plot_continuum(I_fm, m)
    plot_continuum_vs(I_fm, 'RF', 'NN')
    M_fm = load_M()
    real = load_real() if os.path.exists(REAL_CSV) else None
    if real is None:
        print(f'{REAL_CSV} not found: projected_I plots drawn without real data')
    for fm in sorted(M_fm):
        plot_projected(fm, M_fm[fm], I_fm, real)


if __name__ == '__main__':
    main()
