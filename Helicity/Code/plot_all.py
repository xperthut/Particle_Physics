"""Redraw every figure in Data/2026/Images from the data already on disk.

Nothing is trained, projected or refit: each figure is drawn by the plotting
function of the pipeline script that made it, fed from the CSVs that script
wrote.  Before a figure is drawn every input file is checked; a figure with
missing inputs is skipped (the missing files are listed) and the rest still run.

Figures (all written to Data/2026/Images/):
    real_diagnostics   real_M_jackknife, mean_median_and_qq, Mean_vs_W, Std_vs_W (3 columns, one per a)
    real_M_jk_by_FM    real_M_jk_by_FM                 (real M +- sigma_JK, FM panels side by side)
    real_vs_synthetic  M_real_vs_synthetic_FM_*[_full]
    real_vs_synthetic_combined  M_real_vs_synthetic_combined[_full] (3 columns, one per a)
    I_estimated        I(w)_estimated
    model_selection    model_selection_FM_*
    M_curves           M_curves_<best form>
    projected_I        projected_I_no_exp_*            (top-3 models by test error)
    best_model_I       best_model_I_no_exp_<model>         (--model, default RF)
    I_all_FM           I_omega_all_FM_<model>_no_exp       (--model, default RF)
    continuum          I_omega_continuum.{png,pdf}         (model of the last continuum_extrapolation.py run)
    continuum_jk       I_omega_continuum_jk_<model>[_anchored].{png,pdf}, one per CSV present
                       (cutoff systematic, a vs a^2)
    continuum_model_sys I_omega_continuum_jk_<model>_vs_<alt>[_anchored].{png,pdf} (model systematic)
    continuum_M        I_omega_continuum_M_<model>[_anchored].{png,pdf}, one per CSV present

Three plotting functions also rewrite the small CSV of what they draw
(real_M_jackknife.csv, M_curves_<form>.csv, best_model_I_no_exp_<best>.csv);
they are recomputed from the same inputs, so their contents do not change.

Usage (works from any directory):
    python plot_all.py                          # check inputs, plot everything available
    python plot_all.py --check                  # only report which figures have their data
    python plot_all.py --only continuum_jk projected_I
    python plot_all.py --model NN               # single-model figures for NN instead of RF
    python plot_all.py --model ranked           # ... for the overall #1 by test error
"""

import argparse
import glob
import os
import re
import sys
import traceback
from dataclasses import dataclass
from typing import Callable, List

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                   # the pipeline modules use paths relative to Helicity/Code

import matplotlib
matplotlib.use("Agg")            # script context: render to files, no display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.text import Text

# synthetic_data_generator sets figure.figsize / font.size on import; keep that
# style for its own figures only, as when it is run on its own
with matplotlib.rc_context():
    import synthetic_data_generator as sdg
    SDG_RC = {k: matplotlib.rcParams[k] for k in ('figure.figsize', 'font.size')}
import combine_I_omega as cio
import continuum_extrapolation as ce
import continuum_I_jackknife as cij
import continuum_M_extrapolation as cme
import model_selection as ms
import test_error as te
import plot_style

plot_style.apply()               # no-red default colour cycle (a colours are fixed per FM)

# --------------------------------------------------------------------------- FM -> a on the figures
# The labels are written by the pipeline modules as "FM=9" etc.; every figure saved
# from here has its text rewritten to the paper's notation just before saving:
# ensemble names (a09m310, ...), Ioffe time nu instead of omega, momentum label P.
A_LABEL = plot_style.A_LABEL
_A_WITH_FM = re.compile(r'\$a=[\d.]+\$ fm \(FM=(\d+)\)')       # "$a=0.089$ fm (FM=9)"
_FM = re.compile(r'\bFM\s*=\s*(\d+(?:\.\d+)?)')                # "FM=9", "FM=0.09"


def _a_of(v):
    """Ensemble name (a09m310, ...) for FM=9 / FM=0.09 etc."""
    v = float(v)
    fm = int(round(v * 100)) if v < 1 else int(v)
    return plot_style.ENSEMBLE.get(fm, f'$a$={fm / 100:.2f} fm')


def fm_to_a(text):
    text = _A_WITH_FM.sub(lambda m: _a_of(m.group(1)), text)
    return _FM.sub(lambda m: _a_of(m.group(1)), text)


_savefig = Figure.savefig


def _savefig_a(fig, *args, **kwargs):
    for t in fig.findobj(Text):
        s = t.get_text()
        new = plot_style.to_paper(fm_to_a(s) if 'FM' in s else s)   # paper notation
        if new != s:
            t.set_text(new)
    return _savefig(fig, *args, **kwargs)


Figure.savefig = _savefig_a

DATA_DIR = '../Data/2026'
IMG_DIR = os.path.join(DATA_DIR, 'Images')
VARIANT = te.VARIANT
REAL = os.path.join(DATA_DIR, 'All_p_w_m.csv')
RANKING = os.path.join(DATA_DIR, f'test_error_ranking_{VARIANT}.csv')


def data(name):
    return os.path.join(DATA_DIR, name)


@dataclass
class Job:
    group: str
    name: str
    inputs: List[str]
    run: Callable[[], None]


# --------------------------------------------------------------------------- real data / synthetic

def plot_real_M_jk_by_FM():
    """Real M(omega) per P with jackknife error bars, one panel per FM, shared y-axis.

    The Exp rows are jackknife samples, so sigma_JK = sqrt(N-1) * std over Exp;
    the Z=0 (W=0, M=0) anchor rows are dropped.
    """
    df = pd.read_csv(REAL)
    df = df[df.Z != 0]
    stats = (df.groupby(['FM', 'P', 'Z'])
               .agg(W=('W', 'first'), mean=('M', 'mean'), std=('M', 'std'), N=('M', 'size'))
               .reset_index())
    stats['err'] = np.sqrt(stats.N - 1) * stats['std']

    fms = sorted(stats.FM.unique())
    fig, axes = plt.subplots(1, len(fms), figsize=(6 * len(fms), 5), sharey=True)
    for ax, fm in zip(axes, fms):
        s = stats[stats.FM == fm]
        for p, g in s.groupby('P'):
            ax.errorbar(g.W, g['mean'], yerr=g.err, fmt='o-', ms=4, capsize=3, label=f'$P$={p}')
        ax.axhline(0, color='grey', lw=0.5)
        ax.set_title(f'{plot_style.a_label(fm)}  (N={s.N.iloc[0]} configs)')
        ax.set_xlabel(r'$\nu$')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(r'$\mathfrak{M}(\nu,P) \pm \sigma_{JK}$')
    axes[0].legend()
    fig.tight_layout()
    out = os.path.join(IMG_DIR, 'real_M_jk_by_FM.png')
    fig.savefig(out, dpi=200)
    print(f'plot -> {out}')


PANEL_RC = {'font.size': 14}


def plot_by_p_3col(df, col, ylabel, name):
    """``col`` (Mean_M / Std_M) vs omega per P with its linear fit, one panel per a
    (3 columns, one figure) -- the per-FM figures of sdg._plot_by_p side by side."""
    fms = sorted(df.FM.unique())
    with matplotlib.rc_context(PANEL_RC):
        fig, axes = plt.subplots(1, len(fms), figsize=(8 * len(fms), 7), squeeze=False)
        for ax, fm in zip(axes[0], fms):
            df_g = sdg.real_mean_M(df[df.W > 0], fm)
            for p in sorted(df_g.P.unique()):
                t = df_g[df_g.P == p].sort_values('W')
                w, y = t['W'].to_numpy(dtype=float), t[col].to_numpy(dtype=float)
                line, = ax.plot(w, y, 'o', label=fr'$P$={p}')
                r2, coeffs = sdg._poly_r2(w, y, 1)
                if coeffs is not None:
                    ax.plot(w, np.polyval(coeffs, w), '--', color=line.get_color(), lw=1,
                            label=fr'linear fit ($R^2$={r2:.3f})')
            ax.set_title(plot_style.a_label(fm))
            ax.set_xlabel(r'$\nu$')
            ax.set_ylabel(ylabel)
            ax.legend(fontsize=9, ncol=2)
        fig.tight_layout()
        out = os.path.join(IMG_DIR, f'{name}.png')
        fig.savefig(out, dpi=sdg.PLOT_DPI)
        plt.close(fig)
    print(f'plot -> {out}')


def plot_real_vs_synthetic_3col(full_range=False):
    """Real mean M (+- std over Exp) vs the synthetic M(omega) of new_M.csv, all P on one
    axis, one panel per a (3 columns): synthetic_data_generator_abg's
    M_real_vs_synthetic_combined_FM_* side by side.  Title: fitted alpha, beta, gamma."""
    df = pd.read_csv(REAL)
    new_M = pd.read_csv(data('new_M.csv'))
    abg = pd.read_csv(data('optimal_alpha_beta.csv')).set_index('FM')
    fms = sorted(df.FM.unique())
    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    with matplotlib.rc_context(PANEL_RC):
        fig, axes = plt.subplots(1, len(fms), figsize=(8 * len(fms), 7), squeeze=False)
        for ax, fm in zip(axes[0], fms):
            df_g = sdg.real_mean_M(df, fm)
            est = new_M[new_M.FM == fm]
            w_max = df_g.W.max()
            for k, p in enumerate(sorted(df_g.P.unique())):
                c = colors[k % len(colors)]
                r = df_g[df_g.P == p].sort_values('W')
                s = est[est.P == p].sort_values('W')
                if not full_range:
                    s = s[s.W <= w_max * 1.15]
                ax.plot(s.W, s.Est_M, '-', color=c, lw=2, label=fr'synthetic $P$={p}')
                ax.errorbar(r.W, r.Mean_M, yerr=r.Std_M, fmt='^', color=c, ms=6, capsize=3,
                            label=fr'lattice $P$={p}')
            if not full_range:
                ax.set_xlim(-0.2, w_max * 1.15)
            title = plot_style.a_label(fm)
            if fm in abg.index:
                g = abg.loc[fm]
                title += fr'   $\alpha$={g.alpha:.3g}, $\beta$={g.beta:.3g}'
                if g.get('gamma', 0):
                    title += fr', $\gamma$={g.gamma:.3g}'
            ax.set_title(title, fontsize=13)
            ax.set_xlabel(r'$\nu$')
            ax.set_ylabel(plot_style.YLABEL_M)
            ax.legend(fontsize=9, ncol=2)
        fig.tight_layout()
        out = os.path.join(IMG_DIR, f'M_real_vs_synthetic_combined{"_full" if full_range else ""}.png')
        fig.savefig(out, dpi=sdg.PLOT_DPI)
        plt.close(fig)
    print(f'plot -> {out}')


def jobs_synthetic():
    def real_diagnostics():
        df = pd.read_csv(REAL)
        with matplotlib.rc_context(SDG_RC):
            sdg.plot_real_jackknife(df)
            sdg.plot_mean_median_and_qq(df)
        plot_by_p_3col(df, 'Mean_M', 'mean(M)', 'Mean_vs_W')
        plot_by_p_3col(df, 'Std_M', 'std(M)', 'Std_vs_W')

    def real_vs_synthetic_combined():
        for full in (False, True):
            plot_real_vs_synthetic_3col(full_range=full)

    def real_vs_synthetic():
        df = pd.read_csv(REAL)
        new_M = pd.read_csv(data('new_M.csv'))
        mk_model = ms.best_model()
        with matplotlib.rc_context(SDG_RC):
            for fm in sorted(df.FM.unique()):
                est = new_M[new_M.FM == fm][['P', 'W', 'Est_M']]
                if est.empty:
                    raise ValueError(f'new_M.csv has no rows for FM={fm}')
                df_g = sdg.real_mean_M(df, fm)
                for full in (False, True):
                    sdg.plot_real_vs_synthetic(df_g, est, fm, mk_model, full_range=full)

    def I_estimated():
        with matplotlib.rc_context(SDG_RC):
            sdg.plot_I_omega(pd.read_csv(data('I_omega_estimated.csv')))

    return [
        Job('real_diagnostics', 'real_diagnostics', [REAL], real_diagnostics),
        Job('real_M_jk_by_FM', 'real_M_jk_by_FM', [REAL], plot_real_M_jk_by_FM),
        Job('real_vs_synthetic', 'real_vs_synthetic',
            [REAL, data('new_M.csv'), data('model_selection_summary.csv')], real_vs_synthetic),
        Job('real_vs_synthetic_combined', 'real_vs_synthetic_combined',
            [REAL, data('new_M.csv'), data('optimal_alpha_beta.csv')], real_vs_synthetic_combined),
        Job('I_estimated', 'I_estimated', [data('I_omega_estimated.csv')], I_estimated),
    ]


# --------------------------------------------------------------------------- model selection

def jobs_model_selection():
    fits_csv = data('model_selection_fits.csv')

    def model_selection():
        df = ms.load_real_data()
        fits = pd.read_csv(fits_csv)
        for fm in sorted(df.FM.unique()):
            cells, _ = ms.load_cells(df, fm)
            z2_max = float(np.max((cells.W / cells.P) ** 2))
            f = fits[fits.FM == fm]
            theta = {r.model: [r[f'p_{pn}'] for pn in ms.MODELS[r.model][1]]
                     for _, r in f.iterrows()}
            # as in model_selection.main: best three by QAICc, plus M1 for reference
            top = f.sort_values('QAICc').model.head(3).tolist()
            if 'M1' not in top:
                top.append('M1')
            ms.plot_fm(fm, cells, theta, z2_max, top)

    return [
        Job('model_selection', 'model_selection', [REAL, fits_csv], model_selection),
        Job('M_curves', 'M_curves', [REAL, fits_csv, data('model_selection_summary.csv')],
            lambda: ms.plot_curves(ms.best_model())),
    ]


# --------------------------------------------------------------------------- projections (test_error.py)

def projected_fms():
    out = []
    for path in glob.glob(data(f'Projected_M_mean_err_{VARIANT}_*.csv')):
        m = re.search(rf'Projected_M_mean_err_{VARIANT}_(.+)\.csv$', path)
        out.append(m.group(1))
    return sorted(out, key=float)


def w_anchor(fm):
    """Largest real-anchored omega in the projected file (0 for the plain seed-only roll)."""
    path = data(f'Real_data_projected_{fm}_{VARIANT}_v2.csv')
    if not os.path.exists(path) or 'anchored' not in pd.read_csv(path, nrows=0).columns:
        return 0.0
    d = pd.read_csv(path, usecols=['W', 'anchored'])
    d = d[d.anchored == 1]
    return float(np.round(d.W, te.W_DECIMALS).max()) if not d.empty else 0.0


_projected_cache = {}
PRIMARY_MODEL = 'RF'             # central model (domain scientist's choice; NN = model systematic)
FORCE_MODEL = None               # set by --model


def load_projected():
    """(top model names, overall ranking indexed by model, per-FM tuples as in Test_Error.run)."""
    if not _projected_cache:
        rank = pd.read_csv(RANKING).sort_values('overall_rank')
        real = pd.read_csv(REAL, usecols=['FM', 'P', 'Exp', 'W', 'M'])
        per_fm = []
        for fm in projected_fms():
            df_ms = pd.read_csv(data(f'Projected_M_mean_err_{VARIANT}_{fm}.csv'))
            i_path = data(f'Projected_I_{VARIANT}_{fm}.csv')
            df_I = pd.read_csv(i_path) if os.path.exists(i_path) else None
            names = [n for n in te.MODEL_NAMES if f'Mean_M_{n}' in df_ms.columns]
            per_fm.append((fm, VARIANT, df_ms, df_I, w_anchor(fm), names,
                           real[real.FM.astype(str) == fm]))
        top = rank.model.head(te.TOP_K).tolist()
        _projected_cache.update(top=top, best=FORCE_MODEL or top[0],
                                overall=rank.set_index('model'), per_fm=per_fm)
    c = _projected_cache
    return c['top'], c['overall'], c['per_fm']


def jobs_projected():
    fms = projected_fms()
    ms_files = [data(f'Projected_M_mean_err_{VARIANT}_{fm}.csv') for fm in fms]
    I_files = [data(f'Projected_I_{VARIANT}_{fm}.csv') for fm in fms]
    if not fms:                  # nothing found: report the expected pattern as missing
        ms_files = [data(f'Projected_M_mean_err_{VARIANT}_<fm>.csv')]
        I_files = [data(f'Projected_I_{VARIANT}_<fm>.csv')]
    tester = te.Test_Error(data_dir=DATA_DIR)

    def projected_I():
        top, overall, per_fm = load_projected()
        for fm, variant, df_ms, df_I, w_anc, names, real_fm in per_fm:
            plot_names = [n for n in top if n in names] or names
            tester._plot(fm, variant, df_ms, df_I, w_anc, plot_names, real_fm, overall)

    def best_model_I():
        _, overall, per_fm = load_projected()
        tester._plot_best(_projected_cache['best'], per_fm, overall)

    def I_all_FM():
        load_projected()
        best = _projected_cache['best']
        w_real = pd.read_csv(REAL, usecols=['FM', 'W']).groupby('FM').W.max().to_dict()
        cio.plot(cio.collect(DATA_DIR, best, VARIANT), w_real, best, VARIANT,
                 os.path.join(IMG_DIR, f'I_omega_all_FM_{best}_{VARIANT}.png'))
        print(f'plot -> {IMG_DIR}/I_omega_all_FM_{best}_{VARIANT}.png')

    return [
        Job('projected_I', 'projected_I', [REAL, RANKING] + ms_files + I_files, projected_I),
        Job('best_model_I', 'best_model_I', [REAL, RANKING] + ms_files + I_files, best_model_I),
        Job('I_all_FM', 'I_all_FM', [REAL, RANKING] + I_files, I_all_FM),
    ]


# --------------------------------------------------------------------------- continuum limit

def fm_columns(df):
    """Spacings present as I_FM<fm> columns, in increasing order."""
    return sorted(int(c[4:]) for c in df.columns if re.fullmatch(r'I_FM\d+', c))


def jobs_continuum():
    src = data('I_omega_continuum.csv')

    def continuum():
        df = pd.read_csv(src)
        cols = sorted((c for c in df.columns if re.fullmatch(r'I_a\d+\.\d+', c)),
                      key=lambda c: float(c[3:]))
        a = np.array([float(c[3:]) for c in cols])
        fms = np.rint(a / ce.FM_TO_A).astype(int)
        ce.plot(df.omega.to_numpy(), fms, a, df[cols].to_numpy(),
                df.I_a0_a2.to_numpy(), df.I_a0_a.to_numpy(),
                os.path.join(IMG_DIR, 'I_omega_continuum'))

    jobs = [Job('continuum', 'continuum', [src], continuum)]

    # jackknife continuum (continuum_I_jackknife.py): one figure per CSV present
    jk = sorted(glob.glob(data('I_omega_continuum_jk_*.csv')))
    for path in jk:
        m = re.search(r'I_omega_continuum_jk_([A-Za-z]+)(_anchored)?\.csv$', path)
        if not m:
            continue
        model, suffix = m.group(1), m.group(2) or ''

        def run(path=path, model=model, suffix=suffix):
            out = pd.read_csv(path)
            fms = fm_columns(out)
            a = np.array([cij.FM_TO_A[f] for f in fms])
            cij.plot(out, fms, a, model, 'anchored' if suffix else 'roll',
                     os.path.join(IMG_DIR, f'I_omega_continuum_jk_{model}{suffix}'))
        jobs.append(Job('continuum_jk', f'continuum_jk:{model}{suffix}', [path], run))
    if not jk:
        jobs.append(Job('continuum_jk', 'continuum_jk',
                        [data('I_omega_continuum_jk_<model>.csv')], lambda: None))

    # model systematic (continuum_I_jackknife.py --sys_models): separate from the cutoff one
    for path in sorted(glob.glob(data('I_omega_continuum_jk_*_vs_*.csv'))):
        m = re.search(r'I_omega_continuum_jk_([A-Za-z]+)_vs_([A-Za-z]+)(_anchored)?\.csv$', path)
        if not m:
            continue
        model, alt, suffix = m.group(1), m.group(2), m.group(3) or ''

        def run(path=path, model=model, alt=alt, suffix=suffix):
            cij.plot_model_sys(pd.read_csv(path), model, alt, 'anchored' if suffix else 'roll',
                               os.path.join(IMG_DIR, f'I_omega_continuum_jk_{model}_vs_{alt}{suffix}'))
        jobs.append(Job('continuum_model_sys', f'continuum_model_sys:{model}_vs_{alt}{suffix}',
                        [path], run))

    # continuum on M (continuum_M_extrapolation.py): one figure per CSV present
    mc = sorted(glob.glob(data('I_omega_continuum_M_*.csv')))
    for path in mc:
        m = re.search(r'I_omega_continuum_M_([A-Za-z]+)(_anchored)?\.csv$', path)
        if not m:
            continue
        model, suffix = m.group(1), m.group(2) or ''
        fit_csv = data(f'M_continuum_fit_{model}{suffix}.csv')

        def run(path=path, model=model, suffix=suffix, fit_csv=fit_csv):
            out = pd.read_csv(path)
            w_form = pd.read_csv(fit_csv).groupby('form').weight.first().reindex(cme.FORMS)
            weighting = 'equal' if np.allclose(w_form, 1.0 / len(cme.FORMS)) else 'aic'
            _, reach = cme.lattice_units(DATA_DIR)
            fms = fm_columns(out)
            a = np.array([cme.FM_TO_A[f] for f in fms])
            band = (r'jackknife $\oplus$ fit residual'
                    + (r' $\oplus$ GP latent draws' if (out.sigma_model > 0).any() else '')
                    + r' $\oplus$ cutoff-form spread')
            cme.plot(out, fms, a, w_form, weighting, max(reach.values()), model, band,
                     os.path.join(IMG_DIR, f'I_omega_continuum_M_{model}{suffix}'))
        jobs.append(Job('continuum_M', f'continuum_M:{model}{suffix}', [path, fit_csv, REAL], run))
    if not mc:
        jobs.append(Job('continuum_M', 'continuum_M',
                        [data('I_omega_continuum_M_<model>.csv')], lambda: None))
    return jobs


# --------------------------------------------------------------------------- driver

GROUPS = ['real_diagnostics', 'real_M_jk_by_FM', 'real_vs_synthetic',
          'real_vs_synthetic_combined', 'I_estimated', 'model_selection', 'M_curves',
          'projected_I', 'best_model_I', 'I_all_FM', 'continuum', 'continuum_jk',
          'continuum_model_sys', 'continuum_M']


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--check', action='store_true',
                        help='only check that every figure has its input data; plot nothing')
    parser.add_argument('--only', nargs='+', choices=GROUPS, metavar='GROUP',
                        help=f'plot only these groups: {", ".join(GROUPS)}')
    parser.add_argument('--model', choices=te.MODEL_NAMES + ['ranked'], default=PRIMARY_MODEL,
                        help=f'model for best_model_I / I_all_FM (default {PRIMARY_MODEL}, the '
                             f'primary model; "ranked" = overall #1 by test error)')
    args = parser.parse_args()
    global FORCE_MODEL
    FORCE_MODEL = None if args.model == 'ranked' else args.model

    jobs = jobs_synthetic() + jobs_model_selection() + jobs_projected() + jobs_continuum()
    if args.only:
        jobs = [j for j in jobs if j.group in args.only]
    os.makedirs(IMG_DIR, exist_ok=True)

    results = []
    for job in jobs:
        missing = [p for p in job.inputs if not os.path.exists(p)]
        if missing:
            results.append((job.name, 'SKIP', 'missing: ' + ', '.join(missing)))
        elif args.check:
            results.append((job.name, 'READY', ''))
        else:
            print(f'\n=== {job.name}')
            try:
                job.run()
                results.append((job.name, 'OK', ''))
            except (Exception, SystemExit) as exc:
                traceback.print_exc()
                results.append((job.name, 'FAIL', f'{type(exc).__name__}: {exc}'))
            finally:
                plt.close('all')

    width = max(len(n) for n, *_ in results)
    print('\n' + '-' * 72)
    for name, status, note in results:
        print(f'{name:<{width}}  {status:<5}  {note}')
    counts = {s: sum(r[1] == s for r in results) for s in ('OK', 'READY', 'SKIP', 'FAIL')}
    print('-' * 72 + '\n' + ', '.join(f'{v} {k}' for k, v in counts.items() if v))
    return 1 if counts['FAIL'] else 0


if __name__ == '__main__':
    sys.exit(main())
