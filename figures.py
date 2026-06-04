#!/usr/bin/env python3
"""
figures.py
All project figures for few-sensor gust alleviation research.

Style palette:
  Background : #F5F3EE
  Text/axes  : #2D2D2D
  Gold       : #C0822C  (updraft / positive gust direction)
  Teal       : #0F665E  (downdraft / negative gust direction)
  Font       : Inter

Organization:
  Section 1  – Style constants and rcParams
  Section 2  – Shared helper functions
  Section 3  – High-lift time-series data loading and processing
  Section 4  – Cross-condition summary data loading (metrics CSVs)
  Section 5  – HIGH-LIFT PLOTS
                 5a  Baseline vs RL lift-error comparison (2×3 subplots per tap config)
                 5b  Error-reduction diagnostic subplots (2×3, per tap config)
                 5c  Individual test runs – 10×3 grids (updraft + downdraft, all tap configs)
                 5d  Controller average across all gust conditions (10×3 grid)
                 5e  Per-gust-condition comparison across controllers (6×3 grid)
                 5f  Representative examples panel (1×3)
                 5g  All-tap GRP comparison, single downdraft condition (1×1)
                 5h  Rise-time visualization (1×1)
                 5i  Comprehensive GRP summary – all conditions (1×1)
                 5j  Lift-error examples – strong and mild gusts (1×1 each)
                 5k  Sensor sensitivity (1×1)
                 5l  Training curves (1×1)
  Section 6  – CROSS-CONDITION SUMMARY PLOTS (gust_reject notebook)
                 6a  Mean gust reduction and rise time (2×3 grid)
                 6b  Gust reduction STD and rise time STD (2×3 grid)
                 6c  Legend figures

To "build up" a figure line by line for presentations: comment out individual
ax.plot() / ax.errorbar() calls within each block. Each series is on its own
line with a label comment.
"""

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1 – STYLE CONSTANTS AND RCPARAMS
# ─────────────────────────────────────────────────────────────────────────────
import os
import numpy as np
from scipy import stats
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib import rcParams

# Palette
BG   = '#F5F3EE'   # figure / axes background
TEXT = '#2D2D2D'   # text, tick marks, visible spine edges
GOLD = '#C0822C'   # updraft (positive gust direction)
TEAL = '#0F665E'   # downdraft (negative gust direction)
GREY = '#888888'   # neutral / individual test runs

# Shared direction-coding arrays (index: 0=updraft, 1=neutral, 2=downdraft)
d_colors = [GOLD, GREY, TEAL]
d_marks  = ['^', '.', 'v']
alphas   = [1, 0.6, 0.3]   # strong → moderate → mild

# Resolve font: use Inter if installed, otherwise fall back through common sans-serifs.
# To install Inter: https://fonts.google.com/specimen/Inter  →  download & install, then
# delete matplotlib's font cache (~/.cache/matplotlib or %USERPROFILE%\.matplotlib\fontlist*)
_available_fonts = {f.name for f in font_manager.fontManager.ttflist}
_font_preference = ['Inter', 'Helvetica Neue', 'Arial', 'Calibri', 'DejaVu Sans']
FONT = next((f for f in _font_preference if f in _available_fonts), 'sans-serif')
if FONT == 'sans-serif':
    print("Note: Inter not found – using system sans-serif. "
          "Install Inter from fonts.google.com for the intended look.")
else:
    print(f"Font resolved to: {FONT}")

rcParams['font.family']       = FONT
rcParams['text.color']        = TEXT
rcParams['axes.labelcolor']   = TEXT
rcParams['xtick.color']       = TEXT
rcParams['ytick.color']       = TEXT
rcParams['axes.edgecolor']    = TEXT
rcParams['axes.facecolor']    = BG
rcParams['figure.facecolor']  = BG
rcParams['savefig.facecolor'] = BG
rcParams['savefig.dpi']       = 400
rcParams['figure.dpi']        = 200

os.makedirs('plots', exist_ok=True)
degree_sign = u"\N{DEGREE SIGN}"


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2 – SHARED HELPER FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def clean(data, obs=False):
    """Remove time steps surrounding gust generator rotation (indices 100,101,300,301)."""
    axis = 1 if obs else 0
    return np.delete(data, [100, 101, 300, 301], axis)


def diff_mean_and_std(diff, num_seeds=None):
    """Per-seed or overall mean/std of a trajectory array."""
    if num_seeds:
        steps = np.shape(diff)[0]
        mean_diff = np.zeros((steps, num_seeds))
        std_diff  = np.zeros((steps, num_seeds))
        for i in range(num_seeds):
            idx = i * 10
            mean_diff[:, i] = np.mean(diff[:, idx:idx+10], axis=1)
            std_diff[:, i]  = np.std( diff[:, idx:idx+10], axis=1)
        diff_mean = np.mean(mean_diff, axis=1)
        diff_std  = np.sqrt(np.sum(std_diff**2, axis=1)) / num_seeds
        return mean_diff, std_diff, diff_mean, diff_std
    else:
        return np.mean(diff, axis=1), np.std(diff, axis=1)


def _extract_mat(base, rl):
    """
    Return per-seed mean/std trajectory matrix (shape: timesteps × n_seeds × 2).
    Slice [:,:,0] gives per-seed mean trajectories; used by GRP plotting helpers.
    """
    n_seeds = np.shape(rl)[1] // 10
    mean_diff, std_diff, _, _ = diff_mean_and_std(rl, num_seeds=n_seeds)
    return np.append(mean_diff.reshape(-1, n_seeds, 1),
                     std_diff.reshape(-1, n_seeds, 1), axis=2)


def comparison_plot(x, base, RL, ax, row, col, max_row,
                    avg_of=10, xlabel=None, ylabel=None, title=None,
                    color=None, alpha=1):
    """
    Baseline vs RL lift error.
    color=None → subplot-array mode (uses ax[row,col], draws shaded CI bands).
    color given → single-axis mode (dotted baseline, solid RL, same color).
    Returns (base_stats, rl_stats, rl_mat).
    """
    goal   = np.zeros(len(base))
    avg_base, std_base = diff_mean_and_std(base)
    avg_rl_mat, std_rl_mat, avg_rl, std_rl = diff_mean_and_std(
        RL, num_seeds=int(np.shape(RL)[1] / 10))
    num_avgs = np.shape(avg_rl_mat)[1]

    if color:
        # ── single-axis mode ──────────────────────────────────────────────
        ax.plot(x, goal,     color='k',    ls='--')            # target lift = 0
        ax.plot(x, avg_base, color=color,  ls=':')             # baseline (dotted)
        ax.plot(x, avg_rl,   color=color,  alpha=alpha)        # RL controller (solid)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylim(-0.2, 0.2)
        ax.set_xlim(-2, 25)
        if col > 0:
            ax.spines["left"].set_visible(False)
            ax.yaxis.set_visible(False)
        if row < max_row - 1:
            ax.spines["bottom"].set_visible(False)
            ax.xaxis.set_visible(False)
    else:
        # ── subplot-array mode ───────────────────────────────────────────
        a = ax[row, col]
        a.plot(x, goal,    color='k', ls='--')                 # target lift = 0
        a.plot(x, avg_base, color=TEXT, lw=1)                  # baseline mean
        a.fill_between(x, avg_base - std_base*1.96,
                          avg_base + std_base*1.96,
                          alpha=0.2, color=TEXT)               # baseline 95% CI
        a.plot(x, avg_rl,  color=TEAL, lw=1)                   # RL controller mean
        a.fill_between(x, avg_rl - std_rl*1.96,
                          avg_rl + std_rl*1.96,
                          alpha=0.2, color=TEAL)               # RL 95% CI
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.set_ylim(-0.2, 0.2)
        a.set_xlim(-2, 25)
        if col > 0:
            a.spines["left"].set_visible(False)
            a.yaxis.set_visible(False)
        if row < max_row - 1:
            a.spines["bottom"].set_visible(False)
            a.xaxis.set_visible(False)
        if xlabel: a.set_xlabel(xlabel)
        if ylabel: a.set_ylabel(ylabel)
        if title:  a.set_title(title)

    return (np.append(avg_base.reshape(-1, 1), std_base.reshape(-1, 1), axis=1),
            np.append(avg_rl.reshape(-1, 1),   std_rl.reshape(-1, 1),   axis=1),
            np.append(avg_rl_mat.reshape(-1, num_avgs, 1),
                      std_rl_mat.reshape(-1, num_avgs, 1), axis=2))


def median_confidence(data, n=10, q=0.5):
    j = n*q - 1.96*np.sqrt(n*q*(1-q))
    k = n*q + 1.96*np.sqrt(n*q*(1-q))
    data_sorted = np.sort(data, axis=0)
    return data_sorted[int(j)-1], data_sorted[int(k)]


def check_outliers_median(avg, avg_tot):
    Q1, Q3 = np.quantile(avg_tot, 0.25), np.quantile(avg_tot, 0.75)
    out_cap = Q3 + 1.5*(Q3-Q1)
    med     = np.median(avg_tot)
    bot, top = median_confidence(avg_tot)
    mean_avg = np.mean(avg, axis=1)
    if avg_tot[np.argmax(avg_tot)] > out_cap:
        avg_tot[np.argmax(avg_tot)] = out_cap
        med = np.median(avg_tot)
        _, top = median_confidence(avg_tot, n=len(avg_tot))
        mean_avg = np.mean(avg, axis=1)
    return mean_avg, avg_tot, med, bot, top


def check_median_iqr(avg, avg_tot):
    Q1, Q3 = np.quantile(avg_tot, 0.25), np.quantile(avg_tot, 0.75)
    return np.mean(avg, axis=1), avg_tot, np.median(avg_tot), Q1, Q3


def get_out_cap(data):
    Q1, Q3 = np.quantile(data, 0.25), np.quantile(data, 0.75)
    return Q3 + 1.5*(Q3-Q1)


def get_avg_tot_err_red(base, rl):
    """Fractional lift error (relative to baseline mean) during gust window [101:296]."""
    avg_base = np.mean(np.mean(base[101:296, :], axis=0))
    err  = np.zeros(np.shape(rl[101:296]))
    for i in range(err.shape[1]):
        err[:, i] = abs(rl[101:296, i] / avg_base)
    total = abs(np.mean(rl[200:296, :], axis=0) / avg_base)
    return err, total


def error_reduct(base, rl, ax, row, col, max_row,
                 xlabel=None, ylabel=None, title=None):
    """Diagnostic: fractional error per seed vs time; median and outlier cap overlaid."""
    avg_err, avg_tot = get_avg_tot_err_red(base, rl)
    avg, avg_tot, med, bot, top = check_outliers_median(avg_err, avg_tot)
    x = range(len(avg_err))
    a = ax[row, col]
    a.plot(avg_err,                                           color=TEAL, alpha=0.5, lw=0.5)  # per-seed error traces
    a.plot(x, np.ones((len(x), len(avg_tot))) * avg_tot,     color='k', ls='--')              # median settled error
    a.plot(x, np.ones(len(x)) * top,                         color=GOLD, ls='--')             # outlier cap
    a.set_ylim(0, 1)
    a.set_xlim(-2, 200)
    a.spines["top"].set_visible(False)
    a.spines["right"].set_visible(False)
    if col > 0:
        a.spines["left"].set_visible(False)
        a.yaxis.set_visible(False)
    if row < max_row - 1:
        a.spines["bottom"].set_visible(False)
        a.xaxis.set_visible(False)
    if xlabel: a.set_xlabel(xlabel)
    if ylabel: a.set_ylabel(ylabel)
    if title:  a.set_title(title)
    return np.array([med, top])


def error_reduct_1_control_all_runs(time, base, rl, ax, row=None, col=None,
                                     max_row=None, color='k', alpha=1,
                                     xlabel=None, ylabel=None, title=None):
    """
    GRP (%) – individual test runs in GREY (semi-transparent), mean in `color`.
    row=None → single-axes mode; row given → subplot-array mode.
    """
    err, _ = get_avg_tot_err_red(base, rl)
    mean_err = np.mean(err, axis=1)

    def _draw(a, final_row=True, final_col=False):
        a.plot(time, (1 - err) * 100,      color=GREY, lw=0.5, alpha=0.5)  # individual test runs
        a.plot(time, (1 - mean_err) * 100, color=color, lw=1,  alpha=alpha) # controller mean
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)
        a.set_ylim(0, 100)
        a.set_xlim(-0.1, 10.1)
        if not final_col:
            a.spines["left"].set_visible(False)
            a.yaxis.set_visible(False)
        if not final_row:
            a.spines["bottom"].set_visible(False)
            a.xaxis.set_visible(False)
        if xlabel: a.set_xlabel(xlabel)
        if ylabel: a.set_ylabel(ylabel)
        if title:  a.set_title(title)

    if row is None:
        _draw(ax, final_row=True, final_col=True)
    else:
        is_last_row = (row >= max_row - 1)
        is_first_col = (col == 0)
        _draw(ax[row, col], final_row=is_last_row, final_col=is_first_col)

    return np.std(np.mean(err[-100:], axis=0))


def error_reduct_1_control_avg_runs(time, base, rl, ax, color='k', alpha=1,
                                     xlabel=None, ylabel=None, title=None):
    """GRP (%) – mean across all runs (one line per gust condition)."""
    err, _ = get_avg_tot_err_red(base, rl)
    mean_err = np.mean(err, axis=1)
    ax.plot(time, (1 - mean_err) * 100, lw=0.5, color=color, alpha=alpha)  # avg GRP for this condition
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.1, 10.1)
    ax.set_xlabel(xlabel if xlabel else 'Time (s)')
    ax.set_ylabel(ylabel if ylabel else 'GRP (%)')
    if title: ax.set_title(title)
    return mean_err


def all_taps_error_reduct(time, base, rl1, rl2, rl3, ax, color=None,
                           xlabel=None, ylabel=None):
    """
    GRP (%) for 6-tap (solid), 3-tap (dash-dot), 1-tap (dashed) on one axes.
    Settled GRP shown as horizontal dashed black lines.
    """
    def _process(rl):
        err, tot = get_avg_tot_err_red(base, rl)
        return check_median_iqr(err, tot)

    mean1, _, med1, Q1_1, Q3_1 = _process(rl1)
    mean2, _, med2, Q1_2, Q3_2 = _process(rl2)
    mean3, _, med3, Q1_3, Q3_3 = _process(rl3)

    c = color if color else TEAL
    tot1, tot2, tot3 = np.mean(mean1[-100:]), np.mean(mean2[-100:]), np.mean(mean3[-100:])

    ax.plot(time, np.ones(len(time)) * (1-tot1)*100, color='k', ls='--')    # settled GRP – 6-tap
    ax.plot(time, np.ones(len(time)) * (1-tot2)*100, color='k', ls='--')    # settled GRP – 3-tap
    ax.plot(time, np.ones(len(time)) * (1-tot3)*100, color='k', ls='--')    # settled GRP – 1-tap
    ax.plot(time, (1-mean1)*100, color=c, ls='-')                            # 6-tap mean GRP
    ax.plot(time, (1-mean2)*100, color=c, ls=(0,(3,1,1,1,1,1,1,1)))         # 3-tap mean GRP
    ax.plot(time, (1-mean3)*100, color=c, ls=(0,(3,3,1,3)))                  # 1-tap mean GRP
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 90)
    ax.set_xlim(-0.25, 10.25)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)

    return np.array([[med1, Q1_1, Q3_1], [med2, Q1_2, Q3_2], [med3, Q1_3, Q3_3]])


def mean_rise_calc_plot(time, base, rl, ax, color=None, alpha=1):
    """GRP (%) with 10–90% rise-time interval marked by dashed lines and vertical markers."""
    err, tot = get_avg_tot_err_red(base, rl)
    mean_avg, _, med, Q1, Q3 = check_median_iqr(err, tot)

    mean_tot    = np.mean(mean_avg[-100:])
    tot_diff    = 1 - mean_tot
    r_start_err = 1 - tot_diff * 0.1    # 10% of total reduction
    r_end_err   = 1 - tot_diff * 0.9    # 90% of total reduction

    r_start, need_start, r_time = time[0], True, 0
    for i in range(len(mean_avg)):
        if need_start and mean_avg[i] <= r_start_err + 0.025:
            r_start, need_start = time[i], False
        if mean_avg[i] <= r_end_err + 0.025:
            r_time = time[i] - r_start
            break

    c = color if color else TEAL
    ax.plot(time, np.ones(len(time)) * (1-mean_tot)*100,    color='k',  ls='--')          # settled GRP
    ax.plot(time, (1-mean_avg)*100,                          color=c,    ls='-', alpha=alpha)  # mean GRP
    ax.plot(time, np.ones(len(time)) * (1-r_start_err)*100, color='k',  ls='--', alpha=0.7)   # 10% rise threshold
    ax.plot(time, np.ones(len(time)) * (1-r_end_err)*100,   color='k',  ls='--', alpha=0.7)   # 90% rise threshold
    ax.axvline(x=r_start,          color='k', ls=':', alpha=0.7)                              # rise start time
    ax.axvline(x=r_time + r_start, color='k', ls=':', alpha=0.7)                              # rise end time
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 90)
    ax.set_xlim(-0.03, 2)


def ra(data, avg_of=100):
    """Running average of `avg_of` episodes (used for training curves)."""
    out = np.zeros_like(data)
    for i in range(out.shape[0]):
        out[i, :] = np.mean(data[max(0, i-avg_of):(i+1), :], axis=0)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3 – HIGH-LIFT TIME-SERIES DATA LOADING AND PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

# ── 3a. Baseline lift ──────────────────────────────────────────────────────
baseline_g1500_lift_up   = np.loadtxt('Data/high_lift/baseline_g1500_lift_up.csv',   delimiter=',')
baseline_g1500_lift_down = np.loadtxt('Data/high_lift/baseline_g1500_lift_down.csv', delimiter=',')
baseline_g2000_lift_up   = np.loadtxt('Data/high_lift/baseline_g2000_lift_up.csv',   delimiter=',')
baseline_g2000_lift_down = np.loadtxt('Data/high_lift/baseline_g2000_lift_down.csv', delimiter=',')
baseline_g2500_lift_up   = np.loadtxt('Data/high_lift/baseline_g2500_lift_up.csv',   delimiter=',')
baseline_g2500_lift_down = np.loadtxt('Data/high_lift/baseline_g2500_lift_down.csv', delimiter=',')

# ── 3b. Baseline pressure-tap observations ────────────────────────────────
def _load_obs(path):
    raw = np.loadtxt(path, delimiter=',', usecols=range(400))
    return raw.reshape(raw.shape[0]//10, raw.shape[1], 10)

baseline_g1500_obs_up   = _load_obs('Data/high_lift/baseline_g1500_obs_up.csv')
baseline_g1500_obs_down = _load_obs('Data/high_lift/baseline_g1500_obs_down.csv')
baseline_g2000_obs_up   = _load_obs('Data/high_lift/baseline_g2000_obs_up.csv')
baseline_g2000_obs_down = _load_obs('Data/high_lift/baseline_g2000_obs_down.csv')
baseline_g2500_obs_up   = _load_obs('Data/high_lift/baseline_g2500_obs_up.csv')
baseline_g2500_obs_down = _load_obs('Data/high_lift/baseline_g2500_obs_down.csv')

# ── 3c. RL controller lift data (6 / 3 / 1 taps) ─────────────────────────
tap6_g1500_lift_up   = np.loadtxt('Data/high_lift/tap6_g1500_lift_up.csv',   delimiter=',')
tap6_g1500_lift_down = np.loadtxt('Data/high_lift/tap6_g1500_lift_down.csv', delimiter=',')
tap6_g2000_lift_up   = np.loadtxt('Data/high_lift/tap6_g2000_lift_up.csv',   delimiter=',')
tap6_g2000_lift_down = np.loadtxt('Data/high_lift/tap6_g2000_lift_down.csv', delimiter=',')
tap6_g2500_lift_up   = np.loadtxt('Data/high_lift/tap6_g2500_lift_up.csv',   delimiter=',')
tap6_g2500_lift_down = np.loadtxt('Data/high_lift/tap6_g2500_lift_down.csv', delimiter=',')

tap3_g1500_lift_up   = np.loadtxt('Data/high_lift/tap3_g1500_lift_up.csv',   delimiter=',')
tap3_g1500_lift_down = np.loadtxt('Data/high_lift/tap3_g1500_lift_down.csv', delimiter=',')
tap3_g2000_lift_up   = np.loadtxt('Data/high_lift/tap3_g2000_lift_up.csv',   delimiter=',')
tap3_g2000_lift_down = np.loadtxt('Data/high_lift/tap3_g2000_lift_down.csv', delimiter=',')
tap3_g2500_lift_up   = np.loadtxt('Data/high_lift/tap3_g2500_lift_up.csv',   delimiter=',')
tap3_g2500_lift_down = np.loadtxt('Data/high_lift/tap3_g2500_lift_down.csv', delimiter=',')

tap1_g1500_lift_up   = np.loadtxt('Data/high_lift/tap1_g1500_lift_up.csv',   delimiter=',')
tap1_g1500_lift_down = np.loadtxt('Data/high_lift/tap1_g1500_lift_down.csv', delimiter=',')
tap1_g2000_lift_up   = np.loadtxt('Data/high_lift/tap1_g2000_lift_up.csv',   delimiter=',')
tap1_g2000_lift_down = np.loadtxt('Data/high_lift/tap1_g2000_lift_down.csv', delimiter=',')
tap1_g2500_lift_up   = np.loadtxt('Data/high_lift/tap1_g2500_lift_up.csv',   delimiter=',')
tap1_g2500_lift_down = np.loadtxt('Data/high_lift/tap1_g2500_lift_down.csv', delimiter=',')

# ── 3d. Clean (remove gust-generator rotation artifacts) ──────────────────
cleaned_baseline_g1500_lift_up   = clean(baseline_g1500_lift_up)
cleaned_baseline_g1500_lift_down = clean(baseline_g1500_lift_down)
cleaned_baseline_g2000_lift_up   = clean(baseline_g2000_lift_up)
cleaned_baseline_g2000_lift_down = clean(baseline_g2000_lift_down)
cleaned_baseline_g2500_lift_up   = clean(baseline_g2500_lift_up)
cleaned_baseline_g2500_lift_down = clean(baseline_g2500_lift_down)

cleaned_baseline_g1500_obs_up   = clean(baseline_g1500_obs_up,   obs=True)
cleaned_baseline_g1500_obs_down = clean(baseline_g1500_obs_down, obs=True)
cleaned_baseline_g2000_obs_up   = clean(baseline_g2000_obs_up,   obs=True)
cleaned_baseline_g2000_obs_down = clean(baseline_g2000_obs_down, obs=True)
cleaned_baseline_g2500_obs_up   = clean(baseline_g2500_obs_up,   obs=True)
cleaned_baseline_g2500_obs_down = clean(baseline_g2500_obs_down, obs=True)

# ── 3e. Baseline-subtracted lift error ────────────────────────────────────
# diff = lift − mean(pre-gust window) so zero = nominal lift
cleaned_baseline_g1500_lift_up_diff   = cleaned_baseline_g1500_lift_up   - np.mean(cleaned_baseline_g1500_lift_up[50:99],   0)
cleaned_baseline_g1500_lift_down_diff = cleaned_baseline_g1500_lift_down - np.mean(cleaned_baseline_g1500_lift_down[50:99], 0)
cleaned_baseline_g2000_lift_up_diff   = cleaned_baseline_g2000_lift_up   - np.mean(cleaned_baseline_g2000_lift_up[50:99],   0)
cleaned_baseline_g2000_lift_down_diff = cleaned_baseline_g2000_lift_down - np.mean(cleaned_baseline_g2000_lift_down[50:99], 0)
cleaned_baseline_g2500_lift_up_diff   = cleaned_baseline_g2500_lift_up   - np.mean(cleaned_baseline_g2500_lift_up[50:99],   0)
cleaned_baseline_g2500_lift_down_diff = cleaned_baseline_g2500_lift_down - np.mean(cleaned_baseline_g2500_lift_down[50:99], 0)

# ── 3f. Timing vectors (same clean step, then extract gust window) ─────────
time_1500 = np.delete(np.loadtxt('Data/high_lift/timing/baseline_g1500_timing.csv'), [0,100,101,300,301], 0)
time_2000 = np.delete(np.loadtxt('Data/high_lift/timing/baseline_g2000_timing.csv'), [0,100,101,300,301], 0)
time_2500 = np.delete(np.loadtxt('Data/high_lift/timing/baseline_g2500_timing.csv'), [0,100,101,300,301], 0)

gust_time_1500 = time_1500[101:296] - time_1500[101]
gust_time_2000 = time_2000[101:296] - time_2000[101]
gust_time_2500 = time_2500[101:296] - time_2500[101]

# ── 3g. RL cleaned and baseline-subtracted diffs ──────────────────────────
# 6-tap (baseline reference window: 50–99)
cleaned_tap6_g1500_lift_up_diff   = clean(tap6_g1500_lift_up)   - np.mean(clean(tap6_g1500_lift_up)[50:99],   0)
cleaned_tap6_g1500_lift_down_diff = clean(tap6_g1500_lift_down) - np.mean(clean(tap6_g1500_lift_down)[50:99], 0)
cleaned_tap6_g2000_lift_up_diff   = clean(tap6_g2000_lift_up)   - np.mean(clean(tap6_g2000_lift_up)[50:99],   0)
cleaned_tap6_g2000_lift_down_diff = clean(tap6_g2000_lift_down) - np.mean(clean(tap6_g2000_lift_down)[50:99], 0)
cleaned_tap6_g2500_lift_up_diff   = clean(tap6_g2500_lift_up)   - np.mean(clean(tap6_g2500_lift_up)[50:99],   0)
cleaned_tap6_g2500_lift_down_diff = clean(tap6_g2500_lift_down) - np.mean(clean(tap6_g2500_lift_down)[50:99], 0)

# 3-tap (baseline reference window: 30–49)
cleaned_tap3_g1500_lift_up_diff   = clean(tap3_g1500_lift_up)   - np.mean(clean(tap3_g1500_lift_up)[30:49],   0)
cleaned_tap3_g1500_lift_down_diff = clean(tap3_g1500_lift_down) - np.mean(clean(tap3_g1500_lift_down)[30:49], 0)
cleaned_tap3_g2000_lift_up_diff   = clean(tap3_g2000_lift_up)   - np.mean(clean(tap3_g2000_lift_up)[30:49],   0)
cleaned_tap3_g2000_lift_down_diff = clean(tap3_g2000_lift_down) - np.mean(clean(tap3_g2000_lift_down)[30:49], 0)
cleaned_tap3_g2500_lift_up_diff   = clean(tap3_g2500_lift_up)   - np.mean(clean(tap3_g2500_lift_up)[30:49],   0)
cleaned_tap3_g2500_lift_down_diff = clean(tap3_g2500_lift_down) - np.mean(clean(tap3_g2500_lift_down)[30:49], 0)

# 1-tap (baseline reference window: 30–49)
cleaned_tap1_g1500_lift_up_diff   = clean(tap1_g1500_lift_up)   - np.mean(clean(tap1_g1500_lift_up)[30:49],   0)
cleaned_tap1_g1500_lift_down_diff = clean(tap1_g1500_lift_down) - np.mean(clean(tap1_g1500_lift_down)[30:49], 0)
cleaned_tap1_g2000_lift_up_diff   = clean(tap1_g2000_lift_up)   - np.mean(clean(tap1_g2000_lift_up)[30:49],   0)
cleaned_tap1_g2000_lift_down_diff = clean(tap1_g2000_lift_down) - np.mean(clean(tap1_g2000_lift_down)[30:49], 0)
cleaned_tap1_g2500_lift_up_diff   = clean(tap1_g2500_lift_up)   - np.mean(clean(tap1_g2500_lift_up)[30:49],   0)
cleaned_tap1_g2500_lift_down_diff = clean(tap1_g2500_lift_down) - np.mean(clean(tap1_g2500_lift_down)[30:49], 0)

# ── 3h. Short aliases ──────────────────────────────────────────────────────
all_base_1500_up   = cleaned_baseline_g1500_lift_up_diff
all_base_1500_down = cleaned_baseline_g1500_lift_down_diff
all_base_2000_up   = cleaned_baseline_g2000_lift_up_diff
all_base_2000_down = cleaned_baseline_g2000_lift_down_diff
all_base_2500_up   = cleaned_baseline_g2500_lift_up_diff
all_base_2500_down = cleaned_baseline_g2500_lift_down_diff

# ── 3i. Per-seed mean trajectory matrices (needed by several GRP plots) ────
# Each matrix has shape (timesteps, n_seeds, 2); slice [:,:,0] = per-seed means
rl_1500_up_tap6_mat   = _extract_mat(all_base_1500_up,   cleaned_tap6_g1500_lift_up_diff)
rl_1500_down_tap6_mat = _extract_mat(all_base_1500_down, cleaned_tap6_g1500_lift_down_diff)
rl_2000_up_tap6_mat   = _extract_mat(all_base_2000_up,   cleaned_tap6_g2000_lift_up_diff)
rl_2000_down_tap6_mat = _extract_mat(all_base_2000_down, cleaned_tap6_g2000_lift_down_diff)
rl_2500_up_tap6_mat   = _extract_mat(all_base_2500_up,   cleaned_tap6_g2500_lift_up_diff)
rl_2500_down_tap6_mat = _extract_mat(all_base_2500_down, cleaned_tap6_g2500_lift_down_diff)

rl_1500_up_tap3_mat   = _extract_mat(all_base_1500_up,   cleaned_tap3_g1500_lift_up_diff)
rl_1500_down_tap3_mat = _extract_mat(all_base_1500_down, cleaned_tap3_g1500_lift_down_diff)
rl_2000_up_tap3_mat   = _extract_mat(all_base_2000_up,   cleaned_tap3_g2000_lift_up_diff)
rl_2000_down_tap3_mat = _extract_mat(all_base_2000_down, cleaned_tap3_g2000_lift_down_diff)
rl_2500_up_tap3_mat   = _extract_mat(all_base_2500_up,   cleaned_tap3_g2500_lift_up_diff)
rl_2500_down_tap3_mat = _extract_mat(all_base_2500_down, cleaned_tap3_g2500_lift_down_diff)

rl_1500_up_tap1_mat   = _extract_mat(all_base_1500_up,   cleaned_tap1_g1500_lift_up_diff)
rl_1500_down_tap1_mat = _extract_mat(all_base_1500_down, cleaned_tap1_g1500_lift_down_diff)
rl_2000_up_tap1_mat   = _extract_mat(all_base_2000_up,   cleaned_tap1_g2000_lift_up_diff)
rl_2000_down_tap1_mat = _extract_mat(all_base_2000_down, cleaned_tap1_g2000_lift_down_diff)
rl_2500_up_tap1_mat   = _extract_mat(all_base_2500_up,   cleaned_tap1_g2500_lift_up_diff)
rl_2500_down_tap1_mat = _extract_mat(all_base_2500_down, cleaned_tap1_g2500_lift_down_diff)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4 – CROSS-CONDITION SUMMARY DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

long_data_high_lift = pd.read_csv('metrics_data/high_lift_data_long.csv', index_col=0)
long_data_high_lift['AoA'] = 10
long_data_high_lift['gust_mag'] = [0.09 if c==7.5 else 0.12 if c==10 else 0.17 if c==12.5 else 0
                                   for c in long_data_high_lift['gust']]

long_data_low_lift = pd.read_csv('metrics_data/low_lift_data_long.csv', index_col=0)
long_data_low_lift['gust_mag'] = [0.14 if c==4 else 0.23 if c==6 else 0.32 if c==8 else 0
                                  for c in long_data_low_lift['gust']]

long_data_medium_lift = pd.read_csv('metrics_data/med_lift_data_long.csv', index_col=0)
long_data_medium_lift['gust_mag'] = [0.24 if c==3 else 0.4 if c==4.5 else 0.56 if c==6 else 0
                                     for c in long_data_medium_lift['gust']]

total_data_df = pd.concat([long_data_high_lift, long_data_low_lift, long_data_medium_lift]).reset_index(drop=True)
total_data_df['tap_cat']     = ['Ta' if c==6 else 'Tb' if c==3 else 'Tc' for c in total_data_df['taps']]
total_data_df['IDnum']       = [str(int(c)) for c in total_data_df['IDnum']]
total_data_df['gust_dir']    = total_data_df['gust_mag'] * total_data_df['dir']
total_data_df['gustID']      = [str(int(c)) for c in total_data_df['gustID']]
total_data_df['contID']      = [str(int(c)) for c in total_data_df['contID']]
total_data_df['AoA']         = [str(int(c)) for c in total_data_df['AoA']]
total_data_df['speed']       = [str(int(c)) for c in total_data_df['speed']]
total_data_df['e_reduct']    = [c * 100 for c in total_data_df['e_reduct']]
total_data_df['flight_cond'] = total_data_df['AoA'] + '_' + total_data_df['speed']
total_data_df['ind']         = [str(int(c)) for c in total_data_df.index]

for_stats_high_lift = pd.read_csv('metrics_data/high_lift_metrics.csv', index_col=0)
for_stats_low_lift  = pd.read_csv('metrics_data/low_lift_metrics.csv',  index_col=0)
for_stats_med_lift  = pd.read_csv('metrics_data/med_lift_metrics.csv',  index_col=0)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5 – HIGH-LIFT PLOTS
# ─────────────────────────────────────────────────────────────────────────────

# ─── 5a. Baseline vs RL lift-error comparison – 6-tap ────────────────────────
# 2×3 subplots: rows = updraft / downdraft, cols = mild / moderate / strong
# Baseline shown dotted, RL solid, same color. Left-spine = lift error axis.
print("Generating 5a: 6-tap baseline comparison...")
fig, ax = plt.subplots(2, 3, figsize=(12, 6))
comparison_plot(time_1500, all_base_1500_up,   cleaned_tap6_g1500_lift_up_diff,   ax, 0, 0, 2, ylabel='Lift Error (N)', title='7.5'+degree_sign+' Updraft')
comparison_plot(time_1500, all_base_1500_down, cleaned_tap6_g1500_lift_down_diff, ax, 1, 0, 2, ylabel='Lift Error (N)', xlabel='Time (s)')
comparison_plot(time_2000, all_base_2000_up,   cleaned_tap6_g2000_lift_up_diff,   ax, 0, 1, 2, title='10'+degree_sign+' Updraft')
comparison_plot(time_2000, all_base_2000_down, cleaned_tap6_g2000_lift_down_diff, ax, 1, 1, 2, xlabel='Time (s)')
comparison_plot(time_2500, all_base_2500_up,   cleaned_tap6_g2500_lift_up_diff,   ax, 0, 2, 2, title='12.5'+degree_sign+' Updraft')
comparison_plot(time_2500, all_base_2500_down, cleaned_tap6_g2500_lift_down_diff, ax, 1, 2, 2)
legend_elements = [Line2D([0],[0], color=TEXT, lw=2,       label='Baseline'),
                   Line2D([0],[0], color=TEAL, lw=2,       label='RL controller'),
                   Line2D([0],[0], color='k',  lw=2, ls='--', label='Target')]
ax[1,1].legend(handles=legend_elements, frameon=False, loc='lower center', ncol=3)
fig.tight_layout()
fig.savefig('plots/baseline_comparison_6tap')
plt.close(fig)

# ─── 5a (cont.) Baseline vs RL – 3-tap ───────────────────────────────────────
print("Generating 5a: 3-tap baseline comparison...")
fig, ax = plt.subplots(2, 3, figsize=(12, 6))
comparison_plot(time_1500, all_base_1500_up,   cleaned_tap3_g1500_lift_up_diff,   ax, 0, 0, 2, ylabel='Lift Error (N)', title='7.5'+degree_sign+' Updraft')
comparison_plot(time_1500, all_base_1500_down, cleaned_tap3_g1500_lift_down_diff, ax, 1, 0, 2, ylabel='Lift Error (N)', xlabel='Time (s)')
comparison_plot(time_2000, all_base_2000_up,   cleaned_tap3_g2000_lift_up_diff,   ax, 0, 1, 2, title='10'+degree_sign+' Updraft')
comparison_plot(time_2000, all_base_2000_down, cleaned_tap3_g2000_lift_down_diff, ax, 1, 1, 2, xlabel='Time (s)')
comparison_plot(time_2500, all_base_2500_up,   cleaned_tap3_g2500_lift_up_diff,   ax, 0, 2, 2, title='12.5'+degree_sign+' Updraft')
comparison_plot(time_2500, all_base_2500_down, cleaned_tap3_g2500_lift_down_diff, ax, 1, 2, 2)
fig.tight_layout()
fig.savefig('plots/baseline_comparison_3tap')
plt.close(fig)

# ─── 5a (cont.) Baseline vs RL – 1-tap ───────────────────────────────────────
print("Generating 5a: 1-tap baseline comparison...")
fig, ax = plt.subplots(2, 3, figsize=(12, 6))
comparison_plot(time_1500, all_base_1500_up,   cleaned_tap1_g1500_lift_up_diff,   ax, 0, 0, 2, ylabel='Lift Error (N)', title='7.5'+degree_sign+' Updraft')
comparison_plot(time_1500, all_base_1500_down, cleaned_tap1_g1500_lift_down_diff, ax, 1, 0, 2, ylabel='Lift Error (N)', xlabel='Time (s)')
comparison_plot(time_2000, all_base_2000_up,   cleaned_tap1_g2000_lift_up_diff,   ax, 0, 1, 2, title='10'+degree_sign+' Updraft')
comparison_plot(time_2000, all_base_2000_down, cleaned_tap1_g2000_lift_down_diff, ax, 1, 1, 2, xlabel='Time (s)')
comparison_plot(time_2500, all_base_2500_up,   cleaned_tap1_g2500_lift_up_diff,   ax, 0, 2, 2, title='12.5'+degree_sign+' Updraft')
comparison_plot(time_2500, all_base_2500_down, cleaned_tap1_g2500_lift_down_diff, ax, 1, 2, 2)
fig.tight_layout()
fig.savefig('plots/baseline_comparison_1tap')
plt.close(fig)


# ─── 5b. Error-reduction diagnostic subplots ─────────────────────────────────
# 2×3: rows = updraft / downdraft, cols = mild / moderate / strong
# Each subplot: per-seed fractional error vs sample index inside gust window
print("Generating 5b: error-reduction diagnostic subplots...")
for tap_label, mats in [('6tap', (rl_1500_up_tap6_mat, rl_1500_down_tap6_mat,
                                   rl_2000_up_tap6_mat, rl_2000_down_tap6_mat,
                                   rl_2500_up_tap6_mat, rl_2500_down_tap6_mat)),
                         ('3tap', (rl_1500_up_tap3_mat, rl_1500_down_tap3_mat,
                                   rl_2000_up_tap3_mat, rl_2000_down_tap3_mat,
                                   rl_2500_up_tap3_mat, rl_2500_down_tap3_mat)),
                         ('1tap', (rl_1500_up_tap1_mat, rl_1500_down_tap1_mat,
                                   rl_2000_up_tap1_mat, rl_2000_down_tap1_mat,
                                   rl_2500_up_tap1_mat, rl_2500_down_tap1_mat))]:
    bases = [all_base_1500_up, all_base_1500_down,
             all_base_2000_up, all_base_2000_down,
             all_base_2500_up, all_base_2500_down]
    fig, ax = plt.subplots(2, 3, figsize=(12, 6))
    positions = [(0,0),(1,0),(0,1),(1,1),(0,2),(1,2)]
    for (r, c), base, mat in zip(positions, bases, mats):
        error_reduct(base, mat[:,:,0], ax, r, c, 2)
    fig.tight_layout()
    fig.savefig(f'plots/error_reduct_diagnostic_{tap_label}')
    plt.close(fig)


# ─── 5c. Individual test runs – 10×3 grid ────────────────────────────────────
# Rows = 10 controllers, cols = mild / moderate / strong
# Each cell: all 10 test runs in GREY, controller mean in black
# errs6 populated here and re-used by plot 5f (representative examples)
print("Generating 5c: individual test run grids (6 figures)...")
errs6 = np.zeros((60,))

# 6-tap updrafts
fig, ax = plt.subplots(10, 3, figsize=(8, 12))
for i in range(10):
    ind, e_ind = i*10, i*6
    titles = ('Mild', 'Moderate', 'Strong') if i == 0 else (False, False, False)
    xlbl = 'Time (s)' if i == 9 else False
    errs6[e_ind]   = error_reduct_1_control_all_runs(gust_time_1500, all_base_1500_up,   cleaned_tap6_g1500_lift_up_diff[:,ind:ind+10],   ax, i, 0, 10, color='k', xlabel=xlbl, ylabel='GRP (%)', title=titles[0])
    errs6[e_ind+2] = error_reduct_1_control_all_runs(gust_time_2000, all_base_2000_up,   cleaned_tap6_g2000_lift_up_diff[:,ind:ind+10],   ax, i, 1, 10, color='k', xlabel=xlbl, title=titles[1])
    errs6[e_ind+4] = error_reduct_1_control_all_runs(gust_time_2500, all_base_2500_up,   cleaned_tap6_g2500_lift_up_diff[:,ind:ind+10],   ax, i, 2, 10, color='k', xlabel=xlbl, title=titles[2])
fig.tight_layout()
fig.savefig('plots/High_lift_all_test_updrafts_6tap')
plt.close(fig)

# 6-tap downdrafts
fig, ax = plt.subplots(10, 3, figsize=(8, 12))
for i in range(10):
    ind, e_ind = i*10, i*6
    titles = ('-Mild', '-Moderate', '-Strong') if i == 0 else (False, False, False)
    xlbl = 'Time (s)' if i == 9 else False
    errs6[e_ind+1] = error_reduct_1_control_all_runs(gust_time_1500, all_base_1500_down, cleaned_tap6_g1500_lift_down_diff[:,ind:ind+10], ax, i, 0, 10, color='k', xlabel=xlbl, ylabel='GRP (%)', title=titles[0])
    errs6[e_ind+3] = error_reduct_1_control_all_runs(gust_time_2000, all_base_2000_down, cleaned_tap6_g2000_lift_down_diff[:,ind:ind+10], ax, i, 1, 10, color='k', xlabel=xlbl, title=titles[1])
    errs6[e_ind+5] = error_reduct_1_control_all_runs(gust_time_2500, all_base_2500_down, cleaned_tap6_g2500_lift_down_diff[:,ind:ind+10], ax, i, 2, 10, color='k', xlabel=xlbl, title=titles[2])
fig.tight_layout()
fig.savefig('plots/High_lift_all_test_downdrafts_6taps')
plt.close(fig)

# 3-tap updrafts
fig, ax = plt.subplots(10, 3, figsize=(8, 12))
for i in range(10):
    ind = i*10
    titles = ('Mild', 'Moderate', 'Strong') if i == 0 else (False, False, False)
    xlbl = 'Time (s)' if i == 9 else False
    error_reduct_1_control_all_runs(gust_time_1500, all_base_1500_up,   cleaned_tap3_g1500_lift_up_diff[:,ind:ind+10],   ax, i, 0, 10, color='k', xlabel=xlbl, ylabel='GRP (%)', title=titles[0])
    error_reduct_1_control_all_runs(gust_time_2000, all_base_2000_up,   cleaned_tap3_g2000_lift_up_diff[:,ind:ind+10],   ax, i, 1, 10, color='k', xlabel=xlbl, title=titles[1])
    error_reduct_1_control_all_runs(gust_time_2500, all_base_2500_up,   cleaned_tap3_g2500_lift_up_diff[:,ind:ind+10],   ax, i, 2, 10, color='k', xlabel=xlbl, title=titles[2])
fig.tight_layout()
fig.savefig('plots/High_lift_all_test_updrafts_3tap')
plt.close(fig)

# 3-tap downdrafts
fig, ax = plt.subplots(10, 3, figsize=(8, 12))
for i in range(10):
    ind = i*10
    titles = ('-Mild', '-Moderate', '-Strong') if i == 0 else (False, False, False)
    xlbl = 'Time (s)' if i == 9 else False
    error_reduct_1_control_all_runs(gust_time_1500, all_base_1500_down, cleaned_tap3_g1500_lift_down_diff[:,ind:ind+10], ax, i, 0, 10, color='k', xlabel=xlbl, ylabel='GRP (%)', title=titles[0])
    error_reduct_1_control_all_runs(gust_time_2000, all_base_2000_down, cleaned_tap3_g2000_lift_down_diff[:,ind:ind+10], ax, i, 1, 10, color='k', xlabel=xlbl, title=titles[1])
    error_reduct_1_control_all_runs(gust_time_2500, all_base_2500_down, cleaned_tap3_g2500_lift_down_diff[:,ind:ind+10], ax, i, 2, 10, color='k', xlabel=xlbl, title=titles[2])
fig.tight_layout()
fig.savefig('plots/High_lift_all_test_downdrafts_3taps')
plt.close(fig)

# 1-tap updrafts
fig, ax = plt.subplots(10, 3, figsize=(8, 12))
for i in range(10):
    ind = i*10
    titles = ('Mild', 'Moderate', 'Strong') if i == 0 else (False, False, False)
    xlbl = 'Time (s)' if i == 9 else False
    error_reduct_1_control_all_runs(gust_time_1500, all_base_1500_up,   cleaned_tap1_g1500_lift_up_diff[:,ind:ind+10],   ax, i, 0, 10, color='k', xlabel=xlbl, ylabel='GRP (%)', title=titles[0])
    error_reduct_1_control_all_runs(gust_time_2000, all_base_2000_up,   cleaned_tap1_g2000_lift_up_diff[:,ind:ind+10],   ax, i, 1, 10, color='k', xlabel=xlbl, title=titles[1])
    error_reduct_1_control_all_runs(gust_time_2500, all_base_2500_up,   cleaned_tap1_g2500_lift_up_diff[:,ind:ind+10],   ax, i, 2, 10, color='k', xlabel=xlbl, title=titles[2])
fig.tight_layout()
fig.savefig('plots/High_lift_all_test_updrafts_1tap')
plt.close(fig)

# 1-tap downdrafts
fig, ax = plt.subplots(10, 3, figsize=(8, 12))
for i in range(10):
    ind = i*10
    titles = ('-Mild', '-Moderate', '-Strong') if i == 0 else (False, False, False)
    xlbl = 'Time (s)' if i == 9 else False
    error_reduct_1_control_all_runs(gust_time_1500, all_base_1500_down, cleaned_tap1_g1500_lift_down_diff[:,ind:ind+10], ax, i, 0, 10, color='k', xlabel=xlbl, ylabel='GRP (%)', title=titles[0])
    error_reduct_1_control_all_runs(gust_time_2000, all_base_2000_down, cleaned_tap1_g2000_lift_down_diff[:,ind:ind+10], ax, i, 1, 10, color='k', xlabel=xlbl, title=titles[1])
    error_reduct_1_control_all_runs(gust_time_2500, all_base_2500_down, cleaned_tap1_g2500_lift_down_diff[:,ind:ind+10], ax, i, 2, 10, color='k', xlabel=xlbl, title=titles[2])
fig.tight_layout()
fig.savefig('plots/High_lift_all_test_downdrafts_1taps')
plt.close(fig)


# ─── 5d. Controller average across all gust conditions – 10×3 grid ───────────
# Rows = 10 controllers, cols = 6-tap / 3-tap / 1-tap
# Each cell: 6 colored lines (3 updraft strengths in GOLD, 3 downdraft in TEAL)
# with opacity encoding strength (1=strong, 0.6=moderate, 0.3=mild)
# + black mean across all 6 conditions
print("Generating 5d: controller average (10×3 grid)...")
tap6_stds = np.zeros((10,))
tap3_stds = np.zeros((10,))
tap1_stds = np.zeros((10,))
fig, ax = plt.subplots(10, 3, figsize=(6, 12))
for i in range(10):
    ind = i * 10
    t6 = np.zeros((len(all_base_1500_up[101:296]), 6))
    t3 = np.zeros_like(t6)
    t1 = np.zeros_like(t6)

    # 6-tap: 6 conditions (3 updraft + 3 downdraft, strong→mild)
    t6[:,0] = error_reduct_1_control_avg_runs(gust_time_1500, all_base_1500_up,   cleaned_tap6_g1500_lift_up_diff[:,ind:ind+10],   ax[i,0], color=d_colors[0], alpha=alphas[2])  # mild updraft
    t6[:,1] = error_reduct_1_control_avg_runs(gust_time_1500, all_base_1500_down, cleaned_tap6_g1500_lift_down_diff[:,ind:ind+10], ax[i,0], color=d_colors[2], alpha=alphas[2])  # mild downdraft
    t6[:,2] = error_reduct_1_control_avg_runs(gust_time_2000, all_base_2000_up,   cleaned_tap6_g2000_lift_up_diff[:,ind:ind+10],   ax[i,0], color=d_colors[0], alpha=alphas[1])  # moderate updraft
    t6[:,3] = error_reduct_1_control_avg_runs(gust_time_2000, all_base_2000_down, cleaned_tap6_g2000_lift_down_diff[:,ind:ind+10], ax[i,0], color=d_colors[2], alpha=alphas[1])  # moderate downdraft
    t6[:,4] = error_reduct_1_control_avg_runs(gust_time_2500, all_base_2500_up,   cleaned_tap6_g2500_lift_up_diff[:,ind:ind+10],   ax[i,0], color=d_colors[0])                   # strong updraft
    t6[:,5] = error_reduct_1_control_avg_runs(gust_time_2500, all_base_2500_down, cleaned_tap6_g2500_lift_down_diff[:,ind:ind+10], ax[i,0], color=d_colors[2])                   # strong downdraft
    ax[i,0].plot(gust_time_2000, (1-np.mean(t6, axis=1))*100, color='k', lw=1)              # overall mean

    # 3-tap
    t3[:,0] = error_reduct_1_control_avg_runs(gust_time_1500, all_base_1500_up,   cleaned_tap3_g1500_lift_up_diff[:,ind:ind+10],   ax[i,1], color=d_colors[0], alpha=alphas[2])
    t3[:,1] = error_reduct_1_control_avg_runs(gust_time_1500, all_base_1500_down, cleaned_tap3_g1500_lift_down_diff[:,ind:ind+10], ax[i,1], color=d_colors[2], alpha=alphas[2])
    t3[:,2] = error_reduct_1_control_avg_runs(gust_time_2000, all_base_2000_up,   cleaned_tap3_g2000_lift_up_diff[:,ind:ind+10],   ax[i,1], color=d_colors[0], alpha=alphas[1])
    t3[:,3] = error_reduct_1_control_avg_runs(gust_time_2000, all_base_2000_down, cleaned_tap3_g2000_lift_down_diff[:,ind:ind+10], ax[i,1], color=d_colors[2], alpha=alphas[1])
    t3[:,4] = error_reduct_1_control_avg_runs(gust_time_2500, all_base_2500_up,   cleaned_tap3_g2500_lift_up_diff[:,ind:ind+10],   ax[i,1], color=d_colors[0])
    t3[:,5] = error_reduct_1_control_avg_runs(gust_time_2500, all_base_2500_down, cleaned_tap3_g2500_lift_down_diff[:,ind:ind+10], ax[i,1], color=d_colors[2])
    ax[i,1].plot(gust_time_2000, (1-np.mean(t3, axis=1))*100, color='k', lw=1)

    # 1-tap
    t1[:,0] = error_reduct_1_control_avg_runs(gust_time_1500, all_base_1500_up,   cleaned_tap1_g1500_lift_up_diff[:,ind:ind+10],   ax[i,2], color=d_colors[0], alpha=alphas[2])
    t1[:,1] = error_reduct_1_control_avg_runs(gust_time_1500, all_base_1500_down, cleaned_tap1_g1500_lift_down_diff[:,ind:ind+10], ax[i,2], color=d_colors[2], alpha=alphas[2])
    t1[:,2] = error_reduct_1_control_avg_runs(gust_time_2000, all_base_2000_up,   cleaned_tap1_g2000_lift_up_diff[:,ind:ind+10],   ax[i,2], color=d_colors[0], alpha=alphas[1])
    t1[:,3] = error_reduct_1_control_avg_runs(gust_time_2000, all_base_2000_down, cleaned_tap1_g2000_lift_down_diff[:,ind:ind+10], ax[i,2], color=d_colors[2], alpha=alphas[1])
    t1[:,4] = error_reduct_1_control_avg_runs(gust_time_2500, all_base_2500_up,   cleaned_tap1_g2500_lift_up_diff[:,ind:ind+10],   ax[i,2], color=d_colors[0])
    t1[:,5] = error_reduct_1_control_avg_runs(gust_time_2500, all_base_2500_down, cleaned_tap1_g2500_lift_down_diff[:,ind:ind+10], ax[i,2], color=d_colors[2])
    ax[i,2].plot(gust_time_2000, (1-np.mean(t1, axis=1))*100, color='k', lw=1)

    for j in range(3):
        ax[i,j].spines["right"].set_visible(False)
        ax[i,j].spines["top"].set_visible(False)
        if i < 9:
            ax[i,j].spines["bottom"].set_visible(False)
            ax[i,j].xaxis.set_visible(False)
    ax[i,1].spines["left"].set_visible(False)
    ax[i,1].yaxis.set_visible(False)
    ax[i,2].spines["left"].set_visible(False)
    ax[i,2].yaxis.set_visible(False)

    tap6_stds[i] = np.std(t6[-100:])
    tap3_stds[i] = np.std(t3[-100:])
    tap1_stds[i] = np.std(t1[-100:])

ax[0,0].set_title('6-tap STD: ' + str(round(np.mean(tap6_stds)*100, 1)) + '%')
ax[0,1].set_title('3-tap STD: ' + str(round(np.mean(tap3_stds)*100, 1)) + '%')
ax[0,2].set_title('1-tap STD: ' + str(round(np.mean(tap1_stds)*100, 1)) + '%')
legend_e1 = [Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[0], label='+Strong'),
             Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[1], label='+Moderate'),
             Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[2], label='+Mild'),
             Line2D([0],[0], color='k', ls='-',  lw=2, alpha=alphas[0], label='Average')]
legend_e2 = [Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[0], label='- Strong'),
             Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[1], label='- Moderate'),
             Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[2], label='- Mild')]
fig.legend(handles=legend_e1, frameon=False, bbox_to_anchor=(0.9, 0),   loc=1, ncol=4, borderaxespad=0, title='Gust Deflections')
fig.legend(handles=legend_e2, frameon=False, bbox_to_anchor=(0.85,-0.05), loc=1, ncol=3, borderaxespad=0)
fig.tight_layout()
fig.savefig('plots/high_lift_gust_diffs')
plt.close(fig)


# ─── 5e. Per-gust-condition comparison across all controllers – 6×3 grid ─────
# Rows ordered: Strong / Moderate / Mild / -Mild / -Moderate / -Strong
# Cols = 6-tap / 3-tap / 1-tap. Each cell: all 10 controllers' mean GRP.
# Right y-axis labels the gust condition name.
print("Generating 5e: per-gust-condition comparison (6×3 grid)...")
fig, ax = plt.subplots(6, 3, figsize=(6, 6))
stds6 = np.zeros((6,))
stds3 = np.zeros((6,))
stds1 = np.zeros((6,))
# Row ordering: 0=Strong(2500up), 1=Moderate(2000up), 2=Mild(1500up),
#               3=-Mild(1500dn), 4=-Moderate(2000dn), 5=-Strong(2500dn)
stds6[4] = error_reduct_1_control_all_runs(gust_time_2500, all_base_2500_up,   rl_2500_up_tap6_mat[:,:,0],   ax, 0, 0, 6)   # strong updraft
stds6[2] = error_reduct_1_control_all_runs(gust_time_2000, all_base_2000_up,   rl_2000_up_tap6_mat[:,:,0],   ax, 1, 0, 6)   # moderate updraft
stds6[0] = error_reduct_1_control_all_runs(gust_time_1500, all_base_1500_up,   rl_1500_up_tap6_mat[:,:,0],   ax, 2, 0, 6)   # mild updraft
stds6[1] = error_reduct_1_control_all_runs(gust_time_1500, all_base_1500_down, rl_1500_down_tap6_mat[:,:,0], ax, 3, 0, 6, xlabel='Time (s)')  # mild downdraft
stds6[3] = error_reduct_1_control_all_runs(gust_time_2000, all_base_2000_down, rl_2000_down_tap6_mat[:,:,0], ax, 4, 0, 6, xlabel='Time (s)')  # moderate downdraft
stds6[5] = error_reduct_1_control_all_runs(gust_time_2500, all_base_2500_down, rl_2500_down_tap6_mat[:,:,0], ax, 5, 0, 6, xlabel='Time (s)')  # strong downdraft

stds3[4] = error_reduct_1_control_all_runs(gust_time_2500, all_base_2500_up,   rl_2500_up_tap3_mat[:,:,0],   ax, 0, 1, 6)
stds3[2] = error_reduct_1_control_all_runs(gust_time_2000, all_base_2000_up,   rl_2000_up_tap3_mat[:,:,0],   ax, 1, 1, 6)
stds3[0] = error_reduct_1_control_all_runs(gust_time_1500, all_base_1500_up,   rl_1500_up_tap3_mat[:,:,0],   ax, 2, 1, 6)
stds3[1] = error_reduct_1_control_all_runs(gust_time_1500, all_base_1500_down, rl_1500_down_tap3_mat[:,:,0], ax, 3, 1, 6, xlabel='Time (s)')
stds3[3] = error_reduct_1_control_all_runs(gust_time_2000, all_base_2000_down, rl_2000_down_tap3_mat[:,:,0], ax, 4, 1, 6, xlabel='Time (s)')
stds3[5] = error_reduct_1_control_all_runs(gust_time_2500, all_base_2500_down, rl_2500_down_tap3_mat[:,:,0], ax, 5, 1, 6, xlabel='Time (s)')

stds1[4] = error_reduct_1_control_all_runs(gust_time_2500, all_base_2500_up,   rl_2500_up_tap1_mat[:,:,0],   ax, 0, 2, 6)
stds1[2] = error_reduct_1_control_all_runs(gust_time_2000, all_base_2000_up,   rl_2000_up_tap1_mat[:,:,0],   ax, 1, 2, 6)
stds1[0] = error_reduct_1_control_all_runs(gust_time_1500, all_base_1500_up,   rl_1500_up_tap1_mat[:,:,0],   ax, 2, 2, 6)
stds1[1] = error_reduct_1_control_all_runs(gust_time_1500, all_base_1500_down, rl_1500_down_tap1_mat[:,:,0], ax, 3, 2, 6, xlabel='Time (s)')
stds1[3] = error_reduct_1_control_all_runs(gust_time_2000, all_base_2000_down, rl_2000_down_tap1_mat[:,:,0], ax, 4, 2, 6, xlabel='Time (s)')
stds1[5] = error_reduct_1_control_all_runs(gust_time_2500, all_base_2500_down, rl_2500_down_tap1_mat[:,:,0], ax, 5, 2, 6, xlabel='Time (s)')

row_labels = ['Strong', 'Moderate', 'Mild', '-Mild', '-Moderate', '-Strong']
for i, lbl in enumerate(row_labels):
    ax[i, 0].set_ylabel('GRP (%)')
    ax[i, 2].yaxis.set_label_position("right")
    ax[i, 2].set_ylabel(lbl)
    ax[i, 2].yaxis.set_visible(True)
    ax[i, 2].set_yticks([])

ax[0,0].set_title('6-tap STD: ' + str(round(np.mean(stds6)*100, 1)) + '%')
ax[0,1].set_title('3-tap STD: ' + str(round(np.mean(stds3)*100, 1)) + '%')
ax[0,2].set_title('1-tap STD: ' + str(round(np.mean(stds1)*100, 1)) + '%')
fig.tight_layout()
fig.savefig('plots/high_lift_avg_per_gust')
plt.close(fig)


# ─── 5f. Representative examples panel – 1×3 ─────────────────────────────────
# Col 0 (Testing):         one median controller, one gust condition, all 10 runs
# Col 1 (Gust Conditions): one controller avg across all 6 conditions
# Col 2 (Training):        all 10 controllers' mean GRP for one strong updraft
print("Generating 5f: representative examples (1×3)...")
fig, ax = plt.subplots(1, 3, figsize=(9, 3))

# Col 0 – testing: pick the median-STD controller from the 6-tap 2000 downdraft
med_ind = np.argsort(errs6)[len(errs6)//2]
ooa_ind = (med_ind // 6) * 10
error_reduct_1_control_all_runs(gust_time_2000, all_base_2000_down,
                                 cleaned_tap6_g2000_lift_down_diff[:, ooa_ind:ooa_ind+10],
                                 ax[0], color='k')

# Col 1 – gust conditions: best (index 9) controller average across all 6 conditions
oaa_ind = 9 * 10
grp_conds = np.zeros((len(all_base_1500_up[101:296]), 6))
grp_conds[:,0] = error_reduct_1_control_avg_runs(gust_time_1500, all_base_1500_up,   cleaned_tap6_g1500_lift_up_diff[:,oaa_ind:oaa_ind+10],   ax[1], color=d_colors[0], alpha=alphas[2])  # mild updraft
grp_conds[:,1] = error_reduct_1_control_avg_runs(gust_time_1500, all_base_1500_down, cleaned_tap6_g1500_lift_down_diff[:,oaa_ind:oaa_ind+10], ax[1], color=d_colors[2], alpha=alphas[2])  # mild downdraft
grp_conds[:,2] = error_reduct_1_control_avg_runs(gust_time_2000, all_base_2000_up,   cleaned_tap6_g2000_lift_up_diff[:,oaa_ind:oaa_ind+10],   ax[1], color=d_colors[0], alpha=alphas[1])  # moderate updraft
grp_conds[:,3] = error_reduct_1_control_avg_runs(gust_time_2000, all_base_2000_down, cleaned_tap6_g2000_lift_down_diff[:,oaa_ind:oaa_ind+10], ax[1], color=d_colors[2], alpha=alphas[1])  # moderate downdraft
grp_conds[:,4] = error_reduct_1_control_avg_runs(gust_time_2500, all_base_2500_up,   cleaned_tap6_g2500_lift_up_diff[:,oaa_ind:oaa_ind+10],   ax[1], color=d_colors[0])                   # strong updraft
grp_conds[:,5] = error_reduct_1_control_avg_runs(gust_time_2500, all_base_2500_down, cleaned_tap6_g2500_lift_down_diff[:,oaa_ind:oaa_ind+10], ax[1], color=d_colors[2])                   # strong downdraft
ax[1].plot(gust_time_2000, (1-np.mean(grp_conds, axis=1))*100, color='k', lw=2.5)             # overall mean

# Col 2 – training: all 10 controllers on the strong updraft condition
error_reduct_1_control_all_runs(gust_time_2500, all_base_2500_up,
                                 rl_2500_up_tap6_mat[:,:,0], ax[2])

ax[1].spines["left"].set_visible(False)
ax[2].spines["left"].set_visible(False)
ax[1].yaxis.set_visible(False)
ax[2].yaxis.set_visible(False)
ax[0].set_ylabel('GRP (%)')
ax[1].set_xlabel('Time (s)')
ax[0].set_title('Testing')
ax[1].set_title('Gust Conditions')
ax[2].set_title('Training')
fig.tight_layout()
fig.savefig('plots/raw_comp_err')
plt.close(fig)


# ─── 5g. All-tap GRP comparison for one gust condition – 1×1 ─────────────────
# Strong downdraft (2500). Three line styles: solid=6-tap, dash-dot=3-tap, dashed=1-tap.
print("Generating 5g: all-tap GRP comparison (strong downdraft)...")
fig, ax = plt.subplots(1, 1, figsize=(4, 4))
all_taps_error_reduct(gust_time_2500, all_base_2500_down,
                      rl_2500_down_tap6_mat[:,:,0],
                      rl_2500_down_tap3_mat[:,:,0],
                      rl_2500_down_tap1_mat[:,:,0],
                      ax, color=d_colors[2])
ax.set_ylabel('GRP (%)', fontsize=14)
ax.set_xlabel('Time (s)', fontsize=14)
legend_taps = [Line2D([0],[0], color=d_colors[2], lw=2, ls='-',                   label='6 taps'),
               Line2D([0],[0], color=d_colors[2], lw=2, ls=(0,(3,1,1,1,1,1,1,1)), label='3 taps'),
               Line2D([0],[0], color=d_colors[2], lw=2, ls=(0,(3,3,1,3)),          label='1 tap'),
               Line2D([0],[0], color='k',          lw=2, ls='--',                  label='Settled GRP')]
ax.legend(handles=legend_taps, frameon=False, bbox_to_anchor=(0.6, 0.05),
          loc=3, ncol=1, borderaxespad=0, title='Number of taps')
fig.tight_layout()
fig.savefig('plots/all_taps_err_reduct_down')
plt.close(fig)


# ─── 5h. Rise-time visualization – 1×1 ───────────────────────────────────────
# Moderate updraft (2000). Shows mean GRP with 10–90% rise interval annotated.
print("Generating 5h: rise-time visualization...")
fig, ax = plt.subplots(1, 1, figsize=(4, 4))
mean_rise_calc_plot(gust_time_2000, all_base_2000_up,
                    rl_2000_up_tap6_mat[:,:,0], ax, color=d_colors[0], alpha=0.66)
ax.set_ylabel('GRP (%)', fontsize=14)
ax.set_xlabel('Time (s)', fontsize=14)
legend_rise = [Line2D([0],[0], color=d_colors[0], lw=2, ls='-',    alpha=0.66, label='Mean GRP'),
               Line2D([0],[0], color='k',          lw=2, ls='--',              label='Settled GRP'),
               Line2D([0],[0], color='k',          lw=2, ls='--',  alpha=0.7,  label='80% Rise range'),
               Line2D([0],[0], color='k',          lw=2, ls=':',   alpha=0.7,  label='Rise time interval')]
ax.legend(handles=legend_rise, frameon=False)
fig.tight_layout()
fig.savefig('plots/rise_time_calc_up')
plt.close(fig)


# ─── 5i. Comprehensive GRP summary – all 6 conditions on one axes ─────────────
# Best controller (index 9), averaged across all runs.
# Color = GOLD (updraft) / TEAL (downdraft); opacity = strength.
# Black thick line = overall mean across all 6 conditions.
print("Generating 5i: comprehensive GRP summary...")
fig, ax = plt.subplots(1, 1, figsize=(6, 4))
oaa = 9 * 10
grp_all = np.zeros((len(all_base_1500_up[101:296]), 6))
grp_all[:,0] = error_reduct_1_control_avg_runs(gust_time_1500, all_base_1500_up,   rl_1500_up_tap6_mat[:,:,0],   ax, color=d_colors[0], alpha=alphas[2])  # mild updraft
grp_all[:,1] = error_reduct_1_control_avg_runs(gust_time_1500, all_base_1500_down, rl_1500_down_tap6_mat[:,:,0], ax, color=d_colors[2], alpha=alphas[2])  # mild downdraft
grp_all[:,2] = error_reduct_1_control_avg_runs(gust_time_2000, all_base_2000_up,   rl_2000_up_tap6_mat[:,:,0],   ax, color=d_colors[0], alpha=alphas[1])  # moderate updraft
grp_all[:,3] = error_reduct_1_control_avg_runs(gust_time_2000, all_base_2000_down, rl_2000_down_tap6_mat[:,:,0], ax, color=d_colors[2], alpha=alphas[1])  # moderate downdraft
grp_all[:,4] = error_reduct_1_control_avg_runs(gust_time_2500, all_base_2500_up,   rl_2500_up_tap6_mat[:,:,0],   ax, color=d_colors[0])                   # strong updraft
grp_all[:,5] = error_reduct_1_control_avg_runs(gust_time_2500, all_base_2500_down, rl_2500_down_tap6_mat[:,:,0], ax, color=d_colors[2])                   # strong downdraft
ax.plot(gust_time_2000, (1-np.mean(grp_all, axis=1))*100, color='k', lw=2.5)               # overall mean
legend_all = [Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[0], label='+Strong'),
              Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[1], label='+Moderate'),
              Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[2], label='+Mild'),
              Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[2], label='- Mild'),
              Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[1], label='- Moderate'),
              Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[0], label='- Strong'),
              Line2D([0],[0], color='k',          lw=2, alpha=alphas[0], label='Average')]
ax.legend(handles=legend_all, frameon=False, bbox_to_anchor=(0.75, 0.05),
          loc=3, ncol=1, borderaxespad=0, title='Gust Deflections')
ax.set_ylabel('GRP (%)', fontsize=14)
ax.set_xlabel('Time (s)', fontsize=14)
fig.savefig('plots/Comp_lift_err')
plt.close(fig)


# ─── 5j. Lift-error examples (Change in Lift vs Time) ────────────────────────
# Strong gust (12.5°): both updraft and downdraft, baseline dotted vs RL solid
print("Generating 5j: lift error examples...")
fig, ax = plt.subplots(figsize=(6, 4))
comparison_plot(time_2500, all_base_2500_up,   cleaned_tap6_g2500_lift_up_diff,   ax, 1, 0, 2, color=d_colors[0])  # strong updraft
comparison_plot(time_2500, all_base_2500_down, cleaned_tap6_g2500_lift_down_diff, ax, 1, 0, 2, color=d_colors[2])  # strong downdraft
ax.set_ylabel('Change in Lift (N)', fontsize=14)
ax.set_xlabel('Time (s)', fontsize=14)
legend_le = [Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[0], label='+gust'),
             Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[0], label='-gust'),
             Line2D([0],[0], color='k',          lw=2, ls=':',          label='Baseline')]
ax.legend(handles=legend_le, frameon=False, bbox_to_anchor=(0.75, 0.05),
          loc=3, ncol=1, borderaxespad=0, title='Gust Deflections')
fig.tight_layout()
fig.savefig('plots/Lift_err_with_legend')
plt.close(fig)

# Mild gust (7.5°): same layout, lower alpha to show individual-run spread
fig, ax = plt.subplots(figsize=(6, 4))
comparison_plot(time_1500, all_base_1500_up,   cleaned_tap6_g1500_lift_up_diff,   ax, 1, 0, 2, color=d_colors[0], alpha=0.33)  # mild updraft
comparison_plot(time_1500, all_base_1500_down, cleaned_tap6_g1500_lift_down_diff, ax, 1, 0, 2, color=d_colors[2], alpha=0.33)  # mild downdraft
ax.set_ylabel('Change in Lift (N)', fontsize=14)
ax.set_xlabel('Time (s)', fontsize=14)
ax.set_ylim([-0.15, 0.15])
legend_le2 = [Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[2], label='+Mild'),
              Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[2], label='- Mild'),
              Line2D([0],[0], color='k',          lw=2, ls=':',          label='Baseline')]
ax.legend(handles=legend_le2, frameon=False, bbox_to_anchor=(0.75, 0.05),
          loc=3, ncol=1, borderaxespad=0, title='Gust Deflections')
fig.tight_layout()
fig.savefig('plots/Lift_err_1500_legend')
plt.close(fig)


# ─── 5k. Sensor sensitivity – pressure tap position vs mean signal ────────────
# Each line = one gust condition; errorbars = 95% CI across runs.
# First 6 taps plotted (tap 7 excluded); x-axis = tap position 1–6.
print("Generating 5k: sensor sensitivity...")
mean_obs = np.zeros((7, 7))
std_obs  = np.zeros((7, 7))
mean_obs[:,0] = np.mean(cleaned_baseline_g2500_obs_up[:,101:296,:],  axis=(1,2))  # strong updraft
std_obs[:,0]  = np.std( cleaned_baseline_g2500_obs_up[:,101:296,:],  axis=(1,2))
mean_obs[:,1] = np.mean(cleaned_baseline_g2000_obs_up[:,101:296,:],  axis=(1,2))  # moderate updraft
std_obs[:,1]  = np.std( cleaned_baseline_g2000_obs_up[:,101:296,:],  axis=(1,2))
mean_obs[:,2] = np.mean(cleaned_baseline_g1500_obs_up[:,101:296,:],  axis=(1,2))  # mild updraft
std_obs[:,2]  = np.std( cleaned_baseline_g1500_obs_up[:,101:296,:],  axis=(1,2))
mean_obs[:,3] = np.mean(cleaned_baseline_g1500_obs_up[:,:99,:],      axis=(1,2))  # neutral / pre-gust
std_obs[:,3]  = np.std( cleaned_baseline_g1500_obs_up[:,:99,:],      axis=(1,2))
mean_obs[:,4] = np.mean(cleaned_baseline_g1500_obs_down[:,101:296,:], axis=(1,2)) # mild downdraft
std_obs[:,4]  = np.std( cleaned_baseline_g1500_obs_down[:,101:296,:], axis=(1,2))
mean_obs[:,5] = np.mean(cleaned_baseline_g2000_obs_down[:,101:296,:], axis=(1,2)) # moderate downdraft
std_obs[:,5]  = np.std( cleaned_baseline_g2000_obs_down[:,101:296,:], axis=(1,2))
mean_obs[:,6] = np.mean(cleaned_baseline_g2500_obs_down[:,101:296,:], axis=(1,2)) # strong downdraft
std_obs[:,6]  = np.std( cleaned_baseline_g2500_obs_down[:,101:296,:], axis=(1,2))

obs_colors = [GOLD, GOLD, GOLD, GREY, TEAL, TEAL, TEAL]
obs_alphas = [1, 0.6, 0.3, 0.3, 0.3, 0.6, 1]
obs_labels = ['+Strong', '+Moderate', '+Mild', 'Neutral', '- Mild', '- Moderate', '- Strong']

fig, ax = plt.subplots(1, figsize=(6, 6))
for i in range(7):
    ax.errorbar(np.arange(6)+1, mean_obs[:-1, i], std_obs[:-1, i]*1.96,
                color=obs_colors[i], ls='-', alpha=obs_alphas[i],
                label=obs_labels[i], capsize=3)                             # mean ± 95% CI per tap
ax.set_xlabel('Pressure Tap Position', fontsize=14)
ax.set_ylabel('Pressure Signal', fontsize=14)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(frameon=False, title='Gust Deflection', loc=4)
fig.savefig('plots/high_lift_Sensor_Sensitivity')
plt.close(fig)


# ─── 5l. Training curves – running average reward vs episode ──────────────────
# Three tap configs overlaid. Fill = min/max across seeds. Line = mean.
# Line styles match the all-tap GRP comparison (5g) for visual consistency.
print("Generating 5l: training curves...")
train1 = ra(np.loadtxt('Data/high_lift/training/high_lift_1tap_training_score.csv'))
train3 = ra(np.loadtxt('Data/high_lift/training/high_lift_3tap_training_score.csv'))
train6 = ra(np.loadtxt('Data/high_lift/training/high_lift_6tap_training_score.csv'))

avg1 = [np.mean(train1, axis=1), np.min(train1, axis=1), np.max(train1, axis=1)]
avg3 = [np.mean(train3, axis=1), np.min(train3, axis=1), np.max(train3, axis=1)]
avg6 = [np.mean(train6, axis=1), np.min(train6, axis=1), np.max(train6, axis=1)]

fig, ax = plt.subplots(1, figsize=(6, 3))
ax.fill_between(range(1000), avg6[1], avg6[2], color=TEAL,  alpha=0.3)                       # 6-tap min/max band
ax.plot(        range(1000), avg6[0],           color=TEAL,  ls='-')                          # 6-tap mean reward
ax.fill_between(range(1000), avg3[1], avg3[2], color=GOLD,  alpha=0.3)                       # 3-tap min/max band
ax.plot(        range(1000), avg3[0],           color=GOLD,  ls=(0,(3,1,1,1,1,1,1,1)))       # 3-tap mean reward
ax.fill_between(range(1000), avg1[1], avg1[2], color=GREY,  alpha=0.3)                       # 1-tap min/max band
ax.plot(        range(1000), avg1[0],           color=GREY,  ls=(0,(3,3,1,3)))                # 1-tap mean reward
ax.set_ylim([-300, 0])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_xlabel('Training Episode')
ax.set_ylabel('Running Average Reward (of 100)')
legend_train = [Line2D([0],[0], color=TEAL, lw=2, ls='-',                   label='6 taps'),
                Line2D([0],[0], color=GOLD, lw=2, ls=(0,(3,1,1,1,1,1,1,1)), label='3 taps'),
                Line2D([0],[0], color=GREY, lw=2, ls=(0,(3,3,1,3)),          label='1 tap')]
ax.legend(handles=legend_train, frameon=False)
ax.set_title('High Lift')
fig.tight_layout()
fig.savefig('plots/high_lift_training')
plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 6 – CROSS-CONDITION SUMMARY PLOTS  (gust_reject notebook)
# ─────────────────────────────────────────────────────────────────────────────

gusts_high = [7.5, 10, 12.5]
gusts_med  = [3, 4.5, 6]
gusts_low  = [4, 6, 8]
dirs       = [1, -1]
taps       = [1, 3, 6]


# ─── 6a. Mean gust reduction and rise time – 2×3 grid ────────────────────────
# Rows: top = mean GRP (%), bottom = mean rise time (s)
# Cols: high-lift / medium-lift / low-lift flight conditions
# Each point = one (gust magnitude × direction); color = direction, alpha = strength.
# Dashed line + open/closed dots mark statistical significance between tap counts.
print("Generating 6a: mean GRP and rise time (2×3 grid)...")
fig, ax = plt.subplots(2, 3, figsize=(8, 6))
for gust_ind in range(len(gusts_high)):
    for dir_ind in range(len(dirs)):
        for stats_df, col in [(for_stats_high_lift, 0),
                               (for_stats_med_lift,  1),
                               (for_stats_low_lift,  2)]:
            gusts = [gusts_high, gusts_med, gusts_low][col]
            rel = stats_df.loc[stats_df.gust == gusts[gust_ind]].loc[stats_df.dir == dirs[dir_ind]].reset_index()
            ax[0, col].errorbar(rel['taps'], rel['red_mean']*100, yerr=0,
                                color=rel['d_colors'][0], marker=rel['d_marks'][0], alpha=rel['alphas'][0])   # mean GRP point
            ax[1, col].errorbar(rel['taps'], rel['rise_mean'], yerr=0,
                                color=rel['d_colors'][0], marker=rel['d_marks'][0], alpha=rel['alphas'][0])   # mean rise time point

# Statistical significance markers (dashed reference line + open/closed dots)
for col in range(3):
    ax[0, col].plot([1,3,6], [99,99,99], ls=(0,(3,3,3,3)), color='k')          # significance reference level
    ax[0, col].scatter([3,6], [99,99],  color='k', marker='o')                 # nonsignificant (filled)
    ax[0, col].scatter([1],   [99],     color='k', marker='o', facecolor='w')  # significant (open)
    ax[1, col].plot([1,3,6], [0.1,0.1,0.1], ls=(0,(3,3,3,3)), color='k')
    ax[1, col].scatter([1,3,6], [0.1,0.1,0.1], color='k', marker='o')

# Spine and axis visibility
ax[0,0].spines["top"].set_visible(False);  ax[0,0].spines["right"].set_visible(False)
ax[0,0].spines["bottom"].set_visible(False); ax[0,0].xaxis.set_visible(False)
ax[1,0].spines["top"].set_visible(False);  ax[1,0].spines["right"].set_visible(False)

for col in [1, 2]:
    ax[0,col].spines["top"].set_visible(False);    ax[0,col].spines["right"].set_visible(False)
    ax[0,col].spines["left"].set_visible(False);   ax[0,col].spines["bottom"].set_visible(False)
    ax[0,col].yaxis.set_visible(False);            ax[0,col].xaxis.set_visible(False)
    ax[1,col].spines["top"].set_visible(False);    ax[1,col].spines["right"].set_visible(False)
    ax[1,col].spines["left"].set_visible(False);   ax[1,col].yaxis.set_visible(False)

ax[0,0].set_ylabel('Mean Gust Reduction (%)', fontsize=14)
ax[1,0].set_ylabel('Mean Rise Time (s)',       fontsize=14)
ax[1,1].set_xlabel('Number of taps',           fontsize=14)

for col in range(3):
    ax[0,col].set_ylim([40, 101]); ax[0,col].set_xlim([0, 7])
    ax[1,col].set_ylim([0, 1.25]); ax[1,col].set_xlim([0, 7])
    ax[1,col].set_xticks(taps)

ax[0,0].set_xticks(taps); ax[0,0].set_yticks([40,60,80,100])
ax[1,0].set_yticks([0.25,0.50,0.75,1,1.25])

fig.tight_layout()
fig.savefig('plots/e_reduct_mean_and_rise')
plt.close(fig)


# ─── 6b. Gust reduction STD and rise time STD – 2×3 grid ─────────────────────
# Same layout as 6a but y-axes show standard deviations instead of means.
print("Generating 6b: GRP STD and rise time STD (2×3 grid)...")
fig, ax = plt.subplots(2, 3, figsize=(8, 6))
for gust_ind in range(len(gusts_high)):
    for dir_ind in range(len(dirs)):
        for stats_df, col in [(for_stats_high_lift, 0),
                               (for_stats_med_lift,  1),
                               (for_stats_low_lift,  2)]:
            gusts = [gusts_high, gusts_med, gusts_low][col]
            rel = stats_df.loc[stats_df.gust == gusts[gust_ind]].loc[stats_df.dir == dirs[dir_ind]].reset_index()
            ax[0, col].errorbar(rel['taps'], rel['red_std']*100, yerr=0,
                                color=rel['d_colors'][0], marker=rel['d_marks'][0], alpha=rel['alphas'][0])   # GRP std
            ax[1, col].errorbar(rel['taps'], rel['rise_std'], yerr=0,
                                color=rel['d_colors'][0], marker=rel['d_marks'][0], alpha=rel['alphas'][0])   # rise time std

ax[0,0].spines["top"].set_visible(False);  ax[0,0].spines["right"].set_visible(False)
ax[0,0].spines["bottom"].set_visible(False); ax[0,0].xaxis.set_visible(False)
ax[1,0].spines["top"].set_visible(False);  ax[1,0].spines["right"].set_visible(False)

for col in [1, 2]:
    ax[0,col].spines["top"].set_visible(False);    ax[0,col].spines["right"].set_visible(False)
    ax[0,col].spines["left"].set_visible(False);   ax[0,col].spines["bottom"].set_visible(False)
    ax[0,col].yaxis.set_visible(False);            ax[0,col].xaxis.set_visible(False)
    ax[1,col].spines["top"].set_visible(False);    ax[1,col].spines["right"].set_visible(False)
    ax[1,col].spines["left"].set_visible(False);   ax[1,col].yaxis.set_visible(False)

ax[0,0].set_ylabel('Gust Reduction STD (%)', fontsize=14)
ax[1,0].set_ylabel('Rise Time STD (s)',       fontsize=14)
ax[1,1].set_xlabel('Number of taps',          fontsize=14)

for col in range(3):
    ax[0,col].set_ylim([0, 45]); ax[0,col].set_xlim([0, 7])
    ax[1,col].set_ylim([0, 1.6]); ax[1,col].set_xlim([0, 7])
    ax[1,col].set_xticks(taps)

ax[0,0].set_xticks(taps); ax[0,0].set_yticks([0,15,30,45])
ax[1,0].set_yticks([0, 0.4, 0.8, 1.2, 1.6])

fig.tight_layout()
fig.savefig('plots/e_reduct_std_and_rise')
plt.close(fig)


# ─── 6c. Legend figures ───────────────────────────────────────────────────────
# Three standalone legend panels reused across slides.
print("Generating 6c: legend figures...")

# Legend A – gust deflections (color+marker) + statistical significance markers
fig, ax = plt.subplots(1, 1, figsize=(6, 3))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
leg_gust = [Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[0], marker='^', label='+Strong'),
            Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[1], marker='^', label='+Moderate'),
            Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[2], marker='^', label='+Mild'),
            Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[2], marker='v', label='- Mild'),
            Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[1], marker='v', label='- Moderate'),
            Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[0], marker='v', label='- Strong')]
leg_stat = [Line2D([0],[0], marker='o', color='w', markerfacecolor='none', markeredgecolor=TEXT,
                   label='Significant', markersize=6),
            Line2D([0],[0], marker='o', color='w', markerfacecolor=TEXT,  markeredgecolor=TEXT,
                   label='Nonsignificant', markersize=6)]
fig.legend(handles=leg_gust, frameon=False, bbox_to_anchor=(0.25, 0.25), loc=3, ncol=1,
           borderaxespad=0, title='$\\bf{Gust\\ Deflections}$')
fig.legend(handles=leg_stat, frameon=False, bbox_to_anchor=(0.50, 0.37), loc=3, ncol=1,
           borderaxespad=0, title='$\\bf{Statistical\\ Difference}$')
fig.tight_layout()
fig.savefig('plots/legend')
plt.close(fig)

# Legend B – compact direction legend with average line
fig, ax = plt.subplots(1, 1, figsize=(6, 3))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
leg_b1 = [Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[0], label='+Strong'),
          Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[1], label='+Moderate'),
          Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[2], label='+Mild'),
          Line2D([0],[0], color='k',          lw=2, alpha=alphas[0], label='Average')]
leg_b2 = [Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[0], label='- Strong'),
          Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[1], label='- Moderate'),
          Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[2], label='- Mild')]
fig.legend(handles=leg_b1, frameon=False, bbox_to_anchor=(0.1, 0.55), loc=3, ncol=4,
           borderaxespad=0, title='Gust Deflections')
fig.legend(handles=leg_b2, frameon=False, bbox_to_anchor=(0.2, 0.5),  loc=3, ncol=3, borderaxespad=0)
fig.tight_layout()
fig.savefig('plots/other_legend')
plt.close(fig)

# Legend C – individual test run vs controller average (grey / black)
fig, ax = plt.subplots(1, 1, figsize=(6, 3))
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
leg_c = [Line2D([0],[0], color=GREY, lw=2, alpha=0.5, label='Individual test'),
         Line2D([0],[0], color='k',   lw=2, alpha=1.0, label='Controller average')]
fig.legend(handles=leg_c, frameon=False, bbox_to_anchor=(0.1, 0.55), loc=3, ncol=2, borderaxespad=0)
fig.tight_layout()
fig.savefig('plots/gray_legend')
plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 7 – PRESENTATION BUILD-UP FIGURES
# ─────────────────────────────────────────────────────────────────────────────

# ─── 7a. All-tap GRP – 6 taps only (strong downdraft) ────────────────────────
print("Generating 7a: 6-tap-only GRP – strong downdraft...")
fig, ax = plt.subplots(1, 1, figsize=(4, 4))
_err_6d, _settled_6d = get_avg_tot_err_red(all_base_2500_down, rl_2500_down_tap6_mat[:,:,0])
_mean_6d, _, _, _, _ = check_median_iqr(_err_6d, _settled_6d)
_settled_6d_val = np.mean(_mean_6d[-100:])
ax.plot(gust_time_2500, np.ones(len(gust_time_2500)) * (1 - _settled_6d_val) * 100, color='k', ls='--')
ax.plot(gust_time_2500, (1 - _mean_6d) * 100, color=d_colors[2], ls='-')
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_ylim(0, 90)
ax.set_xlim(-0.25, 10.25)
ax.set_ylabel('GRP (%)', fontsize=14)
ax.set_xlabel('Time (s)', fontsize=14)
legend_7a = [Line2D([0],[0], color=d_colors[2], lw=2, ls='-',  label='6 taps'),
             Line2D([0],[0], color='k',          lw=2, ls='--', label='Settled GRP')]
ax.legend(handles=legend_7a, frameon=False, bbox_to_anchor=(0.6, 0.05),
          loc=3, ncol=1, borderaxespad=0, title='Number of taps')
fig.tight_layout()
fig.savefig('plots/all_taps_err_reduct_down_6tap')
plt.close(fig)


# ─── 7b. Lift-error baseline only (dotted lines, no RL) ──────────────────────
print("Generating 7b: baseline-only lift error...")
fig, ax = plt.subplots(figsize=(6, 4))
_avg_base_2500_up,   _ = diff_mean_and_std(all_base_2500_up)
_avg_base_2500_down, _ = diff_mean_and_std(all_base_2500_down)
ax.plot(time_2500, np.zeros(len(time_2500)), color='k',         ls='--')
ax.plot(time_2500, _avg_base_2500_up,        color=d_colors[0], ls=':')
ax.plot(time_2500, _avg_base_2500_down,      color=d_colors[2], ls=':')
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_ylim(-0.2, 0.2)
ax.set_xlim(-2, 25)
ax.set_ylabel('Change in Lift (N)', fontsize=14)
ax.set_xlabel('Time (s)', fontsize=14)
legend_7b = [Line2D([0],[0], color=d_colors[0], lw=2, alpha=alphas[0], ls=':', label='+gust'),
             Line2D([0],[0], color=d_colors[2], lw=2, alpha=alphas[0], ls=':', label='-gust'),
             Line2D([0],[0], color='k',          lw=2, ls='--',                 label='Target')]
ax.legend(handles=legend_7b, frameon=False, bbox_to_anchor=(0.75, 0.05),
          loc=3, ncol=1, borderaxespad=0, title='Gust Deflections')
fig.tight_layout()
fig.savefig('plots/Lift_err_baseline_only')
plt.close(fig)


# ─── 7c. Training curve – 6 taps only ────────────────────────────────────────
print("Generating 7c: 6-tap-only training curve...")
fig, ax = plt.subplots(1, figsize=(6, 3))
ax.fill_between(range(1000), avg6[1], avg6[2], color=TEAL, alpha=0.3)
ax.plot(range(1000), avg6[0], color=TEAL, ls='-')
ax.set_ylim([-300, 0])
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.set_xlabel('Training Episode')
ax.set_ylabel('Running Average Reward (of 100)')
legend_7c = [Line2D([0],[0], color=TEAL, lw=2, ls='-', label='6 taps')]
ax.legend(handles=legend_7c, frameon=False)
ax.set_title('High Lift')
fig.tight_layout()
fig.savefig('plots/high_lift_training_6tap')
plt.close(fig)


# ─── 7d. Mean GRP only – top row of 6a (1×3 grid) ────────────────────────────
print("Generating 7d: mean GRP – top row only (1×3)...")
fig, ax = plt.subplots(1, 3, figsize=(8, 3))
for gust_ind in range(len(gusts_high)):
    for dir_ind in range(len(dirs)):
        for stats_df, col in [(for_stats_high_lift, 0),
                               (for_stats_med_lift,  1),
                               (for_stats_low_lift,  2)]:
            gusts = [gusts_high, gusts_med, gusts_low][col]
            rel = stats_df.loc[stats_df.gust == gusts[gust_ind]].loc[
                  stats_df.dir == dirs[dir_ind]].reset_index()
            ax[col].errorbar(rel['taps'], rel['red_mean']*100, yerr=0,
                             color=rel['d_colors'][0], marker=rel['d_marks'][0],
                             alpha=rel['alphas'][0])
for col in range(3):
    ax[col].plot([1,3,6], [99,99,99], ls=(0,(3,3,3,3)), color='k')
    ax[col].scatter([3,6], [99,99],   color='k', marker='o')
    ax[col].scatter([1],   [99],      color='k', marker='o', facecolor='w')
    ax[col].spines["top"].set_visible(False)
    ax[col].spines["right"].set_visible(False)
    ax[col].set_ylim([40, 101])
    ax[col].set_xlim([0, 7])
    ax[col].set_xticks(taps)
ax[0].set_yticks([40, 60, 80, 100])
ax[0].set_ylabel('Mean Gust Reduction (%)', fontsize=14)
ax[1].set_xlabel('Number of taps', fontsize=14)
for col in [1, 2]:
    ax[col].spines["left"].set_visible(False)
    ax[col].yaxis.set_visible(False)
fig.tight_layout()
fig.savefig('plots/e_reduct_mean_only')
plt.close(fig)


# ─── 7e. Medium lift mean GRP build-up – 6 standalone figures ─────────────────
# Each figure adds one gust condition: -Strong → -Moderate → -Mild → +Mild → +Moderate → +Strong
print("Generating 7e: medium lift mean GRP build-up (6 figures)...")
_buildup_conds = [
    (gusts_med[2], -1),   # -Strong   (TEAL, alpha=1.0)
    (gusts_med[1], -1),   # -Moderate (TEAL, alpha=0.6)
    (gusts_med[0], -1),   # -Mild     (TEAL, alpha=0.3)
    (gusts_med[0],  1),   # +Mild     (GOLD, alpha=0.3)
    (gusts_med[1],  1),   # +Moderate (GOLD, alpha=0.6)
    (gusts_med[2],  1),   # +Strong   (GOLD, alpha=1.0)
]
for step in range(1, 7):
    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    for gust_val, dir_val in _buildup_conds[:step]:
        rel = for_stats_med_lift.loc[for_stats_med_lift.gust == gust_val].loc[
              for_stats_med_lift.dir == dir_val].reset_index()
        ax.errorbar(rel['taps'], rel['red_mean']*100, yerr=0,
                    color=rel['d_colors'][0], marker=rel['d_marks'][0],
                    alpha=rel['alphas'][0])
    ax.plot([1,3,6], [99,99,99], ls=(0,(3,3,3,3)), color='k')
    ax.scatter([3,6], [99,99],   color='k', marker='o')
    ax.scatter([1],   [99],      color='k', marker='o', facecolor='w')
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim([40, 101])
    ax.set_xlim([0, 7])
    ax.set_xticks(taps)
    ax.set_yticks([40, 60, 80, 100])
    ax.set_ylabel('Mean Gust Reduction (%)', fontsize=14)
    ax.set_xlabel('Number of taps', fontsize=14)
    fig.tight_layout()
    fig.savefig(f'plots/e_reduct_mean_med_buildup_{step}')
    plt.close(fig)


# ─── 7f. Medium lift mean GRP – 6 taps only ──────────────────────────────────
print("Generating 7f: medium lift mean GRP – 6 taps only...")
fig, ax = plt.subplots(1, 1, figsize=(4, 4))
for gust_val, dir_val in _buildup_conds:
    rel = for_stats_med_lift.loc[for_stats_med_lift.gust == gust_val].loc[
          for_stats_med_lift.dir == dir_val].loc[
          for_stats_med_lift.taps == 6].reset_index()
    if len(rel) > 0:
        ax.errorbar(rel['taps'], rel['red_mean']*100, yerr=0,
                    color=rel['d_colors'][0], marker=rel['d_marks'][0],
                    alpha=rel['alphas'][0])
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_ylim([40, 101])
ax.set_xlim([0, 7])
ax.set_xticks(taps)
ax.set_yticks([40, 60, 80, 100])
ax.set_ylabel('Mean Gust Reduction (%)', fontsize=14)
ax.set_xlabel('Number of taps', fontsize=14)
fig.tight_layout()
fig.savefig('plots/e_reduct_mean_med_6tap')
plt.close(fig)


# ─── 7g. Medium lift mean GRP – 6 taps + 3 taps ─────────────────────────────
print("Generating 7g: medium lift mean GRP – 6 + 3 taps...")
fig, ax = plt.subplots(1, 1, figsize=(4, 4))
for gust_val, dir_val in _buildup_conds:
    rel = for_stats_med_lift.loc[for_stats_med_lift.gust == gust_val].loc[
          for_stats_med_lift.dir == dir_val].loc[
          for_stats_med_lift.taps.isin([3, 6])].reset_index()
    if len(rel) > 0:
        ax.errorbar(rel['taps'], rel['red_mean']*100, yerr=0,
                    color=rel['d_colors'][0], marker=rel['d_marks'][0],
                    alpha=rel['alphas'][0])
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_ylim([40, 101])
ax.set_xlim([0, 7])
ax.set_xticks(taps)
ax.set_yticks([40, 60, 80, 100])
ax.set_ylabel('Mean Gust Reduction (%)', fontsize=14)
ax.set_xlabel('Number of taps', fontsize=14)
fig.tight_layout()
fig.savefig('plots/e_reduct_mean_med_6tap_3tap')
plt.close(fig)


# ─── 7h. Bar chart: medium lift mean GRP – 6 taps, per gust condition ────────
print("Generating 7h: bar chart – medium lift mean GRP, 6 taps...")
_bar_conds = [
    (gusts_med[2], -1, TEAL, alphas[0], '-Strong'),
    (gusts_med[1], -1, TEAL, alphas[1], '-Moderate'),
    (gusts_med[0], -1, TEAL, alphas[2], '-Mild'),
    (gusts_med[0],  1, GOLD, alphas[2], '+Mild'),
    (gusts_med[1],  1, GOLD, alphas[1], '+Moderate'),
    (gusts_med[2],  1, GOLD, alphas[0], '+Strong'),
]
fig, ax = plt.subplots(1, 1, figsize=(6, 4))
for i, (gust_val, dir_val, color, alpha, lbl) in enumerate(_bar_conds):
    rel = for_stats_med_lift.loc[for_stats_med_lift.gust == gust_val].loc[
          for_stats_med_lift.dir == dir_val].loc[
          for_stats_med_lift.taps == 6].reset_index()
    if len(rel) > 0:
        ax.bar(i, rel['red_mean'].values[0] * 100, color=color, alpha=alpha)
ax.set_xticks(range(len(_bar_conds)))
ax.set_xticklabels([c[4] for c in _bar_conds], rotation=15)
ax.set_ylabel('Mean GRP (%)', fontsize=14)
ax.set_xlabel('Gust Condition', fontsize=14)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.set_ylim([0, 101])
fig.tight_layout()
fig.savefig('plots/e_reduct_mean_med_6tap_bar')
plt.close(fig)



# ─── 7i. Bar chart build-up: medium lift mean GRP – 6 taps (6 figures) ────────
# Adds one gust-condition bar per figure: -Strong → -Moderate → -Mild → +Mild → +Moderate → +Strong
print("Generating 7i: bar chart build-up – 6 taps, medium lift (6 figures)...")
for step in range(1, 7):
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    for i, (gust_val, dir_val, color, alpha, lbl) in enumerate(_bar_conds[:step]):
        rel = for_stats_med_lift.loc[for_stats_med_lift.gust == gust_val].loc[
              for_stats_med_lift.dir == dir_val].loc[
              for_stats_med_lift.taps == 6].reset_index()
        if len(rel) > 0:
            ax.bar(i, rel['red_mean'].values[0] * 100, color=color, alpha=alpha)
    ax.set_xticks(range(len(_bar_conds)))
    ax.set_xticklabels([c[4] for c in _bar_conds], rotation=15)
    ax.set_ylabel('Mean GRP (%)', fontsize=14)
    ax.set_xlabel('Gust Condition', fontsize=14)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim([0, 101])
    fig.tight_layout()
    fig.savefig(f'plots/e_reduct_mean_med_6tap_bar_buildup_{step}')
    plt.close(fig)


# ─── 7j. GRP time-series: 6 taps, one figure per gust condition (6 figures) ───
# Each figure shows a single gust condition with the appropriate color/alpha.
print("Generating 7j: GRP time-series – 6 taps, individual gust conditions (6 figures)...")
_grp_cond_data = [
    (all_base_2500_down, rl_2500_down_tap6_mat[:,:,0], gust_time_2500, d_colors[2], alphas[0]),  # -Strong
    (all_base_2000_down, rl_2000_down_tap6_mat[:,:,0], gust_time_2000, d_colors[2], alphas[1]),  # -Moderate
    (all_base_1500_down, rl_1500_down_tap6_mat[:,:,0], gust_time_1500, d_colors[2], alphas[2]),  # -Mild
    (all_base_1500_up,   rl_1500_up_tap6_mat[:,:,0],   gust_time_1500, d_colors[0], alphas[2]),  # +Mild
    (all_base_2000_up,   rl_2000_up_tap6_mat[:,:,0],   gust_time_2000, d_colors[0], alphas[1]),  # +Moderate
    (all_base_2500_up,   rl_2500_up_tap6_mat[:,:,0],   gust_time_2500, d_colors[0], alphas[0]),  # +Strong
]
for cond_ind, (base, rl_mat, gust_time, color, alpha) in enumerate(_grp_cond_data, start=1):
    fig, ax = plt.subplots(1, 1, figsize=(4, 4))
    err, settled = get_avg_tot_err_red(base, rl_mat)
    mean_err, _, _, _, _ = check_median_iqr(err, settled)
    settled_val = np.mean(mean_err[-100:])
    ax.plot(gust_time, np.ones(len(gust_time)) * (1 - settled_val) * 100, color='k', ls='--')
    ax.plot(gust_time, (1 - mean_err) * 100, color=color, ls='-', alpha=alpha)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(0, 90)
    ax.set_xlim(-0.25, 10.25)
    ax.set_ylabel('GRP (%)', fontsize=14)
    ax.set_xlabel('Time (s)', fontsize=14)
    fig.tight_layout()
    fig.savefig(f'plots/all_taps_err_reduct_6tap_cond_{cond_ind}')
    plt.close(fig)


print("All figures saved to plots/")
