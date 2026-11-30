#!/usr/bin/env python
# coding: utf-8
"""
Particle simulations of the extended Schloegl model (K_eq = 1e-3) vs. the 2D CME.

  reference  : 2D CME at the target rates l = (1.5, 1500, 150, 25, 5.75, 25)
  prediction : 2D CME at the achieved rates of the time-stepped scheme (model "full", S = L/(xi sigma) = 7.049)

Distance between distributions: total variation d_TV(p, q) = 1/2 sum_x |p(x) - q(x)|, on bins of width DTV_BIN.

Per case the script also fits the relative change eps of the catalytic rates (l2+ and l2- both x(1+eps),
ratio fixed) that makes the 2D-CME distribution closest (in d_TV) to the simulated histogram:
    eps_hat = argmin_eps d_TV(p_sim, P_eps)        (+- bootstrap s.e. over trajectories)
and compares it with the eps of the prediction, eps_pred = l2+(achieved)/l2+(target) - 1.
delta = eps_hat - eps_pred is what the discrete-time theory does not explain.

Output: figure 1 (six panels, simulation vs reference vs prediction),
        figure 2 (sensitivity of the 2D CME to eps, with the six cases), printed summary table.
"""
import contextlib
import io
import os
import random
import sys

import matplotlib.pyplot as plt
import numpy as np

# --- project modules (the notebook lives in 'notebooks/') ---
project_root = os.path.abspath('..')
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from scripts.analysis.data_loader import load_spatial_full_data
from scripts.analysis.analyze_distributions import hist_np, get_pretty_upper_bound
from scripts.analysis.cme2d_full_model import solve_cme_2d

# ======================================================================================
# settings
# ======================================================================================
A_C, B_C, VOL = 10, 20, 8.0
L_TARGET = np.array((1.5, 1500., 150., 25., 5.75, 25.))
XMAX_CME = 420           # 2D CME state space (boundary mass is ~1e-7 at the target rates)
X_MAX = 600              # distributions are stored on 0..X_MAX-1 (data above go into the last bin)
DTV_BIN = 4
P_LOW_CUT = 135
N_TRAJ_USED = 100        # trajectories per panel (None = all); fixed seed
BURN_FRAC = 0.25      # fraction of the first samples of every trajectory that is discarded (0 = use everything)
SEED = 0
N_BOOT = 200
EPS_GRID = np.linspace(-0.02, 0.02, 81)          # relative change of l2+- for the fit / sensitivity curve
SHOW_DTV_ON_PLOT = True
# figure 2, left panel: False = pure model sensitivity (curve + the six predicted eps_pred only).
# True = additionally the simulations at (eps_hat, measured d_TV to the reference); those points do
# NOT lie on the curve, and the vertical gap is the part of the deviation that no eps can reproduce.
SHOW_SIM_IN_SENSITIVITY = False
OUT_FIG1, OUT_FIG2 = "simulation_dist.pdf", "sensitivity_2d.pdf"

# prediction = achieved rates of the discrete scheme, model "full", midpoint rule, S = L/(xi*sigma) = 20/2.837297 = 7.049
# (periodic simple-cubic lattice; S=10 would be the inscribed sphere)
# (discrete_rates.achieved_rates(D, tau, S=20/2.837297, rule="mid", model="full")); order (l1+, l1-, l2+, l2-, l3+, l3-)
CASES = [
    dict(folder="homo_updated_tf_24.0_750.0_tau_2e-06",    tau_label=r'$\tau=2 \times 10^{-6}$',
         pred=[1.499911, 1500, 149.3738, 24.8956, 5.75, 25]),
    dict(folder="homo_updated_tf_24.0_1500.0_tau_1e-06",   tau_label=r'$\tau=1 \times 10^{-6}$',
         pred=[1.499955, 1500, 149.7172, 24.9529, 5.75, 25]),
    dict(folder="homo_updated_tf_24.0_3000.0_tau_5e-07",   tau_label=r'$\tau=5 \times 10^{-7}$',
         pred=[1.499977, 1500, 149.8655, 24.9776, 5.75, 25]),
    dict(folder="homo_updated_tf_24.0_750.0_tau_1e-06",    tau_label=r'$\tau=1 \times 10^{-6}$',
         pred=[1.500175, 1500, 151.0014, 25.1669, 5.75, 25]),
    dict(folder="homo_updated_tf_24.0_1500.0_tau_5e-07",   tau_label=r'$\tau=5 \times 10^{-7}$',
         pred=[1.500087, 1500, 150.5089, 25.0848, 5.75, 25]),
    dict(folder="homo_updated_tf_24.0_3000.0_tau_2.5e-07", tau_label=r'$\tau=2.5 \times 10^{-7}$',
         pred=[1.500043, 1500, 150.2562, 25.0427, 5.75, 25]),
]

COL_HEADERS = [r"$D = 750$", r"$D = 1500$", r"$D = 3000$"]
ROW_HEADERS = [r"$\gamma = 0.7746$", r"$\gamma = 0.5477$"]


# ======================================================================================
# distributions and distances
# ======================================================================================
def cme2d_pmf(l):
    """marginal distribution of the free monomers X from the 2D CME, array over X = 0..X_MAX-1"""
    l = np.asarray(l, float)
    m = XMAX_CME ** 2 * l[0] / (VOL * l[1])                    # mean number of dimers at X = XMAX_CME
    ymax = int(np.ceil(m + 6 * np.sqrt(m))) + 10
    with contextlib.redirect_stdout(io.StringIO()):            # the solver prints a lot
        px = solve_cme_2d(l, A_C, B_C, VOL, Xmax=XMAX_CME, Ymax=ymax)[0]
    p = np.zeros(X_MAX)
    p[:len(px)] = px / px.sum()
    return p


def l_scaled(eps):
    """catalytic rates changed by the relative amount eps: l2+ and l2- both x(1+eps), ratio fixed"""
    l = L_TARGET.copy()
    l[2:4] *= 1 + eps
    return l


def coarse_grain(p, width=DTV_BIN):
    n = int(np.ceil(len(p) / width)) * width
    return np.pad(p, (0, n - len(p))).reshape(-1, width).sum(axis=1)


def dtv(p, q):
    return 0.5 * np.abs(p - q).sum()


def _burned(x):
    """drop the first BURN_FRAC of a trajectory"""
    return x[int(BURN_FRAC * len(x)):]


def traj_histograms(trajs, width=DTV_BIN, n_max=X_MAX):
    """counts per trajectory on bins of the given width, shape (n_traj, n_bins)"""
    edges = np.arange(0, int(np.ceil(n_max / width)) * width + width, width)
    return np.array([np.histogram(np.minimum(_burned(t['species_log']['X']), n_max - 1), bins=edges)[0]
                     for t in trajs], dtype=float)


def bootstrap_stats(counts, p_ref_b, p_pred_b, P_eps_b, n_boot=N_BOOT, seed=SEED):
    """d_TV to reference and prediction, the sampling spread, and eps_hat = argmin_eps d_TV(sim, P_eps);
    errors are bootstrap s.e. over trajectories"""
    rng = np.random.default_rng(seed)
    n = len(counts)

    def one(c):
        p = c.sum(axis=0) / c.sum()
        d_eps = 0.5 * np.abs(P_eps_b - p).sum(axis=1)
        k = int(np.argmin(d_eps))
        # d_fit = distance that is left at the best eps: how well the simulated distribution can be
        # represented by *any* member of the one-parameter CME family at all
        return dtv(p, p_ref_b), dtv(p, p_pred_b), 100 * EPS_GRID[k], d_eps[k], p

    d_ref, d_pred, eps_hat, d_fit, p_full = one(counts)
    boots = [one(counts[rng.integers(0, n, n)]) for _ in range(n_boot)]
    se = lambda k: np.std([b[k] for b in boots], ddof=1)
    spread = np.mean([dtv(b[4], p_full) for b in boots])
    return dict(d_ref=(d_ref, se(0)), d_pred=(d_pred, se(1)), eps_hat=(eps_hat, se(2)),
                d_fit=(d_fit, se(3)), spread=spread)


def keq_estimate(X, X2):
    """exact in the stationary state: <X2> = K <X(X-1)> / V"""
    return X2.mean() * VOL / (X * (X - 1)).mean()


# ======================================================================================
# one panel
# ======================================================================================
def analyse_and_plot(ax, idx, case, rng, ref, P_eps_b):
    trajs, _, _, _, meta = load_spatial_full_data(file_str="spatial_data/" + case['folder'])
    if not trajs:
        print(f"  -> skipping {case['folder']}: no data")
        return None
    if N_TRAJ_USED is not None and N_TRAJ_USED < len(trajs):
        trajs = rng.sample(trajs, N_TRAJ_USED)
    assert np.allclose(meta['macrorates'], L_TARGET), "target rates in the data differ from L_TARGET"

    n0 = len(trajs[0]['species_log']['X'])
    print(f"  BURN_FRAC={BURN_FRAC}: {n0} samples per trajectory -> {len(_burned(trajs[0]['species_log']['X']))} used "
          f"({len(trajs)} trajectories)")
    X = np.concatenate([_burned(t['species_log']['X']) for t in trajs])
    X2 = np.concatenate([_burned(t['species_log']['X2']) for t in trajs])
    pred = cme2d_pmf(case['pred'])
    counts = traj_histograms(trajs)
    res = bootstrap_stats(counts, coarse_grain(ref), coarse_grain(pred), P_eps_b)

    eps_pred = 100 * (case['pred'][2] / L_TARGET[2] - 1)
    plow_traj = np.array([np.mean(_burned(t['species_log']['X']) < P_LOW_CUT) for t in trajs])
    res.update(n=len(trajs), eps_pred=eps_pred,
               p_low=(plow_traj.mean(), plow_traj.std(ddof=1) / np.sqrt(len(trajs))),
               p_low_pred=pred[:P_LOW_CUT].sum(), p_low_ref=ref[:P_LOW_CUT].sum(),
               keq=keq_estimate(X.astype(float), X2.astype(float)) * 1e3)

    upper = get_pretty_upper_bound(X)
    bar_x, bar_y = hist_np(X, upper, 4.0)
    xs = np.arange(upper)
    ax.bar(bar_x, bar_y * 100, width=4.0, color="#1f77b4", alpha=0.6, label='Particle Simulation')
    ax.plot(xs, ref[:upper] * 100, color='#e74c3c', lw=1.5, label='Reference (2D CME, target rates)')
    ax.plot(xs, pred[:upper] * 100, color="black", alpha=0.8, lw=1.5, ls='--', label='Discrete-time Prediction')
    ax.text(0.97, 0.96, f"({chr(97 + idx)}) {case['tau_label']}", transform=ax.transAxes,
            fontsize=7.5, fontweight='bold', va='top', ha='right')
    if SHOW_DTV_ON_PLOT:
        ax.text(0.97, 0.82, rf"$d_{{\mathrm{{TV}}}}={res['d_pred'][0]:.2f}$", transform=ax.transAxes,
                fontsize=7.5, va='top', ha='right')
    ax.set_xlim(0, upper)
    ax.set_ylim(0, 1.5)
    ax.grid(True, linestyle=':', alpha=0.4)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    return res


def print_summary(rows):
    print(f"\nd_TV on bins of width {DTV_BIN}; +- = bootstrap s.e. over trajectories (spread = d_TV from sampling noise alone)")
    print("  d_TV fit = distance left at eps_hat: if it is at the level of 'spread', the simulated distribution"
          " is a member of the CME family at a shifted rate, which is what makes eps_hat meaningful at all")
    print(f"{'case':5s} {'d_TV pred':>13s} {'d_TV ref':>13s} {'d_TV fit':>13s} {'spread':>7s} |"
          f" {'eps_pred':>8s} {'eps_hat':>13s} {'delta':>13s} |"
          f" {'p_low sim':>14s} {'pred':>6s} {'ref':>6s} | {'K_eq 1e-3':>9s}")
    for lab, s in rows:
        if s is None:
            continue
        eh, se = s['eps_hat']
        print(f"({lab})  {s['d_pred'][0]:6.3f}+-{s['d_pred'][1]:.3f} {s['d_ref'][0]:6.3f}+-{s['d_ref'][1]:.3f} "
              f"{s['d_fit'][0]:6.3f}+-{s['d_fit'][1]:.3f} "
              f"{s['spread']:7.3f} | {s['eps_pred']:+7.2f}% {eh:+6.2f}+-{se:.2f}% {eh - s['eps_pred']:+6.2f}+-{se:.2f}% | "
              f"{s['p_low'][0]:7.3f}+-{s['p_low'][1]:.3f} {s['p_low_pred']:6.3f} {s['p_low_ref']:6.3f} | {s['keq']:9.4f}")


# ======================================================================================
# figures
# ======================================================================================
def figure_cases(ref, P_eps_b):
    rng = random.Random(SEED)
    fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(7.0, 3.8), sharex=True, sharey=True)
    rows = []
    for i, case in enumerate(CASES):
        print(f"Loading {case['folder']}")
        rows.append((chr(97 + i), analyse_and_plot(axs[i // 3, i % 3], i, case, rng, ref, P_eps_b)))
    for j, header in enumerate(COL_HEADERS):
        axs[0, j].set_title(header, fontsize=8, pad=5, fontweight='bold')
    plt.subplots_adjust(left=0.11, right=0.98, top=0.86, bottom=0.14, hspace=0.22, wspace=0.15)
    fig.text(0.02, 0.70, ROW_HEADERS[0], rotation=90, ha='center', va='center', fontsize=8, fontweight='bold')
    fig.text(0.02, 0.30, ROW_HEADERS[1], rotation=90, ha='center', va='center', fontsize=8, fontweight='bold')
    fig.supxlabel("Particle count $X$", fontsize=8, y=0.02)
    fig.supylabel("Probability (%)", fontsize=8, x=0.05)
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.55, 0.92), ncol=3, frameon=False, fontsize=7.5)
    plt.savefig(OUT_FIG1, dpi=300, bbox_inches='tight')
    plt.show()
    return rows


def figure_sensitivity(rows, ref, P_eps):
    """left : d_TV(P_eps, reference) vs eps; open marker = prediction, filled marker = simulation (eps_hat);
       right: the 2D-CME distributions for eps = -1% ... +1%"""
    d_curve = np.array([dtv(coarse_grain(p), coarse_grain(ref)) for p in P_eps])
    on_curve = lambda e: np.interp(e / 100, EPS_GRID, d_curve)
    plt.rcParams.update({'font.size': 8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    plt.subplots_adjust(wspace=0.38)

    ax1.plot(100 * EPS_GRID, d_curve, color='C0', lw=1.5)
    valid = [(lab, s) for lab, s in rows if s is not None]
    # the open markers sit ON the curve: eps_pred is a rate, the curve is evaluated at it.
    # the filled markers are only drawn if SHOW_SIM_IN_SENSITIVITY: their x is a *fit* (eps_hat) and
    # their y is the measured d_TV(sim, reference), so they do not lie on the curve by construction.
    key = 'eps_hat' if SHOW_SIM_IN_SENSITIVITY else 'eps_pred'
    for lab, s in valid:
        ep = s['eps_pred']
        ax1.plot(ep, on_curve(ep), 'o', mfc='w', mec='k', ms=3.5, mew=0.8)
        if SHOW_SIM_IN_SENSITIVITY:
            eh, se = s['eps_hat']
            ax1.annotate("", xy=(eh, s['d_ref'][0]), xytext=(ep, on_curve(ep)),
                         arrowprops=dict(arrowstyle='->', color='0.5', lw=0.7, shrinkA=2, shrinkB=2))
            ax1.errorbar(eh, s['d_ref'][0], xerr=se, yerr=s['d_ref'][1], fmt='o', color='k',
                         ms=3.5, lw=0.8, capsize=1.5)
    # label the markers; cases within 0.12% of each other in eps share one label
    get = lambda s: s[key][0] if isinstance(s[key], tuple) else s[key]
    pos = lambda s: (get(s), s['d_ref'][0] if SHOW_SIM_IN_SENSITIVITY else on_curve(get(s)))
    order = sorted(valid, key=lambda r: get(r[1]))
    groups, cur = [], [order[0]]
    for r in order[1:]:
        if get(r[1]) - get(cur[-1][1]) < 0.12:
            cur.append(r)
        else:
            groups.append(cur); cur = [r]
    groups.append(cur)
    for g in groups:
        xm, ym = np.mean([[*pos(r[1])] for r in g], axis=0)
        left = xm < 0
        ax1.annotate("(" + ",".join(r[0] for r in g) + ")", (xm, ym), textcoords='offset points',
                     xytext=(-7 if left else 7, 9), ha='right' if left else 'left', fontsize=6.5)
    ax1.plot([], [], 'o', mfc='w', mec='k', ms=3.5, label='discrete-time prediction')
    if SHOW_SIM_IN_SENSITIVITY:
        ax1.plot([], [], 'o', color='k', ms=3.5, label='simulation (measured $d_{\\mathrm{TV}}$)')
    ax1.set_xlabel(r'relative change of the catalytic rates $\epsilon$ (%)')
    ax1.set_ylabel(r'$d_{\mathrm{TV}}$ to the reference')
    ax1.set_xlim(-1.5, 1.5); ax1.set_ylim(0, 0.3)
    ax1.legend(fontsize=6.5, frameon=False, loc='upper center'); ax1.grid(True, alpha=0.3)

    cmap = plt.get_cmap('coolwarm')
    x = np.arange(XMAX_CME + 1)
    for e in np.linspace(-0.01, 0.01, 9):
        k = int(np.argmin(np.abs(EPS_GRID - e)))
        lab = (rf"$\epsilon={100 * e:+.1f}\%$, $d_{{\mathrm{{TV}}}}={d_curve[k]:.2f}$"
               if round(e, 4) in (-0.01, -0.005, 0.005, 0.01) else None)
        ax2.plot(x, 100 * P_eps[k][:len(x)], color=cmap((e + 0.01) / 0.02), lw=1.5, alpha=0.85, label=lab)
    ax2.plot(x, 100 * ref[:len(x)], color='k', lw=1.1, label='reference')
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1)); sm.set_array([])
    fig.colorbar(sm, ax=ax2).set_label(r'$\epsilon$ (%)', fontsize=8, labelpad=2)
    ax2.set_xlabel('Particle number $X$'); ax2.set_ylabel('Probability (%)')
    ax2.set_xlim(0, 420); ax2.set_ylim(0, 2.0); ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=6, frameon=False, loc='upper right')
    plt.savefig(OUT_FIG2, dpi=300, bbox_inches='tight')
    plt.show()


def main():
    plt.rcParams.update({
        'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix'})
    print("2D-CME distributions: reference and the eps-sweep ...")
    ref = cme2d_pmf(L_TARGET)
    P_eps = [cme2d_pmf(l_scaled(e)) for e in EPS_GRID]
    P_eps_b = np.array([coarse_grain(p) for p in P_eps])

    rows = figure_cases(ref, P_eps_b)
    print_summary(rows)
    figure_sensitivity(rows, ref, P_eps)


if __name__ == "__main__":
    main()
