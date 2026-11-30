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
from matplotlib.patches import Patch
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

def l_scaled_l1(eps):
    """catalytic rates changed by the relative amount eps: l1+ x(1+eps), ratio fixed"""
    l = L_TARGET.copy()
    l[0] *= 1 + eps
    return l

def coarse_grain(p, width=DTV_BIN):
    n = int(np.ceil(len(p) / width)) * width
    return np.pad(p, (0, n - len(p))).reshape(-1, width).sum(axis=1)


def dtv(p, q):
    return 0.5 * np.abs(p - q).sum()

def figure_sensitivity(ref, P_eps, P_eps_l1):
    """left : d_TV(P_eps, reference) vs eps, with the six predicted eps (open markers);
       right: the 2D-CME distributions for eps = -1% ... +1%"""
    d_curve = np.array([dtv(coarse_grain(p), coarse_grain(ref)) for p in P_eps])
    d_curve_l1 = np.array([dtv(coarse_grain(p), coarse_grain(ref)) for p in P_eps_l1])
    on_curve = lambda e: np.interp(e / 100, EPS_GRID, d_curve)
    # predicted eps (in %) of every case, straight from the achieved rates in CASES
    eps_pred = [(chr(97 + i), 100 * (c['pred'][2] / L_TARGET[2] - 1)) for i, c in enumerate(CASES)]

    plt.rcParams.update({'font.size': 8})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6))
    plt.subplots_adjust(wspace=0.38)

    order = sorted(eps_pred, key=lambda r: r[1])
    groups, cur = [], [order[0]]
    for r in order[1:]:
        if r[1] - cur[-1][1] < 0.02:
            cur.append(r)
        else:
            groups.append(cur); cur = [r]
    groups.append(cur)
    # for g in groups:
    #     xm = np.mean([r[1] for r in g])
    #     left = xm < 0
    #     ax1.annotate("(" + ",".join(r[0] for r in g) + ")", (xm, on_curve(xm)), textcoords='offset points',
    #                  xytext=(-3.5 if left else 3.5, 1), ha='right' if left else 'left', fontsize=8.5)
    # ax1.plot([], [], 'o', mfc='w', mec='k', ms=3.5, label='discrete-time prediction')
    ax1.fill_between([-1.5, 1.5], 0, 0.1, color='0.9', lw=0)
    eps2 = [100 * (c['pred'][2] / L_TARGET[2] - 1) for c in CASES]    # eps_pred of l2+-
    eps1 = [100 * (c['pred'][0] / L_TARGET[0] - 1) for c in CASES]    # change of l1+

    ax1.axhspan(0, 0.1, color='0.92', zorder=0)
    ax1.axhline(0.1, color='0.5', ls='--', lw=0.9, zorder=1)
    ax1.text(0.98, 0.07, r'$d_{\mathrm{TV}}<0.1$', transform=ax1.get_yaxis_transform(),
             ha='right', va='center', fontsize=8.5, color='0.4')

    # sensitivity curves (the two coincide)
    ax1.plot(100 * EPS_GRID, d_curve, color='C0', lw=1.7, zorder=3, ) # alpha=0.8, label=r'$\ell_2^\pm$'
    # ax1.plot(100 * EPS_GRID, d_curve_l1, color='C1', lw=1.0, ls='--', zorder=4, label=r'$\ell_1^+$')
    gap_curves = np.max(np.abs(d_curve - d_curve_l1))
    # distance between the two distributions themselves (what you want to state)
    gap_dist = max(dtv(P_eps[k], P_eps_l1[k]) for k in range(len(EPS_GRID)))
    print(f"max |d_TV curve (l2) - d_TV curve (l1)| = {gap_curves:.4f}")
    print(f"max d_TV(P_eps(l2), P_eps(l1))          = {gap_dist:.4f}")
    # ranges of the shifts realized in the six cases: no fill, hatching only
    
    ax1.axvspan(min(eps1), max(eps1), color='C3', lw=0, zorder=2,
                label=r'$\ell_1^+$ range') #  in cases (a)--(f)
    ax1.axvspan(min(eps2), max(eps2), facecolor='none', edgecolor='0.55', hatch='///', lw=0, zorder=2,
                    label=r'$\ell_2^\pm$ range') 

    ax1.set_xlabel(r'relative change of $\ell_2^\pm$ (or of $\ell_1^+$), $\varepsilon$ (%)')
    ax1.set_ylabel(r'$d_{\mathrm{TV}}$ to the reference')
    ax1.set_xlim(-1.5, 1.5); ax1.set_ylim(0, 0.3); ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5, frameon=False, loc='upper left')
    ax1.set_title('(a)', loc='left')
    # colors = plt.cm.viridis(np.linspace(0.05, 0.8, len(l_plot)))
    cmap = plt.get_cmap('viridis')
    x = np.arange(XMAX_CME + 1)
    for e in np.linspace(-0.01, 0.01, 9):
        k = int(np.argmin(np.abs(EPS_GRID - e)))
        (alp, linesty, lab) = ((0.85, '-', rf"$\epsilon={100 * e:+.1f}\%$, $d_{{\mathrm{{TV}}}}={d_curve[k]:.2f}$")
               if round(e, 4) in (0.01, 0.005, -0.005, -0.01) else (0.0, '-', None))
        ax2.plot(x, 100 * P_eps[k][:len(x)], color=cmap((e + 0.02) / 0.04), lw=1.5, alpha=alp, linestyle=linesty, label=lab)
        print(dtv(P_eps[k][:len(x)], P_eps_l1[k][:len(x)]))
        # ax2.plot(x, 100 * P_eps_l1[k][:len(x)], color=cmap((e + 0.02) / 0.04), lw=1.5, alpha=alp, linestyle=linesty, label=lab)
    ax2.plot(x, 100 * ref[:len(x)], color='k', lw=1.1, label='reference')
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1)); sm.set_array([])
    fig.colorbar(sm, ax=ax2).set_label(r'$\epsilon$ (%)', fontsize=10, labelpad=2)
    ax2.set_xlabel('Particle number $X$'); ax2.set_ylabel('Probability (%)')
    ax2.set_xlim(0, 420); ax2.set_ylim(0, 2.0); ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=7.5, frameon=False, loc='upper right')
    ax2.set_title('(b)', loc='left')
    plt.savefig(OUT_FIG2, dpi=300, bbox_inches='tight')
    plt.show()


from scripts.analysis.discrete_rates import achieved_rates
from simulation.solvers.rate_conversions import calculate_kappas

RHO = 0.1
LS = L_TARGET      # target macroscopic rates (l1+, l1-, l2+, l2-, l3+, l3-)
GAMMA2_FACTOR = 1.0

def fig_sens_to_truncation(ref):
    D = 175.0 # 6000.0
    DA, DX, DX2 = np.ones(3) * D
    base_kappa = calculate_kappas(LS, DA, DX, DX2, np.ones(4) * RHO, verbose=False)
    base_tau = 5e-7 # 1e-7
    
    s_grid = [5.0, 7.05, 10.0, 50.0, 100.0, 200.0, 350.0, 500.0, 750.0, 1000.0]
    s_grid_plot = [5.0, 7.05, 100.0, 1000.0]
    l_list = []
    for s in s_grid:
        print(f"current S={s}. Calculating...")
        l1p, l2p, l2m = achieved_rates(D, base_tau,base_kappa, S=s)
        l_list.append(np.array((l1p, LS[1], l2p, l2m, LS[4], LS[5])))
    dist_list = [cme2d_pmf(l) for l in l_list]
    s_dtv_list = np.array([dtv(coarse_grain(p), coarse_grain(ref)) for p in dist_list])
    print(s_dtv_list)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 2.6))
    plt.subplots_adjust(wspace=0.5)
    # cmap = plt.get_cmap('viridis'
    x = np.arange(XMAX_CME + 1)
    for idx, curve in enumerate(dist_list):
        if s_grid[idx] in s_grid_plot:
            ax1.plot(x, 100 * curve[:len(x)], lw=1.5, alpha=0.7, label=f"S={s_grid[idx]}")

    ax1.plot(x, 100 * ref[:len(x)], color='k', lw=1.1, label='reference')
    # sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(-1, 1)); sm.set_array([])
    # fig.colorbar(sm, ax=ax2).set_label(r'$\epsilon$ (%)', fontsize=10, labelpad=2)
    ax1.set_xlabel('Particle number $X$'); ax1.set_ylabel('Probability (%)')
    ax1.set_xlim(0, 420); ax1.set_ylim(0, 2.0); ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=7.5, frameon=False, loc='upper right')
    ax1.set_title('(a)', loc='left')
    
    dist_ref_S = dist_list[-1]                               # converged prediction (S=1000)
    dtv_to_conv = np.array([dtv(coarse_grain(p), coarse_grain(ref)) for p in dist_list])
    ax2.semilogx(s_grid, dtv_to_conv, 'o-', ms=3)
    ax2.axvline(7.05, color='C3', ls=':', lw=1)               # box value
    ax2.axhline(0.0, color='0.5', ls='--', lw=0.8)            # dist coincides
    ax2.axhline(0.1, color='0.5', ls='--', lw=0.8)            # dist similar
    ax2.set_xlabel(r'Truncation radius $S$ (in units of $\sigma$)')
    ax2.set_ylabel(r'$d_{TV}$ to the reference')
    ax2.set_title('(b)', loc='left')
    
    OUT_FIG3 = "truncation.pdf"
    plt.savefig(OUT_FIG3, dpi=300, bbox_inches='tight')
    plt.show()


def main(sens_to_L:bool):
    
    plt.rcParams.update({
        'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
        'font.family': 'serif', 'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'mathtext.fontset': 'stix'})
    
    ref = cme2d_pmf(L_TARGET)
    if sens_to_L:
        print("2D-CME distributions: reference and the eps-sweep ...")

        P_eps = [cme2d_pmf(l_scaled(e)) for e in EPS_GRID]
        P_eps_l1 = [cme2d_pmf(l_scaled_l1(e)) for e in EPS_GRID]
        P_eps_b = np.array([coarse_grain(p) for p in P_eps])

        figure_sensitivity(ref, P_eps, P_eps_l1)
    else:
        print("2D-CME distributions: at different truncation values ...")
        
        fig_sens_to_truncation(ref)

if __name__ == "__main__":
    main(sens_to_L=False)
