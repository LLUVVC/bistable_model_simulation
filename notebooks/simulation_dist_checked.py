#!/usr/bin/env python
# coding: utf-8

import sys
import os
import numpy as np
import random
import matplotlib.pyplot as plt
from pathlib import Path

project_root = os.path.abspath('..')
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from scripts.analysis.data_loader import load_spatial_full_data
from scripts.analysis.analyze_distributions import hist_np, kde_sk, get_pretty_upper_bound
from scripts.analysis.cme1d_schloegl_model import get_analytical_curve
from simulation.solvers.rate_conversions import calculate_k_from_l
from scipy.stats import wasserstein_distance
from matplotlib.ticker import ScalarFormatter


def count_transitions_hysteresis(trajectories, tau, low_thresh=100, high_thresh=200):
    """
    Count genuine state switches using hysteresis.
    Only counts a transition when the trajectory fully commits
    to the other state (crosses the far threshold).
    """
    rates = []
    for traj in trajectories:
        x = traj['species_log']['X']
        t = traj['timescale'] * tau

        transitions = 0
        if x[0] < low_thresh:
            current_state = 'low'
        elif x[0] > high_thresh:
            current_state = 'high'
        else:
            current_state = 'unknown'

        for xi in x[1:]:
            if current_state == 'low' and xi > high_thresh:
                transitions += 1
                current_state = 'high'
            elif current_state == 'high' and xi < low_thresh:
                transitions += 1
                current_state = 'low'
            elif current_state == 'unknown':
                if xi < low_thresh:
                    current_state = 'low'
                elif xi > high_thresh:
                    current_state = 'high'

        total_time = t[-1] - t[0]
        rate = transitions / total_time if total_time > 0 else 0
        rates.append(rate)

    return np.array(rates)


def count_directional_transitions(trajectories, tau, low_thresh=100, high_thresh=200):
    low_to_high = []
    high_to_low = []

    for traj in trajectories:
        x = traj['species_log']['X']
        t = traj['timescale'] * tau
        total_time = t[-1] - t[0]

        n_lh, n_hl = 0, 0
        if x[0] < low_thresh:
            current_state = 'low'
        elif x[0] > high_thresh:
            current_state = 'high'
        else:
            current_state = 'unknown'

        for xi in x[1:]:
            if current_state == 'low' and xi > high_thresh:
                n_lh += 1
                current_state = 'high'
            elif current_state == 'high' and xi < low_thresh:
                n_hl += 1
                current_state = 'low'
            elif current_state == 'unknown':
                if xi < low_thresh: current_state = 'low'
                elif xi > high_thresh: current_state = 'high'

        low_to_high.append(n_lh / total_time)
        high_to_low.append(n_hl / total_time)

    return np.array(low_to_high), np.array(high_to_low)


# ----------------------------------------------------------------------
# NEW: equilibration check and p_low helper
# ----------------------------------------------------------------------
X_CUT = 135   # unstable fixed point of the original Schlögl model (a=10, b=20, V=8)


def equilibration_check(trajectories, tau, x_cut=X_CUT, low_thresh=100, high_thresh=200):
    """p_low = P(X < x_cut): per trajectory, per quarter of the run, and the initial states."""
    p_traj, quarters, init = [], [], []
    T = None
    for traj in trajectories:
        x = np.asarray(traj['species_log']['X'])
        t = traj['timescale'] * tau
        T = t[-1] - t[0]
        p_traj.append((x < x_cut).mean())
        quarters.append([(qi < x_cut).mean() for qi in np.array_split(x, 4)])
        init.append('low' if x[0] < low_thresh else 'high' if x[0] > high_thresh else 'mid')
    p_traj = np.array(p_traj)
    quarters = np.array(quarters)
    n = len(p_traj)
    se = p_traj.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    print(f"  n_traj={n}, time per trajectory={T:.1f}")
    print(f"  initial states: low={init.count('low')}, high={init.count('high')}, mid={init.count('mid')}")
    print(f"  p_low (mean over trajectories) = {p_traj.mean():.3f} +- {se:.3f} (s.e.)")
    print(f"  p_low per quarter of the run: {np.round(quarters.mean(axis=0), 3)}")
    return p_traj.mean(), se


def p_low_of(ps, d, cut=X_CUT):
    ps = np.asarray(ps)
    return d[ps < cut].sum() / d.sum()


folders = [
    "homo_updated_tf_24.0_750.0_tau_2e-06",
    "homo_updated_tf_24.0_1500.0_tau_1e-06",
    "homo_updated_tf_24.0_3000.0_tau_5e-07",

    "homo_updated_tf_24.0_750.0_tau_1e-06",
    "homo_updated_tf_24.0_1500.0_tau_5e-07",
    "homo_updated_tf_24.0_3000.0_tau_2.5e-07"
]

# OLD rates (your previous script; S=10, right-endpoint rule, half-step formulation)
rate_configs = [
        [1.499940, 1500, 150.961190, 25.584481, 5.75, 25], # (a)
        [1.500026, 1500, 150.501288, 25.282129, 5.75, 25], # (b)
        [1.500069, 1500, 150.259643, 25.139464, 5.75, 25], # (c)
        [1.500208, 1500, 151.398089, 25.445299, 5.75, 25], # (d)
        [1.500160, 1500, 150.708939, 25.217480, 5.75, 25], # (e)
        [1.500136, 1500, 150.360984, 25.108267, 5.75, 25], # (f)
    ]

# NEW rates: discrete_rates.py, model="full" (P = exact two-state probabilities over the diffusion
# step tau, same gamma for both channels, S=160, midpoint rule)
rate_configs_full = [
        [1.499606, 1500, 147.6339, 24.6056, 5.75, 25],  # (a)
        [1.499802, 1500, 148.8381, 24.8063, 5.75, 25],  # (b)
        [1.499901, 1500, 149.4238, 24.9040, 5.75, 25],  # (c)
        [1.499864, 1500, 149.1850, 24.8642, 5.75, 25],  # (d)
        [1.499931, 1500, 149.6012, 24.9335, 5.75, 25],  # (e)
        [1.499965, 1500, 149.8025, 24.9671, 5.75, 25],  # (f)
    ]

labels = [
    r"(a) Case 1: $\gamma=0.7746,D=750, \tau=2 \times 10^{-6}$",
    r"(b) Case 2: $\gamma=0.7746,D=1500, \tau=1\times 10^{-6}$",
    r"(c) Case 3: $\gamma=0.7746,D=3000, \tau=5\times 10^{-7}$",
    r"(d) Case 4: $\gamma=0.5477,D=750, \tau=1 \times 10^{-6}$",
    r"(e) Case 5: $\gamma=0.5477,D=1500, \tau=5 \times 10^{-7}$",
    r"(f) Case 6: $\gamma=0.5477,D=3000, \tau=2.5 \times 10^{-7}$"
]
time_labels = [r'$\tau=2 \times 10^{-6}$', r'$\tau=1 \times 10^{-6}$', r'$\tau=5 \times 10^{-7}$',
              r'$\tau=1 \times 10^{-6}$', r'$\tau=5 \times 10^{-7}$', r'$\tau=2.5 \times 10^{-7}$',]
col_headers = [r"$D = 750$", r"$D = 1500$", r"$D = 3000$"]
row_headers = [r"$\gamma = 0.7746$", r"$\gamma = 0.5477$"]

fig, axs = plt.subplots(nrows=2, ncols=3, figsize=(7.0, 3.8), sharex=True, sharey=True)

color_x = "#0072B2"
color_x2 = "#D55E00"
num_plot_traj = 100
summary = []

plt.rcParams.update({
    'font.size': 8,
    'axes.titlesize': 8,
    'axes.labelsize': 8,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'mathtext.fontset': 'stix'
})

for col_cnt, (folder, label) in enumerate(zip(folders, labels)):

    file_str = "spatial_data/" + folder
    print(f"\nLoading data from: {file_str}")

    trajectories, combined_data, _, _, metadata = load_spatial_full_data(file_str=file_str)

    if not trajectories:
        print(f"  -> Skipping {folder} - no data found.")
        continue

    tau = metadata['timestep']
    slice_val = max(1, int(1e-2/tau))

    # NEW: equilibration check on ALL loaded trajectories (before any sub-sampling)
    print(f"{label}")
    p_sim, p_sim_se = equilibration_check(trajectories, tau)

    col = col_cnt % 3
    i = col_cnt // 3
    ax_dist = axs[i, col]

    if num_plot_traj < len(trajectories):
        random.seed(0)                                   # NEW: reproducible sub-sample
        trajectories = random.sample(trajectories, num_plot_traj)
        print(f"the number of trajs is {len(trajectories)}")
        combined_data_X = np.concatenate([t['species_log']['X'] for t in trajectories])
        if 'X2' in trajectories[0]['species_log']:
            combined_data_X2 = np.concatenate([t['species_log']['X2'] for t in trajectories])
        else:
            combined_data_X2 = np.array([])
    else:
        print(f"the number of trajs is {len(trajectories)}")
        combined_data_X = combined_data['X']
        combined_data_X2 = combined_data.get('X2', np.array([]))

    rates = count_transitions_hysteresis(trajectories, tau)
    print(f"  Mean switching rate: {np.mean(rates):.4f} transitions/time")
    print(f"  Std:                 {np.std(rates):.4f}")

    valid_idx = combined_data_X > 0
    safe_X = combined_data_X[valid_idx]
    safe_X2 = combined_data_X2[valid_idx]
    ratio_1 = np.mean(safe_X2 * 8.0 / (safe_X**2)) * 10**3
    print(f"  ----- Test: the ratio is {ratio_1:.6f} x 10^-3 -----")

    upper_bound = get_pretty_upper_bound(combined_data_X)

    bin_width = 4.0
    band_width = 2.5714

    hist_bin, density_hist = hist_np(combined_data_X, upper_bound, bin_width)
    x_axis_plot, kde_X = kde_sk(combined_data_X, upper_bound, band_width)

    macrorates = metadata['macrorates']
    a = metadata['a']
    b = metadata['b']
    box_shape = metadata['box_shape']
    vol = np.prod(box_shape)

    if len(combined_data) > 1:
        macrorates_k = calculate_k_from_l(macrorates)
    else:
        macrorates_k = macrorates

    p_states, stat_dist = get_analytical_curve(upper_bound, macrorates_k, a, b, vol)
    W_d = wasserstein_distance(p_states, x_axis_plot, stat_dist, kde_X)

    ax_dist.bar(hist_bin, density_hist*100, width=bin_width, color="#1f77b4", alpha=0.6, label='Particle Simulation (Extended Schlögl)')
    ax_dist.plot(p_states, stat_dist*100, color='#e74c3c', linewidth=1.5, label='Stationary distribution (Schlögl)')

    # NEW: index with col_cnt (was `col`, which reused the rates of (a),(b),(c) for (d),(e),(f))
    k_old = calculate_k_from_l(rate_configs[col_cnt])
    p_states2, stat_dist2 = get_analytical_curve(upper_bound, k_old, a, b, vol)
    ax_dist.plot(p_states2, stat_dist2*100, color="black", alpha=0.8, linewidth=1.5, linestyle='--',
                 label='Prediction (old rates)')

    # NEW: prediction with the corrected discrete rates
    k_new = calculate_k_from_l(rate_configs_full[col_cnt])
    p_states3, stat_dist3 = get_analytical_curve(upper_bound, k_new, a, b, vol)
    ax_dist.plot(p_states3, stat_dist3*100, color="#009E73", linewidth=1.5, linestyle=':',
                 label='Prediction (corrected rates)')

    # NEW: one-number comparison: weight of the low state (X < 135) and Wasserstein distance to the simulation
    p_ref = p_low_of(p_states, stat_dist)
    p_old = p_low_of(p_states2, stat_dist2)
    p_new = p_low_of(p_states3, stat_dist3)
    W_old = wasserstein_distance(p_states2, x_axis_plot, stat_dist2, kde_X)
    W_new = wasserstein_distance(p_states3, x_axis_plot, stat_dist3, kde_X)
    print(f"  p_low: reference={p_ref:.3f}  old={p_old:.3f}  corrected={p_new:.3f}  simulation={p_sim:.3f} +- {p_sim_se:.3f}")
    print(f"  W to simulation: reference={W_d:.2f}  old={W_old:.2f}  corrected={W_new:.2f}")
    summary.append((chr(97 + col_cnt), p_ref, p_old, p_new, p_sim, p_sim_se, W_d, W_old, W_new))

    time_label = time_labels[col_cnt]
    ax_dist.text(
        0.04, 0.88, f'({chr(97+col_cnt)}) {time_label}',
        transform=ax_dist.transAxes, fontsize=7.5, fontweight='bold', va='top'
    )

    ax_dist.set_xlim(0, upper_bound)
    ax_dist.set_ylim(0, 1.3)

    ax_dist.grid(True, linestyle=':', alpha=0.4)
    ax_dist.spines['top'].set_visible(False)
    ax_dist.spines['right'].set_visible(False)

for col_idx, header in enumerate(col_headers):
    axs[0, col_idx].set_title(header, fontsize=8, pad=5, fontweight='bold')

plt.subplots_adjust(left=0.11, right=0.98, top=0.86, bottom=0.14, hspace=0.22, wspace=0.15)

fig.text(0.02, 0.70, row_headers[0], rotation=90, ha='center', va='center', fontsize=8, fontweight='bold')
fig.text(0.02, 0.30, row_headers[1], rotation=90, ha='center', va='center', fontsize=8, fontweight='bold')
fig.supxlabel("Particle count $X$", fontsize=8, y=0.02)
fig.supylabel("Probability (%)", fontsize=8, x=0.05)

handles, legend_labels = axs[0, 0].get_legend_handles_labels()
fig.legend(
    handles, legend_labels,
    loc="lower center", bbox_to_anchor=(0.55, 0.92),
    ncol=4, frameon=False, fontsize=6.5
)
plt.savefig("simulation_dist.pdf", dpi=300, bbox_inches='tight')
plt.show()

# NEW: summary table
print("\ncase | p_low: ref   old   corr  sim (+-se) |  W: ref   old   corr")
for lab, pr, po, pn, ps, se, w0, wo, wn in summary:
    print(f"({lab})  |        {pr:.3f} {po:.3f} {pn:.3f} {ps:.3f} (+-{se:.3f}) |     {w0:5.2f} {wo:5.2f} {wn:5.2f}")


def check_conditional_keq(trajectories, vol=8.0, low_thresh=100, high_thresh=200):
    keq_low_list = []
    keq_high_list = []

    for traj in trajectories:
        x = traj['species_log']['X']
        if 'X2' not in traj['species_log']:
            continue
        x2 = traj['species_log']['X2']

        valid = x > 0
        x_valid = x[valid]
        x2_valid = x2[valid]

        mask_low = x_valid < low_thresh
        mask_high = x_valid > high_thresh

        if np.any(mask_low):
            mean_X2_low = np.mean(x2_valid[mask_low])
            mean_Xsq_low = np.mean(x_valid[mask_low]**2)
            keq_low = (mean_X2_low * vol) / mean_Xsq_low
            keq_low_list.append(keq_low)

        if np.any(mask_high):
            mean_X2_high = np.mean(x2_valid[mask_high])
            mean_Xsq_high = np.mean(x_valid[mask_high]**2)
            keq_high = (mean_X2_high * vol) / mean_Xsq_high
            keq_high_list.append(keq_high)

    avg_keq_low = np.mean(keq_low_list) * 1000
    avg_keq_high = np.mean(keq_high_list) * 1000

    return avg_keq_low, avg_keq_high