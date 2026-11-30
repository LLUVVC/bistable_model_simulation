#!/usr/bin/env python
# coding: utf-8
"""
equilibration_check.py
======================
Does the sampling window of the spatial runs actually see the stationary distribution,
or does the measured p_low still remember the initial condition?

Two diagnostics per case:

(1) p_low(t): fraction of trajectories in the low well as a function of time, in N_BLOCKS blocks.
    If the initial X of a run is drawn from the stationary distribution, this is flat from t=0.
    If it drifts monotonically, the ensemble is still relaxing and the measured histogram is a
    mixture of the initial allocation and the stationary one -- burn-in would have to be longer
    than the drift, which for a bistable system is the *switching* time, not the relaxation time
    inside a well.

(2) number of well-to-well switches per trajectory (hysteresis thresholds LOW/HIGH, so that
    fluctuations around the separatrix are not counted).
      mean switches >> 1  : every run forgets where it started, p_low is the stationary one,
                            no burn-in needed whatever the initial condition
      mean switches ~< 1  : p_low is set mostly by the initial allocation, and cutting the first
                            samples does not fix it (longer runs or a stationary start do)

Run it from the same place as the plotting script (so that 'scripts' is importable):
    python3 equilibration_check.py
"""
import os
import sys

import numpy as np

project_root = os.path.abspath('..')
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from scripts.analysis.data_loader import load_spatial_full_data

# ======================================================================================
# settings
# ======================================================================================
DATA_DIR = "spatial_data"      # the loader itself prepends <project>/simulation_data/
FOLDERS = [
    ("a", "homo_updated_tf_24.0_750.0_tau_2e-06"),
    ("b", "homo_updated_tf_24.0_1500.0_tau_1e-06"),
    ("c", "homo_updated_tf_24.0_3000.0_tau_5e-07"),
    ("d", "homo_updated_tf_24.0_750.0_tau_1e-06"),
    ("e", "homo_updated_tf_24.0_1500.0_tau_5e-07"),
    ("f", "homo_updated_tf_24.0_3000.0_tau_2.5e-07"),
]
P_LOW_CUT = 135          # separatrix used for p_low
LOW, HIGH = 100, 180     # hysteresis band for counting switches
N_BLOCKS = 10            # time blocks for p_low(t)


# ======================================================================================
def stack(trajs):
    """(n_traj, n_t) array of X, truncated to the shortest trajectory"""
    xs = [np.asarray(t['species_log']['X']) for t in trajs]
    n = min(len(x) for x in xs)
    return np.array([x[:n] for x in xs], dtype=float)


def switches(X, low=LOW, high=HIGH):
    """number of well-to-well transitions per trajectory, with hysteresis"""
    out = np.zeros(len(X), dtype=int)
    for i, x in enumerate(X):
        state, n = None, 0
        for v in x:
            if v < low:
                s = 0
            elif v > high:
                s = 1
            else:
                continue
            if state is None:
                state = s
            elif s != state:
                n += 1
                state = s
        out[i] = n
    return out


def analyse(tag, folder):
    path = os.path.join(DATA_DIR, folder)
    trajs, *_ = load_spatial_full_data(path)
    if not trajs:
        print(f"({tag}) no data in {path}")
        return
    X = stack(trajs)
    n_traj, n_t = X.shape
    low = X < P_LOW_CUT

    blocks = np.array_split(np.arange(n_t), N_BLOCKS)
    p_block = np.array([low[:, b].mean() for b in blocks])
    se_block = np.array([low[:, b].mean(axis=1).std(ddof=1) / np.sqrt(n_traj) for b in blocks])

    nsw = switches(X)
    p0 = low[:, 0].mean()

    print(f"\n({tag}) {folder}")
    print(f"     {n_traj} trajectories, {n_t} samples each")
    print(f"     p_low at t=0 (initial allocation) : {p0:.3f}")
    print(f"     p_low pooled over everything      : {low.mean():.3f}")
    print(f"     p_low first half / second half    : {low[:, :n_t // 2].mean():.3f} / {low[:, n_t // 2:].mean():.3f}")
    print("     p_low per block                   : " + " ".join(f"{p:.3f}" for p in p_block))
    print("       +- (over trajectories)          : " + " ".join(f"{s:.3f}" for s in se_block))
    print(f"     switches per trajectory           : mean {nsw.mean():.1f}, median {np.median(nsw):.0f},"
          f" min {nsw.min()}, max {nsw.max()}, never switched: {100 * (nsw == 0).mean():.0f}%")

    drift = abs(p_block[-1] - p_block[0])
    tol = 2 * np.hypot(se_block[0], se_block[-1])
    if nsw.mean() > 10:
        print("     -> many switches: the window is self-averaging, no burn-in needed")
    elif drift < tol:
        print(f"     -> p_low flat within the error ({drift:.3f} < {tol:.3f}): no burn-in needed")
    else:
        print(f"     -> p_low drifts by {drift:.3f} (> {tol:.3f}) and runs switch rarely:"
              f" the histogram still remembers the initial condition")


if __name__ == "__main__":
    for tag, folder in FOLDERS:
        analyse(tag, folder)
