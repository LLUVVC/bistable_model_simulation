"""
fit_eps_sim.py
==============
Signed effective rate shift eps_sim of each particle simulation.

For every case the simulated histogram of X is compared with the stationary distribution of the
2D CME in which both catalytic rates are scaled, l2+- -> (1+eps) l2+-  (all other rates at target).
eps_sim = the eps with the smallest d_TV (bins of width 4). The error bar comes from a bootstrap
over trajectories (files). Compare with eps_pred (the shift predicted by the discrete solver).

Run from the project root:
    python -m scripts.analysis.fit_eps_sim

Edit CASES below: for every case give the name of the folder in simulation_data/spatial_data/
and eps_pred in percent. Nothing else needs to be changed.
"""
import glob
import os
import sys
import numpy as np
from scipy.interpolate import CubicSpline

from scripts.analysis.cme2d_full_model import solve_cme_2d
from scripts.analysis.data_loader import get_data_dir

# ------------------------------------------------------------------ edit this ----
CASES = {   # label: (folder in simulation_data/spatial_data/,  eps_pred in %)
    "a": ("homo_updated_tf_24.0_750.0_tau_2e-06", -0.42),
    "b": ("homo_updated_tf_24.0_1500.0_tau_1e-06", -0.19),
    "c": ("homo_updated_tf_24.0_3000.0_tau_5e-07", -0.09),
    "d": ("homo_updated_tf_24.0_750.0_tau_1e-06", +0.67),
    "e": ("homo_updated_tf_24.0_1500.0_tau_5e-07", +0.34),
    "f": ("homo_updated_tf_24.0_3000.0_tau_2.5e-07", +0.17),
}
LS = np.array((1.5, 1500., 150., 25., 5.75, 25.))   # target rates
A, B, V = 10.0, 20.0, 8.0
XMAX, YMAX = 420, 400
BIN = 4
EXTRA_BURNIN = 0.0     # the runner already discards its own burn-in; set e.g. 0.25 if the files still contain it
SLICE = 1              # use every SLICE-th saved point; 1 = all points (fast, one histogram per trajectory)
N_BOOT = 200
EPS_COARSE = np.arange(-0.02, 0.0201, 0.005)   # CME solved here ...
EPS_FINE = np.arange(-0.02, 0.0201, 0.0005)    # ... and interpolated (smooth in eps) to this grid
CACHE = "cme_eps_grid.npz"
# -------------------------------------------------------------------------------


def binned(PX):
    n = int(np.ceil(len(PX) / BIN))
    out = np.zeros(n)
    for m, p in enumerate(PX):
        out[m // BIN] += p
    return out


def cme_grid():
    """binned stationary marginal for eps in EPS_FINE (cached)."""
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        if np.allclose(z["eps"], EPS_FINE):
            return z["P"]
    Pc = []
    for e in EPS_COARSE:
        l = LS.copy(); l[2] *= 1 + e; l[3] *= 1 + e
        print(f"CME for eps = {100*e:+.2f} %", flush=True)
        PX = solve_cme_2d(l, A, B, V, XMAX, YMAX)[0]
        Pc.append(binned(PX))
    Pc = np.array(Pc)
    P = CubicSpline(EPS_COARSE, Pc, axis=0)(EPS_FINE)
    P = np.clip(P, 0, None); P /= P.sum(axis=1, keepdims=True)
    np.savez(CACHE, eps=EPS_FINE, P=P)
    return P


def load_counts(folder, nbins):
    """one histogram (counts per bin) per trajectory; the raw 12M-point arrays are not kept."""
    d = get_data_dir(os.path.join("spatial_data", folder))
    files = sorted(glob.glob(os.path.join(d, "run_data_spatial_*.npz")))
    counts = []
    for k, f in enumerate(files):
        with np.load(f, allow_pickle=True) as z:
            x = z["X"][::SLICE]
        x = x[int(EXTRA_BURNIN * len(x)):]
        counts.append(np.bincount(np.minimum(x.astype(np.int64) // BIN, nbins - 1), minlength=nbins).astype(float))
        print(f"\r  loaded {k+1}/{len(files)}", end="", flush=True)
    print()
    return np.array(counts)          # shape (n_traj, nbins)


def fit(h, P):
    return EPS_FINE[np.argmin(0.5 * np.abs(P - h[None, :]).sum(axis=1))]


def eps_sim(counts, P, rng):
    pooled = counts.sum(axis=0)
    e0 = fit(pooled / pooled.sum(), P)
    boot = []
    for _ in range(N_BOOT):
        c = counts[rng.integers(0, len(counts), len(counts))].sum(axis=0)
        boot.append(fit(c / c.sum(), P))
    return 100 * e0, 100 * np.std(boot)


if __name__ == "__main__":
    P = cme_grid()
    rng = np.random.default_rng(0)
    print("\ncase   eps_pred(%)   eps_sim(%)   +-   eps_sim - eps_pred (%)")
    rows = []
    for lab, (folder, ep) in CASES.items():
        if folder.startswith("FOLDER_OF"):
            print(f"({lab}) folder not set"); continue
        print(f"case ({lab}): {folder}")
        es, err = eps_sim(load_counts(folder, P.shape[1]), P, rng)
        rows.append((lab, ep, es, err))
        print(f" ({lab})   {ep:+.2f}      {es:+.2f}      {err:.2f}      {es-ep:+.2f}")
    if rows:
        np.savetxt("eps_sim_table.csv", np.array([(r[1], r[2], r[3]) for r in rows]), delimiter=",",
                   header="eps_pred_pct,eps_sim_pct,err_pct", fmt="%.3f")
