"""
check_keq.py
============
Checks the dimerization equilibrium constant in the spatial simulations.

In the stationary state of the 2D CME the balance of X2 gives EXACTLY
    <X2> = (l1+/l1-) * <X(X-1)> / V ,
so K_est = <X2> V / <X(X-1)> must reproduce l1+/l1- = 1e-3 (target). The script prints several
estimators, so that you can see which one your earlier "ratio" printout used:
    A  <X2> V / <X(X-1)>             (the exact one)
    B  <X2> V / <X>^2 ... <X^2>      (uses X^2 instead of X(X-1): biased low by ~<X>/<X^2>)
    C  mean over time of X2 V / (X(X-1))   (mean of ratios: biased, shown for completeness)
Errors: bootstrap over trajectories. Also shown with the first quarter of each trajectory removed
(transient) and separately for the low (X<cut) and the high (X>=cut) well.

Usage (from the project root):
    python3 -m scripts.analysis.check_keq simulation_data/spatial_data/homo_updated_tf_24.0_750.0_tau_1e-06 [more folders]
"""
import glob
import os
import sys

import numpy as np

V = 8.0
TARGET = 1.5 / 1500.0
STRIDE = 2000            # use every STRIDE-th step (the files hold X, X2 at every step)


def load(folder, stride=None):
    stride = STRIDE if stride is None else stride
    folder = os.path.expanduser(folder)
    files = sorted(glob.glob(os.path.join(folder, "run_data_spatial_*.npz")))
    out = []
    for f in files:
        with np.load(f, allow_pickle=True) as z:
            out.append((np.asarray(z["X"][::stride], float), np.asarray(z["X2"][::stride], float)))
    return files, out


def estimators(trajs, mask_fn=None, skip=0.0):
    """pool all (X, X2) samples of the given trajectories"""
    xs, x2s = [], []
    for X, X2 in trajs:
        n0 = int(skip * len(X))
        x, x2 = X[n0:], X2[n0:]
        if mask_fn is not None:
            m = mask_fn(x)
            x, x2 = x[m], x2[m]
        xs.append(x)
        x2s.append(x2)
    x, x2 = np.concatenate(xs), np.concatenate(x2s)
    ok = x > 1
    A = x2.mean() * V / (x * (x - 1)).mean()
    B = x2.mean() * V / (x ** 2).mean()
    C = np.mean(x2[ok] * V / (x[ok] * (x[ok] - 1)))
    return np.array([A, B, C])


def boot(trajs, nb=200, **kw):
    rng = np.random.default_rng(0)
    est = estimators(trajs, **kw)
    bs = np.array([estimators([trajs[i] for i in rng.integers(0, len(trajs), len(trajs))], **kw)
                   for _ in range(nb)])
    return est, bs.std(axis=0)


def report(folder, cut=135):
    files, trajs = load(folder)
    print(f"\n{folder}\n  {len(files)} trajectories, {len(trajs[0][0])} samples each (stride {STRIDE})")
    print(f"  target l1+/l1- = {TARGET:.4e}")
    rows = [("all samples", dict()),
            ("first 25% removed", dict(skip=0.25)),
            (f"low well X<{cut}", dict(mask_fn=lambda x: x < cut)),
            (f"high well X>={cut}", dict(mask_fn=lambda x: x >= cut))]
    print(f"  {'':22s} {'A: <X2>V/<X(X-1)>':>26s} {'B: <X2>V/<X^2>':>20s} {'C: mean of ratios':>20s}")
    for name, kw in rows:
        e, s = boot(trajs, **kw)
        print(f"  {name:22s} {e[0]*1e3:9.4f}e-3 ({100*(e[0]/TARGET-1):+5.2f}%)+-{100*s[0]/TARGET:.2f}%"
              f"  {e[1]*1e3:8.4f}e-3  {e[2]*1e3:8.4f}e-3")


if __name__ == "__main__":
    for fo in sys.argv[1:]:
        report(fo)
