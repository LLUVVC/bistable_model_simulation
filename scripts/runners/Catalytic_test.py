"""
catalytic_test.py
=================
Measures the achieved catalytic rates l2+ and l2- of the spatial simulation directly,
without the bistability amplification of p_low.

Setup: R1 and R3 are switched off (kappa_1+-=kappa_3+-=0), so the number of X2 is fixed
(n2) and the bath keeps A fixed (n_A). The only dynamics is  X2 + A <-> X2 + X, hence

    d<X>/dt = (n2/V) * ( l2+ * n_A - l2- * <X> )
    <X>(t)  = X_eq * (1 - exp(-lam * t)),   lam = l2- * n2 / V,   X_eq / n_A = l2+ / l2-

Every run starts from X = 0, runs for t_f (several relaxation times 1/lam) and stores X(t)
every `stride` steps. `--analyze` averages over all runs, fits the curve and prints
l2-, l2+ and l2+/l2- with bootstrap errors, next to the target and to the predictions of the
discrete theory (S=10, midpoint rule) for the 'full' and the 'half' (gamma2=gamma/sqrt2) model.

Run from the project root (so that `simulation` is importable), e.g. one cluster task:
    python3 -m scripts.runners.catalytic_test --D 750 --tau 2e-6 --n_runs 2
and, after all tasks have finished:
    python3 -m scripts.runners.catalytic_test --D 750 --tau 2e-6 --analyze

Defaults: L=2, sigma=0.1, c_A=10, c_B=20 (A=80, B=160), n2=100, t_f=0.03
(about 9 relaxation times 1/lam = V/(l2- n2) = 3.2e-3).
"""
import argparse
import glob
import os
import time
from pathlib import Path

import numpy as np

LS = np.array((1.5, 1500., 150., 25., 5.75, 25.))
L_BOX, SIGMA, C_A, C_B = 2.0, 0.1, 10, 20

# predictions of the discrete theory at S=10 (midpoint rule), (l2+, l2-, ratio), from discrete_rates.py
PRED = {
    (750.0, 2e-06):   {"full": (148.854, 24.8091, 6.0), "half": (150.879, 25.5706, 5.9005)},
    (1500.0, 1e-06):  {"full": (149.456, 24.9093, 6.0), "half": (150.455, 25.2743, 5.9529)},
    (3000.0, 5e-07):  {"full": (149.734, 24.9557, 6.0), "half": (150.231, 25.1346, 5.9770)},
    (750.0, 1e-06):   {"full": (150.453, 25.0754, 6.0), "half": (151.244, 25.4194, 5.9499)},
    (1500.0, 5e-07):  {"full": (150.236, 25.0393, 6.0), "half": (150.627, 25.2038, 5.9764)},
    (3000.0, 2.5e-07): {"full": (150.120, 25.0200, 6.0), "half": (150.314, 25.1005, 5.9885)},
}


def get_out_dir(D, tau):
    try:
        root = Path(__file__).resolve().parent                    # script lives in the project root ...
        if not (root / "simulation").exists():
            root = root.parent.parent                             # ... or in scripts/runners/
    except NameError:
        root = Path(os.getcwd()).resolve()
    d = root / "simulation_data" / "catalytic_test" / f"D{D:g}_tau{tau:g}"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------------------------- simulation
def run_simulation(D, tau, n_runs, t_f, n2, stride):
    from simulation.solvers.rate_conversions import calculate_kappas
    from simulation.solvers.spatial_process import simul_initialize, simul_run

    out = get_out_dir(D, tau)
    box = np.array((L_BOX, L_BOX, L_BOX))
    vol = float(np.prod(box))
    sig = np.ones(4) * SIGMA
    diffs = np.tile((np.ones(4) * D)[:, None], (1, 3))            # rows: X, X2, A, B ; all D
    kap = np.array(calculate_kappas(LS, D, D, D, sig), dtype=float)
    kap[[0, 1, 4, 5]] = 0.0                                       # R1 and R3 off: catalysis only
    kap = kap[:, None]
    n_a, n_b = int(C_A * vol), int(C_B * vol)
    steps = int(np.ceil(t_f / tau))
    print(f"D={D}, tau={tau}, steps/run={steps}, n2={n2}, A={n_a}, B={n_b}", flush=True)

    for i in range(n_runs):
        t0 = time.time()
        pos_x, pos_x2, pos_a, pos_b = simul_initialize(np.array((0, n2, n_a, n_b), dtype=int), box)
        log, _, _ = simul_run(steps, pos_x, pos_x2, pos_a, pos_b, sig, kap, diffs, tau, box, n_a, n_b)
        x = np.asarray(log[::stride, 0], dtype=np.int32)
        t = np.arange(0, steps, stride) * tau
        fn = out / (f"cat_{os.environ.get('SLURM_ARRAY_JOB_ID', '0')}_{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}"
                     f"_{os.getpid()}_{i}.npz")
        np.savez_compressed(fn, X=x, t=t, X2=np.asarray(log[::stride, 1], dtype=np.int32),
                            D=D, tau=tau, n2=n2, n_a=n_a, vol=vol)
        print(f"run {i}: {time.time() - t0:.0f}s, X_end={x[-1]}, saved {fn.name}", flush=True)


# ----------------------------------------------------------------------------------- analysis
def _fit(t, xm, n_a):
    """least squares fit of xm(t) = x_eq (1 - exp(-lam t))"""
    from scipy.optimize import curve_fit
    f = lambda tt, xe, lam: xe * (1.0 - np.exp(-lam * tt))
    p, _ = curve_fit(f, t, xm, p0=(6.0 * n_a, 300.0))
    return p


def analyze(D, tau):
    out = get_out_dir(D, tau)
    files = sorted(glob.glob(str(out / "cat_*.npz")))
    if not files:
        print("no files in", out)
        return
    runs = []
    for f in files:
        z = np.load(f)
        runs.append(z["X"].astype(float))
        t, n2, n_a, vol = z["t"], int(z["n2"]), int(z["n_a"]), float(z["vol"])
    nmin = min(len(r) for r in runs)
    X = np.array([r[:nmin] for r in runs])
    t = t[:nmin]
    print(f"{len(runs)} runs, {nmin} points per run, t_f={t[-1]:.4f}, n2={n2}, A={n_a}, D={D}, tau={tau}")

    def rates(Xs):
        xe, lam = _fit(t, Xs.mean(axis=0), n_a)
        lm = lam * vol / n2
        return lm * xe / n_a, lm, xe / n_a

    lp, lm, ratio = rates(X)
    rng = np.random.default_rng(0)
    boot = np.array([rates(X[rng.integers(0, len(X), len(X))]) for _ in range(300)])
    se = boot.std(axis=0)
    # time-average of the plateau as a cross-check on the ratio (last 40% of the run)
    plat = X[:, int(0.6 * nmin):].mean() / n_a
    plat_se = X[:, int(0.6 * nmin):].mean(axis=1).std(ddof=1) / np.sqrt(len(X)) / n_a

    print(f"\n{'':22s} {'l2+':>16s} {'l2-':>16s} {'l2+/l2-':>16s}")
    print(f"{'measured (fit)':22s} {lp:9.3f}+-{se[0]:5.3f} {lm:9.4f}+-{se[1]:5.4f} {ratio:9.4f}+-{se[2]:5.4f}")
    print(f"{'ratio from plateau':22s} {'':16s} {'':16s} {plat:9.4f}+-{plat_se:5.4f}")
    print(f"{'target':22s} {LS[2]:9.3f}{'':7s} {LS[3]:9.4f}{'':7s} {LS[2] / LS[3]:9.4f}")
    for name, v in PRED.get((D, tau), {}).items():
        print(f"{'pred. ' + name + ' S=10':22s} {v[0]:9.3f}{'':7s} {v[1]:9.4f}{'':7s} {v[2]:9.4f}")
    print(f"\nmeasured vs target:  l2+ {100 * (lp / LS[2] - 1):+.2f}%  l2- {100 * (lm / LS[3] - 1):+.2f}%"
          f"  ratio {100 * (ratio / 6 - 1):+.2f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=float, required=True)
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--n_runs", type=int, default=2)
    ap.add_argument("--t_f", type=float, default=0.03)
    ap.add_argument("--n2", type=int, default=100)
    ap.add_argument("--stride", type=int, default=100, help="store X every `stride` steps")
    ap.add_argument("--analyze", action="store_true")
    a = ap.parse_args()
    if a.analyze:
        analyze(a.D, a.tau)
    else:
        run_simulation(a.D, a.tau, a.n_runs, a.t_f, a.n2, a.stride)
