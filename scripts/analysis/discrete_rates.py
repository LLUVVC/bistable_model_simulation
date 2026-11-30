"""
discrete_rates.py
=================
Achieved macroscopic rates l1+, l2+, l2- of the time-stepped (Erban-Chapman)
model, and the convergence tests for them.

Run from the project root (so that `simulation` is importable):
    python discrete_rates.py table      # achieved rates for your six cases, converged numerics
    python discrete_rates.py numerics   # convergence in S, in grid spacing, and in the quadrature
    python discrete_rates.py tau0       # does the discrete solver return the targets as tau -> 0?
    python discrete_rates.py gamma      # deviation vs gamma at fixed kappa and D (saves csv + png)

Conventions
    * rho = sigma = 0.1 for all bimolecular channels
    * gamma = sqrt(2 (D_a + D_b) tau) / rho : relative displacement per diffusion step / sigma.
      Both bimolecular channels have relative diffusivity 2D here, so they share the same gamma.
    * MODEL "full" (default): one reaction opportunity per diffusion step with the exact
      probabilities of the continuous-time chain over the full step tau,
          dimerization : P1  = 1 - exp(-k1 tau)
          catalysis    : P2+- = k2+- / (k2+ + k2-) * (1 - exp(-(k2+ + k2-) tau))
      so that P2+/P2- = k2+/k2- exactly, and l = rho^3 * I / tau.
      This model returns the target rates as tau -> 0 (see `tau0`).
    * MODEL "half" (your old script): P = 1 - exp(-k tau/2) and l = 2 rho^3 I / tau.
      Kept only to reproduce the old numbers. It does NOT return the targets as tau -> 0
      (the profile is computed with rate k/2 but the flux is multiplied by 2) and its
      ratio l2+/l2- is P+/P- != k+/k-.
      GAMMA2_FACTOR = 0.5**0.5 reproduces the extra factor in your old `gamma_2`.
"""
import sys
import numpy as np
from simulation.solvers.rate_conversions import calculate_kappas

RHO = 0.1
LS = np.array((1.5, 1500., 150., 25., 5.75, 25.))      # target macroscopic rates (l1+, l1-, l2+, l2-, l3+, l3-)
GAMMA2_FACTOR = 1.0


# ─── numerics ───────────────────────────────────────────────────────────

def kernel(r, rp, g):
    """Erban kernel K(r, r'; g), vectorised: rows r, columns r'."""
    r = r[:, None]
    rp = rp[None, :]
    return rp / (r * g * np.sqrt(2 * np.pi)) * (
        np.exp(-(r - rp) ** 2 / (2 * g * g)) - np.exp(-(r + rp) ** 2 / (2 * g * g)))


def make_grid(g, S, N1=None, h=None, rule="mid"):
    """Reactive zone [0,1] with N1 cells, bulk [1,S] with spacing ~h.
    The kernel has width g, so the spacing must be small compared with g."""
    N1 = N1 or int(max(500, np.ceil(10.0 / g)))
    h = h or min(0.1, g / 4.0)
    N2 = int(np.ceil((S - 1.0) / h))
    off = 0.5 if rule == "mid" else 1.0           # "mid": cell midpoints, "right": right end points (old code)
    r1 = (np.arange(N1) + off) / N1 # grids
    w1 = np.full(N1, 1.0 / N1) # grid weights
    r2 = 1.0 + (S - 1.0) * (np.arange(N2) + off) / N2 
    w2 = np.full(N2, (S - 1.0) / N2)
    return np.concatenate([r1, r2]), np.concatenate([w1, w2]), N1


def solve_profiles(g, Pp, Pm, S=160.0, N1=None, h=None, rule="mid", coupled=True):
    """Dimensionless integrals of the reaction rates over the reactive ball.
    coupled=False : dimerization (Pm ignored); returns the homo-reaction integral P*I/2
    coupled=True  : catalytic pair, returns (int_plus, int_minus)
    Unknown fields are delta_A = 1 - phi_A and phi_X (both vanish at infinity), so no
    O(1) quantities are subtracted (see the appendix)."""
    r, w, n1 = make_grid(g, S, N1, h, rule)
    K = kernel(r, r, g) * w[None, :]
    Pt = Pp + Pm
    M = K.copy()
    M[:, :n1] *= (1.0 - Pt)
    kr1 = K[:, :n1].sum(axis=1)                       # kernel integrated over the reactive zone
    A = np.eye(len(r)) - M
    dV = 4 * np.pi * r[:n1] ** 2 * w[:n1]
    if coupled:
        sol = np.linalg.solve(A, np.stack([Pp * kr1, Pm * kr1], axis=1))
        dA, pX = sol[:, 0], sol[:, 1]
        return np.sum((Pp - Pt * dA[:n1]) * dV), np.sum((Pm - Pt * pX[:n1]) * dV)
    d = np.linalg.solve(A, Pp * kr1)
    return Pp * np.sum((1.0 - d[:n1]) * dV) / 2.0


# ─── achieved rates ─────────────────────────────────────────────────────

def kappas_from_targets(D, ls=LS):
    dif = np.ones(4) * D
    return calculate_kappas(ls, dif[2], dif[0], dif[1], np.ones(4) * RHO, verbose=False)


def achieved_rates(D, tau, kap=None, S=160.0, N1=None, h=None, rule="mid",
                   model="full", gamma2_factor=None):
    """Achieved (l1+, l2+, l2-) for given D, tau and microscopic kappas (default: the ones
    obtained from the continuous relation for the targets LS)."""
    gamma2_factor = GAMMA2_FACTOR if gamma2_factor is None else gamma2_factor
    kap = kappas_from_targets(D) if kap is None else kap
    g1 = np.sqrt(2 * (D + D) * tau) / RHO
    g2 = g1 * gamma2_factor
    if model == "full": # the 'full' model is the eq.(14) in the paper
        ks = kap[2] + kap[3]
        P1 = 1.0 - np.exp(-kap[0] * tau)
        P2p = kap[2] / ks * (1.0 - np.exp(-ks * tau))
        P2m = kap[3] / ks * (1.0 - np.exp(-ks * tau))
        f = RHO ** 3 / tau
    else:                                              # "half": old script
        P1, P2p, P2m = (1.0 - np.exp(-kap[i] * 0.5 * tau) for i in (0, 2, 3))
        f = 2 * RHO ** 3 / tau
    i1 = solve_profiles(g1, P1, 0.0, S, N1, h, rule, coupled=False)
    Pt = P2p + P2m
    I_psi = 2.0 * solve_profiles(g2, Pt, 0.0, S, N1, h, rule, coupled=False) / Pt   # = ∫ 4π r² ψ dr
    ip, im = P2p * I_psi, P2m * I_psi
    # ip, im = solve_profiles(g2, P2p, P2m, S, N1, h, rule, coupled=True)
    return f * i1, f * ip, f * im


# ─── tests ──────────────────────────────────────────────────────────────
CASES = {  # D, tau  (your six cases)
    "a": (750., 2e-6), "b": (1500., 1e-6), "c": (3000., 5e-7),
    "d": (750., 1e-6), "e": (1500., 5e-7), "f": (3000., 2.5e-7)}

def fmt(vals):
    l1, l2p, l2m = vals
    return (f"l1+={l1:.6f} ({100*(l1/LS[0]-1):+.3f}%)  l2+={l2p:.4f} ({100*(l2p/LS[2]-1):+.3f}%)  "
            f"l2-={l2m:.4f} ({100*(l2m/LS[3]-1):+.3f}%)  ratio={l2p/l2m:.4f}")


def test_table():
    S_setvalue=7.05
    # print("Achieved rates for your six cases (converged numerics: S=160, midpoint rule).")
    print(f"Achieved rates for your six cases (converged numerics: S={S_setvalue}, midpoint rule).")
    print("\n--- model 'full' (default) ---")
    for lab, (D, tau) in CASES.items():
        print(f"({lab}) D={D:<6g} tau={tau:<8g} gamma={np.sqrt(4*D*tau)/RHO:.4f} {fmt(achieved_rates(D, tau, S=S_setvalue))}") # S=7.05
    # print("\n--- model 'half' (old script), gamma2 = gamma1 ---")
    # for lab, (D, tau) in CASES.items():
    #     print(f"({lab}) D={D:<6g} tau={tau:<8g} {fmt(achieved_rates(D, tau, model='half', gamma2_factor=1.0))}")

    # print("\n--- model 'half' (old script), gamma2 = gamma1/sqrt(2) as in the old micro_to_macro ---")
    # for lab, (D, tau) in CASES.items():
         
    #     # print(f"({lab}) D={D:<6g} tau={tau:<8g} {fmt(achieved_rates(D, tau, model='half', gamma2_factor=0.5**0.5))}")
    #     print(f"({lab}) D={D:<6g} tau={tau:<8g} {fmt(achieved_rates(D, tau, S=10., rule='mid', model='half', gamma2_factor=0.5**0.5))}")

    # print("\n--- model 'half' (old script), gamma2 = gamma1 as in the old micro_to_macro ---")
    # for lab, (D, tau) in CASES.items():
    #     print(f"({lab}) D={D:<6g} tau={tau:<8g} gamma={np.sqrt(4*D*tau)/RHO:.4f} {fmt(achieved_rates(D, tau/2))}")
       


def test_numerics(D=1500., tau=1e-6):
    print(f"D={D}, tau={tau}")
    print("\n1) outer truncation S (bulk spacing fixed):")
    for S in (10, 20, 40, 80, 160, 320, 640):
        print(f"  S={S:<4d} {fmt(achieved_rates(D, tau, S=float(S)))}")
    print("\n2) grid spacing (S=160):")
    for N1, h in ((250, 0.2), (500, 0.1), (1000, 0.05), (2000, 0.025)):
        print(f"  N1={N1:<5d} h={h:<6g} {fmt(achieved_rates(D, tau, S=160., N1=N1, h=h))}")
    print("\n3) quadrature rule at S=10, N1=500, h=0.03 (the old script used 'right'):")
    for rule in ("right", "mid"):
        print(f"  {rule:5s} {fmt(achieved_rates(D, tau, S=10., N1=500, h=0.03, rule=rule))}")


def test_tau0(D=1500., tau0=1e-6, factors=(1, 2, 4, 8, 16)):
    """kappa is held fixed (obtained from the continuous relation at the original tau0);
    only tau is reduced. All three achieved rates must converge to the targets."""
    kap = kappas_from_targets(D)
    print(f"D={D}, kappa fixed; targets l1+={LS[0]}, l2+={LS[2]}, l2-={LS[3]}")
    for model, fac in (("full", 1.0), ("half", 1.0)):
        print(f"\n  model '{model}':")
        for f in factors:
            tau = tau0 / f
            g1 = np.sqrt(4 * D * tau) / RHO
            print(f"    tau={tau:.2e} gamma={g1:.3f} {fmt(achieved_rates(D, tau, kap=kap, model=model, gamma2_factor=fac))}")


def test_gamma(D=1500., gammas=np.linspace(0.15, 1.2, 12)):
    import pandas as pd
    kap = kappas_from_targets(D)
    rows = []
    for g in gammas:
        tau = (g * RHO) ** 2 / (4 * D)
        l1, l2p, l2m = achieved_rates(D, tau, kap=kap)
        rows.append(dict(gamma=g, tau=tau, l1=l1, l2p=l2p, l2m=l2m,
                         dev1=l1 / LS[0] - 1, dev2p=l2p / LS[2] - 1, dev2m=l2m / LS[3] - 1))
        print(f"gamma={g:.3f} tau={tau:.2e} {fmt((l1, l2p, l2m))}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"gamma_sweep_D{D:g}.csv", index=False)
    
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.5))
    for c, lab in (("dev1", r"$\ell_1^+$"), ("dev2p", r"$\ell_2^+$"), ("dev2m", r"$\ell_2^-$")):
        ax.plot(df.gamma, 100 * df[c], "-o", ms=3, label=lab)
    ax.axhline(0, color="0.3", lw=0.8)
    ax.set_xlabel(r"$\gamma$"); ax.set_ylabel("deviation from target (%)"); ax.legend()
    fig.tight_layout(); fig.savefig(f"gamma_sweep_D{D:g}.png", dpi=200)


if __name__ == "__main__":
    {"table": test_table, "numerics": test_numerics, "tau0": test_tau0,
     "gamma": test_gamma}[sys.argv[1] if len(sys.argv) > 1 else "table"]()
    
    