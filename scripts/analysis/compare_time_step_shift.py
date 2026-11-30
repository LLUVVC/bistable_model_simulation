"""
compare_time_step_shift.py
==========================
Is the time-step shift of the achieved rates explained by P/tau alone?

For each of the six cases (a)-(f):
  1. target      : the macroscopic rate we ask for (l1+, l2+, l2-)
  2. kappa       : microscopic rate from the continuous relation at this D
  3. P/tau       : reaction probability per step divided by tau
                   (what the simulation "really" uses instead of kappa)
  4. P/tau only  : continuous relation evaluated with kappa -> P/tau
                   (prediction if P/tau were the only effect of the time step)
  5. solver      : achieved rate from the discrete solver (discrete_rates.py),
                   large truncation radius S so that the box effect is negligible
                   -> time-step effect only
  6. solver, box : same solver at S = S_BOX = 7.05 (the periodic box L = 2 used in
                   the simulations) -> time step + box = what the simulation achieves
  7. box effect  : dev(solver, box) - dev(solver)
If column 4 and column 5 differ, the time step changes more than P/tau.

Run from the project root, next to discrete_rates.py:
    python compare_time_step_shift.py            # S = 640
    python compare_time_step_shift.py 160        # other S
Writes time_step_shift.csv and prints the table.
"""
import sys
import numpy as np
import pandas as pd
import scripts.analysis.discrete_rates as d

RHO = d.RHO
S_BOX = 7.05      # truncated sphere matched to the periodic box L = 2 (S = L/(xi*sigma))
XI = 2.837297

def box_eff(lp, lm, D, L=2.):
    fac = XI/(4*np.pi*L)
    if lm==0:
        # dimerization step
        ell_lp = lp/(1-fac*lp/D)
        return ell_lp
    else:
        # catalytic. suppose D1=D2.
        denom = 1 - fac*(lp+lm)/(2*D) # relative D
        return lp/denom, lm/denom

def ell_cont(kp, km, D):
    """Continuous relation, relative diffusivity 2D.
    Returns (l1+ for kappa=kp as dimerization, l2+ and l2- for the catalytic pair kp, km)."""
    Drel = 2 * D
    def core(k):
        a = np.sqrt(k / Drel)
        return 4 * np.pi * Drel * (RHO - np.tanh(a * RHO) / a)     # Smoluchowski-Collins-Kimball type
    return core(kp), core(kp + km) * kp / (kp + km), core(kp + km) * km / (kp + km)


def dimer(k, D):
    return 0.5 * ell_cont(k, 0.0, D)[0]          # factor 1/2 for identical particles


def catalytic(kp, km, D):
    _, lp, lm = ell_cont(kp, km, D)
    return lp, lm


def pct(x, ref):
    return 100.0 * (x / ref - 1.0)


def main(S=640.0):
    rows = []
    for lab, (D, tau) in d.CASES.items():
        kap = d.kappas_from_targets(D)
        k1, kp, km = kap[0], kap[2], kap[3]
        gamma = np.sqrt(4 * D * tau) / RHO

        # check: continuous relation with kappa gives back the targets
        assert abs(dimer(k1, D) / d.LS[0] - 1) < 1e-6
        lp0, lm0 = catalytic(kp, km, D)
        assert abs(lp0 / d.LS[2] - 1) < 1e-6 and abs(lm0 / d.LS[3] - 1) < 1e-6

        # P/tau, same probabilities as in the solver (model "full")
        P1_t = (1 - np.exp(-k1 * tau)) / tau
        ks = kp + km
        Pp_t = kp / ks * (1 - np.exp(-ks * tau)) / tau
        Pm_t = km / ks * (1 - np.exp(-ks * tau)) / tau

        '''
        if we consider the only effect introduced by the discrete solver is the P/tau one
        '''
        only1 = dimer(P1_t, D) 
        onlyp, onlym = catalytic(Pp_t, Pm_t, D)

        s1, sp, sm = d.achieved_rates(D, tau, S=S)
        b1, bp, bm = d.achieved_rates(D, tau, S=S_BOX)

        fnp1 = box_eff(d.LS[0], 0, D)
        fnp2p, fnp2m = box_eff(d.LS[2], d.LS[3], D)

        for name, tgt, k, pt, only, sol, box, fnp in (
                ("l1+", d.LS[0], k1, P1_t, only1, s1, b1, fnp1),
                ("l2+", d.LS[2], kp, Pp_t, onlyp, sp, bp, fnp2p),
                ("l2-", d.LS[3], km, Pm_t, onlym, sm, bm, fnp2m)):
            rows.append({
                "case": lab, "D": D, "tau": tau, "gamma": round(gamma, 4), "rate": name,
                "target": tgt,
                "kappa": k, "P/tau": pt, "P/tau vs kappa(%)": pct(pt, k),
                "l(P/tau only)": only, "dev P/tau only(%)": pct(only, tgt),
                "l(solver)": sol, "dev solver(%)": pct(sol, tgt),
                "solver/(P/tau)-only shift": pct(sol, tgt) / pct(only, tgt),
                "l(solver, box)": box, "dev solver, box(%)": pct(box, tgt),
                "box effect(%)": pct(box, tgt) - pct(sol, tgt),
                "l(fnp)": fnp, "fnp, box(%)": pct(fnp, tgt)
            })
    df = pd.DataFrame(rows)
    df.to_csv("time_step_shift.csv", index=False)

    pd.set_option("display.width", 150, "display.max_columns", 40)
    fmt = {"tau": "{:.2g}".format, "target": "{:.3g}".format, "kappa": "{:.6g}".format, 
           "P/tau": "{:.6g}".format, "l (P/tau only)": "{:.6g}".format, "l (solver)": "{:.6g}".format,
           "P/tau vs kappa (%)": "{:+.4f}".format, "dev P/tau only (%)": "{:+.4f}".format,
           "dev solver (%)": "{:+.4f}".format, "solver / P/tau-only shift": "{:.3f}".format,
           "l (solver, box)": "{:.6g}".format, "dev solver, box (%)": "{:+.4f}".format,
           "box effect (%)": "{:+.4f}".format, "l(fnp)":"{:.4f}".format, "fnp, box(%)":"{:+.4f}".format}
    print(f"Achieved rates: time step only (S = {S:g}) and time step + box (S = {S_BOX})\n")
    for name in ("l1+", "l2+", "l2-"):
        print(f"--- {name} ---")
        print(df[df.rate == name].drop(columns="D").to_string(index=False, formatters=fmt))
        # print(df[df.rate == name].drop(columns="rate").to_string(index=False, formatters=fmt))
        print()
    print("dev = deviation from target. 'solver / P/tau-only shift' = 1 would mean P/tau explains everything.")
    print(f"'solver' = S={S:g} (time step only); 'solver, box' = S={S_BOX} (time step + box, as in the simulations).")
    print("Saved: time_step_shift.csv")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 960.0) # 640.0 # 160.0
