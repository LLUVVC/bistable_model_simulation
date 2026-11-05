import os
import numpy as np
from scipy.signal import find_peaks
from scripts.analysis.cme2d_full_model import solve_cme_2d

def k_to_l(keq, l1m):
    k = np.array((0.15, 0.025, 5.75, 25.))
    return np.array((l1m*keq, l1m, k[0]/keq, k[1]/keq, k[2], k[3]))

Xmax, a, b, vol = 420, 10, 20, 8
keq_grid = np.geomspace(1e-5, 5e-2, 40)          # same point density as before, extended left
l1m_list = np.array([300, 1500, 7500, 37500, 150000])
data_file = "schloegl_grid_results.npz"

X0, XCAP = 420, 1600
shape = (len(l1m_list), len(keq_grid))
eig_shape = (len(l1m_list), len(keq_grid), 7)

if os.path.exists(data_file):
    d = np.load(data_file)
    tau2_grid, tau3_grid, eig_value_grid = d["tau2_grid"], d["tau3_grid"], d["eig_value"]
    px_grid, n_peaks, p_low = d["px_grid"], d["n_peaks"], d["p_low"]
    Xm_grid, bnd_x, bnd_y, max_imag = d["Xm_grid"], d["bnd_x"], d["bnd_y"], d["max_imag"]
else:
    tau2_grid = np.full(shape, np.nan); tau3_grid = np.full(shape, np.nan)
    eig_value_grid = np.full(eig_shape, np.nan)
    n_peaks = np.zeros(shape, dtype=int); p_low = np.full(shape, np.nan)
    bnd_x = np.full(shape, np.nan); bnd_y = np.full(shape, np.nan)
    max_imag = np.full(shape, np.nan); Xm_grid = np.zeros(shape, dtype=int)
    px_grid = np.full(shape + (XCAP + 1,), np.nan)      # padded with NaN beyond Xm

    for i, l1m in enumerate(l1m_list):
        for j, keq in enumerate(keq_grid):
            l = k_to_l(keq, l1m)
            Xm = X0
            while True:
                m = Xm**2 * l[0] / (vol * l[1])
                Ymax = int(np.ceil(m + 6*np.sqrt(m))) + 10
                px, P, t2, t3, eig_value, img = solve_cme_2d(l, a, b, vol, Xmax=Xm, Ymax=Ymax)
                bx = P[-3:, :].sum()
                if bx < 1e-6 or Xm >= XCAP:
                    break
                Xm = min(int(1.5 * Xm), XCAP)

            px = np.clip(px, 0, None)
            pk, _ = find_peaks(px, prominence=0.05*px.max())
            px_grid[i, j, :Xm + 1] = px
            Xm_grid[i, j] = Xm
            n_peaks[i, j] = len(pk)
            p_low[i, j] = px[:135].sum()
            bnd_x[i, j] = bx
            bnd_y[i, j] = P[:, -3:].sum()
            tau2_grid[i, j], tau3_grid[i, j], eig_value_grid[i, j], max_imag[i, j] = t2, t3, eig_value, img

        np.savez_compressed(data_file, keq_grid=keq_grid, l1m_list=l1m_list,
                            tau2_grid=tau2_grid, tau3_grid=tau3_grid, eig_value=eig_value_grid,
                            px_grid=px_grid, n_peaks=n_peaks, p_low=p_low,
                            Xm_grid=Xm_grid, bnd_x=bnd_x, bnd_y=bnd_y, max_imag=max_imag,
                            a=a, b=b, vol=vol)