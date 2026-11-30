"""Exact stationary distribution of the full well-mixed model (X, X2) from the 2D CME.

Reactions (counts; A = a*V, B = b*V are buffered):
  2X -> X2        l1p/V * X(X-1)
  X2 -> 2X        l1m * X2
  X2 + A -> X2+X  l2p * a * X2
  X2 + X -> X2+A  l2m/V * X2 * X
  B -> X          l3p * b * V
  X -> B          l3m * X
Truncated state space X in [0, Xmax], X2 in [0, Ymax]; moves leaving it are dropped.
Check that the returned P is ~0 at the boundary, otherwise enlarge Xmax / Ymax.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from scipy.sparse.linalg import eigs


def solve_cme_2d(l, a, b, V, Xmax, Ymax):
    """
    Xmax= M_max (X), Ymax=N_max (X_2)
    
    The matrix is of the form idx-(target, source)
    """
    l1p, l1m, l2p, l2m, l3p, l3m = l
    nx, ny = int(Xmax + 1), int(Ymax + 1) 
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    idx = lambda x, y: x * ny + y # idx corresponds to s.
    rows, cols, vals = [], [], []

    def add(rate, dx, dy):
        x2, y2 = X + dx, Y + dy ### new state
        ### find the nonzero entry (rate>0) that is valid (inside the domain)
        ok = (rate > 0) & (x2 >= 0) & (x2 <= Xmax) & (y2 >= 0) & (y2 <= Ymax)
        ### i: current state; j: the neighbouring target state; rate: rate values in nonzero entries
        ### i and j are flattend states ids (s)
        i, j, r = idx(X[ok], Y[ok]), idx(x2[ok], y2[ok]), rate[ok]
        ### from the column i {source, the cols.extend([i,_])} to row j {target, the rows.extend([j,_])},
        ### the rate value is +r: flowing from source to target
        ### from the column i {source, the cols.extend([_,i])} to row i {target, the rows.extend([_,i])},
        ### the rate value is -r: flowing out from the target
        rows.extend([j, i]); cols.extend([i, i]); vals.extend([r, -r])   # transposed generator Q^T

    add(l1p / V * X * (X - 1.0), -2, 1)
    add(l1m * Y * 1.0, 2, -1)
    add(l2p * a * Y * 1.0, 1, 0)
    add(l2m / V * Y * X * 1.0, -1, 0)
    add(np.full(X.shape, l3p * b * V), 1, 0)
    add(l3m * X * 1.0, -1, 0)

    n = int(nx * ny)
    QT = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tolil()
    Q = QT.tocsc().copy()
    QT = QT.tolil()

    # replace one equation by normalization sum(P) = 1
    QT[0, :] = 1.0                  
    rhs = np.zeros(n); rhs[0] = 1.0

    P = spl.spsolve(QT.tocsc(), rhs).reshape(nx, ny)
    PX = P.sum(axis=1)
    print(f'The minimum 2D-CME solver entry is {PX.min()}.')                 # keep this: shows the size of the numerical noise
    if abs(PX.min())<10**(-14):
        PX = np.clip(PX, 0.0, None)
        PX /= PX.sum()                  # changes the total by ~1e-16, i.e. nothing

    vals, vecs = eigs(Q, k=8, sigma=1e-3, which='LM')

    # vals = eigs(Q, k=8, sigma=1e-3, which='LM', return_eigenvectors=False)
    o = np.argsort(-vals.real)
    vals, vecs = vals[o], vecs[:, o]
    stat, rest = vals[0], vals[1:]
    rest = rest[np.argsort(-rest.real)]
    if abs(stat) > 1e-4 * abs(rest[0].real):
        print("warning: stationary eigenvalue not negligible vs lambda_2 -> tau2 may be inaccurate:", stat, rest[0])
    # nz = vals[np.abs(vals) > 1e-8]          # drop the stationary eigenvalue # the threshold is too small for some extreme cases
    tau = 1.0 / np.abs(rest.real)

    tau2 = tau[0]              # slowest non-zero mode
    tau3 = tau[1]
    max_imag = np.max(np.abs(vals.imag))
    
    marg = np.array([vecs[:, j].real.reshape(nx, ny).sum(axis=1) for j in range(1, 5)])   # modes 2..5
    net   = np.abs(marg[:, :135].sum(axis=1)) / np.abs(marg).sum(axis=1)   # net probability moved into the low state
    f_low = (marg[:, :135]**2).sum(axis=1) / (marg**2).sum(axis=1)         # share of squared amplitude at X < 135

    print(" P(X<135) =", PX[:135].sum())
    print(" boundary mass:", P[-1, :].sum(), P[:, -1].sum())
    return PX, P, tau2, tau3, rest, max_imag, net, f_low, vecs         # marginal P(X = x), joint P(X, X2)

if __name__ == "__main__":
    a, b, V = 10.0, 20.0, 8.0
    l = (37.5, 1500, 6, 1, 5.75, 25)    # K_eq = 0.025
    # PX, P, _, _ = solve_cme_2d(l, a, b, V, 420, 400)
    # print("P(X<150) =", PX[:135].sum(), " boundary mass:", P[-1, :].sum(), P[:, -1].sum())

