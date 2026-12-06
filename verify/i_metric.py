"""Step I: does the ground cost, given the SAME corrected density, change Fig. 5(b)?

Density = the erratum's long-time average (parity blocks, orthonormal basis, one projector per
degenerate group, groups merged at tol = 1e-9).

  M1 code disMat   populations over the N momentum eigenstates, cost = the m x m torus distance of
                   kickedRotorStatXP.disMat (momentum index n -> (n // m, n % m) * 2 pi / m)
  M2 p-line        same populations, cost = hbar * torus distance on the momentum line (maximum pi)
  M3 p-cells       populations summed over each 2 pi/m momentum cell (m values), ring metric
  M4 Planck cells  populations of the Planck cells (|X, P> of Sec. V A), cost = the same disMat

    python verify/i_metric.py [--backend auto|ot|highs]
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib
import qkr_engine as Q
import transport as T

M, K = 30, 0.9
N = M * M
hbar = 2.0 * np.pi / N
dm = 2.0 * np.pi / M
TOL = 1e-9


def densities():
    lam, Z, Zmom, res, sector, method = Q.floquet_eigs(M, K, paper=True)
    pk_mom = Q.gauss_packets(M, basis="momentum")
    m1 = Q.long_time_density(lam, Zmom, pk_mom, tol=TOL, m=M)      # momentum states, folded grid
    m4 = Q.planck_cell_density(lam, Zmom, pk_mom, tol=TOL, m=M)    # Planck cells (Wannier), same metric
    m1 = np.maximum(m1, 0.0)
    m4 = np.maximum(m4, 0.0)
    m1 /= m1.sum(1, keepdims=True)
    m4 /= m4.sum(1, keepdims=True)
    return m1, m4, lam


def line_metric(n):
    """1-D torus distance between momentum indices, scaled by hbar (maximum pi)"""
    d = np.abs(np.subtract.outer(n, n))
    return hbar * np.minimum(d, N - d)


def ring_metric(k):
    d = np.abs(np.subtract.outer(k, k))
    return dm * np.minimum(d, M - d)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=("auto", "ot", "highs"))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--path", default="w1")
    a = ap.parse_args(argv)

    D2 = T.torus_dmat(M)
    D1 = line_metric(np.arange(N))
    m1, m4, lam = densities()
    m3 = m1.reshape(m1.shape[0], M, M).sum(2)
    Dc = ring_metric(np.arange(M))
    print("density: momentum [%.4f, %.4f] median %.4f ; Planck cells [%.4f, %.4f] median %.4f"
          % (m1.min(), m1.max(), np.median(m1), m4.min(), m4.max(), np.median(m4)))

    out = {}
    for tag, dens, D in (("M1 code disMat on momentum states", m1, D2),
                         ("M2 p-line metric same states", m1, D1),
                         ("M3 30 momentum cells ring", m3, Dc),
                         ("M4 Planck cells disMat", m4, D2)):
        size = int(round(np.sqrt(D.shape[0])))          # m of the lattice that D describes
        v = T.w1_all(dens, size, workers=a.workers, backend=a.backend, D=D)
        s = dict(min=float(v.min()), median=float(np.median(v)), mean=float(v.mean()), max=float(v.max()))
        s["v"] = v
        print("%-34s [%.4f, %.4f]  median %.4f  mean %.4f"
              % (tag, s["min"], s["max"], s["median"], s["mean"]), flush=True)
        out[tag] = s
        np.save(os.path.join(a.path, tag.split()[0] + ".npy"), v)

    ref = out["M1 code disMat on momentum states"]["v"]
    for tag, s in out.items():
        r = np.corrcoef(np.argsort(np.argsort(ref)), np.argsort(np.argsort(s.pop("v"))))[0, 1]
        s["rank_corr_with_M1"] = float(r)
        print("  %-34s rank correlation with M1: %.3f" % (tag, r))
    json.dump(out, open(os.path.join(HERE, "i_metric.json"), "w"), indent=1)
    print("wrote i_metric.json")
    return out


if __name__ == "__main__":
    main()
