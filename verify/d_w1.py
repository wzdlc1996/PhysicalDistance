"""Step D: W1 for every density variant, exact LP on the torus grid (what the reply's table quotes).

    python verify/d_w1.py                 (about 6 min with POT, ~2 h with scipy's HiGHS)
    python verify/d_w1.py --backend highs

Rows: the erratum's own convention (parity blocks, projector per degenerate group at tol = 1e-9) and the
neighbouring choices -- tolerance, the committed einsum, and the np.linalg.eig route of the old scripts.
Densities are computed here, so nothing has to be shipped with the repository.
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib
import qkr_engine as Q
import transport as T

m, K = 30, 0.9


def densities():
    """(lam, momentum amplitudes of the corrected spectrum, authors' packets)"""
    lam, Z, Zmom, res, sector, method = Q.floquet_eigs(m, K, paper=True)
    return lam, Zmom, Q.gauss_packets(m, basis="momentum")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=("auto", "ot", "highs"))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--path", default=os.path.join(HERE, "w1"))
    a = ap.parse_args(argv)

    lam, Zmom, pk = densities()
    pd = {"tag": "density"}

    def d_engine(tol, form):
        return np.real(lib.closed(pk, lam, Zmom, tol, form)).reshape(-1, m, m).reshape(-1, m * m)

    def d_authors(tol, form):
        return np.real(lib.density(m, K, tol=tol, form=form, engine="authors"))

    print("m=%d K=%g: %d levels, %d packets" % (m, K, lam.size, pk.shape[0]))
    out = {}
    variants = [
        ("D1 engine tol=1e-9 fixed (erratum)", lambda: d_engine(1e-9, "fixed")),
        ("D2 engine tol=1e-6 fixed", lambda: d_engine(1e-6, "fixed")),
        ("D3 engine tol=0 fixed (exact average)", lambda: d_engine(0.0, "fixed")),
        ("D4 engine tol=1e-6 committed einsum", lambda: d_engine(1e-6, "buggy")),
        ("D5 np.linalg.eig tol=1e-6 fixed", lambda: d_authors(1e-6, "fixed")),
        ("D6 np.linalg.eig tol=1e-6 committed", lambda: d_authors(1e-6, "buggy")),
    ]
    for tag, f in variants:
        dens = f()
        tot = dens.sum(1)
        print("\n%s: total mass %.4f..%.4f%s" % (tag, tot.min(), tot.max(),
                                                 "" if tot.min() > 0.999 else "  (clipped and renormalised, as chaoIndic does)"))
        v, s = T.w1_tagged(dens, tag, m, backend=a.backend, workers=a.workers, path=a.path)
        s["mass_min"], s["mass_max"] = float(tot.min()), float(tot.max())
        out[tag] = s
        json.dump(out, open(os.path.join(HERE, "d_w1.json"), "w"), indent=1)
    print("\nwrote d_w1.json")
    return out


if __name__ == "__main__":
    main()
