"""Step G: how the W1 statistics move with the degeneracy tolerance.

    python verify/g_gap.py [--backend auto|ot|highs]

For each tolerance: the number of multiply degenerate groups, the largest within-group chord, the total
mass per packet (must be 1 for the corrected formula), and the W1 statistics.  The tolerance has no
natural stopping point -- 186 pairs at 1e-6, 187 at 1e-5, 332 at 1e-4 -- so both ends of the tolerance
range are shown together with the exact average (tol = 0, parity sectors kept separate).
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib
import qkr_engine as Q
import transport as T

m, K = 30, 0.9


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=("auto", "ot", "highs"))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--path", default=os.path.join(HERE, "w1"))
    ap.add_argument("--tols", default="0,1e-13,1e-11,1e-9,1e-8,1e-6,1e-5,1e-4")
    a = ap.parse_args(argv)

    lam, Z, Zmom, res, sector, method = Q.floquet_eigs(m, K, paper=True)
    pk = Q.gauss_packets(m, basis="momentum")
    out = {}
    print("m=%d K=%g: %d levels, ||Zmom^H Zmom - 1|| = %.1e" % (m, K, lam.size, Q.orthonormality_defect(Zmom)))
    for tol in [float(t) for t in a.tols.split(",")]:
        gl = Q.degenerate_groups(lam, tol)
        multi = [g for g in gl if len(g) > 1]
        chord = lib.cluster_chord(lam, gl, tol)
        dens = Q.long_time_density(lam, Zmom, pk, tol=tol, m=m)
        tot = dens.sum(1)
        v, s = T.w1_tagged(dens, "G tol=%g" % tol, m, backend=a.backend, workers=a.workers, path=a.path)
        s.update(tol=tol, n_groups=len(gl), n_multi=len(multi),
                 largest_group=max((len(g) for g in gl), default=0),
                 max_intra_group_chord=chord, mass_min=float(tot.min()), mass_max=float(tot.max()))
        print("  tol=%-7g groups>1 %3d  largest %d  chord %.1e  mass [%.6f, %.6f]"
              % (tol, len(multi), s["largest_group"], chord, tot.min(), tot.max()), flush=True)
        out["tol=%g" % tol] = s
        json.dump(out, open(os.path.join(HERE, "g_gap.json"), "w"), indent=1)
    print("\nwrote g_gap.json")
    return out


if __name__ == "__main__":
    main()
