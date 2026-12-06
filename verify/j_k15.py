"""Step J: the einsum defect is independent of K -- what does it do at K = 1.5, where the truncation was
already correct (Fig. 5(d))?

    python verify/j_k15.py [--backend auto|ot|highs]

Same corrected operator (l = -1..1), same packets, tol = 1e-6, only the averaging formula differs.
"""
import argparse, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib
import qkr_engine as Q
import transport as T

m, K = 30, 1.5


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="auto", choices=("auto", "ot", "highs"))
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--path", default=os.path.join(HERE, "w1"))
    a = ap.parse_args(argv)

    lam, Z, Zmom, res, sector, method = Q.floquet_eigs(m, K, paper=True)
    pk = Q.gauss_packets(m, basis="momentum")
    print("m=%d K=%g: %d levels (%s), ||Zmom^H Zmom - 1|| = %.1e"
          % (m, K, lam.size, method, Q.orthonormality_defect(Zmom)))
    out = {}
    for form, tag in (("fixed", "J1 K=1.5 corrected formula tol=1e-6"),
                      ("buggy", "J2 K=1.5 committed einsum tol=1e-6")):
        r = lib.closed(pk, lam, Zmom, 1e-6, form)
        d = lib.report(r, tag)
        print("  %-38s mass [%.4f, %.4f]  neg %4.1f%%  max|Im| %.1e  (clipped + renormalised as chaoIndic)"
              % (tag, d["mass_min"], d["mass_max"], 100 * d["neg_frac"], d["imag_max"]))
        v, s = T.w1_tagged(np.maximum(np.real(r), 0.0), tag, m, backend=a.backend, workers=a.workers, path=a.path)
        s.update(d)
        out[tag] = s
        json.dump(out, open(os.path.join(HERE, "j_k15.json"), "w"), indent=1)
        print("  %-38s [%.4f, %.4f] median %.4f" % (tag, v.min(), v.max(), np.median(v)), flush=True)
    print("\nwrote j_k15.json")
    return out


if __name__ == "__main__":
    main()
