"""Step A: the structure of the corrected spectrum, which is what makes the averaging convention matter.

    python verify/a_setup.py           (about 20 s)

Checks, at m = 30, K = 0.9:
  * the committed truncation is not unitary (l = -1 missing), the corrected one is;
  * how many pairs of levels satisfy the code's degeneracy test, and how close they are;
  * that every such pair is a pair of opposite parity under n -> -n (a doublet of the time-reversal
    symmetry of the kicked rotor, not an accident of one eigenvalue);
  * how far np.linalg.eig is from an orthonormal basis, against the parity-block engine.
No data files are needed: everything is recomputed.
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib
import qkr_engine as Q

m, K = 30, 0.9
N = m * m


def pairs(lam, tol):
    """the code's own relation, as pairs (i < j, chord distance)"""
    c = lam / np.abs(lam)
    i, j = np.triu_indices(c.size, 1)
    d = np.abs(c[i] * np.conj(c[j]) - 1)
    keep = d <= tol
    return list(zip(i[keep], j[keep], d[keep]))


def parity(v):
    """overlap of v with the even and the odd subspace of n -> -n (mod N), i.e. p -> -p.  A Floquet vector
    of the kicked rotor is even or odd under this, so min of the two is 0 to rounding (7.8e-15 here)."""
    r = v[(N - np.arange(N)) % N]
    return np.linalg.norm(0.5 * (v + r)), np.linalg.norm(0.5 * (v - r))


out = {}

H_old = lib.authors_matrix(m, K, lmax=0)
H_new = lib.authors_matrix(m, K)
for tag, H in (("committed (l = 0)", H_old), ("corrected (l = -1..1)", H_new)):
    lam = np.linalg.eigvals(H)
    out[tag] = dict(unitarity=float(np.abs(H.conj().T @ H - np.eye(N)).max()),
                    off_circle=int(np.sum(np.abs(np.abs(lam) - 1) > 1e-8)),
                    min_abs_eig=float(np.abs(lam).min()))
    print("%-22s ||H^H H - 1|| = %.3e   eigenvalues off the unit circle: %3d   min |lam| = %.3e"
          % (tag, out[tag]["unitarity"], out[tag]["off_circle"], out[tag]["min_abs_eig"]))

lam, Z, Zmom, res, sector, method = Q.floquet_eigs(m, K, paper=True)
lamA, VA = np.linalg.eig(H_new)
print("\neigenbasis: %s,  ||Z^H Z - 1|| = %.3e" % (method, Q.orthonormality_defect(Zmom)))
print("             np.linalg.eig, ||V^H V - 1|| = %.3e" % np.abs(VA.conj().T @ VA - np.eye(N)).max())
out["defect_engine"] = float(Q.orthonormality_defect(Zmom))
out["defect_lapack"] = float(np.abs(VA.conj().T @ VA - np.eye(N)).max())

print("\ndegenerate pairs, |lam_i conj(lam_j) - 1| <= tol")
print("  %-8s %6s %8s %8s %8s   %s" % ("tol", "pairs", "<1e-13", "<1e-9", "groups", "opposite parity"))
for tol in (1e-13, 1e-11, 1e-9, 1e-6, 1e-5, 1e-4):
    P = pairs(lam, tol)
    d = np.array([p[2] for p in P]) if P else np.array([0.0])
    gl = lib.groups(lam, tol)
    bad = 0
    for (i, j, _) in P:
        p_, m_ = parity(Zmom[:, i])
        q_, n_ = parity(Zmom[:, j])
        bad += int((p_ < m_) == (q_ < n_))          # both even or both odd -> not a parity pair
    tag = "tol=%g" % tol
    out[tag] = dict(n_pairs=len(P), n_below_1e13=int(np.sum(d < 1e-13)),
                    n_below_1e9=int(np.sum(d < 1e-9)), n_groups_over_1=sum(1 for g in gl if len(g) > 1),
                    not_opposite=bad, max_chord=float(d.max()) if len(P) else 0.0)
    print("  %-8g %6d %8d %8d %8d   %d of %d are NOT opposite"
          % (tol, len(P), out[tag]["n_below_1e13"], out[tag]["n_below_1e9"],
             out[tag]["n_groups_over_1"], bad, len(P)))

print("\nThe 114 pairs below 1e-13 cannot be told apart in double precision: only rounding decides which")
print("linear combinations np.linalg.eig returns for them, and the old einsum summed |V_ij|^2 instead of")
print("the projector, so the old result was decided by that rounding. The tolerance has no natural")
print("stopping point either (114 pairs at 1e-13, 155 at 1e-9, 186 at 1e-6, and 220 pairs in 205")
print("groups at 1e-4), which is why the averaging convention has to be quoted with the number (see")
print("verify/g_gap.py).")

json.dump(out, open(os.path.join(HERE, "a_setup.json"), "w"), indent=1)
print("\nwrote a_setup.json")
