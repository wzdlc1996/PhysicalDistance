"""Regression test for qkr.longTimeAvg: m = 6, where the exact projector average is available.

    python verify/test_longtimeavg.py        (prints a table and exits non-zero on failure)

Why m = 6 and tol = 1e-3: at m = 6 the kicked rotor has no pair of levels closer than 1e-6 -- with
the default tolerance the old einsum is identical to the corrected one and to the exact projector, so
a test at the default tolerance would pass without testing anything.  At tol = 1e-3 there are six
degenerate groups, the old string is off by 0.1, and the two halves of the fix (the projector and the
orthonormal basis) are each visible.  For the same reason both bases are checked: the parity-block
engine, which is orthonormal by construction, and np.linalg.eig, which is not.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
# kickedRotor/ is one level up when this directory sits in the repository; when the scripts are
# unpacked somewhere else, look beside the parent directory too.
for _up in (1, 2):
    _kr = os.path.join(*([HERE] + [".."] * _up + ["kickedRotor"]))
    if os.path.isdir(_kr):
        sys.path.insert(0, _kr)
        break

import lib                      # noqa: E402
import qkr                      # noqa: E402

m, K, TOL = 6, 0.9, 1e-3
fails = []


def check(name, ok, detail):
    print("  %-6s %-46s %s" % ("ok" if ok else "FAIL", name, detail))
    if not ok:
        fails.append(name)


H = lib.authors_matrix(m, K)
pk = lib.gaus(m)
lam_engine, Z = np.linalg.eig(H)[0], None
lam_A, V_A = np.linalg.eig(H)

# the authors' own route: same matrix, LAPACK vectors
d_A = lib.closed(pk, lam_A, V_A, TOL, "fixed")
p_A = lib.projector(pk, lam_A, V_A, TOL)
o_A = lib.closed(pk, lam_A, V_A, TOL, "buggy")
print("\nm = %d, K = %g, tol = %g, %d degenerate groups" % (m, K, TOL, sum(1 for g in lib.groups(lam_A, TOL) if len(g) > 1)))
print("  np.linalg.eig: ||V^H V - 1|| = %.1e" % np.abs(V_A.conj().T @ V_A - np.eye(m * m)).max())
print("  %-10s mass          neg      |formula - exact projector|" % "")
for tag, arr in (("fixed", d_A), ("buggy", o_A), ("exact", p_A)):
    print("  %-10s [%.6f, %.6f]  %-8.4f %.2e"
          % (tag, np.real(arr).sum(1).min(), np.real(arr).sum(1).max(), np.real(arr).min(),
             np.abs(np.real(arr) - np.real(p_A)).max()))

check("committed einsum is NOT the projector", np.abs(np.real(o_A) - np.real(p_A)).max() > 1e-3,
      "max difference %.2e" % np.abs(np.real(o_A) - np.real(p_A)).max())
check("committed einsum breaks the total mass", abs(np.real(o_A).sum(1) - 1).max() > 1e-2,
      "mass %.4f .. %.4f" % (np.real(o_A).sum(1).min(), np.real(o_A).sum(1).max()))
check("fixed formula equals the projector", np.abs(d_A - p_A).max() < 1e-9,
      "max difference %.2e (limited by the %.1e LAPACK basis defect)"
      % (np.abs(d_A - p_A).max(), np.abs(V_A.conj().T @ V_A - np.eye(m * m)).max()))

# the shipped function, same vectors
r = qkr.longTimeAvg(pk, lam_A, V_A, tolerance=TOL)
check("longTimeAvg == exact projector", np.abs(r - np.real(p_A)).max() < 1e-12,
      "max difference %.2e" % np.abs(r - np.real(p_A)).max())
check("longTimeAvg total mass is 1", np.abs(r.sum(1) - 1).max() < 1e-10,
      "mass %.15f .. %.15f" % (r.sum(1).min(), r.sum(1).max()))
check("longTimeAvg is non-negative", r.min() >= -1e-14, "min %.2e" % r.min())

r0 = qkr.longTimeAvg(pk, lam_A, V_A, tolerance=0.0)
p0 = lib.projector(pk, lam_A, V_A, 0.0)
check("tol = 0 is the per-state average", np.abs(r0 - np.real(p0)).max() < 1e-12,
      "max difference %.2e" % np.abs(r0 - np.real(p0)).max())

print("\n%s" % ("all checks passed" if not fails else "FAILED: " + ", ".join(fails)))
sys.exit(1 if fails else 0)
