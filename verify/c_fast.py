"""Step C: the formulas themselves -- literal einsum, closed form, exact projector.

    python verify/c_fast.py            (about 90 s)

Part 1 checks the two einsum strings against a brute-force loop and against the closed forms on a
random 5 x 5 unitary with a planted degeneracy, and against the exact projector average.
Part 2 applies them to m = 30, K = 0.9: what the committed string does to the distribution (total mass,
negative entries, imaginary part), and how the corrected one behaves as the tolerance moves.
"""
import json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib
import qkr_engine as Q

out = {}

# ------------------------------------------------------------------ part 1: ground truth on N = 5
rng = np.random.default_rng(0)
N, P = 5, 3
V5 = np.linalg.qr(rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N)))[0]
psi5 = rng.normal(size=(P, N)) + 1j * rng.normal(size=(P, N))
psi5 = psi5 / np.linalg.norm(psi5, axis=1, keepdims=True)
lam5 = np.exp(1j * rng.uniform(0, 2 * np.pi, N))
lam5[1] = lam5[0]


def brute(form):
    gl = lib.groups(lam5, 1e-6)
    psiE = np.conj(V5.T) @ psi5.T                       # (N, P)
    res = np.zeros((P, N), dtype=complex)
    for a in range(P):
        for g in gl:
            for i in range(N):
                if form == "fixed":
                    res[a, i] += abs(sum(V5[i, j] * psiE[j, a] for j in g)) ** 2
                else:
                    res[a, i] += sum(abs(V5[i, j]) ** 2 * sum(psiE[k, a] for k in g) * np.conj(psiE[j, a])
                                     for j in g)
    return res


print("random 5x5 unitary, one planted degenerate pair")
for form in ("buggy", "fixed"):
    lit = lib.literal(psi5, lam5, V5, 1e-6, form)
    clo = lib.closed(psi5, lam5, V5, 1e-6, form)
    bf = brute(form)
    print("  %-5s literal vs brute %.1e ; closed vs brute %.1e"
          % (form, np.abs(lit - bf).max(), np.abs(clo - bf).max()))
fx = lib.closed(psi5, lam5, V5, 1e-6, "fixed")
bg = lib.closed(psi5, lam5, V5, 1e-6, "buggy")
pr = lib.projector(psi5, lam5, V5, 1e-6)
print("  fixed vs exact projector: %.1e ;  buggy vs exact projector: %.1e" % (np.abs(fx - pr).max(),
                                                                             np.abs(bg - pr).max()))
print("  total mass: fixed %.15f..%.15f ; buggy %.6f..%.6f"
      % (np.real(fx).sum(1).min(), np.real(fx).sum(1).max(), np.real(bg).sum(1).min(), np.real(bg).sum(1).max()))
out["ground_truth"] = {"fixed_vs_projector": float(np.abs(fx - pr).max()),
                       "buggy_vs_projector": float(np.abs(bg - pr).max())}

# ------------------------------------------------------------------------------ part 2: m = 30
m, K = 30, 0.9
print("\nm = %d, K = %g" % (m, K))
H_old = lib.authors_matrix(m, K, lmax=0)
H_new = lib.authors_matrix(m, K)
print("  ||H^H H - 1||: committed truncation %.3f ; corrected %.1e"
      % (np.abs(H_old.conj().T @ H_old - np.eye(m * m)).max(), np.abs(H_new.conj().T @ H_new - np.eye(m * m)).max()))

lam, Z, Zmom, res, sector, method = Q.floquet_eigs(m, K, paper=True)
pk = Q.gauss_packets(m, basis="momentum")
print("  %s: ||Zmom^H Zmom - 1|| = %.1e" % (method, Q.orthonormality_defect(Zmom)))

# the other basis in play: np.linalg.eig on the authors' matrix, exactly as the committed scripts do it
lamA, VA = np.linalg.eig(H_new)
print("  np.linalg.eig: ||V^H V - 1|| = %.1e" % np.abs(VA.conj().T @ VA - np.eye(m * m)).max())

for basis, (lam, V) in (("B engine", (lam, Zmom)), ("A np.linalg.eig", (lamA, VA))):
    tols = (0.0, 1e-13, 1e-9, 1e-6, 1e-5, 1e-4) if basis.startswith("B") else (1e-9, 1e-6)
    for tol in tols:
        gl = lib.groups(lam, tol)
        n_multi = sum(1 for g in gl if len(g) > 1)
        d = {}
        for form in ("fixed", "buggy"):
            r = lib.closed(pk, lam, V, tol, form)
            d[form] = lib.report(r, "%s/%s/tol=%g" % (basis[0], form, tol))
            d[form]["n_multi"] = n_multi
            d[form]["max_intra_group_chord"] = lib.cluster_chord(lam, gl, tol)
        print("  %-16s tol=%-7g groups>1 %3d | fixed mass [%.6f, %.6f] | committed mass [%.3f, %.3f] "
              "neg %4.1f%% max|Im| %.1e"
              % (basis, tol, n_multi, d["fixed"]["mass_min"], d["fixed"]["mass_max"],
                 d["buggy"]["mass_min"], d["buggy"]["mass_max"],
                 100 * d["buggy"]["neg_frac"], d["buggy"]["imag_max"]), flush=True)
        out["%s/tol=%g" % (basis, tol)] = d

json.dump(out, open(os.path.join(HERE, "c_fast.json"), "w"), indent=1)
print("\nwrote c_fast.json")
