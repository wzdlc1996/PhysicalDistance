"""Rotation invariance inside a degenerate group, and the dependence on the BLAS thread count.

Two claims of the reply (item 2) are checked here, both without a transport:

  (a) the average of a degenerate group is basis independent only when it is written as the projector.
      Rotating the (orthonormal) eigenvectors inside a group leaves the true average alone but moves the
      committed einsum, because |V_ij|^2 is not invariant.
  (b) the eigenvalues of the Floquet operator are a deterministic function of the matrix; only the
      *vectors* inside the 114 doublets that are degenerate to rounding can move with the summation
      order.  Here: does the thread count change the grouping, and by how much does it move a cell?

Usage:  python verify/l_robust.py            (about 3 minutes; (b) runs two eigensolves)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
import qkr_engine as Q

M, K, TOL = 30, 0.9, 1e-6        # 1e-6: the 186 pairs the reply quotes


def setup():
    lam, Z, Zmom, res, sector, method = Q.floquet_eigs(M, K, paper=True)
    return lam, Zmom, Q.gauss_packets(M, basis="momentum")


def rotation(a):
    """worst per-cell change of each formula when a random unitary is applied inside one group at a
    time, and when every group is rotated at once.

    Only the contribution of the group under rotation is recomputed (the rest of the sum is untouched),
    which is what makes 186 rotations cheap: for the committed form the group contributes
    |V[:,g]|^2 (s conj(psiE[g])) with s the group sum of psiE, and rotating the group replaces V[:,g]
    by V[:,g] q and psiE[g] by q^H psiE[g]."""
    lam, V, pk = setup()
    groups = [g for g in Q.degenerate_groups(lam, TOL) if len(g) > 1]
    psiE = np.conj(V.T) @ pk.T

    def contrib(Vg, s, psiEg, form):
        if form == "fixed":
            B = Vg @ psiEg
            return B.conj() * B
        return (np.abs(Vg) ** 2) @ (s * np.conj(psiEg))

    base = {g[0]: {f: contrib(V[:, g], psiE[g].sum(0), psiE[g], f) for f in ("fixed", "buggy")}
            for g in groups}
    # the total of each form, to check the rotation is a symmetry of the sum and not only of one term
    tot = {f: sum(base[g[0]][f] for g in groups) for f in ("fixed", "buggy")}

    worst_one = {"fixed": 0.0, "buggy": 0.0}
    rng = np.random.default_rng(12345)
    per_group = []
    for g in groups:
        q, _ = np.linalg.qr(rng.normal(size=(len(g), len(g))) + 1j * rng.normal(size=(len(g), len(g))))
        psiEg2 = q.conj().T @ psiE[g]
        s2 = psiEg2.sum(0)
        for f in ("fixed", "buggy"):
            d = float(np.abs(contrib(V[:, g] @ q, s2, psiEg2, f) - base[g[0]][f]).max())
            worst_one[f] = max(worst_one[f], d)
            if f == "buggy":
                per_group.append(d)

    # every group rotated at once: the average must survive all of them
    W = V.copy()
    for g in groups:
        q, _ = np.linalg.qr(rng.normal(size=(len(g), len(g))) + 1j * rng.normal(size=(len(g), len(g))))
        W[:, g] = W[:, g] @ q
    worst_all = {f: float(np.abs(lib.closed(pk, lam, W, TOL, f) - lib.closed(pk, lam, V, TOL, f)).max())
                 for f in ("fixed", "buggy")}
    print("  %d groups rotated (one at a time, random unitaries)" % len(groups))
    print("  worst change of a cell     fixed %8.2e   buggy %8.2e" % (worst_one["fixed"], worst_one["buggy"]))
    print("  median / 90th pct, buggy   %8.2e   %8.2e"
          % (np.median(per_group), np.quantile(per_group, 0.9)))
    print("  all groups at once         fixed %8.2e   buggy %8.2e" % (worst_all["fixed"], worst_all["buggy"]))
    return {"groups": len(groups), "one_at_a_time": worst_one, "all_at_once": worst_all,
            "buggy_median": float(np.median(per_group)), "buggy_p90": float(np.quantile(per_group, 0.9))}


CHILD = r"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.environ["VERIFY_DIR"])
import lib, qkr_engine as Q
lam, Z, Zmom, res, sector, method = Q.floquet_eigs(30, 0.9, paper=True)
pk = Q.gauss_packets(30, basis="momentum")
out = {"ngroups": {t: len(Q.degenerate_groups(lam, t)) for t in (1e-9, 1e-6)}}
for f in ("fixed", "buggy"):
    np.save(os.path.join(os.environ["OUT"], "th_%s.npy" % f), lib.closed(pk, lam, Zmom, 1e-9, f))
np.save(os.path.join(os.environ["OUT"], "th_eigs.npy"), lam)
json.dump(out, open(os.path.join(os.environ["OUT"], "th_meta.json"), "w"))
"""


def threads(workers):
    """run the same eigensolve with one BLAS thread and with `workers`, compare"""
    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "th")
    os.makedirs(out, exist_ok=True)
    runs = {}
    for name, n in (("1", 1), (str(workers), workers)):
        env = dict(os.environ, VERIFY_DIR=here, OUT=out,
                   OMP_NUM_THREADS=str(n), OPENBLAS_NUM_THREADS=str(n),
                   MKL_NUM_THREADS=str(n), NUMEXPR_NUM_THREADS=str(n), VECLIB_MAXIMUM_THREADS=str(n))
        subprocess.run([sys.executable, "-c", CHILD], env=env, check=True,
                       stdout=subprocess.DEVNULL)
        runs[name] = {f: np.load(os.path.join(out, "th_%s.npy" % f)) for f in ("fixed", "buggy")}
        runs[name]["eigs"] = np.load(os.path.join(out, "th_eigs.npy"))
        runs[name].update(json.load(open(os.path.join(out, "th_meta.json"))))

    a, b = runs["1"], runs[str(workers)]
    eigs = float(np.abs(np.sort_complex(a["eigs"]) - np.sort_complex(b["eigs"])).max())
    out_d = {f: float(np.abs(a[f] - b[f]).max()) for f in ("fixed", "buggy")}
    same = {t: a["ngroups"][t] == b["ngroups"][t] for t in ("1e-09", "1e-06")}
    print("  eigenvalues: max change %.2e" % eigs)
    print("  groups at 1e-9: %d / %d ; at 1e-6: %d / %d - identical: %s"
          % (a["ngroups"]["1e-09"], b["ngroups"]["1e-09"], a["ngroups"]["1e-06"], b["ngroups"]["1e-06"],
             all(same.values())))
    print("  worst change of a cell     fixed %8.2e   buggy %8.2e" % (out_d["fixed"], out_d["buggy"]))
    shutil.rmtree(out)
    return {"eigs": eigs, "cells": out_d, "groups_identical": same,
            "ngroups": {"%s" % t: int(a["ngroups"][t]) for t in ("1e-09", "1e-06")}}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=12, help="thread count for the second run")
    a = a.parse_args()
    res = {}
    print("m = %d, K = %g, tol = %g" % (M, K, TOL))
    print("(a) rotation inside the degenerate groups", flush=True)
    res["rotation"] = rotation(a)
    print("(b) 1 thread against %d" % a.workers, flush=True)
    res["threads"] = threads(a.workers)
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(res, open(os.path.join(here, "l_robust.json"), "w"), indent=1)
    print("\nwrote l_robust.json")


if __name__ == "__main__":
    main()
