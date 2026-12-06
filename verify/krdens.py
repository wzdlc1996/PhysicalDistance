"""Corrected Fig. 5 at arbitrary resolution m (Hilbert space N = m^2), self-contained.

    python verify/krdens.py 30,0.9              # one run: densities + W1 statistics
    python verify/krdens.py 30,0.9 30,1.5 --basis both --save out

packet_densities(m, K)  -> (N, N): column k is the infinite-time average rho_k of the k-th packet,
                           mass 1, folded onto the m x m grid exactly as kickedRotorStatXP.disMat
                           folds the momentum index (n -> (n // m, n % m)).
w1_grid(m, K)           -> (m^2,) Wasserstein-1 to the uniform distribution, cached on disk.

This replaces the earlier version that imported the Qchaos engine; the spectrum now comes from
verify/qkr_engine.py and the transport from verify/transport.py, so numpy + scipy is all that is needed.
`--basis momentum` is what the committed scripts measure (the diagonal of the density matrix in the
momentum eigenbasis); `--basis cell` is the Planck-cell (Wannier) version, eigPrb in the old code.
"""
import argparse, json, math, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qkr_engine as Q
import transport as T

CHUNK = 300


def packet_densities(m, K, tol=1e-9, basis="momentum", check=True, trace=None):
    """(P, N) infinite-time average of every packet, P = N = m^2, in the requested basis."""
    N = m * m
    lam, Z, Zmom, res, sector, method = Q.floquet_eigs(m, K, paper=True, trace=trace)
    if check:
        print(f"  m={m} K={K}: {method}", flush=True)
        print(f"  m={m} K={K}: ||Z^H Z - 1|| = {Q.orthonormality_defect(Z):.1e}"
              f"   ||Zmom^H Zmom - 1|| = {Q.orthonormality_defect(Zmom):.1e}"
              f"   max residual {res.max():.1e}", flush=True)
    gl = Q.degenerate_groups(lam, tol)
    if check:
        sizes = [len(g) for g in gl]
        print(f"  m={m} K={K}: {len(gl)} groups at tol={tol:g}, largest {max(sizes)},"
              f" {sum(1 for s in sizes if s > 1)} with more than one level", flush=True)
    if basis == "momentum":
        pk = Q.gauss_packets(m, basis="momentum")
        dens = Q.long_time_density(lam, Zmom, pk, tol=tol, m=m)
    elif basis == "cell":
        pk = Q.gauss_packets(m, basis="momentum")
        dens = Q.planck_cell_density(lam, Zmom, pk, tol=tol, m=m)
    else:
        raise ValueError("basis must be 'momentum' or 'cell'")
    tot = dens.sum(1)
    if check:
        print(f"  m={m} K={K}: total mass {tot.min():.15f} .. {tot.max():.15f}", flush=True)
    return dens


def w1_grid(m, K, basis="momentum", tol=1e-9, backend="auto", workers=None, dens=None, save=None):
    """W1 of every packet to the uniform distribution, cached as w1_m{m}_K{K}_{basis}_tol{tol}.npy."""
    N = m * m
    name = f"w1_m{m}_K{K}_{basis}_tol{tol:g}.npy" if save is None else save
    if not os.path.isabs(name):
        name = os.path.join(HERE, name)
    if os.path.exists(name):
        return np.load(name)
    t0 = time.perf_counter()
    dens = packet_densities(m, K, tol=tol, basis=basis) if dens is None else dens
    vals = T.w1_all(dens, m, workers=workers, backend=backend)
    np.save(name, vals)
    print(f"  m={m} K={K} [{basis}]: W1 {vals.min():.4f} .. {vals.max():.4f}"
          f"  median {np.median(vals):.4f}   ({time.perf_counter() - t0:.0f}s)", flush=True)
    return vals


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("specs", nargs="+", help="m,K pairs, e.g. 30,0.9")
    ap.add_argument("--basis", default="momentum", choices=("momentum", "cell", "both"))
    ap.add_argument("--tol", type=float, default=1e-9, help="degeneracy tolerance (default 1e-9)")
    ap.add_argument("--backend", default="auto", choices=("auto", "ot", "highs"),
                    help="transport LP backend; ot (POT) is ~7x faster than scipy's HiGHS")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--no-w1", action="store_true", help="densities only")
    ap.add_argument("--save", default=None, help="prefix for the density .npy files")
    a = ap.parse_args(argv)
    out = {}
    for spec in a.specs:
        m, K = (float(x) for x in spec.split(","))
        m = int(m)
        bases = ("momentum", "cell") if a.basis == "both" else (a.basis,)
        for basis in bases:
            dens = packet_densities(m, K, tol=a.tol, basis=basis)
            if a.save:
                np.save(f"{a.save}_dens_{basis}_m{m}_K{K}_tol{a.tol:g}.npy", dens)
            if a.no_w1:
                continue
            vals = w1_grid(m, K, basis=basis, tol=a.tol, backend=a.backend, workers=a.workers,
                           dens=dens, save=f"w1_m{m}_K{K}_{basis}_tol{a.tol:g}.npy")
            out[f"{basis}_m{m}_K{K}"] = {"min": float(vals.min()), "median": float(np.median(vals)),
                                        "max": float(vals.max()), "mean": float(vals.mean())}
    if out:
        json.dump(out, open(os.path.join(HERE, "krdens_summary.json"), "w"), indent=1)
        print("\nwrote verify/krdens_summary.json")
    return out


if __name__ == "__main__":
    main()
