"""Wasserstein-1 on the m x m torus grid: exact LP (small m) and an FFT-circulant Sinkhorn (large m).

The ground cost is the flat-torus Euclidean distance -- the same object as the authors' disMat, whose
coordinates are (n // m, n % m) * 2 pi / m for the momentum index n.  On a regular grid the Gibbs kernel
exp(-C/eps) depends only on the wrap-around index difference, so it is a CIRCULANT 2D operator: one
Sinkhorn iteration costs two (m x m) FFTs and O(m^2) memory instead of O(m^4).  The entropic bias is
removed by eps-scaling plus Richardson extrapolation of the last two eps values.

`w1_exact` is the linear program itself (scipy HiGHS, no other solver needed).  When the POT package
happens to be installed, `w1_exact(..., check=True)` re-solves with it and returns the difference, which
is the cheapest way to confirm that the LP path and the figures agree.
"""
import numpy as np

DMAX = np.pi * np.sqrt(2.0)


def grid_vec(m):
    """wrap-around distance of one index offset, in radians (length m)"""
    d = np.arange(m) / m * 2 * np.pi
    return np.minimum(d, 2 * np.pi - d)


def grid_axis(m):
    """pairwise wrap-around distance between indices, in radians (m x m)"""
    i = np.arange(m) / m * 2 * np.pi
    d = np.abs(i[:, None] - i[None, :])
    return np.minimum(d, 2 * np.pi - d)


def torus_dmat(m):
    """m^2 x m^2 ground cost, index a * m + b like disMat"""
    a = grid_axis(m)
    return np.sqrt(a[:, None, :, None] ** 2 + a[None, :, None, :] ** 2).reshape(m * m, m * m)


# ----------------------------------------------------------------------------------------- exact LP
def _lp_highs(a, b, D):
    """Exact transport LP through scipy's HiGHS: dual formulation (2n variables, n^2 constraints), IPM.
    Verified against POT to 1e-15; ~15 s at m = 30, so 900 packets take about 4 hours."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    n = a.size
    rows = np.repeat(np.arange(n * n), 2)
    cols = np.empty(2 * n * n, dtype=np.int64)
    cols[0::2] = np.repeat(np.arange(n), n)          # phi_i
    cols[1::2] = n + np.tile(np.arange(n), n)        # psi_j
    A = coo_matrix((np.ones(2 * n * n), (rows, cols)), shape=(n * n, 2 * n)).tocsr()
    res = linprog(-np.concatenate([a, b]), A_ub=A, b_ub=np.asarray(D).ravel(),
                  bounds=[(None, None)] * (2 * n), method="highs-ipm")
    if not res.success:
        raise RuntimeError(f"transport LP failed: {res.message}")
    return float(-res.fun)


def w1_exact(p, m, D=None, backend="auto", check=False):
    """Exact W1 to the uniform distribution on the m x m torus grid.

    p: (m^2,) non-negative (normalised internally).  D: ground cost (default torus_dmat(m)).
    backend: 'ot' (POT's network simplex, ~2 s at m = 30), 'highs' (scipy only, ~15 s), or 'auto'
    (POT when it is installed, HiGHS otherwise).  Both backends solve the same linear program; they agree
    to 1e-15, and `check=True` re-solves with the other one and returns (w1, |difference|)."""
    a = np.maximum(np.asarray(p, dtype=np.float64).ravel(), 0.0)
    a = a / a.sum()
    n = a.size
    D = torus_dmat(m) if D is None else D
    if D.shape != (n, n):
        raise ValueError("cost matrix %s does not match a distribution of size %d" % (D.shape, n))
    b = np.full(n, 1.0 / n)
    if backend == "auto":
        try:
            import ot                                     # noqa: F401
            backend = "ot"
        except Exception:
            backend = "highs"
    if backend == "ot":
        import ot
        val = float(ot.emd2(a, b, np.asarray(D)))
        other = _lp_highs(a, b, D) if check else None
    elif backend == "highs":
        val = _lp_highs(a, b, D)
        other = None
        if check:
            try:
                import ot
                other = float(ot.emd2(a, b, np.asarray(D)))
            except Exception:
                other = None
    else:
        raise ValueError("backend must be 'auto', 'ot' or 'highs'")
    return (val, abs(val - other)) if check and other is not None else val


def w1_all(dens, m, workers=None, D=None, backend="auto"):
    """W1 of every row of dens (packets x m^2).  Uses multiprocessing when available."""
    n = len(dens)
    D = torus_dmat(m) if D is None else D
    try:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            vals = pool.starmap(w1_exact, [(dens[i], m, D, backend) for i in range(n)], chunksize=8)
    except Exception:
        vals = [w1_exact(dens[i], m, D, backend) for i in range(n)]
    return np.asarray(vals)


# ------------------------------------------------------------------------------------ entropic path
def kernel_fft(m, eps):
    d = grid_vec(m)
    return np.fft.fft2(np.exp(-np.sqrt(d[:, None] ** 2 + d[None, :] ** 2) / eps))


def sinkhorn(p, m, eps_seq, iters=3000, tol=1e-12, verbose=False):
    """p: (N,) non-negative with sum 1; target uniform.  Returns [W_eps] for each eps in eps_seq."""
    P = np.maximum(np.asarray(p).reshape(m, m), 1e-15)
    P = P / P.sum()
    U = np.full((m, m), 1.0 / (m * m))
    logp = np.log(P)
    logu = np.full((m, m), -np.log(m * m))
    F = np.zeros((m, m))
    G = np.zeros((m, m))
    out = []
    for eps in eps_seq:
        Kh = kernel_fft(m, eps)
        val = -np.inf
        for it in range(iters):
            s = G.max()
            L = np.log(np.maximum(np.real(np.fft.ifft2(Kh * np.fft.fft2(np.exp(G - s)))), 1e-300)) + s
            F = logp - L                                     # u = p / (K v)
            s = F.max()
            L = np.log(np.maximum(np.real(np.fft.ifft2(Kh.conj() * np.fft.fft2(np.exp(F - s)))), 1e-300)) + s
            G = logu - L                                     # v = q / (K^T u)
            c = F.mean()                                     # gauge fix: F + G pointwise, marginals unchanged
            F -= c
            G += c
            new = eps * (np.sum(F * P) + np.sum(G * U))
            if abs(new - val) < tol * max(1.0, abs(new)):
                val = new
                break
            val = new
        out.append(val)
        if verbose:
            print(f"      eps={eps:g}: W_eps={val:.5f} ({it + 1} it)", flush=True)
        F = F - F.mean()
        G = G - G.mean()
    return out


def w1_fast(p, m, eps_max=0.25, n_eps=4, richardson=True, **kw):
    """eps-scaling from eps_max down by factors of 2.  W(eps) = W1 + c eps -> two-point extrapolation."""
    eps = np.array([eps_max / 2 ** k for k in range(n_eps)])
    v = np.array(sinkhorn(p, m, eps, **kw))
    if not richardson:
        return float(v[-1]), v, eps
    w1 = (eps[-2] * v[-1] - eps[-1] * v[-2]) / (eps[-2] - eps[-1])
    return float(w1), v, eps


def w1_tagged(dens, tag, m, backend="auto", workers=None, path=None):
    """W1 of every row, cached as <path>/<tag>.npy so the scripts can be re-run without re-solving the
    LPs.  `path` defaults to a `w1/` directory next to this file, so the cache does not depend on the
    working directory.  Returns (values, stats dict)."""
    import os
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "w1")
    os.makedirs(path, exist_ok=True)
    f = os.path.join(path, tag.replace(" ", "_").replace(",", "") + ".npy")
    if os.path.exists(f):
        v = np.load(f)
    else:
        import time
        t0 = time.perf_counter()
        v = w1_all(dens, m, workers=workers, backend=backend, D=torus_dmat(m))
        np.save(f, v)
        print("  [%s] solved in %.0f s" % (tag, time.perf_counter() - t0), flush=True)
    s = dict(tag=tag, min=float(v.min()), median=float(np.median(v)), mean=float(v.mean()),
             max=float(v.max()), n=int(v.size))
    print("%-42s [%.4f, %.4f]  median %.4f  mean %.4f"
          % (tag, s["min"], s["max"], s["median"], s["mean"]), flush=True)
    return v, s
