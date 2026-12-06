"""Floquet spectrum of the kicked rotor, self-contained (numpy only).

Replaces the `qpd.spectral` engine that the erratum numbers were produced with, so that nothing outside
this repository is needed.  The physics and the numerics are the same:

  U(period) = D_h* G D_h  with   G = F^-1 D_free F (circulant, first column g = ifft(free)),
                                 h_j = exp(-i (K/2 hbar) cos(2 pi j / N)),  free_j = exp(-i pi j^2 / N),

(kick first; the authors' matrix uses the other order, U = D_h G D_h*, selected by `paper=True`).
G is complex symmetric (g_-d = g_d) and commutes with parity j -> -j, and so does U.  For even N the
Hilbert space therefore splits into an even and an odd block, each complex symmetric and unitary, and
each block is diagonalised in real arithmetic: A = Re(e^{-i phi} M) and B = Im(e^{-i phi} M) are real
symmetric and commute, so ONE real orthogonal matrix diagonalises M.  A single real symmetric function
of M is not enough (cos t + g sin t covers the unit circle twice and mixes mirror-image eigenvalues),
so the split is done in two steps: eigh of Im(e^{-i phi} M) separates the two half circles (its
positive and negative eigenspaces are invariant), then eigh of Re(e^{-i phi} M) restricted to each
half orders the levels inside it.  Residuals ||M o - lam o|| are evaluated against the operator,
applied by FFTs, and the split angle is chosen so that they stay at the level of the arithmetic.

Eigenvectors of U are obtained from the block coordinates by the parity embedding
    x = w_a e_{i_a} + q_a e_{p_a}
and the phase factor that undoes the symmetrisation.  They are orthonormal to ~1e-15, which is what
makes the degenerate-subspace average in `long_time_density` well defined: inside a group of levels
that the arithmetic cannot resolve, the PROJECTOR P_g = sum_{levels in g} |l><l| is what the
infinite-time average needs, and its matrix elements are basis-independent only if the basis used for
the group is orthonormal.
"""
import math

import numpy as np

_U = np.finfo(np.float64).eps / 2
# split angles tried in turn by kr_parity_eig; a different one is used if the residuals of the first
# are larger than 64 n u (see the docstring there)
KR_SPLIT_ANGLES = (0.3 * math.pi + 0.123, 1.1 * math.pi + 0.0457, 1.7 * math.pi + 0.0811)


# ----------------------------------------------------------------------------- phases and operator
def kr_phases(m, K):
    """(kick, kick_half, free) phase vectors on the N = m^2 position grid.

    exp(-i (K/hbar) cos(2 pi j/N)), its square root, and exp(-i pi j^2/N).  The free phase is reduced in
    integers (j^2 mod 2N); the kick argument is formed in extended precision, because plain float64
    would carry an error of order u K N rad (3.8e-11 at N = 160000, K = 1.5) into every eigenvalue."""
    N = m * m
    j = np.arange(N, dtype=np.int64)
    free = np.exp(-1j * math.pi * ((j * j) % (2 * N)).astype(np.float64) / N)
    ld = np.longdouble
    pi = np.arccos(ld(-1.0))
    arg = (ld(K) * ld(N) / (2 * pi)) * np.cos((2 * pi / ld(N)) * j.astype(ld))
    kick = np.exp(-1j * np.mod(arg, 2 * pi).astype(np.float64))
    half = np.exp(-0.5j * np.mod(arg, 4 * pi).astype(np.float64))
    return kick, half, free


def floquet_matrix(m, K, paper=False):
    """Dense one-period operator on the N = m^2 position grid (column j = image of basis state j).
    Only for checking: the eigenpairs are computed block by block, without an N x N matrix."""
    _, half, free = kr_phases(m, K)
    N = m * m
    X = np.eye(N, dtype=np.complex128)
    if paper:
        X = np.fft.ifft(np.fft.fft(X, axis=0, norm="ortho") * free[:, None], axis=0, norm="ortho") * half[:, None]
        X = X * half[:, None]
    else:
        X = half[:, None] * X
        X = np.fft.ifft(np.fft.fft(X, axis=0, norm="ortho") * free[:, None], axis=0, norm="ortho")
        X = X * half[:, None]
    return X.T


# ---------------------------------------------------------------------------------- parity blocks
def kr_parity_bases(N):
    """Real orthonormal parity bases (N even) as (index, partner, weight, partner weight): basis vector a
    is w_a e_{i_a} + q_a e_{p_a}.  Even: e_0, e_{N/2}, (e_j + e_{N-j})/sqrt2; odd: (e_j - e_{N-j})/sqrt2."""
    if N % 2:
        raise ValueError("parity bases need an even N")
    j = np.arange(1, N // 2)
    r = 1.0 / math.sqrt(2.0)
    even = (np.concatenate([[0, N // 2], j]), np.concatenate([[0, N // 2], N - j]),
            np.concatenate([[1.0, 1.0], np.full(j.size, r)]), np.concatenate([[0.0, 0.0], np.full(j.size, r)]))
    odd = (j, N - j, np.full(j.size, r), np.full(j.size, -r))
    return even, odd


def kr_embed(O, basis, N):
    """Parity-basis coordinates (n x b) -> position-basis vectors (N x b).  Within i, and within p, the
    indices are distinct, so buffered fancy-index addition is exact (the partner weight of e_0 and
    e_{N/2} is zero)."""
    i, p, w, q = basis
    X = np.zeros((N,) + O.shape[1:], dtype=O.dtype)
    X[i] += w.reshape((-1,) + (1,) * (O.ndim - 1)) * O
    X[p] += q.reshape((-1,) + (1,) * (O.ndim - 1)) * O
    return X


class KRParityBlock:
    """One parity block M of the symmetrised operator Us = D_h G D_h (see kr_parity_eig)."""

    def __init__(self, N, half, free, basis, label=""):
        self.N, self.h, self.free, self.basis, self.label = N, half, free, basis, label
        g = np.fft.ifft(free)                            # first column of the circulant G = F^-1 D_free F
        self.g = 0.5 * (g + g[(-np.arange(N)) % N])      # g_-d = g_d exactly, so the formed block is symmetric
        self.n = basis[0].size

    def dense(self, phase=1.0, part="imag", rows=None):
        """Real symmetric part ('real' or 'imag') of phase * M, entry by entry:
        M_ac = h_a h_c [(w_a w_c + q_a q_c) g_(a-c) + (w_a q_c + q_a w_c) g_(a+c)]  (indices mod N)."""
        i, p, w, q = self.basis
        n, N = self.n, self.N
        hc = self.h[i]
        out = np.empty((n, n))
        rows = rows or max(1, int(2 ** 22 // max(n, 1)))
        for s in range(0, n, rows):
            a = slice(s, min(s + rows, n))
            ia = i[a][:, None]
            Mb = (self.h[i[a]][:, None] * hc[None, :]) * (
                (w[a][:, None] * w[None, :] + q[a][:, None] * q[None, :]) * self.g[(ia - i[None, :]) % N]
                + (w[a][:, None] * q[None, :] + q[a][:, None] * w[None, :]) * self.g[(ia + i[None, :]) % N])
            out[a] = (phase * Mb).imag if part == "imag" else (phase * Mb).real
        return out

    def apply(self, O):
        """M @ O for parity-basis columns, through FFTs on the position grid (independent of `dense`)."""
        i, p, w, q = self.basis
        X = kr_embed(np.asarray(O, np.complex128), self.basis, self.N)
        Y = self.h[:, None] * np.fft.ifft(self.free[:, None] * np.fft.fft(self.h[:, None] * X, axis=0), axis=0)
        return w[:, None] * Y[i] + q[:, None] * Y[p]


def _rayleigh(block, O):
    MO = block.apply(O)
    lam = np.einsum("ij,ij->j", O, MO).astype(np.complex128)
    res = np.linalg.norm(MO - O * lam[None, :], axis=0)
    return lam, res


def _split_unitary_eig(block, phi):
    """Real orthogonal eigenvectors of the complex symmetric unitary block (steps 1 and 2 above).
    eigh returns ascending values, so each half circle is a contiguous column range of Q."""
    s, Q = np.linalg.eigh(block.dense(np.exp(-1j * phi), "imag"))
    Q = np.asarray(Q, order="F")
    k = int(np.searchsorted(s, 0.0))
    for half in (slice(0, k), slice(k, Q.shape[1])):
        Qh = Q[:, half]
        if Qh.shape[1] == 0:
            continue
        T = (Qh.T @ (np.exp(-1j * phi) * block.apply(Qh))).real
        _, R = np.linalg.eigh(0.5 * (T + T.T))
        Q[:, half] = Qh @ R
    lam, res = _rayleigh(block, Q)
    return lam, Q, res


def kr_parity_eig(N, half, free, residual_limit=None, max_residual=1e-8, trace=None):
    """Eigenpairs of both parity blocks of the kicked-rotor operator, N even.

    Returns [(label, eigenvalues, coordinates, residuals, basis)] for the even and the odd block.
    The split angle decides the residuals, never the spectrum: angles are tried in turn until the worst
    residual of both blocks is at most residual_limit = 64 n u (about 3e-12 at N = 900); if none
    passes, the best angle is recomputed and kept when its residual is at most max_residual."""
    note = (lambda d: None) if trace is None else (trace if callable(trace) else trace.append)
    out = []
    for label, basis in zip(("even", "odd"), kr_parity_bases(N)):
        block = KRParityBlock(N, half, free, basis, label)
        limit = float(64.0 * block.n * _U) if residual_limit is None else float(residual_limit)
        best = None
        for phi in KR_SPLIT_ANGLES:
            lam, O, res = _split_unitary_eig(block, phi)
            worst = float(res.max()) if res.size else 0.0
            note({"block": label, "n": block.n, "split_angle": phi, "max_residual": worst,
                  "limit": limit, "accepted": bool(worst <= limit)})
            if worst <= limit:
                break
            if best is None or worst < best[1]:
                best = (phi, worst)
            del lam, O, res
        else:
            phi, worst = best
            if worst > max_residual:
                raise RuntimeError(f"kicked-rotor {label} block: worst residual {worst:.1e} of "
                                   f"{len(KR_SPLIT_ANGLES)} split angles exceeds {max_residual:.0e}")
            lam, O, res = _split_unitary_eig(block, phi)
            note({"block": label, "n": block.n, "split_angle": phi, "max_residual": float(res.max()),
                  "limit": max_residual, "accepted": True})
        out.append((label, lam, O, res, basis))
    return out


# ----------------------------------------------------------------------------------- eigenpairs of U
def floquet_parts(m, K, paper=True, trace=None):
    """(parts, factor, method): the parity blocks, and the phase factor that converts block coordinates
    into eigenvectors of U (U = D_h* Us D_h gives factor = h, the authors' order D_h Us D_h* gives
    factor = conj(h))."""
    N = m * m
    if N % 2:
        raise NotImplementedError("odd N: the dense complex-Schur path of the original engine is not "
                                  "ported; the erratum uses N = m^2 with even m")
    _, half, free = kr_phases(m, K)
    parts = kr_parity_eig(N, half, free, trace=trace)
    return parts, (half if paper else half.conj()), "parity blocks, real orthogonal (split half circles)"


def floquet_eigs(m, K, paper=True, trace=None):
    """Eigenvalues and orthonormal eigenvectors of U: position basis (lam, Z_pos) and momentum
    amplitudes (lam, Z_mom) with Z_mom[n, l] = <p_n | l>, n = 0 .. N-1, p_n = n hbar, hbar = 2 pi / N.
    Also returns the residuals and the sector label of every level."""
    N = m * m
    parts, factor, method = floquet_parts(m, K, paper, trace)
    lam = np.concatenate([p[1] for p in parts])
    Z = np.hstack([factor[:, None] * kr_embed(p[2], p[4], N) for p in parts])
    res = np.concatenate([p[3] for p in parts])
    sector = np.concatenate([[p[0]] * p[1].size for p in parts])
    Zmom = np.fft.fft(Z, axis=0) / math.sqrt(N)
    return lam, Z, Zmom, res, sector, method


def orthonormality_defect(V):
    """||V^H V - 1||_max for a nearly orthonormal set of columns (the check qkr.longTimeAvg needs)."""
    return float(np.abs(V.conj().T @ V - np.eye(V.shape[1])).max())


# ----------------------------------------------------------------------------------------- packets
def gauss_packets(m, q_list=None, p_list=None, basis="position"):
    """The authors' packets (gaus() in kickedRotor/*.py): |psi|^2 of width 2 pi/m (one Planck cell) in
    theta, centred at (q, p) in momentum k = p/hbar.  Returns (P, N) amplitudes in the requested basis
    ('position' or 'momentum').  Default: the m x m grid of centres (i 2pi/m, j 2pi/m), which is the set
    the figures use."""
    N = m * m
    hbar = 2.0 * np.pi / N
    qax = np.arange(N) * 2.0 * np.pi / N
    if q_list is None:
        q_list = [x * 2 * np.pi / m for x in range(m) for y in range(m)]
        p_list = [y * 2 * np.pi / m for x in range(m) for y in range(m)]
    out = np.empty((len(q_list), N), dtype=np.complex128)
    for a, (q, p) in enumerate(zip(q_list, p_list)):
        psi = np.exp(-(qax - q) ** 2 / (4.0 * (2.0 * np.pi / m) ** 2) + 1j * (qax - q) * p / hbar)
        out[a] = psi / np.linalg.norm(psi)
    if basis == "momentum":
        out = np.fft.fft(out, axis=-1) / math.sqrt(N)
    elif basis != "position":
        raise ValueError("basis must be 'position' or 'momentum'")
    return out


# ------------------------------------------------------------------------------- infinite-time average
def degenerate_groups(lam, tol):
    """Connected components of |lam_i conj(lam_j) - 1| <= tol (the relation qkr.longTimeAvg uses).
    Union-find, so groups are cliques up to rounding only if `tol` is small compared with the spacing."""
    lam = np.asarray(lam)
    n = lam.size
    par = np.arange(n)

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    if tol > 0:
        c = lam / np.abs(lam)
        for i in range(n):
            d = np.abs(c[i] * np.conj(c[i + 1:]) - 1.0)
            for off in np.nonzero(d <= tol)[0]:
                a, b = find(i), find(i + 1 + off)
                if a != b:
                    par[b] = a
    out = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return [np.array(g) for g in out.values()]


def long_time_density(lam, V, packets, tol=1e-9, basis="momentum", m=None):
    """Infinite-time average of every packet, as a distribution over the m^2 folded cells.

    lam, V : eigenvalues and orthonormal eigenvectors.  For basis="momentum" pass the momentum
             amplitudes Zmom (V[n, l] = <p_n|l>); for basis="position" pass Z.
    packets: (P, N) amplitudes in the SAME basis as the rows of V.
    Returns (P, m^2) with index a*m + b, the folding of the momentum index n = a*m + b that
    kickedRotorStatXP.disMat uses for its coordinates.

    Inside a group of degenerate levels the average is the PROJECTOR P_g = sum_{l in g} |l><l|:
        Upsilon[n, packet] = sum_g |<n| P_g |packet>|^2
    i.e. the amplitudes of a group are summed coherently BEFORE squaring.  Squaring level by level
    (the "ij,kj,ji,ka,aj->ai" string) gives |V_ij|^2 instead of V_ik conj(V_ij) and is not a
    distribution: it depends on the basis chosen inside the group and its total mass per packet is not 1.
    """
    N = V.shape[0]
    m = m or int(round(math.sqrt(N)))
    psiE = V.conj().T @ np.asarray(packets).T          # (levels, packets): <level|packet>
    out = np.zeros((N, psiE.shape[1]), dtype=np.float64)
    for g in degenerate_groups(lam, tol):
        out += np.abs(V[:, g] @ psiE[g, :]) ** 2
    dens = out.T.reshape(-1, m, m)                     # n = a*m + b  ->  [a, b]
    return dens.reshape(dens.shape[0], m * m)


def planck_cell_density(lam, Zmom, packets, tol=1e-9, m=None):
    """Infinite-time average read in the Planck-cell (Wannier) basis |X, P>, i.e. the quantity
    kickedRotorStatXP.py saves as eigPrb.

    A momentum index n = a*m + b carries a p-cell a and a fine index b; the Wannier function |X, P> is
    localised in the cell X = a and P is the position within the cell, so the change of basis is a
    discrete Fourier transform of the fine index.  Populations are summed over the degenerate groups with
    the same projector as long_time_density, and the result is ordered like the rows of the m x m torus,
    so that the same cost matrix applies.
    """
    Zmom = np.asarray(Zmom)
    N = Zmom.shape[0]
    m = m or int(round(math.sqrt(N)))
    psiE = Zmom.conj().T @ np.asarray(packets).T
    out = np.zeros((N, psiE.shape[1]), dtype=np.float64)
    for g in degenerate_groups(lam, tol):
        B = Zmom[:, g] @ psiE[g, :]                       # momentum amplitudes of P_g |packet>
        cell = np.fft.fft(B.reshape(m, m, -1), axis=1) / math.sqrt(m)
        out += (np.abs(cell) ** 2).reshape(N, -1)
    return out.T
