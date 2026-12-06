"""Shared pieces: the authors' Floquet matrix, packets, degenerate groups, and the density formulas.

Two ways to obtain an orthonormal eigenbasis:
  engine="engine"   verify/qkr_engine.py, parity blocks, real orthogonal, residual-checked (unitary to 1e-15)
  engine="authors"  the authors' matrix built from blc(), diagonalised with np.linalg.eig (the committed
                    scripts' route; MGS-orthonormal only ~1e-14 and no residual control)
`density` then averages the infinite-time limit either correctly (form="fixed", one projector per
degenerate group) or the way the committed qkr.longTimeAvg does it (form="buggy", |V_ij|^2).
"""
import math
import os
import sys

import numpy as np
import scipy.special as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qkr_engine as Q


# --------------------------------------------------------------------------------- authors' matrix
def blc(m, K, l):
    """one term of the authors' Bessel sum (kickedRotor/*.py), in the momentum representation"""
    N = m * m
    hbar = 2.0 * np.pi / N
    bone = np.arange(N)
    ind = (bone + l * N) - bone[:, None]
    return ((-1j) ** ind) * sp.jv(ind, K / hbar) * np.exp(-1j * bone ** 2 * hbar / 2.0)


def authors_matrix(m, K, lmax=None):
    """lmax=None -> the corrected bound max(1, int(3K/pi)); lmax=0 -> the committed bound int(3K/pi),
    which is 0 for K < pi/3 and leaves ||H^H H - 1|| = 0.498 at K = 0.9."""
    if lmax is None:
        lmax = max(1, int(3.0 * K / np.pi))
    return np.sum([blc(m, K, l) for l in np.arange(-lmax, lmax + 1)], axis=0)


def gaus(m, q_list=None, p_list=None, basis="momentum"):
    """the authors' packets; momentum amplitudes by default (that is what gaus() returns)"""
    pk = Q.gauss_packets(m, q_list, p_list, basis="position")
    if basis == "momentum":
        return np.fft.fft(pk, axis=-1) / math.sqrt(m * m)
    return pk


# ------------------------------------------------------------------------------- degenerate groups
def groups(lam, tol):
    """Connected components of |lam_i conj(lam_j) - 1| <= tol -- the relation qkr.longTimeAvg uses."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    lam = np.asarray(lam)
    if tol <= 0:
        return [np.array([i]) for i in range(lam.size)]
    c = lam / np.abs(lam)
    A = np.abs(np.outer(c, np.conj(c)) - 1.0)
    _, lab = connected_components(csr_matrix(np.triu(A <= tol, 1)), directed=False)
    return [np.where(lab == g)[0] for g in range(lab.max() + 1)]


def cluster_chord(lam, gl, tol):
    """the largest within-group |lam_i conj(lam_j) - 1|: the projector form is legal only when this is
    of the order of the rounding, i.e. when the group really is one degenerate subspace."""
    worst = 0.0
    c = np.asarray(lam) / np.abs(lam)
    for g in gl:
        if len(g) > 1:
            worst = max(worst, float(np.abs(np.outer(c[g], np.conj(c[g])) - 1.0).max()))
    return worst


# ------------------------------------------------------------------------------------ the formulas
def closed(inis, lam, V, tol, form="fixed"):
    """(packets, N).  fixed -> sum_G |P_G psi|^2 with an orthonormal basis of each group (the projector,
    basis independent).  buggy -> the committed sum_j |V_ij|^2 sum_{k in G(j)} psiE_k conj(psiE_j)."""
    psiE = np.conj(V.T) @ inis.T
    P, N = inis.shape[0], np.asarray(lam).size
    gl = groups(lam, tol)
    res = np.zeros((P, N), dtype=complex)
    if form == "fixed":
        for g in gl:
            B = V[:, g] @ psiE[g, :]
            res += (B.conj() * B).T
        return res
    S = psiE.copy()
    for g in gl:
        if len(g) > 1:
            S[g, :] = psiE[g, :].sum(0)
    return ((np.abs(V) ** 2) @ (S * np.conj(psiE))).T


def literal(inis, lam, V, tol, form="fixed"):
    """The einsum string itself, N x N matrices and all -- only for checking `closed` on small grids."""
    lam = np.asarray(lam)
    N = lam.size
    delt = np.zeros((N, N))
    for i in range(N):
        delt[i, i] = 1
        for j in range(i + 1, N):
            if np.abs(lam[i] * np.conj(lam[j]) - 1) <= tol:
                delt[i, j] = delt[j, i] = 1
    psiE = np.conj(V.T) @ inis.T
    spec = "ij,kj,ji,ka,aj->ai" if form == "buggy" else "ik,kj,ji,ka,aj->ai"
    return np.einsum(spec, V, delt, V.conj().T, psiE, psiE.conj().T, optimize="greedy")


def projector(inis, lam, V, tol):
    """exact reference: sum_G |P_G psi|^2 with each group's span orthonormalised by QR"""
    N = np.asarray(lam).size
    res = np.zeros((inis.shape[0], N), dtype=complex)
    for g in groups(lam, tol):
        Qb = np.linalg.qr(V[:, g])[0] if len(g) > 1 else V[:, g]
        res += (np.abs(Qb @ (Qb.conj().T @ inis.T)) ** 2).T
    return res


# ---------------------------------------------------------------------------------------- densities
def density(m, K, tol=1e-9, form="fixed", engine="engine", basis="momentum"):
    """(P, N) infinite-time average of the m^2 packets, folded onto the m x m grid (index a*m + b)."""
    N = m * m
    if engine == "engine":
        lam, Z, Zmom, res, sector, method = Q.floquet_eigs(m, K, paper=True)
        V = Zmom if basis == "momentum" else Z
    elif engine == "authors":
        H = authors_matrix(m, K)
        lam, Z = np.linalg.eig(H)
        V = Z if basis == "momentum" else np.fft.ifft(Z, axis=0) * math.sqrt(N)
    else:
        raise ValueError("engine must be 'engine' or 'authors'")
    inis = gaus(m, basis=basis)
    d = closed(inis, lam, V, tol, form)
    if basis == "momentum":
        d = d.reshape(-1, m, m)                       # n = a*m + b -> [a, b]
        return d.reshape(d.shape[0], N)
    return np.real(d)


def report(res, tag):
    """mass / negativity / imaginary-part diagnostics of one density array"""
    r = np.real(res)
    return dict(tag=tag, mass_min=float(r.sum(1).min()), mass_max=float(r.sum(1).max()),
                neg_frac=float((r < 0).mean()), neg_min=float(r.min()),
                imag_max=float(np.abs(np.imag(res)).max()),
                value_min=float(r.min()), value_max=float(r.max()))
