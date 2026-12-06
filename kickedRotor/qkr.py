# -*- coding: utf-8 -*-
import numpy as np
import scipy.special as sp
import pyemd

tol = 1e-6

# Sparse emd
def emd(p1,p2,dmat):
    # pyemd adds extra_mass_penalty = max(dmat) by default whenever the two
    # histograms do not have the same total mass.  That used to happen silently
    # (a long-time average with total mass != 1 gives values above max(dmat),
    # up to 82 rad instead of 1.5 in Fig. 5b of the paper), so both histograms
    # are normalised here and the penalty is switched off explicitly.
    p1 = np.abs(np.asarray(p1, dtype=float))
    p2 = np.abs(np.asarray(p2, dtype=float))
    s1, s2 = p1.sum(), p2.sum()
    if abs(s1 - 1.) > 1e-6 or abs(s2 - 1.) > 1e-6:
        print("Warning: emd inputs are not normalised (total mass " + str(s1) + ", "
              + str(s2) + "), renormalising.")
    p1, p2 = p1 / s1, p2 / s2
    msk = (p1+p2) >tol
    usdp1 = p1[msk]
    usdp2 = p2[msk]
    usdp1 = usdp1 / usdp1.sum()
    usdp2 = usdp2 / usdp2.sum()
    usdd = np.transpose(dmat[msk])[msk]
    return pyemd.emd(usdp1,usdp2,usdd, extra_mass_penalty=0.)

class emdFunc(object):
    def __init__(self, dMat):
        self.dMat = dMat
    def __call__(self, pair):
        return emd(pair[0], pair[1], self.dMat)
    
# metric-dependent width: E(d(X_1,X_2))
class varFunc(object):
    def __init__(self, dMat):
        self.dMat = dMat
    def __call__(self, p):
        pp = np.kron(p,p).reshape((len(p),len(p)))
        return np.sum(pp*self.dMat)
    
# information entropy
def ent(p):
    return -np.sum(p*np.log(p+1e-10))

def crossEnt(pair):
    return np.sum(0.5*(pair[0]*np.log((pair[0]+1e-6)/(pair[1]+1e-6))) + 0.5*(pair[1]*np.log((pair[1]+1e-6)/(pair[0]+1e-6))))

# Kimetic distance
def geoDist(pair):
    return np.sum((pair[0]-pair[1])**2)

# Classical Distance
def dist(pair):
    diff = np.abs(np.subtract(pair[0],pair[1]))
    return np.sqrt(np.sum(np.min([diff,2.*np.pi-diff],axis = 0)**2))

# Some function of Floquet Operator construction

def sparsBesJ(n, x):
    if np.abs(n) > 10. * x:
        return 0.
    else:
        return sp.jv(n,x)
    
def degenerateGroups(eigs, tolerance):
    """Connected components of |eigs[i] conj(eigs[j]) - 1| <= tolerance: the levels that the long-time
average cannot tell apart, so that they have to be averaged as one subspace (see longTimeAvg).  A group
is larger than a pair only where the threshold is loose enough to chain levels together."""
    dim = len(eigs)
    parent = np.arange(dim)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    if tolerance > 0:
        for i in range(dim):
            d = np.abs(eigs[i] * np.conj(eigs[i + 1:]) - 1)
            for off in np.nonzero(d <= tolerance)[0]:
                a, b = find(i), find(i + 1 + int(off))
                if a != b:
                    parent[b] = a
    groups = {}
    for i in range(dim):
        groups.setdefault(find(i), []).append(i)
    return [np.array(g, dtype=int) for g in groups.values()]


def orthonormalGroups(eigv, groups):
    """Orthonormal basis of each degenerate group's span.  np.linalg.eig returns eigenvectors that are
only orthonormal to ~1e-14 for simple levels and far worse (0.9 at N = 900) inside a degenerate
subspace, where the individual vectors are arbitrary.  Averaging over the subspace needs an orthonormal
basis of it, and the QR decomposition gives one without changing the subspace."""
    V = np.array(eigv, dtype=complex, copy=True)
    for g in groups:
        if len(g) > 1:
            V[:, g] = np.linalg.qr(V[:, g])[0]
    return V


def longTimeAvg(inis, eigs, eigv, tolerance=None):
    """
    Return the long time average distribution with given initial states, eigen
    -values, and eigenvectors.

    The average is  sum_g <i|P_g|psi><psi|P_g|i>,  with P_g the projector on one group of degenerate
    levels and the sum over i in the chosen basis.  Written as an einsum over the (N x N) matrices this
    is "ik,kj,ji,ka,aj->ai" with deltMat the indicator of a group: the two eigenvectors of a group have
    to be summed COHERENTLY, i.e. V_ik conj(V_ij), and not as |V_ij|^2.  The old string
    "ij,kj,ji,ka,aj->ai" used |V_ij|^2, which is not a projector average: it drops the cross terms, its
    result depends on the basis that the eigensolver happened to choose inside the group, and it is not
    a probability distribution (total mass 0.2-1.8 per packet at K = 0.9, m = 30, with negative entries).

    tolerance: degeneracy threshold.  Default: the module-level `tol` (1e-6).  The result depends on it,
    because levels closer than the threshold are merged into one subspace; with a threshold of 0 each
    level is averaged separately and the answer is the infinite-time average with every Floquet state
    kept apart.
    """
    tolerance = tol if tolerance is None else tolerance
    dim = len(eigs) # Dimension of the Hilbert space
    deltMat = np.zeros((dim, dim))
    groups = degenerateGroups(eigs, tolerance)
    for g in groups:
        deltMat[np.ix_(g, g)] = 1
    eigv = orthonormalGroups(eigv, groups)
    eta = np.max(np.abs(eigv.conj().T.dot(eigv) - np.eye(dim)))
    if eta > 1e-8:
        print("Warning: eigenvectors are not orthonormal (||V^H V - 1|| = " + str(eta) + "), the average "
              "of a degenerate group is not well defined. Check the eigensolver.")
    psiE = np.conj(eigv.T).dot(inis.T)
    res = np.einsum("ik,kj,ji,ka,aj->ai",eigv,deltMat,eigv.conj().T,psiE,psiE.conj().T, optimize=True)
    z = np.max(np.abs(np.imag(res)))
    if z > 1e-12:
        print("Warning: Result distribution has non-neglectable imaginary part, maximum: "+str(z)+ " , check code again!")
    mass = np.real(res).sum(axis=1)
    if np.max(np.abs(mass - 1.)) > 1e-8:
        print("Warning: total mass per state runs " + str(mass.min()) + " to " + str(mass.max())
              + ", it should be 1.")
    return np.real(res)
    
