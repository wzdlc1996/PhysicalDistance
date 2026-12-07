# README

Code for manuscript [arxiv:2007.06244](https://arxiv.org/abs/2007.06244) without data.

Published as *Quantum chaos and physical distance between quantum states*,
Phys. Rev. E **103**, 042209 (2021).

## Known issue in the colour range of Fig. 5(b)

The value range printed in the caption of Fig. 5(b), `[1.07, 82.3]`, is an artifact of the
analysis script and not a property of the physics. It is fixed in the code below, so **new
runs will not reproduce the published colour range**; the corrected range is `[0.43, 1.47]`.

What happened, in one paragraph. `blc()` truncates the Bessel expansion of the Floquet
operator at `|l| <= int(3K/pi)`, and the scripts built the operator with
`np.arange(-int(3K/pi), 1 + int(3K/pi))`. For `K < pi/3` this gives `int(3K/pi) = 0`,
i.e. only `l = 0`; the `l = -1` term is missing, the operator is not unitary
(`||H^H - 1|| = 0.50` and 449 of 900 eigenvalues off the unit circle at `K = 0.9`), the
eigenbasis is not orthogonal, and the long-time average of the density matrix returned by
`qkr.longTimeAvg()` had total mass 0.8-1.4 instead of 1. That distribution was then passed
to `pyemd`, which by default adds `extra_mass_penalty = max(dmat) = pi*sqrt(2) = 4.442883`
whenever the two histograms do not have equal total mass. The penalty is applied silently,
so 44 of the 900 cells of Fig. 5(b) came out above `pi*sqrt(2)` (up to 82.34) and 26 of them
were pinned at `pi*sqrt(2)` to within `1e-4`. At `K = 1.5`, `int(3*1.5/pi) = 1` and the truncation is
correct, which is why Fig. 5(d) is unaffected.

The corrected values keep the same picture. With `|l| <= max(1, int(3K/pi))` (so that
`l = -1, 0, 1` are always present), an orthonormal eigenbasis, an explicitly normalised
long-time average and an exact transport with equal marginals, `Upsilon` at `m = 30` ranges
over `[0.43, 1.47]` for `K = 0.9` and `[0.03, 1.41]` for `K = 1.5`; the regular islands
still have a large `Upsilon` and the chaotic sea a small one (at `m = 45`, `K = 5`: `0.75`
for the islands against `0.01` for the sea). All statements in the paper, which are
ordinal, are unaffected, and Fig. 5(a),
(c) and (d) were not affected at all. The scripts behind these numbers are in `verify/`
(`verify/README.md` lists them, what each one establishes and how long it takes); they need only
numpy, scipy and POT, and no data files.

Changes:

* `kickedRotor/qkr.py` and `spinChain/scSys.py`: `longTimeAvg()` averages each group of degenerate
  levels as one subspace again.  The einsum string used to be `"ij,kj,ji,ka,aj->ai"`, i.e. `|V_ij|^2`,
  which drops the cross terms between the two eigenvectors of a degenerate group; it is now
  `"ik,kj,ji,ka,aj->ai"` (`V_ik conj(V_ij)`), with an orthonormal basis inside every group, and it
  warns if the eigenvectors are not orthonormal, if the result has an imaginary part, or if the total
  mass -- which has to be exactly 1 -- is off.  See the section below on the averaging convention: with
  the old string the distribution was not a probability distribution at all.  In `scSys.py` the
  degenerate groups are the near-degenerate energies, in `qkr.py` the near-degenerate Floquet phases.
* `kickedRotor/kickedRotorStatXP.py`, `kickedRotorStat.py`, `kickedRotor.py`,
  `kickedRotorDyna.py`: the truncation bound is now `max(1, int(3K/pi))`, and the two
  `Stat` scripts print a warning if the constructed Floquet operator is not unitary.
* `kickedRotor/qkr.py` and `spinChain/scSys.py`: `emd()` now normalises both histograms and
  passes `extra_mass_penalty=0.0` explicitly, so an unnormalised distribution can no longer
  inflate the result silently; it prints a warning when renormalising.

## Averaging convention in the long-time average

`qkr.longTimeAvg()` averages over the Floquet states. The infinite-time average of a density matrix is
`sum_i <i|P_i rho P_i|i>` with `P_i` the projector on one non-degenerate level -- equivalently, a sum over
the groups of levels that the numerics cannot tell apart. Two things follow, and both are checked by
`verify/c_fast.py` and `verify/g_gap.py`.

First, the average of a degenerate group has to be a **projector**: the two eigenvectors inside a group
are arbitrary up to a unitary rotation, and `sum_G |P_G psi><P_G psi|` is the only basis-independent
object. Written as an einsum over `N x N` matrices, that is `V_ik conj(V_ij)` (`"ik,kj,ji,ka,aj->ai"`)
and not `|V_ij|^2` (`"ij,kj,ji,ka,aj->ai"`), which is what this code did until now. At `m = 30`,
`K = 0.9`, with the eigenvectors `np.linalg.eig` returns, the old string gave a total mass per packet
between `0.23` and `1.78`, negative entries, and an imaginary part up to `5e-3` (it printed its
"non-neglectable imaginary part" warning); `chaoIndic()` then clipped and renormalised that, silently.
With an orthonormal basis the old string keeps the mass at `0.99`-`1.01` but is still not a projection:
it leaves an imaginary part of `7e-3` and it still depends on the basis chosen inside each group. With
the corrected string and an orthonormal basis the mass is `1` to `1e-15`, there is no imaginary part,
and on small grids the result agrees with the exact projector average to `1e-16`. Both halves are
needed: the corrected string on LAPACK's non-orthonormal vectors alone gives a mass of `0.98`-`1.30`.

Second, the result depends on which levels are merged, and there is no natural threshold: at `m = 30`,
`K = 0.9` the degeneracy `|lam_i conj(lam_j) - 1| <= tol` groups 114 pairs at `tol = 1e-13`, 155 at
`1e-9`, 186 at `1e-6` and 220 pairs in 205 groups at `1e-4`. Up to `1e-6` every one of those pairs is a doublet of
opposite parity under `n -> -n`, and 114 of them are equal to `1e-13`; a larger threshold starts
merging different doublets as well. The W1 statistics move accordingly:

| convention | `Upsilon` range | median |
| --- | --- | --- |
| every Floquet state separate (`tol = 0`, exact average) | `[0.37, 1.47]` | `0.71` |
| pairs merged at `tol = 1e-9` (used for the values below) | `[0.43, 1.47]` | `1.06` |
| pairs merged at `tol = 1e-6` (the default in `qkr.py`) | `[0.52, 1.47]` | `1.15` |

The upper end and the island/sea conclusion are stable; the lower end and the median are not, so quote
the convention with the number. `longTimeAvg()` takes the tolerance as an optional argument.

Two further points, for anyone extending this code:

* The measure depends on the choice of the basis `B` and on the grid spacing `2*pi/m`. As
  the grid is refined from `m = 30` to `m = 45` the pattern is stable (rank correlation
  0.67-0.96) but the absolute values move by up to a factor of 1.7, so absolute values
  should not be compared across different `m`.
* The scripts diagonalise in the **momentum eigenbasis** `|n>`, `p_n = n*hbar`, and the cost matrix
  `disMat` is built from `xpGrid[n] = (2*pi/m) (n // m, n % m)`, i.e. the `m x m` torus of Planck cells,
  whose largest entry is `pi*sqrt(2)`. On the same momentum populations, a one-dimensional momentum
  distance `hbar * min(|dn|, N - |dn|)` (maximum `pi`) moves the values by at most `0.11` per packet
  (median `1.0581 -> 1.0551`, rank correlation `0.993`); reading the Planck-cell populations `|X, P>`
  of Sec. V A instead moves the median to `1.260` (rank correlation `0.907`). The island/sea structure is
  the same in all three readings, but absolute values are not. `eigPrb` -- the Planck-cell probabilities
  -- is computed and saved by `kickedRotorStatXP.py` and not used by the figures.

## Kicked Rotor

run `kickedRotorDyna.py $kval $mval` for dynamical simulation for kicked rotor.
run `kickedRotorStat.py $kval $mval` for chaos measure in phase space

## Spin Chain

run `spinChainStat.py` for chaos measure for spin chain system. Parameters are assigned in the .py file.

## Bose-Hubbard

Matlab code for Bose Hubbard model is stored in .rar archive.

## Visualization

See .nb file for detailed visualization code.
