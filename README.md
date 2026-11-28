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
(c) and (d) were not affected at all.

Changes:

* `kickedRotor/kickedRotorStatXP.py`, `kickedRotorStat.py`, `kickedRotor.py`,
  `kickedRotorDyna.py`: the truncation bound is now `max(1, int(3K/pi))`, and the two
  `Stat` scripts print a warning if the constructed Floquet operator is not unitary.
* `kickedRotor/qkr.py` and `spinChain/scSys.py`: `emd()` now normalises both histograms and
  passes `extra_mass_penalty=0.0` explicitly, so an unnormalised distribution can no longer
  inflate the result silently; it prints a warning when renormalising.

Two further points, for anyone extending this code:

* The measure depends on the choice of the basis `B` and on the grid spacing `2*pi/m`. As
  the grid is refined from `m = 30` to `m = 45` the pattern is stable (rank correlation
  0.67-0.96) but the absolute values move by up to a factor of 1.7, so absolute values
  should not be compared across different `m`.
* For the kicked rotor the basis used for the diagonal `p_i = Tr(|xi_i><xi_i| rho)` matters:
  momentum eigenstates with the one-dimensional momentum distance, or Wannier functions on
  the `m x m` Planck cells with the two-dimensional torus distance. The two agree on the
  island/sea structure but differ by a factor of about 1.5-2 in the values.

## Kicked Rotor

run `kickedRotorDyna.py $kval $mval` for dynamical simulation for kicked rotor.
run `kickedRotorStat.py $kval $mval` for chaos measure in phase space

## Spin Chain

run `spinChainStat.py` for chaos measure for spin chain system. Parameters are assigned in the .py file.

## Bose-Hubbard

Matlab code for Bose Hubbard model is stored in .rar archive.

## Visualization

See .nb file for detailed visualization code.
