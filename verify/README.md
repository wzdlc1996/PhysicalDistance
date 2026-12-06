# verify/ — the checks behind the README section "Averaging convention"

Every script here recomputes what it needs from the model: no data files, no sibling repository, no
dependence on `Qchaos`. Requirements: numpy, scipy, POT (`pip install pot`).

    python verify/a_setup.py            #  20 s   spectrum structure
    python verify/c_fast.py             #   4 min the two formulas vs the exact projector
    python verify/d_w1.py               #   7 min W1 for every variant (900 LPs per row)
    python verify/g_gap.py              #  40 min the tolerance dependence, eight thresholds
    python verify/i_metric.py           #   6 min the cost matrix, four readings
    python verify/j_k15.py              #   3 min K = 1.5, where the defect is inert
    python verify/l_robust.py           #   1.5 min rotations inside the groups, and the thread count
    python verify/test_longtimeavg.py   #   5 s   regression test of qkr.longTimeAvg
    python verify/krdens.py 30,0.9      #   2 min one run of the corrected figure, both bases

`d_w1.py`, `g_gap.py`, `i_metric.py` and `j_k15.py` solve the same transport problem thousands of
times. Results are cached in `w1/<tag>.npy`, so a re-run is instant and deleting `w1/` forces a
recompute. By default the LP goes through POT (`ot.emd2`); `--backend highs` switches to
`scipy.optimize.linprog`, which gives the same optimum but is much slower.

## The pieces

| file | what it is |
| --- | --- |
| `qkr_engine.py` | the Floquet operator and its eigenbasis: `kr_phases`, `floquet_matrix`, `kr_parity_bases` (the `n -> -n` even/odd sectors), `kr_parity_eig` (complex symmetric and real orthogonal blocks, `eigh`, resolved by residual), `floquet_eigs` (levels and momentum-basis amplitudes of the whole spectrum), `gauss_packets` (the authors' `gaus()`), `degenerate_groups`, `long_time_density` (the projector average), `planck_cell_density` (the same average read in the Wannier basis) |
| `lib.py` | the authors' `blc()` sum with either truncation (`authors_matrix`), `groups`, the two einsum formulas (`literal`, `closed`), the exact projector average (`projector`), and the mass/negativity/imaginary-part diagnostics (`report`) |
| `transport.py` | the cost matrix (`torus_dmat`, the code's `disMat`), exact W1 (`w1_exact`, `w1_all`, `w1_tagged` with caching), `--backend ot|highs` |

`qkr_engine.py` is a port of the four routines of `qpd/quantum_physical_distance.py` that the
computation actually uses; the rest of that package (the gauge-invariant extensions, the spin chain)
is not needed here.

## What each script establishes

| script | claim in the README | output |
| --- | --- | --- |
| `a_setup.py` | the committed truncation is not unitary (`0.498`), the corrected one is (`4e-15`); 186 pairs at `1e-6`, 114 of them below `1e-13`, all of them opposite parity under `n -> -n`; `np.linalg.eig` is off orthonormality by `0.87` (`0.92` on the committed truncation) | `a_setup.json` |
| `c_fast.py` | both einsum strings match a brute-force loop and the closed form to `1e-16`; on a small grid the corrected one equals the exact projector average to `5e-16` and the old one does not (`0.3`); at `m = 30` the old string gives mass `0.23`-`1.78` with LAPACK vectors, negative entries and an imaginary part of `5e-3` | `c_fast.json` |
| `d_w1.py` | `[0.43, 1.47]`, median `1.06` at the quoted convention; `[0.37, 1.47]`/`0.71` per state; `[0.52, 1.47]`/`1.15` at the code's default `1e-6` | `d_w1.json`, `w1/` |
| `g_gap.py` | there is no natural threshold: groups and W1 both move with `tol` | `g_gap.json` |
| `i_metric.py` | the cost matrix moves the values by `0.11` at most (median `1.0581 -> 1.0551`, rank correlation `0.993`); the basis moves the median by 20% (`1.260`, rank correlation `0.907`) | `i_metric.json`, `w1/` |
| `j_k15.py` | at `K = 1.5` there is no pair closer than `1e-6`, so the old and the new formula agree and Fig. 5(d) is unaffected | `j_k15.json` |
| `l_robust.py` | the projector average is invariant under rotations inside a group (`3.5e-17`), the old string is not (`1.3e-2` worst cell over 186 rotations); 1 against 12 BLAS threads changes the eigenvalues by `5e-15` and the grouping not at all, while a cell moves by `3.7e-3` (einsum) and `2e-14` (projector) | `l_robust.json` |
| `test_longtimeavg.py` | the shipped `qkr.longTimeAvg` equals the exact projector average, has unit mass and no negative entries — on LAPACK's vectors too | exit code 0/1 |

## Conventions used throughout

* `m = 30`, `K = 0.9` (and `K = 1.5` in `j_k15.py`), `hbar = 2 pi/m^2`, 900 packets centred on the
  `m x m` grid of `2 pi/m`.
* The transport is exact (LP, not Sinkhorn), the target is uniform, both marginals are normalised, and
  the cost is the `m x m` torus metric `torus_dmat(m)`, whose largest entry is `pi*sqrt(2)`.
* The densities are clipped at zero and renormalised before the transport, exactly as `chaoIndic()`
  does, so a variant that is not a probability distribution is measured the way the code measures it.
