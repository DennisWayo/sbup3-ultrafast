# Manuscript rerun on the corrected solver (2 December 2026)

This archive reruns the May 2026 manuscript study (release
`primary_jellison_20260520_081916`) on the corrected UPPE solver, from a clean
commit. The release itself was produced from commit `fcb91a39` with
`dirty: true`, so its code state cannot be recovered from Git. This rerun ties
the sequential-baseline metrics to a clean commit. It does not cover the
matched-discrete, GPAW 26.7 or response-grid results, which have their own
archives.

## Code and environment

- Commit: `624c32e292bbf9ab7ab62050f1b2aac78fc9ab2a` (`dirty: false` in
  `reports/run_primary_jellison.json`).
- Python 3.14.7, NumPy 2.4.5, Matplotlib 3.10.9. The release recorded Python
  3.14.0 with the same NumPy and Matplotlib versions.
- Command, from the repository root:
  `archive/2026-12-02-manuscript-rerun/rerun.sh /path/to/python`

## Inputs

`inputs.sha256` lists the SHA-256 recorded in the release freeze and run record
for every DFT and transition input. All seven matched before the solver ran
(`rerun.log`). The four DFT scalars are stored in `inputs/`. The transition
arrays and metadata come from `archive/2026-10-17-gaas-validation/inputs/` and
`archive/2026-10-17-solver-optics/legacy/`.

The run used the release exports: `SBUP3_DENSITY_M3=1.758546651023198e+28`,
`SBUP3_OSC_NORM_FACTOR=0.9592641193252643`, `SBUP3_POLARIZATION_SCALE=1`.

## Determinism

After the validation sweeps, the script reran the baseline and compared all 36
SBE and UPPE output arrays with the first pass. All matched byte for byte
(`reports/baseline_outputs.sha256`, `rerun.log`).

## Comparison with the manuscript

| Quantity | Manuscript (May 2026) | Rerun | Status |
|---|---|---|---|
| Jellison RMSE_norm(alpha_abs) | 0.2470 | 0.24703 | reproduces |
| Jellison RMSE_shape(alpha_abs) | 0.3602 | 0.36021 | reproduces |
| Jellison RMSE_norm(n) / shape(n) | 0.2600 / 0.2872 | 0.25999 / 0.28718 | reproduces |
| Jellison fitted alpha_abs scale | 1.1718 | 1.17178 | reproduces |
| Aspnes RMSE_norm(alpha_abs) / shape | 0.2575 / 0.4171 | 0.25750 / 0.41706 | reproduces |
| Aspnes RMSE_norm(n) / shape(n) | 0.2629 / 0.2944 | 0.26285 / 0.29439 | reproduces |
| Aspnes fitted alpha_abs scale | 1.0408 | 1.04080 | reproduces |
| Linearity ratio_Pmax | 1.999999430 | 1.9999994305 | reproduces |
| Sweep shape(alpha_abs) range | [0.36019, 0.36021] | [0.36019, 0.36021] | reproduces |
| Sweep shape(n) range | [0.28718, 0.28791] | [0.28718, 0.28791] | reproduces |
| UPPE output centroid shift | +0.01975 eV | -0.03651 eV | **changed (sign)** |
| UPPE output RMS-width change | +0.00905 eV (broadening) | -0.01266 eV (narrowing) | **changed (sign)** |
| UPPE energy proxy max | 1.09e88 | 2.82e8 | **changed** |
| Calibration J_tot | 0.55484 | 0.55158 | **not reproduced** |
| Calibration best density | 1.7585e28 m^-3 | 1.6794e28 m^-3 | **not reproduced** |
| Calibration RMSE_norm alpha / n | 0.48173 / 0.62021 | 0.47457 / 0.62086 | **not reproduced** |

The Jellison and Aspnes metrics agree to about 1e-14 relative. They are computed
from the SBE probe response, which the UPPE correction does not touch.

The UPPE diagnostics come from the corrected propagation operator. The release
field had a 1e88 energy proxy, consistent with the operator defect documented in
`archive/2026-10-17-solver-optics/`.

The calibration result depends on the SBE outputs present when it runs. The
release calibration (08:19:01 UTC) ran before the pinned run (08:19:16 UTC), on
outputs that are not recorded. Calibrating on the pinned-run outputs gives
`reports/calibration_primary_jellison.json`. Calibrating on default-density
outputs gives `reports/calibration_from_defaults/` (J_tot 0.56889, density
2.1142e28). Neither reproduces the release value of 0.55484. The pinned density
and oscillator factor used in every run above are unchanged.

## Figures

`figures/` holds all study figures rendered from these reports with
`analysis/plot_study_figures.py --paths-json`. F6 and the UPPE panels reflect the
corrected solver. Both panels of F4 show the rerun calibration, not the
release calibration.
