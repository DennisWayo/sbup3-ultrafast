#!/usr/bin/env bash
# Rerun of the May 2026 manuscript study (release primary_jellison_20260520_081916)
# on the corrected solver. Run from the repository root of a clean checkout:
#
#   archive/2026-12-02-manuscript-rerun/rerun.sh /path/to/python [/path/to/dft-scalars-dir]
#
# Inputs are checked against the SHA-256 values in the release freeze before any
# solver runs. The script refuses to start on a dirty tree.
set -euo pipefail

PY="${1:?usage: rerun.sh PYTHON [DFT_SCALAR_DIR]}"
SCALAR_SRC="${2:-archive/2026-12-02-manuscript-rerun/inputs}"
HERE="archive/2026-12-02-manuscript-rerun"
REPORTS="analysis/reports/study_rerun_20261202"

if [ -n "$(git status --porcelain --untracked-files=normal)" ]; then
  echo "refusing to run: working tree is dirty" >&2
  git status --porcelain >&2
  exit 1
fi
COMMIT="$(git rev-parse HEAD)"

# --- stage pinned inputs (ignored paths) and verify hashes -------------------
mkdir -p dft "$REPORTS"
cp archive/2026-10-17-gaas-validation/inputs/transitions_E_eV.npy dft/
cp archive/2026-10-17-gaas-validation/inputs/transitions_f.npy dft/
cp archive/2026-10-17-solver-optics/legacy/transitions_meta.json dft/
for f in omega0_rad_s.npy d_eff_Cm.npy E0_eV.npy f0.npy; do cp "$SCALAR_SRC/$f" dft/; done
shasum -a 256 -c "$HERE/inputs.sha256"

# --- release environment exports (release_freeze_primary_jellison_20260520_081916)
export SBUP3_DENSITY_M3=1.758546651023198e+28
export SBUP3_OSC_NORM_FACTOR=0.9592641193252643
export SBUP3_POLARIZATION_SCALE=1
export MPLBACKEND=Agg

# 1) primary sequential run + Jellison validation
"$PY" analysis/run_pipeline.py --mode sequential --validate \
  --ref-csv analysis/data/gaas_exp_jellison_1992.csv \
  --chi-eps 1e-12 --response-power-cutoff 1.0 --chi-max-ev 3.0 \
  --report-dir "$REPORTS"
OUTS="sbe/*.npy uppe/outputs/*.npy"
# shellcheck disable=SC2086
shasum -a 256 $OUTS > "$REPORTS/baseline_outputs.sha256"

# 2) calibration against Jellison (checks the pinned density / osc factor)
"$PY" analysis/calibrate_polarization_scale.py \
  --ref-csv analysis/data/gaas_exp_jellison_1992.csv --fit-channels alpha,n \
  --log10-ratio-min -8 --log10-ratio-max 8 \
  --out-json "$REPORTS/calibration_primary_jellison.json" \
  --write-env "$REPORTS/polarization_primary_jellison.env"

# 3) linearity, 4) convergence sweep, 5) Aspnes secondary validation
"$PY" analysis/validate_sbup3.py --report-dir "$REPORTS/linearity" \
  --ref-csv analysis/data/gaas_exp_jellison_1992.csv --linear-check --linear-amp 1e7
"$PY" analysis/validate_sbup3.py --report-dir "$REPORTS/convergence" \
  --ref-csv analysis/data/gaas_exp_jellison_1992.csv \
  --sweep-dt-as 5,2.5 --sweep-dz 1e-6,5e-7
"$PY" analysis/validate_sbup3.py --report-dir "$REPORTS/aspnes" \
  --ref-csv analysis/data/gaas_exp_aspnes_1986.csv

# 6) the validators rerun SBE/UPPE in place; restore the baseline arrays that
#    the figures read and require them to match step 1 bit for bit
"$PY" analysis/run_pipeline.py --mode sequential \
  --chi-eps 1e-12 --response-power-cutoff 1.0 --chi-max-ev 3.0 \
  --report-dir "$REPORTS/restore"
shasum -a 256 -c "$REPORTS/baseline_outputs.sha256"

echo "rerun complete at commit $COMMIT; reports in $REPORTS"
