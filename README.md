# SBUP³-Ultrafast

SBUP³ couples semiconductor Bloch equations (SBE) to a unidirectional
pulse-propagation equation (UPPE) for femtosecond pulses in bulk GaAs. A
periodic PBE dielectric spectrum is reduced to 16 effective oscillators, their
Bloch dynamics give the polarization, and that polarization drives a real-field
propagator. Every stage writes its arrays, a metadata record and SHA-256
checksums.

![SBUP³ workflow](docs/figures/workflow.png)

## Install

Python 3.10 or newer with NumPy and Matplotlib.

```bash
git clone https://github.com/DennisWayo/sbup3-ultrafast.git
cd sbup3-ultrafast
```

`run_all.sh` creates `.venv` and installs these for you. To use conda instead:

```bash
conda env create -f environment.yml
conda activate sbup3
```

## Run

```bash
./run_all.sh
```

This runs SBE, then UPPE, then plots and validation, and takes about ten
seconds. Figures go to `analysis/figures/` and JSON reports to
`analysis/reports/`.

Common options:

```bash
./run_all.sh --mode coupling            # iterative SBE-UPPE loop
./run_all.sh --mode full                # sequential and coupled runs
./run_all.sh --no-setup --python PATH   # use an existing Python
./run_all.sh --help                     # all options
```

Tests:

```bash
python -m unittest discover -s tests
```

## Reproduce the paper

The CPC manuscript's sequential baseline was rerun from a clean commit
(`624c32e`). To repeat it from a clean checkout:

```bash
archive/2026-12-02-manuscript-rerun/rerun.sh /path/to/python
python analysis/plot_cpc_figures.py --out-dir figures
```

`rerun.sh` checks all seven DFT and transition inputs against their recorded
checksums before running, and refuses to start on a modified tree. See
[archive/2026-12-02-manuscript-rerun/README.md](archive/2026-12-02-manuscript-rerun/README.md)
for the reproduced values.

## GaAs optical input

The model starts from a periodic PBE dielectric calculation of GaAs, compared
here with measured data. The ticks mark the 16 effective oscillator centres
that the SBE stage integrates; the shaded band is the 1.57–2.98 eV window used
for calibration.

![GaAs optical input](docs/figures/reference_optics.png)

*(a) Absorption coefficient and (b) refractive index: PBE input (dashed),
Jellison 1992 (line) and Aspnes 1986 (circles).*

SBUP³ is a reduced model, not a first-principles simulation: the fitted
density and oscillator scale are model parameters, and the calibrated optical
constants do not match measured GaAs quantitatively.

## Layout

| Path | Contents |
| --- | --- |
| `sbe/` | reduced multi-transition SBE solver (RK4) |
| `uppe/` | real-field UPPE propagator |
| `coupling/` | iterative SBE-UPPE loop |
| `analysis/` | pipeline, calibration, validation and plotting |
| `dft/` | optional GPAW scripts for regenerating the dielectric input |
| `archive/` | dated, checksummed records of reported runs |
| `tests/` | unit tests |

Calibration, probe, dispersion and DFT options are described in
[docs/advanced.md](docs/advanced.md).

## License

MIT. See [LICENSE](LICENSE).
