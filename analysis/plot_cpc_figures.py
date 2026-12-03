"""Data figures for the CPC manuscript, drawn as one matched set.

Writes, into --out-dir:
  cpc_fig_reference_optics.pdf   PBE input against Jellison and Aspnes (n, alpha)
  cpc_fig_transition_model.pdf   16-centre reduction of the PBE eps2 spectrum
  cpc_fig_stage_optics.pdf       measured vs PBE input vs calibrated SBE probe
  cpc_fig_propagation_check.pdf  real-field UPPE operator against analytic fields

Inputs are read from tracked archive paths, except the SBE probe arrays, which
are outputs of archive/2026-12-02-manuscript-rerun/rerun.sh. Their SHA-256 values
are checked against that archive before plotting.

Usage, from the repository root:
  python analysis/plot_cpc_figures.py --out-dir /path/to/figures
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from uppe.uppe_2d import c0, eps0, propagate_uppe_2d  # noqa: E402

HBAR_EV_S = 6.582119569e-16
TEXT_WIDTH_IN = 5.24  # elsarticle preprint text width

# Colours shared with the TikZ workflow figure (Okabe-Ito).
C_MEAS = "#111111"
C_PBE = "#6B7280"
C_TRANS = "#B86E00"
C_SBE = "#0072B2"
C_UPPE = "#009E73"
WINDOW_EV = (1.5716, 2.9777)  # Jellison comparison window used in the paper

INPUTS = {
    "dielectric": "analysis/data/gaas_dielectric_reference.csv",
    "jellison": "analysis/data/gaas_exp_jellison_1992.csv",
    "aspnes": "analysis/data/gaas_exp_aspnes_1986.csv",
    "trans_e": "archive/2026-10-17-gaas-validation/inputs/transitions_E_eV.npy",
    "trans_f": "archive/2026-10-17-gaas-validation/inputs/transitions_f.npy",
}
PROBE = {
    "omega": "sbe/probe_omega_rad_s.npy",
    "alpha": "sbe/probe_alpha_m_inv.npy",
    "n": "sbe/probe_n_real.npy",
    "support": "sbe/probe_chi_support_mask.npy",
}
PROBE_HASHES = "archive/2026-12-02-manuscript-rerun/reports/baseline_outputs.sha256"
INPUT_HASHES = "archive/2026-12-02-manuscript-rerun/inputs.sha256"


def _style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 1.2,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
    })


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_hashes(manifest: Path, names: list[str], base: Path) -> None:
    recorded = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        recorded[Path(name).name] = digest
    for name in names:
        path = base / name
        want = recorded.get(path.name)
        if want is None:
            raise SystemExit(f"{path.name} is not listed in {manifest}")
        if _sha256(path) != want:
            raise SystemExit(f"hash mismatch for {path} against {manifest}")


def _csv(path: Path) -> dict[str, np.ndarray]:
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for key in rows[0]:
        try:
            out[key] = np.array([float(r[key]) for r in rows])
        except ValueError:
            continue
    return out


def _panel(ax, label: str, x: float = -0.02) -> None:
    ax.text(x, 1.02, f"({label})", transform=ax.transAxes, ha="right",
            va="bottom", fontweight="bold")


def _shade(ax) -> None:
    ax.axvspan(*WINDOW_EV, color="#000000", alpha=0.05, lw=0, zorder=0)


def fig_reference_optics(d, jel, asp, trans_e, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.15),
                             constrained_layout=True)
    a, b = axes
    for ax, key, scale in ((a, "alpha", 1e7), (b, "n", 1.0)):
        dkey = "alpha_m_inv" if key == "alpha" else "n"
        _shade(ax)
        ax.plot(d["energy_eV"], d[dkey] / scale, color=C_PBE, ls="--",
                lw=1.0, label="PBE input")
        ax.plot(jel["energy_eV"], jel[key] / scale, color=C_MEAS,
                label="Jellison 1992")
        ax.plot(asp["energy_eV"], asp[key] / scale, ls="none", marker="o",
                ms=3.2, mfc="white", mec=C_MEAS, mew=0.7, label="Aspnes 1986")
        ax.set_xlim(0.0, 6.0)
        ax.set_xlabel("Photon energy (eV)")
    ymax = a.get_ylim()[1]
    a.vlines(trans_e, 0.94 * ymax, ymax, color=C_TRANS, lw=0.8)
    a.text(trans_e.max() + 0.08, 0.97 * ymax, "centres", color=C_TRANS,
           fontsize=6.5, va="center")
    a.set_ylim(0, ymax)
    a.set_ylabel(r"$\alpha$ ($10^{7}$ m$^{-1}$)")
    b.set_ylabel(r"$n$")
    b.set_ylim(0, None)
    b.legend(loc="lower left", handlelength=1.8)
    _panel(a, "a")
    _panel(b, "b")
    fig.savefig(out / "cpc_fig_reference_optics.pdf")
    plt.close(fig)


def fig_transition_model(d, trans_e, trans_f, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 1.75),
                             constrained_layout=True,
                             gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})
    a, b, c = axes
    e, eps2 = d["energy_eV"], d["eps2_lf"]
    a.plot(e, eps2, color=C_PBE, ls="--", lw=1.0)
    a.vlines(trans_e, 0, np.interp(trans_e, e, eps2), color=C_TRANS, lw=0.9)
    a.set_xlim(0.0, 3.1)
    a.set_ylim(0, None)
    a.set_xlabel("Photon energy (eV)")
    a.set_ylabel(r"$\varepsilon_2^{\mathrm{lf}}$")

    b.vlines(trans_e, 0, trans_f, color=C_TRANS, lw=0.9)
    b.plot(trans_e, trans_f, ls="none", marker="o", ms=2.6, color=C_TRANS)
    b.set_xlim(1.3, 3.1)
    b.set_xticks([1.5, 2.0, 2.5, 3.0])
    b.set_ylim(0, None)
    b.set_xlabel("Photon energy (eV)")
    b.set_ylabel(r"$f_j$")

    idx = np.arange(1, len(trans_f) + 1)
    c.plot(idx, np.cumsum(trans_f), color=C_TRANS, marker="o", ms=2.6, lw=0.9)
    c.set_xlim(0.5, len(trans_f) + 0.5)
    c.set_ylim(0, 1.05)
    c.set_xticks([1, 4, 8, 12, 16])
    c.set_xlabel("Centre index $j$")
    c.set_ylabel(r"cumulative $f_j$")
    for ax, lab in zip(axes, "abc"):
        _panel(ax, lab)
    fig.savefig(out / "cpc_fig_transition_model.pdf")
    plt.close(fig)


def fig_stage_optics(d, jel, asp, probe, out: Path) -> None:
    e_probe = HBAR_EV_S * probe["omega"]
    keep = probe["support"].astype(bool) & (e_probe >= WINDOW_EV[0] - 0.05) \
        & (e_probe <= WINDOW_EV[1] + 0.05)
    order = np.argsort(e_probe[keep])
    e_sbe = e_probe[keep][order]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.15),
                             constrained_layout=True)
    a, b = axes
    sel_d = (d["energy_eV"] >= 1.45) & (d["energy_eV"] <= 3.05)
    for ax, key, dkey, pkey, scale in ((a, "alpha", "alpha_m_inv", "alpha", 1e7),
                                       (b, "n", "n", "n", 1.0)):
        ax.plot(jel["energy_eV"], jel[key] / scale, color=C_MEAS,
                label="Jellison 1992")
        ax.plot(asp["energy_eV"], asp[key] / scale, ls="none", marker="o",
                ms=3.2, mfc="white", mec=C_MEAS, mew=0.7, label="Aspnes 1986")
        ax.plot(d["energy_eV"][sel_d], d[dkey][sel_d] / scale, color=C_PBE,
                ls="--", lw=1.0, label="PBE input")
        y = np.abs(probe[pkey][keep][order]) if pkey == "alpha" \
            else probe[pkey][keep][order]
        ax.plot(e_sbe, y / scale, color=C_SBE, marker="o", ms=2.6, lw=1.0,
                label="calibrated SBE probe")
        lo, hi = WINDOW_EV[0] - 0.05, WINDOW_EV[1] + 0.05
        ax.set_xlim(lo, hi)
        vis = [jel[key][(jel["energy_eV"] >= lo) & (jel["energy_eV"] <= hi)],
               d[dkey][sel_d], y]
        ax.set_ylim(0, 1.12 * max(float(np.max(v)) for v in vis) / scale)
        ax.set_xlabel("Photon energy (eV)")
    a.set_ylabel(r"$|\alpha|$ ($10^{7}$ m$^{-1}$)")
    b.set_ylabel(r"$n$")
    a.legend(loc="upper left", handlelength=1.8)
    _panel(a, "a")
    _panel(b, "b")
    fig.savefig(out / "cpc_fig_stage_optics.pdf")
    plt.close(fig)
    return int(keep.sum())


def propagation_cases() -> dict:
    """Same manufactured fields as analysis/propagation_benchmark.py."""
    wavelength = 1.55e-6
    period = wavelength / c0
    time = np.arange(256) * period / 64
    x = np.arange(8) * 0.5e-6
    carrier = np.cos(2 * np.pi * time / period)
    field = np.broadcast_to(carrier, (len(x), len(time))).copy()
    zero = np.zeros_like(field)

    lossless = propagate_uppe_2d(x, time, field, zero, wavelength / (4 * 3.6), 1,
                                 background_index=3.6)[0]
    lossless_ref = np.cos(2 * np.pi * time / period - np.pi / 2)

    chi = 0.02
    dist = wavelength / 8
    src = eps0 * chi * field
    sourced = propagate_uppe_2d(x, time, field, src, dist, 1,
                                background_index=1.0, polarization_kind="full")[0]
    sourced16 = propagate_uppe_2d(x, time, field, src, dist / 16, 16,
                                  background_index=1.0, polarization_kind="full")[0]
    phase = 2 * np.pi * dist / wavelength
    sourced_ref = ((1 + chi / 2) * np.cos(2 * np.pi * time / period - phase)
                   - chi / 2 * carrier)

    x2 = np.arange(64) * 0.1e-6
    kx = 2 * np.pi / (len(x2) * (x2[1] - x2[0]))
    profile = np.cos(kx * x2)[:, None]
    q = np.sqrt((3.6 * 2 * np.pi / wavelength) ** 2 - kx ** 2)
    d2 = 1.2e-6
    out2 = propagate_uppe_2d(x2, time, profile * carrier[None, :],
                             np.zeros((len(x2), len(time))), d2, 1,
                             background_index=3.6)
    ref2 = profile * np.cos(2 * np.pi * time[None, :] / period - q * d2)
    return {
        "t_fs": time * 1e15, "input": carrier,
        "lossless": (lossless, lossless_ref),
        "sourced": (sourced, sourced_ref, sourced16),
        "transverse": (out2[0], ref2[0], float(np.max(np.abs(out2 - ref2)))),
    }


def fig_propagation_check(out: Path) -> dict:
    cs = propagation_cases()
    t = cs["t_fs"]
    sel = t <= 2 * t[64]  # two optical periods
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.0),
                             constrained_layout=True, sharey=True)
    titles = ("lossless background", "prescribed source", "transverse mode")
    errs = {}
    for ax, key, title in zip(axes, ("lossless", "sourced", "transverse"), titles):
        num, ref = cs[key][0], cs[key][1]
        err = cs[key][2] if key == "transverse" else float(np.max(np.abs(num - ref)))
        errs[key] = err
        ax.plot(t[sel], cs["input"][sel], color=C_PBE, ls=":", lw=0.9,
                label="input")
        ax.plot(t[sel], ref[sel], color=C_MEAS, lw=1.0, label="analytic")
        ax.plot(t[sel][::4], num[sel][::4], ls="none", marker="o", ms=2.6,
                color=C_UPPE, label="SBUP$^3$")
        ax.set_title(title, pad=3)
        ax.text(0.98, 0.98, _err_label(err), transform=ax.transAxes,
                fontsize=6.5, va="top", ha="right")
        ax.set_xlabel("Time (fs)")
        ax.set_ylim(-1.15, 1.55)
    errs["sourced_one_vs_16"] = float(np.max(np.abs(cs["sourced"][0] - cs["sourced"][2])))
    axes[0].set_ylabel("Field (unit input)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center",
               ncol=3, handlelength=1.6, columnspacing=1.2)
    for ax, lab in zip(axes, "abc"):
        _panel(ax, lab)
    fig.savefig(out / "cpc_fig_propagation_check.pdf")
    plt.close(fig)
    return errs


def _err_label(err: float) -> str:
    mant, exp = f"{err:.1e}".split("e")
    return rf"max $|\Delta E| = {mant}\times10^{{{int(exp)}}}$"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _style()

    _check_hashes(ROOT / INPUT_HASHES, [Path(INPUTS["trans_e"]).name,
                                        Path(INPUTS["trans_f"]).name],
                  ROOT / Path(INPUTS["trans_e"]).parent)
    _check_hashes(ROOT / PROBE_HASHES, list(PROBE.values()), ROOT)

    d = _csv(ROOT / INPUTS["dielectric"])
    jel = _csv(ROOT / INPUTS["jellison"])
    asp = _csv(ROOT / INPUTS["aspnes"])
    trans_e = np.load(ROOT / INPUTS["trans_e"])
    trans_f = np.load(ROOT / INPUTS["trans_f"])
    probe = {k: np.load(ROOT / v) for k, v in PROBE.items()}

    fig_reference_optics(d, jel, asp, trans_e, args.out_dir)
    fig_transition_model(d, trans_e, trans_f, args.out_dir)
    n_support = fig_stage_optics(d, jel, asp, probe, args.out_dir)
    errs = fig_propagation_check(args.out_dir)

    record = {
        "inputs": {k: _sha256(ROOT / v) for k, v in INPUTS.items()},
        "probe_arrays": {k: _sha256(ROOT / v) for k, v in PROBE.items()},
        "probe_support_points_plotted": n_support,
        "propagation_max_abs_error": errs,
        "script_sha256": _sha256(Path(__file__)),
    }
    (args.out_dir / "cpc_figures_record.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
