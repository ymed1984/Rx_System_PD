"""Compare NRZ/OOK sensitivity with fixed and power-dependent PD bandwidth."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oma_ber import (
    BandwidthPoint,
    Photodiode,
    Receiver,
    effective_bandwidth_hz,
    oma_intervals_dbm,
    saturation_levels,
    sweep_oma,
    watt_to_dbm,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ER_DB = 6.0
TARGET_BER = 1e-12
PD = Photodiode(
    responsivity_a_per_w=0.8,
    dark_current_a=1e-9,
    saturation_model="static_1db",
    saturation_power_w=100e-6,
    bandwidth_3db_hz=40e9,
    # Illustrative data only. Each pair is average PD input in W and 3 dB bandwidth in Hz.
    bandwidth_curve=(
        BandwidthPoint(10e-6, 40e9),
        BandwidthPoint(50e-6, 32e9),
        BandwidthPoint(100e-6, 20e9),
        BandwidthPoint(200e-6, 10e9),
        BandwidthPoint(500e-6, 6e9),
        BandwidthPoint(1e-3, 4e9),
    ),
)
FIXED = replace(PD, bandwidth_curve=())
RX = Receiver(25e9, 10e-12, -150, symbol_rate_baud=50e9)
DC = replace(RX, symbol_rate_baud=None)
GRAY = "#52647b"
BLUE = "#215eac"
TEAL = "#007663"
ORANGE = "#ae4815"


def build_figure() -> Figure:
    """Plot bandwidth in GHz, effective current in µA and BER versus OMA in dBm."""
    levels = saturation_levels(ER_DB, PD)
    assert levels is not None
    pc_dbm = watt_to_dbm(levels.oma_w)
    oma_dbm = np.linspace(-22, 0.6, 453)
    cases = [
        ("Static only", FIXED, DC, GRAY, ":"),
        ("Fixed 40 GHz at 50 GBd", FIXED, RX, BLUE, "--"),
        ("Variable at 50 GBd", PD, RX, TEAL, "-"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8), layout="constrained")
    bandwidth, swing, ber, windows = axes.flat
    fig.suptitle(
        "PD bandwidth at high optical input    ·    NRZ/OOK    ·    ER 6 dB    ·    Pc 100 µW",
        fontsize=15,
        weight="semibold",
    )
    for ax in (bandwidth, swing, ber):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)

    # Render the interpolated curve in linear power units on a log axis.
    powers = [p.average_power_w * 1e6 for p in PD.bandwidth_curve]
    values = [p.bandwidth_3db_hz / 1e9 for p in PD.bandwidth_curve]
    bandwidth.set_xscale("log")
    bandwidth.axhline(40, color=BLUE, ls="--", lw=1.6)
    bandwidth.axhline(25, color=GRAY, ls=":", lw=1.5)
    bandwidth.text(165, 26.5, "25 GHz at 50 GBd", color=GRAY)
    bandwidth.axvline(levels.pavg_w * 1e6, color=ORANGE, ls=":")
    bandwidth.text(levels.pavg_w * 1e6 * 1.08, 4, "P1 = Pc", color=ORANGE)
    pavg_w = np.geomspace(5e-6, PD.bandwidth_curve[-1].average_power_w, 501)
    bandwidth.plot(
        pavg_w * 1e6,
        [effective_bandwidth_hz(p, PD) / 1e9 for p in pavg_w],
        color=TEAL,
        lw=2,
    )
    bandwidth.plot(powers, values, "o", ms=6, color=TEAL)
    bandwidth.set_xticks(powers, [f"{v:g}" for v in powers])
    bandwidth.set(
        title="Illustrative PD response",
        xlabel="Average PD input [µW]",
        ylabel="3 dB bandwidth [GHz]",
        ylim=(0, 44),
    )

    for label, pd, rx, color, style in cases:
        rows = sweep_oma(oma_dbm, ER_DB, pd, rx)
        swing.plot(
            oma_dbm,
            [r["effective_delta_i_a"] * 1e6 for r in rows],
            ls=style,
            color=color,
            lw=2,
            label=label,
        )
        error_rates = np.array([r["ber"] for r in rows])
        ber.semilogy(
            oma_dbm,
            np.ma.masked_less_equal(error_rates, 0),
            ls=style,
            color=color,
            lw=2,
        )
    for ax in (swing, ber):
        ax.axvline(pc_dbm, color=ORANGE, ls=":", lw=1.4)
        ax.set(xlabel="OMA [dBm]", xlim=(oma_dbm[0], oma_dbm[-1]))
    swing.legend(frameon=False, loc="upper left")
    swing.set(
        title="Current separation at the decision point",
        ylabel="Effective ΔI [µA]",
        ylim=(0, None),
    )
    ber.axhline(TARGET_BER, color=GRAY, ls=":", lw=1.4)
    ber.set(title="BER and target crossings at 50 GBd", ylabel="BER", ylim=(1e-40, 1))
    ber.text(-21.5, 2.5e-12, "Target 10⁻¹²", color=GRAY)

    # The endpoints include both crossings, even with BER above target at
    # both ends of the search range. Also compare a faster signaling rate.
    windows.spines[["left", "top", "right"]].set_visible(False)
    windows.set(
        title="OMA range meeting BER ≤ 10⁻¹²",
        xlabel="OMA [dBm]",
        xlim=(-17.5, 1.2),
        ylim=(-0.65, 3.8),
    )
    windows.set_yticks([])
    windows.grid(axis="x", alpha=0.2)
    windows.set_axisbelow(True)
    extra = ("Variable at 100 GBd", PD, replace(RX, symbol_rate_baud=100e9), TEAL, "-")
    for i, (label, pd, rx, color, _) in enumerate([*cases, extra]):
        (window,) = oma_intervals_dbm(TARGET_BER, ER_DB, pd, rx)
        lo, hi = window.lower_dbm, window.upper_dbm
        y = 3 - i
        windows.text(-17, y + 0.16, label, color=color, fontsize=10, va="bottom")
        windows.text(
            0.7,
            y + 0.16,
            f"{window.width_db:.2f} dB",
            color=color,
            ha="right",
            va="bottom",
            weight="semibold",
        )
        windows.plot([lo, hi], [y, y], "o-", color=color, lw=3, ms=5)
        for x in (lo, hi):
            windows.text(x, y - 0.1, f"{x:.2f}", ha="center", va="top", fontsize=9)
        if pd is PD and rx is RX:
            ber.axvspan(lo, hi, color=TEAL, alpha=0.09)
            ber.scatter([lo, hi], [TARGET_BER] * 2, color=TEAL, zorder=3)
        print(f"{label}    {lo:.3f} to {hi:.3f} dBm ({window.width_db:.3f} dB)")
    return fig


def main(argv: list[str] | None = None) -> None:
    """Report modeled OMA ranges in dBm and optionally show or save a PNG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save",
        nargs="?",
        const=Path("tmp/pd_bandwidth.png"),
        type=Path,
        help="Save a PNG, defaulting to tmp/pd_bandwidth.png.",
    )
    parser.add_argument("--show", action="store_true", help="Display the figure.")
    args = parser.parse_args(argv)
    fig = build_figure()
    try:
        if args.save is not None:
            path = REPO_ROOT / args.save
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=150)
            print(f"Saved figure to {path}")
        if args.show:
            plt.show()
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()
