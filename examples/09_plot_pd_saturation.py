"""Compare an illustrative static 1 dB PD model with the linear NRZ/OOK receiver."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oma_ber import (
    Photodiode,
    Receiver,
    calculate_ber_from_oma,
    oma_intervals_dbm,
    photocurrent_a,
    required_oma_dbm,
    saturation_levels,
    sweep_oma,
    watt_to_dbm,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ER_DB = 6.0
TARGET_BER = 1e-12
PC_W = 100e-6
LINEAR = Photodiode(responsivity_a_per_w=0.8, dark_current_a=1e-9)
STATIC = replace(LINEAR, saturation_model="static_1db", saturation_power_w=PC_W)
RX = Receiver(
    noise_bandwidth_hz=25e9,
    input_current_noise_density_a_per_sqrt_hz=10e-12,
    rin_db_per_hz=-150,
)

BLUE = "#195795"
TEAL = "#007967"
ORANGE = "#ba5118"


def responsivity_penalties_db() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return R0 in A/W and sensitivity penalties in dB at fixed Pc and fixed Ic."""
    values = np.linspace(0.3, 1.1, 17)
    fixed_pc_db = np.empty_like(values)
    fixed_ic_db = np.empty_like(values)
    for i, value in enumerate(values):
        pd = replace(STATIC, responsivity_a_per_w=float(value))
        linear = replace(LINEAR, responsivity_a_per_w=float(value))
        # Ic = R0 * Pc * 10**(-1/20). Holding Ic fixed requires Pc proportional to 1/R0.
        same_ic = replace(
            pd, saturation_power_w=PC_W * STATIC.responsivity_a_per_w / value
        )
        baseline = required_oma_dbm(TARGET_BER, ER_DB, linear, RX)
        fixed_pc_db[i] = required_oma_dbm(TARGET_BER, ER_DB, pd, RX) - baseline
        fixed_ic_db[i] = required_oma_dbm(TARGET_BER, ER_DB, same_ic, RX) - baseline
    return values, fixed_pc_db, fixed_ic_db


def build_figure() -> Figure:
    """Plot photocurrent, compression, BER and OMA penalty with units on each axis."""
    levels = saturation_levels(ER_DB, STATIC)
    assert levels is not None
    pc_oma_dbm = watt_to_dbm(levels.oma_w)
    (window,) = oma_intervals_dbm(TARGET_BER, ER_DB, STATIC, RX)
    (below_pc,) = oma_intervals_dbm(
        TARGET_BER, ER_DB, STATIC, RX, limit_to_saturation=True
    )
    linear_dbm = required_oma_dbm(TARGET_BER, ER_DB, LINEAR, RX)
    print(
        f"At P1 = Pc = {levels.p1_w * 1e6:.2f} uW, Pavg = {levels.pavg_w * 1e6:.2f} uW "
        f"and OMA = {pc_oma_dbm:.3f} dBm.\n"
        f"BER <= {TARGET_BER:g} from {window.lower_dbm:.3f} to {window.upper_dbm:.3f} dBm "
        f"({window.width_db:.3f} dB span, {window.lower_dbm - linear_dbm:.3f} dB sensitivity penalty).\n"
        f"With P1 <= Pc the upper bound is {below_pc.upper_dbm:.3f} dBm "
        f"({below_pc.width_db:.3f} dB span)."
    )
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    current, compression, ber, penalty = axes.flat
    fig.suptitle(
        f"Static photodiode compression   /   NRZ/OOK model   ·   ER {ER_DB:g} dB   ·   Target BER {TARGET_BER:g}",
        weight="semibold",
        fontsize=15,
    )
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
        ax.set_axisbelow(True)

    power_w = np.linspace(0, 5 * PC_W, 151)
    for pd, label, style, color in [
        (LINEAR, "Linear", "--", BLUE),
        (STATIC, "Static 1 dB", "-", TEAL),
    ]:
        current.plot(
            power_w * 1e6,
            [photocurrent_a(p, pd) * 1e6 for p in power_w],
            style,
            color=color,
            lw=2,
            label=label,
        )
    ic_ua = photocurrent_a(PC_W, STATIC) * 1e6
    current.scatter(PC_W * 1e6, ic_ua, color=ORANGE, zorder=3)
    current.annotate(
        f"Pc = {PC_W * 1e6:g} µW    Ic = {ic_ua:.1f} µA",
        (PC_W * 1e6, ic_ua),
        xytext=(12, -16),
        textcoords="offset points",
        color=ORANGE,
    )
    current.set(
        title="Photocurrent at 0.80 A/W",
        xlabel="Optical input [µW]",
        ylabel="Photocurrent [µA]",
    )
    current.legend(frameon=False)

    oma_dbm = np.linspace(-24.0, 2.0, 261)
    rows = sweep_oma(oma_dbm, ER_DB, STATIC, RX)
    ideal = sweep_oma(oma_dbm, ER_DB, LINEAR, RX)
    compression.plot(
        oma_dbm, [r["modulation_compression_db"] for r in rows], color=TEAL, lw=2
    )
    compression.axvline(pc_oma_dbm, color=ORANGE, ls=":")
    compression_db = calculate_ber_from_oma(pc_oma_dbm, ER_DB, STATIC, RX)[
        "modulation_compression_db"
    ]
    compression.scatter(pc_oma_dbm, compression_db, color=ORANGE, zorder=3)
    compression.annotate(
        f"{compression_db:.3f} dB",
        (pc_oma_dbm, compression_db),
        xytext=(-10, 14),
        textcoords="offset points",
        ha="right",
        color=ORANGE,
    )
    compression.text(
        0.04,
        0.88,
        f"P1 = Pc = {levels.p1_w * 1e6:.0f} µW\nPavg = {levels.pavg_w * 1e6:.2f} µW\nOMA = {pc_oma_dbm:.3f} dBm",
        transform=compression.transAxes,
        color=ORANGE,
        va="top",
        linespacing=1.5,
    )
    compression.set(
        title="Modulation current compression",
        xlabel="OMA [dBm]",
        ylabel="Compression [dB]",
    )

    ber.axvspan(
        window.lower_dbm, window.upper_dbm, color=TEAL, alpha=0.08, label="BER met"
    )
    ber.axvspan(
        below_pc.lower_dbm,
        below_pc.upper_dbm,
        color=TEAL,
        alpha=0.19,
        label=f"BER met, P1 ≤ Pc ({below_pc.width_db:.2f} dB)",
    )
    ber.axvline(pc_oma_dbm, color=ORANGE, ls=":")
    ber.axhline(TARGET_BER, color="#454f60", ls=":", label="Target BER")
    for data, style, color in [(ideal, "--", BLUE), (rows, "-", TEAL)]:
        values = np.array([r["ber"] for r in data])
        # Mask underflowed values in this view only. No BER floors enter the solver.
        ber.semilogy(
            oma_dbm, np.ma.masked_less_equal(values, 0), style, color=color, lw=2
        )
    for boundary in (window.lower_dbm, window.upper_dbm):
        ber.scatter(boundary, TARGET_BER, color=TEAL, zorder=3)
        ber.annotate(
            f"{boundary:.2f}",
            (boundary, TARGET_BER),
            xytext=(-6, 8),
            textcoords="offset points",
            ha="right",
            color=TEAL,
        )
    ber.set(
        title="BER window at 0.80 A/W",
        xlabel="OMA [dBm]",
        ylabel="BER",
        ylim=(1e-18, 1),
    )
    ber.legend(loc="upper center", framealpha=1, edgecolor="none", fontsize=9)

    responsivity, fixed_pc_db, fixed_ic_db = responsivity_penalties_db()
    penalty.plot(
        responsivity,
        fixed_pc_db,
        "o-",
        color=TEAL,
        label=f"Fixed Pc = {PC_W * 1e6:g} µW",
        ms=4,
    )
    penalty.plot(
        responsivity,
        fixed_ic_db,
        "--",
        color=ORANGE,
        label=f"Fixed Ic = {ic_ua:.1f} µA",
        lw=2,
    )
    penalty.set(
        title="Required OMA penalty relative to linear PD",
        xlabel="Responsivity [A/W]",
        ylabel="Penalty [dB]",
        ylim=(0, None),
    )
    penalty.legend(frameon=False)
    return fig


def main(argv: list[str] | None = None) -> None:
    """Print the example result and optionally save a PNG or display the plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save",
        nargs="?",
        type=Path,
        const=Path("tmp/pd_saturation.png"),
        help="Save a PNG, defaulting to tmp/pd_saturation.png.",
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
