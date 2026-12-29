"""Estimate single-tone RF compression and NRZ operating margins for an 80 GHz PD."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oma_ber import (
    Photodiode,
    Receiver,
    calculate_ber_from_oma,
    db_to_linear,
    oma_intervals_dbm,
    photocurrent_a,
    rf_1db_input_power_w,
    rf_response,
    saturation_levels,
    watt_to_dbm,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PC_W = 1e-3
PD = Photodiode(
    responsivity_a_per_w=0.9,
    dark_current_a=1e-9,  # Assumed for the NRZ noise calculation.
    bandwidth_3db_hz=80e9,
    saturation_model="static_1db",
    saturation_power_w=PC_W,
)
ER_DB = 6.0
ER = db_to_linear(ER_DB)
DEPTH = (ER - 1) / (ER + 1)  # Match the optical extrema of the NRZ signal.
TONE_HZ = 50e9
RATE_BAUD = 100e9
TRIAL_OMA_DBM = -8.0
TARGET_BER = 1e-12
BLUE = "#205ea0"
TEAL = "#007665"
ORANGE = "#b84a16"
GRAY = "#51647b"


def receiver(rate_baud: float) -> Receiver:
    """Assume noise bandwidth in Hz equal to half the rate in symbols/s."""
    return Receiver(
        noise_bandwidth_hz=rate_baud / 2,
        input_current_noise_density_a_per_sqrt_hz=10e-12,
        rin_db_per_hz=-150,
        symbol_rate_baud=rate_baud,
    )


def nrz_1db_oma_dbm() -> float:
    """Find the OMA in dBm at 1 dB compression of the two-level current swing."""
    levels = saturation_levels(ER_DB, PD)
    assert levels is not None
    rx = receiver(RATE_BAUD)

    def residual(oma_dbm: float) -> float:
        row = calculate_ber_from_oma(oma_dbm, ER_DB, PD, rx)
        return row["modulation_compression_db"] - 1

    return brentq(residual, -40, watt_to_dbm(levels.oma_w))


def build_figure() -> Figure:
    """Compare RF output in dBm, compression in dB and NRZ input OMA in dBm."""
    rf_w = rf_1db_input_power_w(TONE_HZ, DEPTH, PD)
    assert rf_w is not None
    at_1db = rf_response(rf_w, TONE_HZ, DEPTH, PD)
    out_dbm = watt_to_dbm(at_1db.output_power_w)
    print(f"DC at Pc = {PC_W * 1e3:g} mW: {photocurrent_a(PC_W, PD) * 1e3:.4f} mA")
    print(
        f"RF 1 dB estimate at {TONE_HZ / 1e9:g} GHz, m = {DEPTH:.5f}: "
        f"Pavg = {rf_w * 1e3:.5f} mW, output = {out_dbm:.3f} dBm into 50 ohms"
    )

    fig, axes = plt.subplot_mosaic(
        [["output", "loss"], ["oma", "oma"]],
        figsize=(12.4, 7.7),
        height_ratios=[1.4, 1],
        layout="constrained",
    )
    output, loss, oma = axes["output"], axes["loss"], axes["oma"]
    fig.suptitle(
        "PD design estimate    ·    0.9 A/W    ·    fixed 80 GHz    ·    static 1 dB at 1 mW",
        fontsize=15,
        weight="semibold",
    )
    for ax in axes.values():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)

    powers_w = np.linspace(0.05, 1.1, 211) * PC_W
    tones = [rf_response(p, TONE_HZ, DEPTH, PD) for p in powers_w]
    inputs_mw = powers_w * 1e3
    for ax in (output, loss):
        ax.set(xlim=(0, 1.1), xlabel="Average optical input [mW]")
    output.set(
        title=f"RF fundamental at {TONE_HZ / 1e9:g} GHz   ·   m = {DEPTH:.2%}",
        ylabel="RF output into 50 Ω [dBm]",
    )
    output.plot(
        inputs_mw,
        [watt_to_dbm(r.linear_output_power_w) for r in tones],
        "--",
        color=GRAY,
        label="Low-input extrapolation",
    )
    output.plot(
        inputs_mw,
        [watt_to_dbm(r.output_power_w) for r in tones],
        color=BLUE,
        lw=2.4,
        label="Model",
    )
    output.plot(rf_w * 1e3, out_dbm, "o", color=BLUE)
    output.annotate(
        f"1 dB point\n{out_dbm:.2f} dBm",
        xy=(rf_w * 1e3, out_dbm),
        xytext=(0.65, -37),
        color=BLUE,
        arrowprops={"arrowstyle": "->", "color": BLUE},
    )
    output.legend(frameon=False)

    dc_db = [
        20 * np.log10(PD.responsivity_a_per_w * p / photocurrent_a(p, PD))
        for p in powers_w
    ]
    loss.set(
        title="Loss from the low-input reference",
        ylabel="Compression [dB]",
        ylim=(0, 3.8),
    )
    loss.plot(
        inputs_mw,
        [r.compression_db for r in tones],
        color=BLUE,
        lw=2.4,
        label="RF fundamental",
    )
    loss.plot(inputs_mw, dc_db, color=TEAL, lw=2.4, label="DC photocurrent")
    loss.axhline(1, ls=":", color=GRAY)
    for p, color in [(rf_w, BLUE), (PC_W, TEAL)]:
        loss.plot([p * 1e3] * 2, [0, 1], ":", color=color)
        loss.plot(p * 1e3, 1, "o", color=color)
        loss.annotate(
            f"{p * 1e3:.3f} mW",
            (p * 1e3, 1),
            xytext=(-6, 9),
            textcoords="offset points",
            ha="right",
            color=color,
        )
    loss.legend(loc="upper left", frameon=False)

    upper_dbm = nrz_1db_oma_dbm()
    oma.set(
        title="NRZ/OOK    ·    ER 6 dB    ·    BER ≤ 10⁻¹²    ·    current swing compression ≤ 1 dB",
        xlabel="PD input OMA [dBm]",
        xlim=(-17.5, -0.2),
        ylim=(-0.6, 2.9),
    )
    oma.spines["left"].set_visible(False)
    oma.tick_params(axis="y", length=0)
    oma.grid(False, axis="y")
    oma.axvline(TRIAL_OMA_DBM, color=ORANGE, ls="--", lw=1.5)
    oma.text(TRIAL_OMA_DBM + 0.15, 2.55, f"Trial {TRIAL_OMA_DBM:g} dBm", color=ORANGE)
    rates = [160e9, RATE_BAUD, 50e9]
    oma.set_yticks(range(len(rates)), [f"{r / 1e9:g} GBd" for r in rates])
    for y, rate in enumerate(rates):
        rx = receiver(rate)
        (window,) = oma_intervals_dbm(TARGET_BER, ER_DB, PD, rx, oma_dbm_max=upper_dbm)
        lo, hi = window.lower_dbm, window.upper_dbm
        color = BLUE if rate == RATE_BAUD else GRAY
        oma.plot([lo, hi], [y, y], "o-", color=color, lw=3)
        oma.text(lo - 0.2, y, f"{lo:.2f}", va="center", ha="right", color=color)
        oma.text(hi + 0.2, y, f"{hi:.2f}", va="center", color=color)
        print(
            f"{rate / 1e9:g} GBd, Bn = {rx.noise_bandwidth_hz / 1e9:g} GHz: "
            f"OMA {lo:.3f} to {hi:.3f} dBm"
        )
        if rate == RATE_BAUD:
            trial = calculate_ber_from_oma(TRIAL_OMA_DBM, ER_DB, PD, rx)
            print(
                f"  Trial {TRIAL_OMA_DBM:g} dBm: Pavg = {trial['pavg_w'] * 1e3:.4f} mW, "
                f"P1 = {trial['p1_w'] * 1e3:.4f} mW, swing loss = {trial['modulation_compression_db']:.3f} dB, "
                f"margins = {TRIAL_OMA_DBM - lo:.2f} / {hi - TRIAL_OMA_DBM:.2f} dB"
            )
    return fig


def main(argv: list[str] | None = None) -> None:
    """Print estimates and optionally show or save the figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save",
        nargs="?",
        const=Path("tmp/pd_rf.png"),
        type=Path,
        help="Save a PNG, defaulting to tmp/pd_rf.png.",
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
