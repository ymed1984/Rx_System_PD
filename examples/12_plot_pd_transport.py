"""Compare synthetic PIN transport to fixed-bandwidth, small-signal compression."""

from math import log10
from pathlib import Path
import sys

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from examples import _transport_demo as demo
from examples._transport_demo import COLORS, FREQUENCIES_HZ, GRAY, TARGETS, label
from oma_ber import (
    CompressionSearch,
    OperatingPoint,
    Photodiode,
    TransportDomainError,
    TransportPD,
    differential_responsivity_a_per_w,
    find_transport_1db,
    operating_point,
    photocurrent_a,
    rf_1db_input_power_w,
    small_signal_compression_db,
    transport_bandwidth_hz,
)

LEGACY = Photodiode(
    responsivity_a_per_w=TARGETS.responsivity_a_per_w,
    dark_current_a=0,
    bandwidth_3db_hz=TARGETS.bandwidth_3db_hz,
    saturation_model="static_1db",
    saturation_power_w=TARGETS.dc_1db_input_power_w,
)
POWERS_W = np.linspace(0, 1.05e-3, 211)
RF_END_W = 0.6e-3  # Zoom in on the crossings, independent of the DC 1 dB point.
SMALL_DEPTH = 1e-8  # Check the legacy tone integral in the infinitesimal limit.


def trace(pd: TransportPD) -> list[OperatingPoint]:
    """Sweep incident power [W] up to the last valid reverse-biased solution."""
    points = []
    for p in POWERS_W:
        try:
            points.append(operating_point(p, pd))
        except TransportDomainError:
            break
    return points


def crossings(pd: TransportPD) -> dict[float | None, CompressionSearch]:
    """Find static and small-signal 1 dB inputs [W] within the displayed ranges."""
    return {
        f: find_transport_1db(
            pd, max_power_w=POWERS_W[-1] if f is None else RF_END_W, frequency_hz=f
        )
        for f in (None, *FREQUENCIES_HZ)
    }


def crossing_label(result: CompressionSearch) -> str:
    """Describe a 1 dB input in mW or report why no crossing is shown."""
    if result.input_power_w is None:
        return result.status
    return f"{result.input_power_w * 1e3:.4f} mW"


def legacy_compression_db(power_w: float) -> float:
    """Return small-signal loss [dB] from dI/dP; a fixed pole cancels in the ratio."""
    slope = differential_responsivity_a_per_w(power_w, LEGACY)
    return 20 * log10(LEGACY.responsivity_a_per_w / slope)


def build_figure(devices: dict[str, TransportPD]) -> Figure:
    """Compare field, charge, DC, bandwidth and three RF tones vs optical power."""
    fig, axes = plt.subplots(3, 3, figsize=(14.5, 11.2))
    fig.subplots_adjust(
        left=0.065, right=0.98, top=0.83, bottom=0.065, hspace=0.53, wspace=0.30
    )
    demo.heading(
        fig,
        label(
            "光入力による電界・帯域・RF 圧縮の変化", "PIN transport and RF compression"
        ),
        label(
            "仮想 PD の比較     逆バイアス 1.5 V   /   負荷 50 Ω   /   低入力 0.9 A/W・80 GHz   /   静的 1 dB 点 1 mW",
            "Synthetic PINs at 1.5 V   /   50 Ω load   /   Low input 0.9 A/W and 80 GHz   /   DC 1 dB at 1 mW",
        ),
        legacy=True,
    )
    field, charge, slope, current, dc, bw = axes.flat[:6]
    rf_axes = axes[2]
    titles = [
        label("有効電界", "Effective field"),
        label("蓄積電荷", "Stored charge"),
        label("微分受光感度", "Differential responsivity"),
        label("DC 光電流", "DC photocurrent"),
        label("DC 圧縮", "DC compression"),
        label("3 dB 帯域", "3 dB bandwidth"),
        *[
            f"{f / 1e9:g} GHz  "
            + label("小信号 RF 圧縮", "Small-signal RF compression")
            for f in FREQUENCIES_HZ
        ],
    ]
    for ax, title, unit in zip(
        axes.flat,
        titles,
        ("MV/m", "fC", "A/W", "mA", "dB", "GHz", "dB", "dB", "dB"),
        strict=True,
    ):
        ax.set_title(
            f"{title}  [{unit}]", loc="left", weight="bold", fontsize=12, pad=10
        )
        ax.set_xlabel(label("平均光入力 [mW]", "Average optical input [mW]"))
        ax.set_xlim(0, (RF_END_W if ax in rf_axes else POWERS_W[-1]) * 1e3)
    for ax in (dc, *rf_axes):
        ax.axhline(1, color=GRAY, lw=1, ls=":")
    for ax in rf_axes:
        ax.set_ylim(0, 6)
        ax.text(
            0.04,
            0.89,
            label("1 dB 到達点", "1 dB input"),
            fontsize=10,
            color=demo.INK,
            transform=ax.transAxes,
        )

    # The legacy model has no carrier state. Its DC and RF reference curves
    # share the low-input targets, without adding a second pole to Level 2.
    mw = POWERS_W * 1e3
    dashed = dict(color=GRAY, ls="--", lw=1.7)
    slope.plot(
        mw, [differential_responsivity_a_per_w(p, LEGACY) for p in POWERS_W], **dashed
    )
    currents_a = [photocurrent_a(p, LEGACY) for p in POWERS_W]
    current.plot(mw, np.array(currents_a) * 1e3, **dashed)
    dc.plot(
        mw,
        [
            20 * log10(LEGACY.responsivity_a_per_w * p / i) if p else 0
            for p, i in zip(POWERS_W, currents_a, strict=True)
        ],
        **dashed,
    )
    bw.axhline(TARGETS.bandwidth_3db_hz / 1e9, **dashed)
    for ax, f in zip(rf_axes, FREQUENCIES_HZ, strict=True):
        ax.plot(mw, [legacy_compression_db(p) for p in POWERS_W], **dashed)
        legacy_w = rf_1db_input_power_w(f, SMALL_DEPTH, LEGACY)
        if legacy_w is not None:
            ax.scatter(legacy_w * 1e3, 1, color=GRAY, marker="D", s=32, zorder=4)
            ax.text(
                0.04,
                0.55,
                label("従来", "Legacy") + f"  {legacy_w * 1e3:.4f} mW",
                color=GRAY,
                transform=ax.transAxes,
            )

    for name, pd in devices.items():
        points = trace(pd)
        x = [pt.optical_power_w * 1e3 for pt in points]
        color = COLORS[name]
        style = dict(color=color, lw=2.3)
        field.plot(x, [pt.field_v_per_m / 1e6 for pt in points], **style)
        charge.plot(x, [pt.charge_c * 1e15 for pt in points], **style)
        slope.plot(x, [pt.differential_responsivity_a_per_w for pt in points], **style)
        current.plot(x, [pt.photocurrent_a * 1e3 for pt in points], **style)
        dc.plot(x, [pt.dc_compression_db for pt in points], **style)
        bw.plot(x, [transport_bandwidth_hz(pt, pd) / 1e9 for pt in points], **style)
        if x and x[-1] >= 0.5:
            at_half = transport_bandwidth_hz(operating_point(0.5e-3, pd), pd) / 1e9
            bw.scatter(0.5, at_half, s=35, color=color, zorder=4)
            dx, dy = (6, 6) if name == "A" else (-6, -16)
            bw.annotate(
                f"{at_half:.2f} GHz",
                (0.5, at_half),
                xytext=(dx, dy),
                ha="left" if dx > 0 else "right",
                textcoords="offset points",
                color=color,
            )
        results = crossings(pd)
        if results[None].input_power_w is not None:
            dc.scatter(
                results[None].input_power_w * 1e3, 1, s=42, color=demo.INK, zorder=4
            )
        for ax, f in zip(rf_axes, FREQUENCIES_HZ, strict=True):
            ax.plot(
                x, [small_signal_compression_db(f, pt, pd) for pt in points], **style
            )
            result = results[f]
            if result.input_power_w is not None:
                ax.scatter(
                    result.input_power_w * 1e3,
                    1,
                    color=color,
                    edgecolor="white",
                    s=52,
                    zorder=5,
                )
            ax.text(
                0.04,
                0.77 if name == "A" else 0.66,
                f"{name}   {crossing_label(result)}",
                color=color,
                transform=ax.transAxes,
                weight="bold",
            )
    for ax in (field, charge, current, dc):
        ax.set_ylim(bottom=0)
    return fig


def main(argv: list[str] | None = None) -> None:
    """Print the synthetic comparison and optionally save or display the figure."""
    args = demo.arguments(argv, __doc__, "pd_transport.png")
    devices = demo.devices()
    print("仮想 PD の数値比較   逆バイアス 1.5 V   負荷 50 Ω")
    for name, pd in devices.items():
        pt = operating_point(0.5e-3, pd)
        print(
            f"{name}   0.5 mW   {pt.field_v_per_m / 1e6:.3f} MV/m   {pt.charge_c * 1e15:.3f} fC   "
            f"{pt.photocurrent_a * 1e3:.6f} mA   {pt.dc_compression_db:.4f} dB DC   "
            f"{transport_bandwidth_hz(pt, pd) / 1e9:.3f} GHz"
        )
        for f, result in crossings(pd).items():
            channel = "DC" if f is None else f"{f / 1e9:g} GHz"
            print(f"  {channel}   1 dB 入力 {crossing_label(result)}")
    print(
        f"従来モデルの小信号 RF 1 dB 入力   {rf_1db_input_power_w(50e9, SMALL_DEPTH, LEGACY) * 1e3:.6f} mW"
    )
    if args.save is not None or args.show:
        with plt.rc_context(demo.STYLE):
            demo.output(build_figure(devices), args)


if __name__ == "__main__":
    main()
