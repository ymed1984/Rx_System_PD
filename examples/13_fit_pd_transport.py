"""Calibrate synthetic PIN data at two biases and test a third, unused bias."""

from dataclasses import dataclass, replace
from math import log10
from pathlib import Path
import sys

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from examples import _transport_demo as demo
from examples._transport_demo import COLORS, CONDITIONS, FREQUENCIES_HZ, label
from oma_ber import (
    TransportFit,
    TransportPD,
    TransportResponse,
    TransportSample,
    find_transport_1db,
    fit_transport_pd,
    operating_point,
    small_signal_compression_db,
    small_signal_response_a_per_w,
    transport_bandwidth_hz,
)

TRAIN_BIASES_V = (1.2, 1.8)
TRAIN_POWERS_W = (20e-6, 100e-6, 250e-6, 500e-6, 750e-6, 1e-3)
TRAIN_FREQUENCIES_HZ = (5e9, *FREQUENCIES_HZ, 100e9)
# Independent Gaussian standard deviations for this demonstration only.
SIGMA_CURRENT_A = 1e-6
SIGMA_REAL_A_PER_W = 0.002
SIGMA_IMAG_A_PER_W = 0.003
VALIDATION_POWERS_W = np.linspace(0, 1e-3, 51)
SEARCH_END_W = 1.5e-3  # Numerical search only, not a rating.


def synthetic_samples(pd: TransportPD, seed: int) -> list[TransportSample]:
    """Generate noisy DC [A] and absolute complex response [A/W] at 1.2 and 1.8 V."""
    rng = np.random.default_rng(seed)
    samples = []
    for bias_v in TRAIN_BIASES_V:
        device = replace(pd, conditions=replace(pd.conditions, bias_v=bias_v))
        for power_w in TRAIN_POWERS_W:
            point = operating_point(power_w, device)
            current_a = point.photocurrent_a + rng.normal(0, SIGMA_CURRENT_A)
            responses = []
            for f in TRAIN_FREQUENCIES_HZ:
                z = small_signal_response_a_per_w(f, point, device)
                noise = complex(
                    rng.normal(0, SIGMA_REAL_A_PER_W), rng.normal(0, SIGMA_IMAG_A_PER_W)
                )
                responses.append(
                    TransportResponse(
                        frequency_hz=f,
                        response_a_per_w=z + noise,
                        sigma_real_a_per_w=SIGMA_REAL_A_PER_W,
                        sigma_imag_a_per_w=SIGMA_IMAG_A_PER_W,
                    )
                )
            samples.append(
                TransportSample(
                    bias_v=bias_v,
                    average_power_w=power_w,
                    photocurrent_a=current_a,
                    sigma_current_a=SIGMA_CURRENT_A,
                    responses=tuple(responses),
                )
            )
    return samples


def starting_devices() -> list[TransportPD]:
    """Use identical trial parameters for both devices, independent of the targets."""
    return [
        TransportPD(
            conditions=CONDITIONS,
            extraction_length_m=length_m,
            loss_rate_per_s=rate,
            generation_responsivity_a_per_w=generation,
            screening_v_per_c=screening,
        )
        for length_m, rate, generation, screening in (
            (50e-9, 3e10, 0.85, 1.5e15),
            (90e-9, 1e11, 1.05, 4e15),
            (120e-9, 2e11, 1.20, 7e15),
        )
    ]


@dataclass(frozen=True)
class Validation:
    """Signed prediction minus noise-free reference at the withheld bias."""

    current_error_a: np.ndarray
    bandwidth_error_hz: np.ndarray
    compression_error_db: dict[float, np.ndarray]
    inputs_1db_w: dict[float | None, tuple[float, float]]

    @property
    def input_1db_error_db(self) -> dict[float | None, float]:
        """Return optical power ratio errors in dB for DC and each RF tone [Hz]."""
        return {
            f: 10 * log10(fitted / true)
            for f, (true, fitted) in self.inputs_1db_w.items()
        }


def validate(reference: TransportPD, estimate: TransportPD) -> Validation:
    """Compare at the withheld bias, including 10 log10 of optical power ratios."""
    if (
        reference.conditions != estimate.conditions
        or reference.conditions.bias_v in TRAIN_BIASES_V
    ):
        raise ValueError(
            "Evaluation requires identical conditions at an unused bias_v."
        )

    def curves(pd: TransportPD) -> np.ndarray:
        points = [operating_point(p, pd) for p in VALIDATION_POWERS_W]
        return np.array(
            [
                [pt.photocurrent_a for pt in points],
                [transport_bandwidth_hz(pt, pd) for pt in points],
                *[
                    [small_signal_compression_db(f, pt, pd) for pt in points]
                    for f in FREQUENCIES_HZ
                ],
            ]
        )

    errors = curves(estimate) - curves(reference)
    inputs = {}
    for f in (None, *FREQUENCIES_HZ):
        crossings = [
            find_transport_1db(pd, frequency_hz=f, max_power_w=SEARCH_END_W)
            for pd in (reference, estimate)
        ]
        true, fitted = crossings
        if true.input_power_w is None or fitted.input_power_w is None:
            channel = "DC" if f is None else f"{f:g} Hz"
            raise RuntimeError(
                f"1 dB comparison unavailable at {channel}: {true.status}, {fitted.status}"
            )
        inputs[f] = true.input_power_w, fitted.input_power_w
    return Validation(
        errors[0],
        errors[1],
        dict(zip(FREQUENCIES_HZ, errors[2:], strict=True)),
        inputs,
    )


def report(
    name: str, reference: TransportPD, fit: TransportFit, check: Validation
) -> None:
    """Print fit diagnostics and maximum absolute errors at 1.5 V."""
    print(
        f"\n仮想 PD {name}   規格化残差 RMS {fit.weighted_rms:.4f}   ランク {fit.rank}/{len(fit.parameter_names)}"
    )
    print("特異値", " ".join(f"{v:.2f}" for v in fit.singular_values))
    for i, trial in enumerate(fit.trials, 1):
        print(
            f"初期値 {i}   RMS {trial.weighted_rms:.6f}"
            if trial.pd
            else f"初期値 {i}   {trial.message}"
        )
    for key in fit.parameter_names:
        value = getattr(fit.pd, key)
        truth = getattr(reference, key)
        print(
            f"{key}   真値 {truth:.6g}   推定 {value:.6g}   差 {(value / truth - 1):+.3%}"
        )
    print(
        f"検証時の最大絶対誤差   DC {max(abs(check.current_error_a)) * 1e6:.4f} µA   "
        f"帯域 {max(abs(check.bandwidth_error_hz)) * 1e-9:.4f} GHz"
    )
    for f, delta in check.input_1db_error_db.items():
        channel = "DC" if f is None else f"{f * 1e-9:g} GHz"
        true_w, estimated_w = check.inputs_1db_w[f]
        loss = (
            ""
            if f is None
            else f"   RF 圧縮の最大絶対誤差 {max(abs(check.compression_error_db[f])):.5f} dB"
        )
        print(
            f"{channel}   1 dB 入力 [mW]   真値 {true_w * 1e3:.6f}   推定 {estimated_w * 1e3:.6f}"
            f"   誤差 {delta:+.5f} dB{loss}"
        )


def build_figure(checks: dict[str, Validation]) -> Figure:
    """Plot signed prediction errors at the unused bias of 1.5 V."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    fig.subplots_adjust(
        left=0.09, right=0.97, top=0.79, bottom=0.09, hspace=0.57, wspace=0.25
    )
    demo.heading(
        fig,
        label("合成データでの校正と検証", "Synthetic calibration and validation"),
        label(
            "校正  1.2 V・1.8 V（雑音あり）     検証  1.5 V（推定値と雑音なしの真値の差）",
            "Fit at 1.2 and 1.8 V with noise     |     Test at 1.5 V against noise-free truth",
        ),
    )
    titles = [
        label("DC 光電流", "DC photocurrent"),
        label("3 dB 帯域", "3 dB bandwidth"),
        label("50 GHz の小信号 RF 圧縮", "Small-signal RF compression at 50 GHz"),
        label("1 dB に達する光入力", "Optical input at 1 dB compression"),
    ]
    for i, (ax, title, unit) in enumerate(
        zip(axes.flat, titles, ("µA", "GHz", "dB", "dB"), strict=True)
    ):
        ax.set_title(title, loc="left", weight="bold", pad=10)
        ax.set_ylabel(label("誤差", "Error") + f" [{unit}]")
        ax.axhline(0, color=demo.GRAY, lw=1.1)
        if i < 3:
            ax.set(
                xlim=(0, 1),
                xlabel=label("平均光入力 [mW]", "Average optical input [mW]"),
            )
    bars = axes[1, 1]
    bars.grid(False, axis="x")
    bars.set_xticks(range(4), ["DC", "25 GHz", "50 GHz", "80 GHz"])
    bars.set_xlabel(
        label(
            "光入力誤差 = 10 log₁₀(推定値 / 真値)",
            "Power error = 10 log₁₀(estimate / truth)",
        )
    )
    for name, check in checks.items():
        for ax, values in zip(
            axes.flat,
            (
                check.current_error_a * 1e6,
                check.bandwidth_error_hz * 1e-9,
                check.compression_error_db[50e9],
            ),
        ):
            ax.plot(VALIDATION_POWERS_W * 1e3, values, color=COLORS[name], lw=2.4)
        bars.bar(
            np.arange(4) + (-0.18 if name == "A" else 0.18),
            [check.input_1db_error_db[f] for f in (None, *FREQUENCIES_HZ)],
            width=0.34,
            color=COLORS[name],
        )
    return fig


def main(argv: list[str] | None = None) -> None:
    """Run the deterministic calibration and optionally save or display residuals."""
    args = demo.arguments(argv, __doc__, "pd_transport_fit.png")
    print("合成データのみ・実機精度は未評価   校正 1.2 V / 1.8 V   検証 1.5 V")
    checks = {}
    for name, reference in demo.devices().items():
        samples = synthetic_samples(reference, seed={"A": 1201, "B": 1202}[name])
        fit = fit_transport_pd(samples, starting_devices())
        checks[name] = validate(reference, fit.pd)
        report(name, reference, fit, checks[name])
    if args.save is not None or args.show:
        with plt.rc_context(demo.STYLE):
            demo.output(build_figure(checks), args)


if __name__ == "__main__":
    main()
