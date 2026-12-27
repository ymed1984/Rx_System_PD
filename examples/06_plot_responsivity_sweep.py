"""Plot the required PD-input OMA for an illustrative NRZ/OOK Gaussian receiver."""

import argparse
from math import isclose
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oma_ber import Photodiode, Receiver, calculate_ber_from_oma, required_oma_dbm
from oma_ber.plotting import plot_required_oma_vs_responsivity

REPO_ROOT = Path(__file__).resolve().parents[1]
ER_DB = 6.0
DEFAULT_TARGET_BER = 1e-12
REFERENCE_RESPONSIVITY_A_PER_W = 0.8


def build_example_results(
    target_ber: float = DEFAULT_TARGET_BER,
) -> tuple[np.ndarray, np.ndarray]:
    """Return responsivity in A/W and the OMA in dBm needed for target_ber."""
    rx = Receiver(
        noise_bandwidth_hz=25e9,
        input_current_noise_density_a_per_sqrt_hz=10e-12,
        rin_db_per_hz=-150,
    )
    responsivity_a_per_w = np.linspace(0.3, 1.1, 17)
    oma_dbm = np.empty_like(responsivity_a_per_w)
    for index, value in enumerate(responsivity_a_per_w):
        pd = Photodiode(
            responsivity_a_per_w=float(value),
            dark_current_a=1e-9,
            bandwidth_3db_hz=40e9,
        )
        # At -200 dBm the example BER rounds to 0.5 across the sweep.
        # This brackets loose targets that already pass at the default -40 dBm.
        oma_dbm[index] = required_oma_dbm(
            target_ber=target_ber, er_db=ER_DB, pd=pd, rx=rx, oma_dbm_min=-200.0
        )
        # A Gaussian tail can underflow before the solver reaches a tiny target.
        achieved = calculate_ber_from_oma(float(oma_dbm[index]), ER_DB, pd, rx)["ber"]
        if not isclose(achieved, target_ber, rel_tol=1e-6):
            raise ValueError(
                f"Cannot resolve target BER {target_ber} at {value:.2f} A/W. "
                "Try a larger --target-ber."
            )
    return responsivity_a_per_w, oma_dbm


def main(argv: list[str] | None = None) -> None:
    """Plot required OMA in dBm versus responsivity in A/W, optionally saving a PNG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target-ber",
        type=float,
        default=DEFAULT_TARGET_BER,
        help="Target bit error ratio between 0 and 0.5 (default: %(default)s).",
    )
    parser.add_argument(
        "--save",
        nargs="?",
        type=Path,
        const=Path("tmp/responsivity_sweep.png"),
        help="Save a PNG, defaulting to tmp/responsivity_sweep.png.",
    )
    parser.add_argument("--show", action="store_true", help="Display the figure.")
    args = parser.parse_args(argv)

    try:
        responsivity, oma_dbm = build_example_results(args.target_ber)
    except ValueError as exc:
        parser.error(str(exc))

    fig, ax = plt.subplots(figsize=(8, 4.8), constrained_layout=True)
    plot_required_oma_vs_responsivity(responsivity, oma_dbm, ax=ax)
    fig.suptitle(
        "Required OMA vs. photodiode responsivity", fontsize=16, weight="semibold"
    )
    ax.set_title(
        f"NRZ/OOK Gaussian model    ·    Target BER {args.target_ber}    ·    ER {ER_DB:g} dB",
        fontsize=11,
        color="#425466",
        pad=12,
    )
    ax.set_xticks(responsivity[::2])
    ax.spines[["top", "right"]].set_visible(False)

    # Highlight the same photodiode responsivity as the single-point example.
    index = np.argmin(np.abs(responsivity - REFERENCE_RESPONSIVITY_A_PER_W))
    point = responsivity[index], oma_dbm[index]
    ax.scatter(*point, color="#c45118", edgecolor="white", s=90, zorder=3)
    ax.annotate(
        f"{point[0]:.2f} A/W\n{point[1]:.3f} dBm",
        xy=point,
        xytext=(10, 14),
        textcoords="offset points",
        color="#963b12",
        weight="semibold",
    )

    try:
        if args.save is not None:
            save_path = REPO_ROOT / args.save
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150)
            print(f"Saved figure to {save_path}")
        if args.show:
            plt.show()
        elif args.save is None:
            print(
                f"Target BER {args.target_ber}, ER {ER_DB:g} dB. Required OMA is "
                f"{oma_dbm[0]:.3f} dBm at {responsivity[0]:.2f} A/W, "
                f"{point[1]:.3f} dBm at {point[0]:.2f} A/W, "
                f"{oma_dbm[-1]:.3f} dBm at {responsivity[-1]:.2f} A/W."
            )
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()
