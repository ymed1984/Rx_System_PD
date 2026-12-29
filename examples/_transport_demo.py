"""Shared synthetic cases and optional figure output for Level 2 examples."""

import argparse
from importlib import import_module
from pathlib import Path

from matplotlib import font_manager, pyplot as plt
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from oma_ber import TransportPD, calibrate_transport_pd

# The original text example remains the single source of reference conditions.
reference = (
    import_module(".12_pd_transport", __package__)
    if __package__
    else import_module("12_pd_transport")
)
CONDITIONS = reference.CONDITIONS
TARGETS = reference.TARGETS
FREQUENCIES_HZ = (25e9, 50e9, 80e9)
COLORS = {"A": "#006995", "B": "#c55216"}
GRAY = "#626d7e"
INK = "#172d43"
ROOT = Path(__file__).resolve().parents[1]


def devices() -> dict[str, TransportPD]:
    """Return example 12 devices A and B with loss times of 8 and 20 ps."""
    return {
        name: calibrate_transport_pd(
            CONDITIONS, TARGETS, loss_rate_per_s=1 / lifetime_s
        )
        for name, lifetime_s in (("A", 8e-12), ("B", 20e-12))
    }


_FONTS = {f.name for f in font_manager.fontManager.ttflist}
_JP_FONT = next(
    (
        f
        for f in (
            "Hiragino Sans",
            "Yu Gothic",
            "Meiryo",
            "Noto Sans CJK JP",
            "Noto Sans JP",
            "IPAexGothic",
        )
        if f in _FONTS
    ),
    None,
)
STYLE = {
    "font.family": ["DejaVu Sans", _JP_FONT] if _JP_FONT else ["DejaVu Sans"],
    "font.size": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#aab7c4",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": "#495e71",
    "ytick.color": "#495e71",
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": "#e4eaf0",
}


def label(ja: str, en: str) -> str:
    """Use English when no supported Japanese font is installed."""
    return ja if _JP_FONT else en


def heading(fig: Figure, title: str, detail: str, *, legacy: bool = False) -> None:
    """Label synthetic curves and separate them from the fixed-bandwidth model."""
    fig.text(0.065, 0.965, title, fontsize=18, weight="bold", va="top")
    fig.text(0.065, 0.905, detail, color=GRAY, fontsize=11, va="top")
    handles = [
        Line2D(
            [],
            [],
            color=color,
            lw=2.6,
            label=label(f"仮想 PD {name}", f"Synthetic {name}"),
        )
        for name, color in COLORS.items()
    ]
    if legacy:
        handles.append(
            Line2D(
                [], [], color=GRAY, ls="--", lw=2, label=label("従来モデル", "Legacy")
            )
        )
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.975),
        ncols=len(handles),
        frameon=False,
        columnspacing=1.3,
        handlelength=2,
    )


def arguments(
    argv: list[str] | None, description: str, filename: str
) -> argparse.Namespace:
    """Accept --save [path] and --show without writing by default."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--save",
        nargs="?",
        const=Path("tmp") / filename,
        type=Path,
        help=f"Save the figure (default tmp/{filename}).",
    )
    parser.add_argument("--show", action="store_true", help="Display the figure.")
    return parser.parse_args(argv)


def output(fig: Figure, args: argparse.Namespace) -> None:
    """Save or show a figure only on request, then release it."""
    try:
        if args.save is not None:
            path = ROOT / args.save
            path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(path, dpi=150)
            print(f"保存先  {path}")
        if args.show:
            plt.show()
    finally:
        plt.close(fig)
