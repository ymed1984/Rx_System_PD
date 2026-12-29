"""Optical modulation level calculations for NRZ/OOK signals."""

from dataclasses import dataclass
from math import expm1, isclose, isfinite, log, log1p, ulp

from oma_ber._validation import require_positive, require_scalar
from oma_ber.units import db_to_linear

# Numerical round trips in W, not a measurement uncertainty (plan §3.1).
_REL_TOL = 1e-12
_DB_TO_LOG = log(10.0) / 10.0


@dataclass(frozen=True)
class NRZLevels:
    """Optical NRZ/OOK levels in watts (W) for a given OMA and ER."""

    p0_w: float
    p1_w: float
    pavg_w: float
    oma_w: float
    er_linear: float
    er_db: float


def _er_excess(er_db: float) -> float:
    """Compute E - 1 without cancellation near 0 dB."""
    require_scalar(er_db, "er_db [dB]")
    if er_db <= 0:
        raise ValueError(
            "er_db [dB] must correspond to an extinction ratio larger than 1."
        )
    try:
        # Preserve the legacy power conversion where subtraction is well conditioned.
        x = float(er_db) * _DB_TO_LOG
        excess = expm1(x) if x < log(2.0) else db_to_linear(float(er_db)) - 1
    except OverflowError as exc:
        raise ValueError("er_db [dB] exceeds the representable ratio.") from exc
    if not isfinite(excess) or 1 + excess <= 1:
        raise ValueError("er_db [dB] must give a finite, representable ratio above 1.")
    return excess


def _mean_w(p0_w: float, p1_w: float) -> float:
    total = p0_w + p1_w
    return total / 2 if isfinite(total) else p0_w + (p1_w - p0_w) / 2


def _checked(levels: NRZLevels) -> NRZLevels:
    """Check all six fields, including directly constructed optical inputs."""
    if not isinstance(levels, NRZLevels):
        raise ValueError("levels must be NRZLevels at the PD input [W].")
    p0, p1 = levels.p0_w, levels.p1_w
    require_positive(p0, "p0_w [W]")
    require_positive(p1, "p1_w [W]")
    if p1 <= p0:
        raise ValueError("p1_w must exceed p0_w [W] at floating-point precision.")
    require_positive(levels.pavg_w, "pavg_w [W]")
    require_positive(levels.oma_w, "oma_w [W]")
    require_scalar(levels.er_linear, "er_linear [1]")
    excess = _er_excess(levels.er_db)
    if levels.er_linear <= 1 or not isclose(
        levels.er_linear - 1, excess, rel_tol=_REL_TOL, abs_tol=2 * ulp(1.0)
    ):
        raise ValueError("er_linear [1] is inconsistent with er_db [dB].")
    # At small ER a whole endpoint can lie inside the relative tolerance.
    # Allow for rounding both endpoints when the mean itself was specified.
    mean = _mean_w(p0, p1)
    if (
        not p0 <= levels.pavg_w <= p1
        or not isclose(levels.pavg_w, mean, rel_tol=_REL_TOL)
        or abs(levels.pavg_w - mean) > max(levels.oma_w / 4, 2 * ulp(p1))
    ):
        raise ValueError("pavg_w is inconsistent with the two levels [W].")
    # Endpoints may have rounded separately. Check the independently specified
    # swing against ER as well, with no absolute floor on small positive OMA.
    if not isclose(levels.oma_w, p1 - p0, rel_tol=_REL_TOL, abs_tol=2 * ulp(p1)):
        raise ValueError("oma_w is inconsistent with p1_w - p0_w [W].")
    if not isclose(levels.oma_w / p0, excess, rel_tol=_REL_TOL):
        raise ValueError("oma_w and p0_w [W] are inconsistent with er_db [dB].")
    return levels


def _same_power(actual_w: float, expected_w: float, oma_w: float) -> bool:
    """Distinguish the two endpoints and the mean even at very small ER."""
    return isclose(actual_w, expected_w, rel_tol=_REL_TOL) and (
        abs(actual_w - expected_w) <= oma_w / 4
    )


def nrz_levels_from_oma_er(oma_w: float, er_db: float) -> NRZLevels:
    """Calculate equal-probability NRZ/OOK levels from OMA [W] and ER [dB]."""
    require_positive(oma_w, "oma_w")
    excess = _er_excess(er_db)
    p0 = oma_w / excess
    p1 = p0 + oma_w if excess < 1 else (1 + excess) * p0
    return _checked(NRZLevels(p0, p1, _mean_w(p0, p1), oma_w, 1 + excess, er_db))


def _levels_from_powers(p0_w: float, p1_w: float, oma_w: float) -> NRZLevels:
    """Use the known swing [W] even after loss or an additive background."""
    require_positive(p0_w, "p0_w [W]")
    require_positive(p1_w, "p1_w [W]")
    if p1_w <= p0_w:
        raise ValueError("p1_w must exceed p0_w [W].")
    excess = oma_w / p0_w
    er_db = log1p(excess) / _DB_TO_LOG
    return _checked(
        NRZLevels(p0_w, p1_w, _mean_w(p0_w, p1_w), oma_w, 1 + excess, er_db)
    )


def nrz_levels_from_p0_p1(p0_w: float, p1_w: float) -> NRZLevels:
    """Recover OMA [W], mean [W] and finite ER [dB] from two PD inputs [W]."""
    require_scalar(p0_w, "p0_w [W]")
    require_scalar(p1_w, "p1_w [W]")
    return _levels_from_powers(p0_w, p1_w, p1_w - p0_w)


def nrz_levels_from_average_er(average_power_w: float, er_db: float) -> NRZLevels:
    """Calculate equiprobable NRZ/OOK levels from mean power [W] and ER [dB]."""
    require_positive(average_power_w, "average_power_w [W]")
    excess = _er_excess(er_db)
    p0 = average_power_w / (1 + excess / 2)
    oma_w = p0 * excess
    return _checked(
        NRZLevels(p0, p0 + oma_w, average_power_w, oma_w, 1 + excess, er_db)
    )


def nrz_levels_from_p1_er(p1_w: float, er_db: float) -> NRZLevels:
    """Calculate equiprobable NRZ/OOK levels from optical 1 power [W] and ER [dB]."""
    require_positive(p1_w, "p1_w [W]")
    excess = _er_excess(er_db)
    p0 = p1_w / (1 + excess)
    return _checked(
        NRZLevels(p0, p1_w, _mean_w(p0, p1_w), p0 * excess, 1 + excess, er_db)
    )
