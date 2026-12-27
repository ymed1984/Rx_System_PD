"""Static PD response, derived NRZ levels and optional optical input ratings."""

from math import hypot, log10, sqrt
from typing import Literal

from oma_ber._validation import require_non_negative
from oma_ber.modulation import NRZLevels, nrz_levels_from_oma_er
from oma_ber.photodiode import Photodiode
from oma_ber.units import watt_to_dbm

# I(Pc)/(R0 * Pc) = 10**(-1/20) at the specified optical input Pc.
_SQRT_K = sqrt(10 ** (1 / 10) - 1)


def _gain(optical_power_w: float, pd: Photodiode) -> float:
    """Return the fraction of the linear static responsivity at this power."""
    require_non_negative(optical_power_w, "optical_power_w")
    if pd.saturation_model == "linear":
        return 1.0
    pc_w = pd.saturation_power_w
    assert pc_w is not None  # Validated by Photodiode.
    return pc_w / hypot(pc_w, _SQRT_K * optical_power_w)


def photocurrent_a(optical_power_w: float, pd: Photodiode) -> float:
    """Return dark-subtracted steady photocurrent in A at PD input power in W."""
    pc_w = pd.saturation_power_w
    if (
        pd.saturation_model == "static_1db"
        and pc_w is not None
        and optical_power_w > pc_w
    ):
        # The reciprocal form stays monotone when P greatly exceeds Pc.
        require_non_negative(optical_power_w, "optical_power_w")
        return pd.responsivity_a_per_w * pc_w / hypot(pc_w / optical_power_w, _SQRT_K)
    return pd.responsivity_a_per_w * optical_power_w * _gain(optical_power_w, pd)


def differential_responsivity_a_per_w(optical_power_w: float, pd: Photodiode) -> float:
    """Return the local slope dI/dP in A/W at PD input power in W."""
    return pd.responsivity_a_per_w * _gain(optical_power_w, pd) ** 3


def _modulation_gain(levels: NRZLevels, pd: Photodiode) -> float:
    """Compute (I1 - I0)/(R0 * OMA) without subtracting nearly equal currents."""
    # Rationalize the difference of P1*g1 and P0*g0 by their sum.
    g0 = _gain(levels.p0_w, pd)
    g1 = _gain(levels.p1_w, pd)
    if g1 == 0:
        return 0.0
    ratio = 1.0 / levels.er_linear
    return g0**2 * g1 * (1 + ratio) / (1 + ratio * g0 / g1)


def saturation_levels(er_db: float, pd: Photodiode) -> NRZLevels | None:
    """Return optical powers in W when P1 reaches the static 1 dB point.

    P0 = Pc / ER and Pavg = (Pc + P0) / 2 for equiprobable bits.
    ER is supplied in dB. Linear mode has no active compression reference.
    """
    reference = nrz_levels_from_oma_er(oma_w=1.0, er_db=er_db)
    if pd.saturation_model == "linear":
        return None
    pc_w = pd.saturation_power_w
    assert pc_w is not None
    # Scale the unit-OMA levels to P1 = Pc, preserving the extinction ratio.
    return nrz_levels_from_oma_er(pc_w / reference.p1_w, er_db)


def _margin_db(limit_w: float | None, power_w: float) -> float | None:
    if limit_w is None:
        return None
    return 10 * (log10(limit_w) - log10(power_w))


def _tightest(*values: float | None) -> float | None:
    return min((v for v in values if v is not None), default=None)


def input_power_margins_db(
    levels: NRZLevels, pd: Photodiode
) -> dict[str, float | None]:
    """Return headroom in dB for NRZ levels in W, negative above a limit.

    At fixed ER the P1 and Pavg margins to the same compression point
    coincide. Optional independent optical ratings can only tighten them.
    None denotes the absence of a limit.
    """
    pc_w = pd.saturation_power_w if pd.saturation_model == "static_1db" else None
    saturation_db = _margin_db(pc_w, levels.p1_w)
    level1_db = _tightest(saturation_db, _margin_db(pd.max_level1_power_w, levels.p1_w))
    average_db = _tightest(
        saturation_db, _margin_db(pd.max_average_power_w, levels.pavg_w)
    )
    return {
        "level1_margin_db": level1_db,
        "average_margin_db": average_db,
        "input_margin_db": _tightest(level1_db, average_db),
        "saturation_margin_db": saturation_db,
    }


def _oma_power_limit(
    er_db: float, pd: Photodiode, *, limit_to_saturation: bool
) -> tuple[float, Literal["power_limit", "saturation"]] | None:
    """Return the OMA ceiling in dBm and the constraint that sets it."""
    # Work in W until the last conversion so the search includes exactly
    # watt_to_dbm(saturation_levels(...).oma_w), even at a search bound.
    unit = nrz_levels_from_oma_er(oma_w=1.0, er_db=er_db)
    rated_w = _tightest(
        pd.max_level1_power_w / unit.p1_w
        if pd.max_level1_power_w is not None
        else None,
        pd.max_average_power_w / unit.pavg_w
        if pd.max_average_power_w is not None
        else None,
    )
    if limit_to_saturation:
        levels = saturation_levels(er_db, pd)
        if levels is not None and (rated_w is None or levels.oma_w < rated_w):
            return watt_to_dbm(levels.oma_w), "saturation"
    if rated_w is not None:
        return watt_to_dbm(rated_w), "power_limit"
    return None


def oma_power_limit_dbm(
    er_db: float, pd: Photodiode, *, limit_to_saturation: bool = True
) -> float | None:
    """Return the tightest PD-input OMA limit in dBm at ER in dB.

    Include the compression reference by default. Set limit_to_saturation
    to False to consider only separate optical ratings. None means unbounded.
    """
    limit = _oma_power_limit(er_db, pd, limit_to_saturation=limit_to_saturation)
    return limit[0] if limit is not None else None
