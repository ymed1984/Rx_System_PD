"""Physical optical inputs and separate sensitivity-budget arithmetic."""

from dataclasses import dataclass, field
from typing import Literal

from oma_ber._validation import require_finite, require_non_negative, require_positive
from oma_ber.modulation import (
    NRZLevels,
    _levels_from_powers,
    nrz_levels_from_average_er,
    nrz_levels_from_oma_er,
    nrz_levels_from_p1_er,
)
from oma_ber.units import db_to_linear


@dataclass(frozen=True, kw_only=True)
class OpticalInput:
    """Record one physical input pair [W, dB], its plane and test purpose.

    Only TX inputs may specify common physical losses [dB]. Background [W]
    is added at the PD. The resulting levels are always at the PD plane.
    """

    source_plane: Literal["tx", "pd"]
    purpose: str
    oma_w: float | None = None
    er_db: float | None = None
    p0_w: float | None = None
    p1_w: float | None = None
    average_power_w: float | None = None
    losses_db: tuple[float, ...] = ()
    background_power_w: float = 0.0
    levels: NRZLevels = field(init=False)

    def __post_init__(self) -> None:
        if self.source_plane not in ("tx", "pd"):
            raise ValueError("source_plane must be physical 'tx' or 'pd'.")
        if not isinstance(self.purpose, str) or not self.purpose.strip():
            raise ValueError("purpose must describe the input case.")
        if not isinstance(self.losses_db, tuple):
            raise ValueError("losses_db must be a tuple of physical losses [dB].")
        if self.source_plane == "pd" and self.losses_db:
            raise ValueError("losses_db [dB] cannot be applied to a PD-plane input.")
        for loss_db in self.losses_db:
            require_non_negative(loss_db, "losses_db [dB]")
        for name in ("oma_w", "p0_w", "p1_w", "average_power_w"):
            power = getattr(self, name)
            if power is not None:
                require_positive(power, f"{name} [W]")
        require_non_negative(self.background_power_w, "background_power_w [W]")
        object.__setattr__(self, "levels", _pd_levels(self))


def _pd_levels(spec: OpticalInput) -> NRZLevels:
    """Apply physical loss once and preserve the swing when adding background."""
    transmission = db_to_linear(-sum(spec.losses_db))
    match spec.oma_w, spec.er_db, spec.p0_w, spec.p1_w, spec.average_power_w:
        case oma, er, None, None, None if oma is not None and er is not None:
            levels = nrz_levels_from_oma_er(oma * transmission, er)
        case None, None, p0, p1, None if p0 is not None and p1 is not None:
            levels = _levels_from_powers(
                p0 * transmission, p1 * transmission, (p1 - p0) * transmission
            )
        case None, er, None, None, avg if er is not None and avg is not None:
            levels = nrz_levels_from_average_er(avg * transmission, er)
        case None, er, None, p1, None if er is not None and p1 is not None:
            levels = nrz_levels_from_p1_er(p1 * transmission, er)
        case _:
            raise ValueError(
                "Specify one pair: p0_w and p1_w [W], or er_db [dB] with exactly one of oma_w, average_power_w, p1_w [W]."
            )
    if spec.background_power_w == 0:
        return levels
    return _levels_from_powers(
        levels.p0_w + spec.background_power_w,
        levels.p1_w + spec.background_power_w,
        levels.oma_w,
    )


def pd_input_oma_dbm(
    tx_oma_dbm: float,
    losses_db: list[float] | tuple[float, ...],
    margin_db: float = 0.0,
) -> float:
    """Calculate photodiode-input OMA in dBm from TX OMA and dB losses.

    tx_oma_dbm is the transmitter OMA in dBm. losses_db and margin_db are
    power penalties in dB. A nonzero margin gives a sensitivity budget only.
    Use zero margin for physical power, including overload checks.
    """
    require_finite(tx_oma_dbm, "tx_oma_dbm")
    if not isinstance(losses_db, list | tuple):
        msg = "losses_db must be a list or tuple of dB losses."
        raise ValueError(msg)
    for loss_db in losses_db:
        require_non_negative(loss_db, "losses_db values")
    require_non_negative(margin_db, "margin_db")

    return tx_oma_dbm - sum(losses_db) - margin_db
