"""Receiver-independent evaluation of a static photodiode at a fixed load."""

from dataclasses import dataclass

from oma_ber._validation import require_non_negative
from oma_ber.bandwidth import effective_bandwidth_hz
from oma_ber.link_budget import OpticalInput
from oma_ber.modulation import NRZLevels, _checked, nrz_levels_from_oma_er
from oma_ber.pd_range import PDRange, PowerDomain, PowerInterval
from oma_ber.pd_types import (
    Connection,
    PDCase,
    PDLevel,
    PDResponse,
    _require_connection,
)
from oma_ber.photodiode import Photodiode
from oma_ber.saturation import (
    _margin_db,
    _modulation_gain,
    differential_responsivity_a_per_w,
    photocurrent_a,
)


@dataclass(frozen=True)
class StaticPDProvider:
    """Use a linear or static 1 dB PD characterized at the given connection.

    Bias [V] and load [ohm] describe the supplied characteristics. This model
    does not predict how the device changes at a different bias or load.
    """

    pd: Photodiode
    connection: Connection

    def __post_init__(self) -> None:
        if not isinstance(self.pd, Photodiode):
            raise ValueError("pd must be a Photodiode.")
        _require_connection(self.connection)
        if self.pd.bias_v is not None and self.pd.bias_v != self.connection.bias_v:
            raise ValueError(
                f"bias_v mismatch: PD {self.pd.bias_v} V, connection {self.connection.bias_v} V."
            )

    def range_for_er(
        self, er_db: float, *, frequency_hz: float | None = None
    ) -> PDRange:
        """Return optical limits [W] at fixed ER [dB] for signal evaluation [Hz]."""
        nrz_levels_from_oma_er(1.0, er_db)
        pd = self.pd
        if frequency_hz is not None:
            require_non_negative(frequency_hz, "frequency_hz [Hz]")
            if pd.bandwidth_3db_hz is None:
                raise ValueError("A signal response requires bandwidth_3db_hz [Hz].")
        elif pd.bandwidth_curve:
            raise ValueError(
                "BER with a bandwidth curve requires symbol_rate_baud [Bd]."
            )
        knots = tuple(point.average_power_w for point in pd.bandwidth_curve)
        static = pd.saturation_model == "static_1db"
        return PDRange(
            average=PowerDomain((PowerInterval(upper_w=knots[-1]),), knots)
            if knots
            else PowerDomain(),
            max_level1_power_w=pd.max_level1_power_w,
            max_average_power_w=pd.max_average_power_w,
            static_p1_w=pd.saturation_power_w if static else None,
            static_p1_source=pd.saturation_model,
            static_p1_absence=None if static else "not_applicable",
        )

    def evaluate_dc(self, optical_power_w: float) -> PDLevel:
        """Evaluate one input [W], including darkness, for DC [A] and slope [A/W]."""
        require_non_negative(optical_power_w, "optical_power_w [W]")
        return PDLevel(
            optical_power_w=optical_power_w,
            photocurrent_a=photocurrent_a(optical_power_w, self.pd),
            dark_current_a=self.pd.dark_current_a,
            differential_responsivity_a_per_w=differential_responsivity_a_per_w(
                optical_power_w, self.pd
            ),
            connection=self.connection,
        )

    def evaluate(
        self, levels: NRZLevels | OpticalInput, *, frequency_hz: float | None = None
    ) -> PDCase:
        """Evaluate PD-plane levels [W] and optionally a signal frequency [Hz].

        None skips bandwidth lookup. A frequency of 0 Hz still requires a
        valid bandwidth at the mean input. DC currents [A] are never filtered.
        """
        optical_input = None
        if isinstance(levels, OpticalInput):
            optical_input = levels
            levels = levels.levels
        _checked(levels)
        pd = self.pd
        # A fixed value is known even without a requested frequency. A curve
        # requires a lookup at the mean, which is optional for DC-only cases.
        bandwidth_hz = None if pd.bandwidth_curve else pd.bandwidth_3db_hz
        if frequency_hz is not None:
            require_non_negative(frequency_hz, "frequency_hz [Hz]")
            bandwidth_hz = effective_bandwidth_hz(levels.pavg_w, pd)
        response = PDResponse(
            average_power_w=levels.pavg_w,
            frequency_hz=frequency_hz,
            bandwidth_3db_hz=bandwidth_hz,
            connection=self.connection,
            has_bandwidth_curve=bool(pd.bandwidth_curve),
        )
        static = pd.saturation_model == "static_1db"
        gain = _modulation_gain(levels, pd) if static else 1.0
        return PDCase(
            levels=levels,
            level0=self.evaluate_dc(levels.p0_w),
            level1=self.evaluate_dc(levels.p1_w),
            response=response,
            delta_i_a=pd.responsivity_a_per_w * levels.oma_w * gain,
            reference_responsivity_a_per_w=pd.responsivity_a_per_w,
            source=pd.saturation_model,
            optical_input=optical_input,
            level1_rating_margin_db=_margin_db(pd.max_level1_power_w, levels.p1_w),
            average_rating_margin_db=_margin_db(pd.max_average_power_w, levels.pavg_w),
            static_p1_margin_db=_margin_db(pd.saturation_power_w, levels.p1_w)
            if static
            else None,
        )
