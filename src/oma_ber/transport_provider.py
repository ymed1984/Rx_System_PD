"""Terminal data from a fixed, previously calibrated transport PD."""

from dataclasses import dataclass, field, replace
from math import isfinite, ulp

from scipy.integrate import quad

from oma_ber._validation import require_non_negative, require_positive
from oma_ber.link_budget import OpticalInput
from oma_ber.modulation import NRZLevels, _checked, nrz_levels_from_oma_er
from oma_ber.pd_range import PDPointError, PDRange, PowerDomain, PowerInterval
from oma_ber.pd_types import (
    Acquisition,
    Connection,
    PDCase,
    PDLevel,
    PDResponse,
    _require_connection,
)
from oma_ber.saturation import _margin_db
from oma_ber.transport import (
    OperatingPoint,
    TransportDomainError,
    TransportPD,
    _calibration_edge,
    _power_ceiling_w,
    _static_p1_reference,
    operating_point,
)
from oma_ber.transport_rf import small_signal_response_a_per_w, transport_bandwidth_hz

# Allow for two DC solves (dimensionless charge tolerance 1e-14). Switch
# before subtraction can lose the 1e-9 relative accuracy needed for the swing.
_SMALL_SWING_RATIO = 1e-4
_ENDPOINT_ULPS = 64


class TransportPointError(PDPointError, TransportDomainError):
    """A specified PD input [W] has no physical steady state."""


class TransportConvergenceError(RuntimeError):
    """Unresolved numerical evaluation at a PD input [W], not a physical limit."""

    def __init__(self, stage: str, optical_power_w: float, detail: str) -> None:
        self.stage = stage
        self.optical_power_w = optical_power_w
        super().__init__(f"{stage} at {optical_power_w!r} W: {detail}")


@dataclass(frozen=True)
class TransportPDProvider:
    """Evaluate terminal currents [A] and loaded response [A/W] without refitting.

    Supply the actual acquisition planes, circuit ID and temperature [K] in
    connection. The voltage [V], resistances [ohm] and wavelength [m] must
    match the device's operating conditions. Optional independent level-1
    and average ratings [W] affect inverse feasibility, never the currents.
    """

    pd: TransportPD
    connection: Connection
    max_level1_power_w: float | None = field(default=None, kw_only=True)
    max_average_power_w: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.pd, TransportPD):
            raise ValueError("pd must be a TransportPD.")
        _require_connection(self.connection)
        if self.max_level1_power_w is not None:
            require_positive(self.max_level1_power_w, "max_level1_power_w [W]")
        if self.max_average_power_w is not None:
            require_positive(self.max_average_power_w, "max_average_power_w [W]")
        config = self.pd.conditions
        if (
            config.dark_source is not None
            and self.connection.temperature_k != config.dark_source.temperature_k
        ):
            raise ValueError("Dark model temperature_k [K] mismatch.")
        for name in (
            "bias_v",
            "dc_path_resistance_ohm",
            "series_resistance_ohm",
            "load_ohm",
            "wavelength_m",
        ):
            actual, supplied = getattr(config, name), getattr(self.connection, name)
            if actual != supplied:
                raise ValueError(
                    f"{name} mismatch: PD {actual!r}, connection {supplied!r}."
                )

    def range_for_er(
        self, er_db: float, *, frequency_hz: float | None = None
    ) -> PDRange:
        """Physical powers [W] for the fixed ER [dB] and optional signal [Hz].

        The mean is needed even at explicit 0 Hz. A calibrated dark branch
        can impose an included voltage boundary before a physical limit.
        """
        nrz_levels_from_oma_er(1.0, er_db)
        if frequency_hz is not None:
            require_non_negative(frequency_hz, "frequency_hz [Hz]")
        ceiling_w = _power_ceiling_w(self.pd)
        domain = PowerDomain()
        if ceiling_w is not None:
            calibrated = _calibration_edge(self.pd)
            edge = PowerInterval(
                upper_w=ceiling_w,
                upper_closed=calibrated,
                upper_reason="calibration" if calibrated else "physical_limit",
            )
            domain = PowerDomain((edge,))
        pc_w, absence = _static_p1_reference(self.pd)
        return PDRange(
            level0=domain,
            level1=domain,
            average=domain if frequency_hz is not None else PowerDomain(),
            max_level1_power_w=self.max_level1_power_w,
            max_average_power_w=self.max_average_power_w,
            static_p1_w=pc_w,
            static_p1_source="transport_dc",
            static_p1_absence=absence,
        )

    def _point(self, power_w: float, stage: str) -> OperatingPoint:
        try:
            return operating_point(power_w, self.pd)
        except TransportDomainError as exc:
            raise TransportPointError(stage, power_w, str(exc)) from exc
        except (RuntimeError, ArithmeticError) as exc:
            raise TransportConvergenceError(stage, power_w, str(exc)) from exc

    def _level(self, power_w: float, stage: str) -> PDLevel:
        point = self._point(power_w, stage)
        return PDLevel(
            optical_power_w=power_w,
            photocurrent_a=point.photocurrent_a,
            dark_current_a=point.dark_current_a,
            dark_point=point.dark_point,
            differential_responsivity_a_per_w=point.differential_responsivity_a_per_w,
            connection=self.connection,
        )

    def evaluate_dc(self, optical_power_w: float) -> PDLevel:
        """Solve one DC point [W] including darkness for current [A] and slope [A/W]."""
        require_non_negative(optical_power_w, "optical_power_w [W]")
        return self._level(optical_power_w, "dc")

    def _response(self, power_w: float, frequency_hz: float | None) -> PDResponse:
        if frequency_hz is None:
            return PDResponse(
                average_power_w=power_w,
                frequency_hz=None,
                bandwidth_3db_hz=None,
                connection=self.connection,
            )
        point = self._point(power_w, "average")
        try:
            h = small_signal_response_a_per_w(frequency_hz, point, self.pd)
            bandwidth_hz = transport_bandwidth_hz(point, self.pd)
        except (ArithmeticError, RuntimeError) as exc:
            raise TransportConvergenceError("average", power_w, str(exc)) from exc
        # A finite frequency in this two-pole model has no transmission zero.
        # Do not interpret numerical overflow/underflow as a physical edge.
        if not (0 < abs(h) < float("inf") and 0 < bandwidth_hz < float("inf")):
            raise TransportConvergenceError(
                "average", power_w, f"Unresolved RF response at {frequency_hz:g} Hz."
            )
        return PDResponse(
            average_power_w=power_w,
            frequency_hz=frequency_hz,
            bandwidth_3db_hz=bandwidth_hz,
            connection=self.connection,
            response_a_per_w=h,
            dc_slope_a_per_w=point.differential_responsivity_a_per_w,
        )

    def _integrated_swing(self, levels: NRZLevels) -> float:
        # Integrate over a unit interval so the absolute tolerance cannot
        # erase a weak signal. Use the original OMA, even for adjacent floats.
        def slope(t: float) -> float:
            power_w = levels.p0_w + t * (levels.p1_w - levels.p0_w)
            return self._point(power_w, "swing").differential_responsivity_a_per_w

        result = quad(slope, 0.0, 1.0, epsabs=0, epsrel=1e-10, full_output=1)
        if len(result) > 3:
            raise TransportConvergenceError("swing", levels.pavg_w, result[3])
        swing_a = levels.oma_w * result[0]
        if not isfinite(swing_a) or swing_a <= 0:
            raise TransportConvergenceError(
                "swing", levels.pavg_w, "Unresolved DC swing [A]."
            )
        return swing_a

    def evaluate(
        self, levels: NRZLevels | OpticalInput, *, frequency_hz: float | None = None
    ) -> PDCase:
        """Evaluate both DC levels [W] and optionally the mean RF point [Hz].

        None skips RF. Zero Hz retains the RF load. The DC swing [A] is
        unfiltered. A valid loaded response can lie outside the NRZ model.
        """
        optical_input = None
        if isinstance(levels, OpticalInput):
            optical_input = levels
            levels = levels.levels
        _checked(levels)
        if frequency_hz is not None:
            require_non_negative(frequency_hz, "frequency_hz [Hz]")

        low = self._level(levels.p0_w, "level0")
        response = self._response(levels.pavg_w, frequency_hz)
        high = self._level(levels.p1_w, "level1")
        delta = high.decision_current_a - low.decision_current_a
        if delta <= _SMALL_SWING_RATIO * high.decision_current_a:
            delta = self._integrated_swing(levels)
            # Independent charge solves can reverse nearly equal endpoints.
            # Reconcile only within the solver's floating-point error budget.
            predicted = low.decision_current_a + delta
            if abs(predicted - high.decision_current_a) > max(
                _ENDPOINT_ULPS * ulp(high.decision_current_a), 1e-9 * delta
            ):
                raise TransportConvergenceError(
                    "swing",
                    levels.pavg_w,
                    "DC currents and integrated slope disagree [A].",
                )
            high = replace(
                high, photocurrent_a=predicted * self.pd.conditions.dark_feedback
            )
        acquisition = None
        if low.dark_point is not None:
            model = low.dark_point.model
            acquisition = Acquisition(
                device_id=model.device_id,
                source=model.source,
                role="calibration",
                connection=self.connection,
            )
        return PDCase(
            acquisition=acquisition,
            levels=levels,
            level0=low,
            level1=high,
            response=response,
            delta_i_a=delta,
            reference_responsivity_a_per_w=self.pd.responsivity_a_per_w,
            source="transport" if low.dark_point is None else "transport_coupled",
            optical_input=optical_input,
            level1_rating_margin_db=_margin_db(self.max_level1_power_w, levels.p1_w),
            average_rating_margin_db=_margin_db(
                self.max_average_power_w, levels.pavg_w
            ),
        )
