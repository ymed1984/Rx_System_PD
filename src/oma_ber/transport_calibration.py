"""Conditional inversion of three measured targets for the Level 2 PIN model."""

from dataclasses import dataclass
from math import expm1, log, pi, sqrt

from oma_ber._validation import require_positive
from oma_ber.transport import TransportConditions, TransportPD


@dataclass(frozen=True, kw_only=True)
class TransportTargets:
    """Collected slope in A/W, loaded half-power bandwidth in Hz and DC 1 dB input in W."""

    responsivity_a_per_w: float
    bandwidth_3db_hz: float
    dc_1db_input_power_w: float

    def __post_init__(self) -> None:
        require_positive(self.responsivity_a_per_w, "responsivity_a_per_w")
        require_positive(self.bandwidth_3db_hz, "bandwidth_3db_hz")
        require_positive(self.dc_1db_input_power_w, "dc_1db_input_power_w")


def calibrate_transport_pd(
    conditions: TransportConditions,
    targets: TransportTargets,
    *,
    loss_rate_per_s: float | None = None,
    extraction_length_m: float | None = None,
) -> TransportPD:
    """Infer a Level 2 PD given independent circuit and transport assumptions.

    Supply exactly one of loss_rate_per_s (1/s) or extraction_length_m (m).
    The bandwidth target includes the load. The static target is optical
    input in W at 1 dB loss of dark-subtracted DC photocurrent.
    """
    if conditions.dark_source is not None:
        raise ValueError(
            "Calibrate transport with fixed dark_current_a [A] before coupling."
        )
    if (loss_rate_per_s is None) == (extraction_length_m is None):
        raise ValueError(
            "Supply exactly one of loss_rate_per_s or extraction_length_m."
        )

    # Remove the known electrical pole from the low-input half-power condition.
    omega = 2 * pi * targets.bandwidth_3db_hz
    rc = conditions.rf_resistance_ohm * conditions.total_capacitance_f
    x = omega * rc
    if x >= 1 or rc >= 1 / omega:
        raise ValueError(
            "RF resistance times total_capacitance_f [s] leaves no transport time at bandwidth_3db_hz."
        )
    total_rate = omega * sqrt((1 + x * x) / ((1 - x) * (1 + x)))
    velocity = conditions.dark_velocity_m_per_s
    if loss_rate_per_s is not None:
        require_positive(loss_rate_per_s, "loss_rate_per_s for a finite DC 1 dB point")
        a0 = total_rate - loss_rate_per_s
        require_positive(a0, "extraction rate [1/s] after subtracting loss_rate_per_s")
        extraction_length_m = velocity / a0
    else:
        assert extraction_length_m is not None
        require_positive(extraction_length_m, "extraction_length_m")
        a0 = velocity / extraction_length_m
        loss_rate_per_s = total_rate - a0
        require_positive(
            loss_rate_per_s, "loss_rate_per_s inferred from extraction_length_m"
        )

    # Invert the velocity law at the specified static compression point.
    generation = targets.responsivity_a_per_w * (total_rate / a0)
    pc = targets.dc_1db_input_power_w
    current = targets.responsivity_a_per_w * pc * 10 ** (-1 / 20)
    bias = conditions.dark_bias_v - conditions.dc_path_resistance_ohm * current
    require_positive(bias, "junction bias [V] at dc_1db_input_power_w")
    charge = (generation * pc - current) / loss_rate_per_s
    require_positive(charge, "charge [C] at dc_1db_input_power_w")
    speed = current * extraction_length_m / charge
    require_positive(speed, "velocity [m/s] at dc_1db_input_power_w")
    ratio = speed / conditions.saturation_velocity_m_per_s
    if ratio >= 1:
        raise ValueError(
            "DC 1 dB point requires velocity >= saturation_velocity_m_per_s."
        )
    beta = conditions.velocity_exponent
    factor = (-expm1(beta * log(ratio))) ** (1 / beta)
    require_positive(factor, "inverse velocity law factor [dimensionless]")
    field = speed / (conditions.mobility_m2_per_v_s * factor)
    voltage = conditions.built_in_voltage_v + bias
    screening = voltage / charge * (voltage / (conditions.field_distance_m * field) - 1)
    return TransportPD(
        conditions=conditions,
        extraction_length_m=extraction_length_m,
        loss_rate_per_s=loss_rate_per_s,
        generation_responsivity_a_per_w=generation,
        screening_v_per_c=screening,
    )
