"""Photodiode parameter containers."""

from dataclasses import dataclass

from oma_ber._validation import require_non_negative, require_positive


def _validate_optional_positive(value: float | None, name: str) -> None:
    if value is not None:
        require_positive(value, name)


@dataclass(frozen=True)
class Photodiode:
    """Photodiode parameters with SI units.

    responsivity_a_per_w is in A/W, dark_current_a is in A,
    bandwidth_3db_hz is in Hz, capacitance_f is in F,
    saturation_power_w is in W, return_loss_db is in dB, and bias_v is in V.
    """

    responsivity_a_per_w: float
    dark_current_a: float
    bandwidth_3db_hz: float | None = None
    capacitance_f: float | None = None
    saturation_power_w: float | None = None
    return_loss_db: float | None = None
    bias_v: float | None = None

    def __post_init__(self) -> None:
        require_positive(self.responsivity_a_per_w, "responsivity_a_per_w")
        require_non_negative(self.dark_current_a, "dark_current_a")

        _validate_optional_positive(self.bandwidth_3db_hz, "bandwidth_3db_hz")
        _validate_optional_positive(self.capacitance_f, "capacitance_f")
        _validate_optional_positive(self.saturation_power_w, "saturation_power_w")
        _validate_optional_positive(self.return_loss_db, "return_loss_db")
        _validate_optional_positive(self.bias_v, "bias_v")
