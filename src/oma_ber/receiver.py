"""Receiver parameter containers."""

from dataclasses import dataclass

from oma_ber._validation import require_finite, require_non_negative, require_positive


@dataclass(frozen=True)
class Receiver:
    """Receiver noise and optional NRZ signal parameters.

    noise_bandwidth_hz is in Hz, input_current_noise_density_a_per_sqrt_hz
    is in A/sqrt(Hz), and rin_db_per_hz is in dB/Hz when provided.
    Set symbol_rate_baud (symbols/s) to apply the PD response at half
    that rate. The integrated noise bandwidth remains independent.
    """

    noise_bandwidth_hz: float
    input_current_noise_density_a_per_sqrt_hz: float
    rin_db_per_hz: float | None = None
    symbol_rate_baud: float | None = None

    def __post_init__(self) -> None:
        require_positive(self.noise_bandwidth_hz, "noise_bandwidth_hz")
        require_non_negative(
            self.input_current_noise_density_a_per_sqrt_hz,
            "input_current_noise_density_a_per_sqrt_hz",
        )
        if self.rin_db_per_hz is not None:
            require_finite(self.rin_db_per_hz, "rin_db_per_hz")
        if self.symbol_rate_baud is not None:
            require_positive(self.symbol_rate_baud, "symbol_rate_baud")
