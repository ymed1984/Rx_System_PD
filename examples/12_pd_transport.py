"""Reproduce two synthetic Level 2 PIN designs sharing three calibration targets."""

from cmath import phase
from math import degrees
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oma_ber import (
    TransportConditions,
    TransportTargets,
    calibrate_transport_pd,
    find_transport_1db,
    operating_point,
    small_signal_response_a_per_w,
    transport_bandwidth_hz,
)

# Assumptions for numerical verification only. The DC path excludes the RF load.
CONDITIONS = TransportConditions(
    wavelength_m=1550e-9,
    bias_v=1.5,
    dark_current_a=0.0,
    built_in_voltage_v=0.5,
    field_distance_m=400e-9,
    dc_path_resistance_ohm=10,
    series_resistance_ohm=10,
    load_ohm=50,
    total_capacitance_f=20e-15,
    mobility_m2_per_v_s=0.04,
    saturation_velocity_m_per_s=60e3,
    velocity_exponent=1.0,
)
TARGETS = TransportTargets(
    responsivity_a_per_w=0.9,
    bandwidth_3db_hz=80e9,
    dc_1db_input_power_w=1e-3,
)


def main() -> None:
    """Report static current in mA, bandwidth in GHz and RF 1 dB inputs in mW."""
    print("Synthetic Level 2 PIN examples | small-signal RF | 50 ohm load")
    for name, lifetime_ps in (("A", 8), ("B", 20)):
        pd = calibrate_transport_pd(
            CONDITIONS, TARGETS, loss_rate_per_s=1 / (lifetime_ps * 1e-12)
        )
        dark = operating_point(0.0, pd)
        dc = operating_point(TARGETS.dc_1db_input_power_w, pd)
        point = operating_point(0.5e-3, pd)
        print(
            f"\n{name} | loss time {lifetime_ps} ps | extraction length {pd.extraction_length_m * 1e9:.3f} nm"
        )
        print(
            f"Low input: {pd.responsivity_a_per_w:.3f} A/W, {transport_bandwidth_hz(dark, pd) * 1e-9:.3f} GHz"
        )
        print(
            f"DC at 1 mW: {dc.photocurrent_a * 1e3:.6f} mA, {dc.dc_compression_db:.3f} dB compression"
        )
        print(
            f"At 0.5 mW: {point.charge_c * 1e15:.3f} fC, {point.field_v_per_m * 1e-6:.3f} MV/m, "
            f"{transport_bandwidth_hz(point, pd) * 1e-9:.3f} GHz"
        )
        for frequency_hz in (25e9, 50e9, 80e9):
            response = small_signal_response_a_per_w(frequency_hz, point, pd)
            result = find_transport_1db(
                pd, frequency_hz=frequency_hz, max_power_w=1.5e-3
            )
            crossing = (
                f"{result.input_power_w * 1e3:.6f} mW"
                if result.input_power_w is not None
                else result.status
            )
            print(
                f"{frequency_hz / 1e9:g} GHz | RF 1 dB input {crossing} | "
                f"at 0.5 mW: {abs(response):.4f} A/W, {degrees(phase(response)):.1f} deg"
            )


if __name__ == "__main__":
    main()
