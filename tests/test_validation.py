"""Non-finite physical inputs must be rejected before calculations or root finding."""

from collections.abc import Callable
from math import inf, nan

import numpy as np
import pytest

import oma_ber as ob


@pytest.mark.parametrize("bad", [nan, inf, -inf])
@pytest.mark.parametrize(
    ("name", "call"),
    [
        ("dbm", ob.dbm_to_watt),
        ("watt", ob.watt_to_dbm),
        ("db", ob.db_to_linear),
        ("value", ob.linear_to_db),
        ("rin_db_per_hz", ob.rin_db_per_hz_to_linear),
        ("oma_w", lambda x: ob.nrz_levels_from_oma_er(x, 6.0)),
        ("er_db", lambda x: ob.nrz_levels_from_oma_er(1e-4, x)),
        ("responsivity_a_per_w", lambda x: ob.Photodiode(x, 0.0)),
        ("dark_current_a", lambda x: ob.Photodiode(0.8, x)),
        ("capacitance_f", lambda x: ob.Photodiode(0.8, 0.0, capacitance_f=x)),
        ("noise_bandwidth_hz", lambda x: ob.Receiver(x, 1e-11)),
        ("input_current_noise_density_a_per_sqrt_hz", lambda x: ob.Receiver(25e9, x)),
        ("rin_db_per_hz", lambda x: ob.Receiver(25e9, 1e-11, x)),
        ("current_a", lambda x: ob.shot_noise_rms_a(x, 0.0, 25e9)),
        ("dark_current_a", lambda x: ob.shot_noise_rms_a(1e-6, x, 25e9)),
        ("bandwidth_hz", lambda x: ob.shot_noise_rms_a(1e-6, 0.0, x)),
        ("input_noise_density_a_per_sqrt_hz", lambda x: ob.tia_noise_rms_a(x, 25e9)),
        ("bandwidth_hz", lambda x: ob.tia_noise_rms_a(1e-11, x)),
        ("responsivity_a_per_w", lambda x: ob.rin_noise_rms_a(x, 1e-4, None, 25e9)),
        ("optical_power_w", lambda x: ob.rin_noise_rms_a(0.8, x, None, 25e9)),
        ("rin_db_per_hz", lambda x: ob.rin_noise_rms_a(0.8, 1e-4, x, 25e9)),
        ("bandwidth_hz", lambda x: ob.rin_noise_rms_a(0.8, 1e-4, None, x)),
        ("mu0_a", lambda x: ob.optimum_threshold(x, 1.0, 0.1, 0.2)),
        ("mu1_a", lambda x: ob.optimum_threshold(0.0, x, 0.1, 0.2)),
        ("sigma0_a", lambda x: ob.optimum_threshold(0.0, 1.0, x, 0.2)),
        ("sigma1_a", lambda x: ob.optimum_threshold(0.0, 1.0, 0.1, x)),
        ("threshold_a", lambda x: ob.ber_for_threshold(0.0, 1.0, 0.1, 0.2, x)),
        ("q_rx", ob.ber_from_q),
        ("x", ob.qfunc),
        ("x", lambda x: ob.qfunc(np.array([0.0, x]))),
        ("tx_oma_dbm", lambda x: ob.pd_input_oma_dbm(x, [])),
        ("losses_db", lambda x: ob.pd_input_oma_dbm(0.0, [1.0, x])),
        ("margin_db", lambda x: ob.pd_input_oma_dbm(0.0, [], x)),
    ],
)
def test_nonfinite_input_names_argument(
    bad: float, name: str, call: Callable[[float], object]
) -> None:
    with pytest.raises(ValueError, match=name):
        call(bad)


@pytest.mark.parametrize("bad", [nan, inf, -inf])
def test_nonfinite_receiver_inputs_and_search_bounds(bad: float) -> None:
    pd = ob.Photodiode(0.8, 1e-9)
    rx = ob.Receiver(25e9, 1e-11, rin_db_per_hz=None)

    with pytest.raises(ValueError, match="photocurrent_a"):
        ob.total_noise_rms_a(1e-4, bad, pd, rx)
    with pytest.raises(ValueError, match="oma_dbm"):
        ob.calculate_ber_from_oma(bad, 6.0, pd, rx)
    with pytest.raises(ValueError, match="oma_dbm_values"):
        ob.sweep_oma(np.array([-20.0, bad]), 6.0, pd, rx)
    with pytest.raises(ValueError, match="target_ber"):
        ob.required_oma_dbm(bad, 6.0, pd, rx)
    with pytest.raises(ValueError, match="oma_dbm_min"):
        ob.required_oma_dbm(1e-6, 6.0, pd, rx, oma_dbm_min=bad)
    with pytest.raises(ValueError, match="oma_dbm_max"):
        ob.required_oma_dbm(1e-6, 6.0, pd, rx, oma_dbm_max=bad)
