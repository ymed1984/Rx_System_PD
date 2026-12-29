"""Synthetic recovery, weighting, identifiability and fit failure modes."""

from dataclasses import replace
from math import inf, nan, sqrt

import numpy as np
import pytest
from scipy.constants import c, elementary_charge, h

from oma_ber import (
    TransportPD,
    TransportResponse,
    TransportSample,
    fit_transport_pd,
    operating_point,
    small_signal_response_a_per_w,
)


def _sample(pd: TransportPD, power_w: float, bias_v: float = 1.5) -> TransportSample:
    device = replace(pd, conditions=replace(pd.conditions, bias_v=bias_v))
    point = operating_point(power_w, device)
    return TransportSample(
        bias_v=bias_v,
        average_power_w=power_w,
        photocurrent_a=point.photocurrent_a,
        sigma_current_a=2e-6,
        responses=tuple(
            TransportResponse(
                frequency_hz=f,
                response_a_per_w=small_signal_response_a_per_w(f, point, device),
                sigma_real_a_per_w=0.001,
                sigma_imag_a_per_w=0.004,
            )
            for f in (20e9, 80e9)
        ),
    )


def test_noiseless_recovery_across_bias(transport_pd: TransportPD) -> None:
    samples = [
        _sample(transport_pd, p, bias)
        for bias in (1.0, 2.0)
        for p in (1e-5, 0.4e-3, 1e-3)
    ]
    starts = [
        replace(
            transport_pd,
            extraction_length_m=90e-9,
            loss_rate_per_s=7e10,
            generation_responsivity_a_per_w=1,
            screening_v_per_c=4e15,
        ),
        replace(
            transport_pd,
            extraction_length_m=55e-9,
            loss_rate_per_s=1.7e11,
            generation_responsivity_a_per_w=1.15,
            screening_v_per_c=2e15,
        ),
    ]
    fit = fit_transport_pd(samples, starts)
    assert fit.pd.conditions == transport_pd.conditions
    assert fit.rank == len(fit.parameter_names) == len(fit.singular_values) == 4
    assert all(np.diff(fit.singular_values) < 0)
    assert fit.weighted_rms == min(t.weighted_rms for t in fit.trials)
    assert len(fit.trials) == 2
    for trial in fit.trials:
        assert trial.pd is not None and trial.weighted_rms < 1e-7
        for name in fit.parameter_names:
            assert getattr(trial.pd, name) == pytest.approx(
                getattr(transport_pd, name), rel=1e-7, abs=0
            )


def test_component_weights_and_one_dc_per_sweep(transport_pd: TransportPD) -> None:
    # At zero input, H is linear in generation. The independent scalar
    # least-squares solution also checks the sign of the quadrature term.
    pd = replace(transport_pd, generation_responsivity_a_per_w=1.0)
    data = _sample(pd, 0)
    rows = data.responses
    z = [r.response_a_per_w for r in rows]
    measured = [z[0] + 0.003 - 0.02j, z[1] - 0.008 + 0.006j]
    data = replace(
        data,
        photocurrent_a=2 * data.sigma_current_a,
        responses=tuple(
            replace(r, response_a_per_w=v) for r, v in zip(rows, measured, strict=True)
        ),
    )
    x = np.array([v.real / 0.001 for v in z] + [v.imag / 0.004 for v in z])
    y = np.array(
        [v.real / 0.001 for v in measured] + [v.imag / 0.004 for v in measured]
    )
    expected = x @ y / (x @ x)
    fit = fit_transport_pd(
        [data], [pd], fit_parameters=("generation_responsivity_a_per_w",)
    )
    assert fit.pd.generation_responsivity_a_per_w == pytest.approx(expected, rel=1e-8)
    assert fit.weighted_rms == pytest.approx(
        sqrt((4 + sum((expected * x - y) ** 2)) / 5)
    )
    assert fit.pd.loss_rate_per_s == pd.loss_rate_per_s
    assert fit.rank == 1


def test_unobservable_screening_keeps_multiple_candidates(
    transport_pd: TransportPD,
) -> None:
    # With Q = 0 no frequency tells us the screening coefficient.
    alternative = replace(transport_pd, screening_v_per_c=6e15)
    fit = fit_transport_pd(
        [_sample(transport_pd, 0)],
        [transport_pd, alternative],
        fit_parameters=("screening_v_per_c",),
    )
    assert fit.rank == 0 and fit.singular_values == (0,)
    assert fit.weighted_rms == pytest.approx(0, abs=1e-9)
    assert [t.pd.screening_v_per_c for t in fit.trials] == pytest.approx(
        [transport_pd.screening_v_per_c, 6e15]
    )


def test_generation_upper_bound_and_fixed_zero(transport_pd: TransportPD) -> None:
    pd = replace(transport_pd, loss_rate_per_s=0, screening_v_per_c=0)
    sample = _sample(pd, 0)
    impossible = replace(
        sample,
        responses=tuple(
            replace(r, response_a_per_w=2 * r.response_a_per_w)
            for r in sample.responses
        ),
    )
    fit = fit_transport_pd(
        [impossible], [pd], fit_parameters=("generation_responsivity_a_per_w",)
    )
    limit = elementary_charge * pd.conditions.wavelength_m / (h * c)
    assert fit.pd.generation_responsivity_a_per_w <= limit
    assert fit.pd.generation_responsivity_a_per_w == pytest.approx(limit)
    assert fit.weighted_rms > 1
    assert fit.pd.loss_rate_per_s == fit.pd.screening_v_per_c == 0
    with pytest.raises(ValueError, match="loss_rate_per_s"):
        fit_transport_pd([sample], [pd])


def test_invalid_trial_and_iteration_budget(transport_pd: TransportPD) -> None:
    # Different generation starts straddle the reverse-bias boundary.
    pd = replace(
        transport_pd,
        loss_rate_per_s=0,
        screening_v_per_c=0,
        generation_responsivity_a_per_w=0.6,
    )
    invalid = replace(pd, generation_responsivity_a_per_w=1.2)
    sample = _sample(pd, 0.14)
    free = ("generation_responsivity_a_per_w",)
    fit = fit_transport_pd([sample], [invalid, pd], fit_parameters=free)
    assert fit.trials[0].pd is None and "reverse bias" in fit.trials[0].message
    assert fit.trials[1].pd is not None
    assert fit.weighted_rms == pytest.approx(0, abs=1e-8)
    with pytest.raises(RuntimeError, match="No transport fit converged.*reverse bias"):
        fit_transport_pd([sample], [invalid], fit_parameters=free)
    with pytest.raises(RuntimeError, match="No transport fit converged"):
        fit_transport_pd(
            [sample],
            [replace(pd, generation_responsivity_a_per_w=0.8)],
            fit_parameters=free,
            max_nfev=1,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("bias_v", 0),
        ("average_power_w", -1),
        ("photocurrent_a", nan),
        ("sigma_current_a", 0),
        ("responses", ()),
        ("responses", (None,)),
    ],
)
def test_invalid_sample(transport_pd: TransportPD, field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        replace(_sample(transport_pd, 0), **{field: value})


@pytest.mark.parametrize(
    "field,value",
    [
        ("frequency_hz", -1),
        ("response_a_per_w", complex(inf, 0)),
        ("response_a_per_w", complex(0, nan)),
        ("response_a_per_w", None),
        ("sigma_real_a_per_w", -1),
        ("sigma_imag_a_per_w", inf),
    ],
)
def test_invalid_response(transport_pd: TransportPD, field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        replace(_sample(transport_pd, 0).responses[0], **{field: value})


def test_ambiguous_or_missing_data(transport_pd: TransportPD) -> None:
    sample = _sample(transport_pd, 1e-4)
    with pytest.raises(ValueError, match="frequency_hz"):
        replace(sample, responses=sample.responses * 2)
    with pytest.raises(ValueError, match="average_power_w"):
        fit_transport_pd([sample, sample], [transport_pd])
    with pytest.raises(ValueError, match="samples"):
        fit_transport_pd([], [transport_pd])
    with pytest.raises(ValueError, match="initial_pds"):
        fit_transport_pd([sample], [])
    with pytest.raises(ValueError, match="max_nfev"):
        fit_transport_pd([sample], [transport_pd], max_nfev=0)
    for names in ((), ("bias_v",), ("loss_rate_per_s",) * 2):
        with pytest.raises(ValueError, match="fit_parameters"):
            fit_transport_pd([sample], [transport_pd], fit_parameters=names)
    other = replace(transport_pd, loss_rate_per_s=1e10)
    with pytest.raises(ValueError, match="fixed"):
        fit_transport_pd(
            [sample], [transport_pd, other], fit_parameters=("extraction_length_m",)
        )
    cfg = replace(transport_pd.conditions, dark_current_a=1e-6)
    with pytest.raises(ValueError, match="bias_v"):
        fit_transport_pd(
            [replace(sample, bias_v=1e-6)], [replace(transport_pd, conditions=cfg)]
        )
