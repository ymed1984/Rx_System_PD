# OMA-to-BER model and examples

[README](../README.md) · [Receiver guide in Japanese](RECEIVER_GUIDE.md) · [Measurement checklist](T12_MEASUREMENT_VALIDATION.md#checklist)

Use this reference for the scalar NRZ/OOK Gaussian model, static saturation, units and plotting options. Examples 14–22 cover receiver analysis, provenance, calibration and synthetic BER counts. The simulated values do not establish device ratings or hardware accuracy.

## Installation

This repository is configured for Python 3.12 or newer and `uv`.

```bash
uv sync --frozen
```

The package uses a `src/oma_ber/` layout. Tests are configured to import from `src` when run from the repository root.

## Minimal Example

```python
from oma_ber import Photodiode, Receiver, calculate_ber_from_oma, required_oma_dbm

pd = Photodiode(
    responsivity_a_per_w=0.8,
    dark_current_a=1e-9,
    bandwidth_3db_hz=40e9,
)

rx = Receiver(
    noise_bandwidth_hz=25e9,
    input_current_noise_density_a_per_sqrt_hz=10e-12,
    rin_db_per_hz=-150,
)

result = calculate_ber_from_oma(
    oma_dbm=-10.0,
    er_db=6.0,
    pd=pd,
    rx=rx,
)

print(result["q_rx"], result["ber"])

oma_dbm = required_oma_dbm(target_ber=1e-6, er_db=6.0, pd=pd, rx=rx)
print(f"Required OMA at the PD input: {oma_dbm:.3f} dBm")
```

With these illustrative parameters the required OMA is **−17.169 dBm**.
Keep the unrounded value when checking the achieved BER. The search defaults
to −40 through +10 dBm. It returns the lower bound if that already meets the
target and raises `ValueError` if no OMA in the allowed range meets it.
All OMA searches require `1e-290 <= target_ber < 0.5`.

## Physical Model

For NRZ/OOK, compute the optical modulation amplitude (OMA) by subtracting the two optical power levels in watts. Convert the difference to dBm if needed.

```text
OMA = P1 - P0
```

The extinction ratio (ER) in these equations is a linear power ratio greater than one.

```text
ER = P1 / P0
```

The model recovers both optical levels and their equally weighted average from OMA and ER.

```text
P0 = OMA / (ER - 1)
P1 = ER * OMA / (ER - 1)
Pavg = (P0 + P1) / 2
```

In the default linear model, photodiode responsivity converts optical power to current.

```text
I0 = Rpd * P0
I1 = Rpd * P1
Delta_I = Rpd * OMA
```

The receiver combines independent RMS noise currents at each optical level.
The equivalent noise bandwidth `Bn` in Hz sets how much noise is integrated.
Shot noise depends on photocurrent and dark current. The transimpedance
amplifier (TIA) contributes input-referred current noise at both levels.
Relative intensity noise (RIN) describes fractional optical power fluctuations
per unit bandwidth. Its RMS current increases with optical power in linear mode.

```text
shot noise = sqrt(2 * q * (I + I_dark) * Bn)
TIA noise = input_current_noise_density * sqrt(Bn)
RIN noise = Rpd * P * sqrt(RIN_linear * Bn)
total noise = sqrt(shot^2 + TIA^2 + RIN^2)
```

BER is the average probability of a wrong decision for equally likely 0 and 1
bits. Each current level has a Gaussian distribution with mean `mu` and RMS
noise `sigma`. A current above the threshold `gamma` is decoded as 1.

```text
BER = 0.5 * [Q((gamma - mu0) / sigma0) + Q((mu1 - gamma) / sigma1)]
Q(x) = 0.5 * erfc(x / sqrt(2))
```

By default, `ber` uses the single threshold that minimizes BER between
`mu0` and `mu1`. The solver locates the crossing of the two log densities
on a normalized interval. It selects the best endpoint if there is no
crossing, and the midpoint for equal noise. Use `optimize_threshold=False`
in `calculate_ber_from_oma` to force midpoint detection.

The dimensionless receiver Q measures current separation relative to the
sum of the RMS noise currents. The separate `ber_from_q` estimate is
independent of the threshold setting. It agrees with the optimum BER for
equal noise and can differ when the noise levels are unequal.

```text
Q_rx = (mu1 - mu0) / (sigma1 + sigma0)
BER_Q = 0.5 * erfc(Q_rx / sqrt(2))
```

At −17 dBm with the example parameters, the optimized threshold is
13.2341 µA and BER is 3.94887 × 10⁻⁷. Midpoint detection gives
4.14667 × 10⁻⁷, while the Q estimate gives 3.94923 × 10⁻⁷.

## Static photodiode saturation

The default `saturation_model="linear"` keeps `saturation_power_w` as metadata.
Select `"static_1db"` and supply one PD-input optical power `Pc` in watts.
This simplified model defines Pc by a 1 dB reduction in dark-subtracted DC
photocurrent relative to the low-power extrapolation, using a current amplitude
ratio of `10**(-1/20)`. Optical power ratios still use `10 log10`.

For equally likely NRZ bits, the same point determines all reference levels.
With `E = 10**(er_db/10)`, the optical powers in W are

```text
P1 = Pc
P0 = Pc / E
Pavg = Pc * (1 + 1/E) / 2
OMA = Pc * (1 - 1/E)
```

```python
from oma_ber import Photodiode, Receiver, oma_intervals_dbm, saturation_levels

pd = Photodiode(
    responsivity_a_per_w=0.8,
    dark_current_a=1e-9,
    saturation_model="static_1db",
    saturation_power_w=100e-6,
)
rx = Receiver(25e9, 10e-12, -150)
levels = saturation_levels(er_db=6.0, pd=pd)
print(levels.p1_w, levels.pavg_w, levels.oma_w)
print(oma_intervals_dbm(1e-12, 6.0, pd, rx))
print(oma_intervals_dbm(1e-12, 6.0, pd, rx, limit_to_saturation=True))
```

Here P1 reaches **100 µW** at Pavg **62.56 µW** and OMA **−11.256 dBm**.
Changing ER changes both the average and the OMA at that same P1.
`saturation_levels` returns `None` in linear mode.

### Current, noise and headroom

For each optical level P in W, the static response uses low-power
responsivity R0 in A/W and the following smooth approximation.

```text
u(P) = 1 + (10**0.1 - 1) * (P / Pc)**2
I(P) = R0 * P / sqrt(u(P))
dI/dP = R0 / u(P)**1.5
```

Shot noise uses the compressed photocurrent plus dark current. Small RIN
fluctuations use the local slope `dI/dP` in place of R0. TIA noise and noise
bandwidth stay fixed. `calculate_ber_from_oma` reports
`modulation_compression_db = 20 log10(R0 * OMA_W / (I1 - I0))`. At P1 = Pc
in the example, the modulation current has already compressed by 1.336 dB
because both optical levels contribute.

`saturation_margin_db` is `10 log10(Pc / P1)`. The corresponding
`average_margin_db` and `level1_margin_db` coincide at fixed ER. If the
device has additional optical ratings, supply `max_average_power_w` or
`max_level1_power_w` in W to tighten the respective margin.
`input_margin_db` gives the tighter margin. Negative values indicate
excess power and `None` means no applicable limit. No level is clipped.

### BER intervals and optical limits

At high OMA both photocurrents can approach the same value and BER can rise
again. `oma_intervals_dbm` returns the intervals meeting the target within
the search bounds and any explicit optical ratings. `required_oma_dbm`
returns the first lower endpoint or raises `ValueError` for an empty result.
Endpoint sources distinguish BER crossings, search bounds, device ratings
and the optional compression constraint.

- With the parameters above, BER ≤ 10⁻¹² from **−15.306 to −0.870 dBm**.
  The required OMA increases by 0.113 dB over the linear case.
- Set `limit_to_saturation=True` on either search to require P1 ≤ Pc.
  This leaves **−15.306 to −11.256 dBm**, a **4.050 dB** span.
- `oma_power_limit_dbm` reports the optical ceiling including Pc by default.
  Use `limit_to_saturation=False` there to consider only separate ratings.

The high-power BER crossing is an extrapolation. Establishing a device's
allowable input requires separate measurements or ratings. See the
[model assumptions and numerical references](completed/execplans/OMA_BER_SATURATION_EXECPLAN.md).

## Power-dependent PD bandwidth

Phase 3 uses a separate small-signal bandwidth curve for the same PD.
In [Ge-on-Si measurements, Fig. 2](https://www.mdpi.com/2079-4991/15/5/398),
bandwidth fell while DC responsivity remained approximately constant.
Supply bandwidth data at the same bias, wavelength, temperature and load as
the DC parameters. The model makes no inference about bandwidth from Pc.

Set `Receiver.symbol_rate_baud` to enable a simplified one-pole response.
`Photodiode.bandwidth_3db_hz` is the low-power value at the 0 W anchor.
With an empty `bandwidth_curve` the bandwidth stays fixed. Omitting both
the symbol rate and the curve preserves the original results, including
when a nominal PD bandwidth was already supplied.

```python
from oma_ber import (
    BandwidthPoint, Photodiode, Receiver, calculate_ber_from_oma, oma_intervals_dbm,
)

pd = Photodiode(
    responsivity_a_per_w=0.8,
    dark_current_a=1e-9,
    saturation_model="static_1db",
    saturation_power_w=100e-6,
    bandwidth_3db_hz=40e9,
    # Illustrative (average PD input in W, 3 dB bandwidth in Hz).
    bandwidth_curve=(
        BandwidthPoint(10e-6, 40e9), BandwidthPoint(50e-6, 32e9),
        BandwidthPoint(100e-6, 20e9), BandwidthPoint(200e-6, 10e9),
        BandwidthPoint(500e-6, 6e9), BandwidthPoint(1e-3, 4e9),
    ),
)
rx = Receiver(25e9, 10e-12, -150, symbol_rate_baud=50e9)
row = calculate_ber_from_oma(-15.0, 6.0, pd, rx)
print(row["effective_bandwidth_hz"], row["effective_delta_i_a"], row["ber"])
print(oma_intervals_dbm(1e-12, 6.0, pd, rx))
```

`effective_bandwidth_hz` interpolates linearly in W and Hz at
`Pavg = (P0 + P1) / 2`. Supply strictly increasing positive powers and
positive, nonincreasing bandwidths. Direct evaluation beyond the last
point raises `ValueError`. Both OMA searches stop at the end of the data
and consider each segment separately. An interval ending there carries
`upper_source="bandwidth_data"` when BER still meets the target.

The one-pole response at the NRZ Nyquist frequency estimates the decision
current separation. For symbol rate Rs in baud and bandwidth B in Hz,

```text
B = effective_bandwidth_hz(Pavg, pd)
G = 1 / sqrt(1 + (Rs / (2 * B))**2)
bandwidth_penalty_db = -20 log10(G)
effective_delta_i_a = G * (I1 - I0)
mu0 = (I0 + I1 - effective_delta_i_a) / 2
mu1 = (I0 + I1 + effective_delta_i_a) / 2
```

`i0_a`, `i1_a` and `delta_i_a` retain their DC values. The threshold,
Q and BER use `mu0_a` and `mu1_a`. The noise model keeps the original
DC currents, RIN slopes and receiver noise bandwidth. The amplitude loss
includes the nominal bandwidth response. To find the extra required OMA
in dB, subtract the required OMA in dBm with fixed bandwidth at the same
rate. For the illustrative curve above the extra OMA is **0.162 dB**.

## Units and Conventions

Use finite numerical inputs. Set `rin_db_per_hz=None` to disable RIN.
The functions reject NaN and infinite inputs with a named `ValueError`.

- `oma_dbm` is OMA in dBm.
- `oma_w`, `p0_w`, `p1_w`, `pavg_w` are optical powers in watts.
- `er_db` is extinction ratio in dB.
- `er_linear` is extinction ratio as a linear power ratio.
- `responsivity_a_per_w` is photodiode responsivity in A/W.
- `dark_current_a`, `i0_a`, `i1_a`, `delta_i_a`, `sigma0_a`, `sigma1_a` are currents or RMS current noise in amperes.
- `noise_bandwidth_hz` is the receiver noise bandwidth in Hz. `bandwidth_3db_hz` and `effective_bandwidth_hz` describe PD signal bandwidth in Hz.
- `symbol_rate_baud` is the NRZ symbol rate in symbols/s. `BandwidthPoint.average_power_w` is average PD optical input in W.
- `input_current_noise_density_a_per_sqrt_hz` is TIA input-referred current noise density in A/sqrt(Hz).
- `rin_db_per_hz` is relative intensity noise in dB/Hz.

Convert powers and ratios to linear units before applying the equations.

```text
W = 1e-3 * 10 ** (dBm / 10)
linear = 10 ** (dB / 10)
RIN_linear = 10 ** (RIN_dB_per_Hz / 10)
```

## How to Run Examples

Each command below assumes the repository root as the working directory.

```bash
uv run --frozen python examples/01_nrz_oma_to_ber.py
uv run --frozen python examples/02_sweep_oma.py
uv run --frozen python examples/03_sweep_responsivity.py
uv run --frozen python examples/04_required_oma.py
uv run --frozen python examples/05_plot_oma_sweep.py
uv run --frozen python examples/06_plot_responsivity_sweep.py
uv run --frozen python examples/09_plot_pd_saturation.py
uv run --frozen python examples/10_plot_pd_bandwidth.py
uv run --frozen python examples/11_plot_pd_rf.py
uv run --frozen python examples/12_pd_transport.py
uv run --frozen python examples/12_plot_pd_transport.py
uv run --frozen python examples/13_fit_pd_transport.py
uv run --frozen python examples/14_pd_characteristics.py
uv run --frozen python examples/15_receiver_analysis.py
uv run --frozen python examples/16_transport_receiver.py
uv run --frozen python examples/17_receiver_oma_search.py
uv run --frozen python examples/18_transport_oma_search.py
uv run --frozen python examples/19_measured_pd.py
uv run --frozen python examples/20_dark_current_physics.py
uv run --frozen python examples/21_t12_validation.py
uv run --frozen python examples/22_observed_ber_windows.py
```

These commands print summaries. Example 21 uses a temporary directory unless you specify a new output directory with `--out`. The plotting examples
accept `--show` and `--save [path.png]`. Relative paths start at the repository root.

### BER and Q versus OMA

For example 05, `--save` without a path writes `tmp/oma_sweep.png`.

```bash
uv run --frozen python examples/05_plot_oma_sweep.py --show
uv run --frozen python examples/05_plot_oma_sweep.py --save tmp/oma_sweep.png
```

![BER and receiver Q versus PD-input OMA for the example parameters](../tmp/oma_sweep.png)

At high OMA, a tiny Gaussian tail probability can underflow to `0.0` in
floating-point arithmetic. This does not establish error-free reception.
The calculation preserves that zero. The logarithmic BER plot rejects
nonpositive values, so narrow the OMA range to keep all plotted BER values
positive. The example uses −24 through −8 dBm.

### Required OMA versus responsivity

Example 06 varies photodiode responsivity from 0.30 to 1.10 A/W in 0.05 A/W
steps. It solves for the PD-input OMA at each point with ER fixed at 6 dB
and the same noise parameters as the minimal example. The default target
BER is `1e-12`. The highlighted point at 0.80 A/W requires **−15.420 dBm**.
Use `--target-ber` to choose another target between 0 and 0.5, exclusive.

```bash
uv run --frozen python examples/06_plot_responsivity_sweep.py --show
uv run --frozen python examples/06_plot_responsivity_sweep.py --save
uv run --frozen python examples/06_plot_responsivity_sweep.py --target-ber 1e-6 --save tmp/responsivity_1e-6.png
```

For example 06, `--save` without a path writes `tmp/responsivity_sweep.png`.

![Required PD-input OMA versus responsivity at BER 1e-12](../tmp/responsivity_sweep.png)

In this simplified model, the same target BER requires the same current
separation when only responsivity changes. Doubling responsivity halves the
required OMA in watts, a reduction of about 3.01 dB. The example extends
the search down to −200 dBm for targets near 0.5 and checks each solution
by recalculating BER before plotting.

### Photodiode compression and BER window

Example 09 compares linear and static photocurrent, modulation compression,
BER and the extra OMA needed at each responsivity. It compares holding Pc
fixed with holding the compressed current `Ic = R0 * Pc * 10**(-1/20)`
fixed. In the second case Pc scales inversely with R0. The BER panel shows
values down to 10⁻¹⁸ and masks numerical zeros only for display.

```bash
uv run --frozen python examples/09_plot_pd_saturation.py --show
uv run --frozen python examples/09_plot_pd_saturation.py --save
```

![Static PD compression, BER intervals and required OMA penalty](../tmp/pd_saturation.png)

### High-input bandwidth degradation

Example 10 compares the same static PD with no signal filtering, a fixed
40 GHz response and the illustrative bandwidth curve above. At 50 GBd,
the BER ≤ 10⁻¹² interval changes from **−14.515 to −1.381 dBm** with
fixed bandwidth to **−14.353 to −5.623 dBm** with the curve. At 100 GBd
the curve gives **−12.088 to −8.656 dBm**. The orange line marks P1 = Pc.
These comparisons include the modeled behavior above Pc.

```bash
uv run --frozen python examples/10_plot_pd_bandwidth.py --show
uv run --frozen python examples/10_plot_pd_bandwidth.py --save
```

![PD bandwidth, effective modulation current, BER and OMA ranges](../tmp/pd_bandwidth.png)

### Single-tone RF compression and NRZ design

[Example 11](../examples/11_plot_pd_rf.py) uses a 0.9 A/W PD with fixed 80 GHz
bandwidth and a static 1 dB point of 1 mW. `rf_response` projects the static
photocurrent onto the fundamental of a sinusoidal optical input, then
applies the one-pole response at the tone frequency. Compression is the
RF power deficit from the low-input extrapolation at that frequency.
`rf_1db_input_power_w` returns the average optical input in W at 1 dB
compression, or `None` if the model never reaches it within its domain.

At 50 GHz with 59.85% modulation, the estimated RF 1 dB point is
**0.540 mW** of average optical input and **−29.19 dBm** into an ideal
50 Ω load. The static curve and fixed bandwidth are modeling assumptions.
The NRZ calculation uses the two-level current difference independently.
See the [design note](PD_DESIGN_80GHZ.md) for conditions and limitations.

```bash
uv run --frozen python examples/11_plot_pd_rf.py --save
```

![RF output, RF and DC compression, and NRZ operating ranges](../tmp/pd_rf.png)

### Level 2 PIN transport and small-signal RF

[Example 12](../examples/12_pd_transport.py) reproduces two **synthetic** PIN
photodiodes with 0.9 A/W low-light responsivity, 80 GHz loaded bandwidth
and 1 mW static 1 dB input. It prints charge, effective field, bandwidth,
complex response as magnitude and phase, and RF compression thresholds.

```bash
uv run --frozen python examples/12_pd_transport.py
```

Use `TransportPD` for this opt-in model. Construct it directly or supply
`TransportConditions`, `TransportTargets` and exactly one independent
`loss_rate_per_s` or `extraction_length_m` to `calibrate_transport_pd`.
The three targets alone do not identify a unique device. At 50 GHz the
two examples reach 1 dB at 0.330084 and 0.262325 mW average optical input.

The [model guide](PD_LEVEL2_MODEL.md) describes the equations and
search limits. The static and small-signal calculations share a stored
charge and field. The RF load may differ from the DC bias path. This
model supports single-point NRZ estimates in [example 16](../examples/16_transport_receiver.py)
and constrained OMA searches in [example 18](../examples/18_transport_oma_search.py).
Finite-depth tone analysis remains future work.
Example 11 continues to use the separate static transfer curve.

### Level 2 multipoint calibration with synthetic data

[The comparison](../examples/12_plot_pd_transport.py) evaluates both PINs and
the legacy model in the small-signal limit. At 0.5 mW the two PINs differ
by 14.93 GHz in bandwidth despite a DC photocurrent difference of only 5.25 µA.

[The calibration example](../examples/13_fit_pd_transport.py) fits four shared
transport parameters at 1.2 and 1.8 V and checks prediction errors against
noise-free synthetic truth at 1.5 V. The examples print results by default.
Use `--show` to display figures or `--save [path]` to save them.

```bash
uv run --frozen python examples/12_plot_pd_transport.py --save
uv run --frozen python examples/13_fit_pd_transport.py --save
```

For a numerical fit without provenance checks, pass `fit_transport_pd(samples, initial_pds)` one `TransportSample` per
bias and power, with one DC current in A and a tuple of `TransportResponse`
values in absolute complex A/W. Each residual uses the supplied standard
uncertainty for DC, real or imaginary response. Inspect `pd`, `trials`,
`weighted_rms`, `singular_values` and `rank` on the result. The optional
`fit_parameters` tuple selects the free coefficients. Geometry, circuit
and velocity law stay fixed. These tests establish numerical recovery on
synthetic data. Device accuracy awaits measurements.

See the [comparison figure](../tmp/pd_transport.png), [held-out errors](../tmp/pd_transport_fit.png)
and [Japanese calibration notes](PD_LEVEL2_PHASE3.md).

## How to Run Tests

```bash
uv run --frozen pytest
uv run --frozen ruff check .
```

## Limitations

- The receiver model assumes scalar Gaussian noise.
- The receiver model does not include time-domain intersymbol interference directly.
- The receiver model does not implement PAM4.
- Specify the receiver noise bandwidth independently of the symbol rate.
- The static photodiode path relies on supplied characteristics for capacitance, return loss and bias effects. The transport model includes an explicit circuit and bias conditions.
- The one-pole approximation omits pattern-dependent eye closure, phase response, equalization and frequency-dependent noise filtering. TIA overload and damage limits require separate assessment.
- This tool does not claim standards compliance such as TDECQ.
