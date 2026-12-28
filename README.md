# OMA-to-BER Tool

## Purpose

This package implements a Python-based optical modulation amplitude (OMA) to bit error ratio (BER) calculator for Si photonics photodiode receiver discussions.

The current MVP is a simplified scalar NRZ/OOK Gaussian-noise model. It converts optical OMA and extinction ratio (ER) into optical 0/1 powers, photodiode currents, level-dependent noise, receiver Q estimate, BER, and required OMA for a target BER.

## 日本語ドキュメント

- [光入力から BER までの物理原理](docs/OMA_BER_PHYSICS.md) では、光電変換、雑音、静的圧縮、帯域低下、判定しきい値を、文献と数値例を交えて説明します。
- [OMA–BER 計算の実装と再現手順](docs/OMA_BER_IMPLEMENTATION.md) では、原理とコードの対応、設定方法、結果の読み方、計算例とテストを確認できます。

## Installation

This repository is configured for Python 3.12 or newer and `uv`.

```bash
uv sync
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

## Physical Model

OMA is the optical modulation amplitude in watts or dBm. For NRZ/OOK it is the difference between the optical 1 level and optical 0 level:

```text
OMA = P1 - P0
```

ER is the extinction ratio:

```text
ER = P1 / P0
```

Given OMA and ER, the model calculates:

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
[model assumptions and numerical references](docs/execplans/OMA_BER_SATURATION_EXECPLAN.md).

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

- `oma_dbm`: OMA in dBm.
- `oma_w`, `p0_w`, `p1_w`, `pavg_w`: optical powers in watts.
- `er_db`: extinction ratio in dB.
- `er_linear`: extinction ratio as a linear power ratio.
- `responsivity_a_per_w`: photodiode responsivity in A/W.
- `dark_current_a`, `i0_a`, `i1_a`, `delta_i_a`, `sigma0_a`, `sigma1_a`: currents or RMS current noise in amperes.
- `noise_bandwidth_hz` is the receiver noise bandwidth in Hz. `bandwidth_3db_hz` and `effective_bandwidth_hz` describe PD signal bandwidth in Hz.
- `symbol_rate_baud` is the NRZ symbol rate in symbols/s. `BandwidthPoint.average_power_w` is average PD optical input in W.
- `input_current_noise_density_a_per_sqrt_hz`: TIA input-referred current noise density in A/sqrt(Hz).
- `rin_db_per_hz`: relative intensity noise in dB/Hz.

Conversions use:

```text
W = 1e-3 * 10 ** (dBm / 10)
linear = 10 ** (dB / 10)
RIN_linear = 10 ** (RIN_dB_per_Hz / 10)
```

## How to Run Examples

Run examples from the repository root:

```bash
uv run python examples/01_nrz_oma_to_ber.py
uv run python examples/02_sweep_oma.py
uv run python examples/03_sweep_responsivity.py
uv run python examples/04_required_oma.py
uv run python examples/05_plot_oma_sweep.py
uv run python examples/06_plot_responsivity_sweep.py
uv run python examples/09_plot_pd_saturation.py
uv run python examples/10_plot_pd_bandwidth.py
```

These commands print summaries without saving files. The plotting examples
accept `--show` and `--save [path.png]`. Relative paths start at the repository root.

### BER and Q versus OMA

For example 05, `--save` without a path writes `tmp/oma_sweep.png`.

```bash
uv run python examples/05_plot_oma_sweep.py --show
uv run python examples/05_plot_oma_sweep.py --save tmp/oma_sweep.png
```

![BER and receiver Q versus PD-input OMA for the example parameters](tmp/oma_sweep.png)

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
uv run python examples/06_plot_responsivity_sweep.py --show
uv run python examples/06_plot_responsivity_sweep.py --save
uv run python examples/06_plot_responsivity_sweep.py --target-ber 1e-6 --save tmp/responsivity_1e-6.png
```

For example 06, `--save` without a path writes `tmp/responsivity_sweep.png`.

![Required PD-input OMA versus responsivity at BER 1e-12](tmp/responsivity_sweep.png)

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
uv run python examples/09_plot_pd_saturation.py --show
uv run python examples/09_plot_pd_saturation.py --save
```

![Static PD compression, BER intervals and required OMA penalty](tmp/pd_saturation.png)

### High-input bandwidth degradation

Example 10 compares the same static PD with no signal filtering, a fixed
40 GHz response and the illustrative bandwidth curve above. At 50 GBd,
the BER ≤ 10⁻¹² interval changes from **−14.515 to −1.381 dBm** with
fixed bandwidth to **−14.353 to −5.623 dBm** with the curve. At 100 GBd
the curve gives **−12.088 to −8.656 dBm**. The orange line marks P1 = Pc.
These comparisons include the modeled behavior above Pc.

```bash
uv run python examples/10_plot_pd_bandwidth.py --show
uv run python examples/10_plot_pd_bandwidth.py --save
```

![PD bandwidth, effective modulation current, BER and OMA ranges](tmp/pd_bandwidth.png)

## How to Run Tests

```bash
uv run pytest
uv run ruff check .
```

## Limitations

- The MVP assumes scalar Gaussian noise.
- The MVP does not include time-domain intersymbol interference directly.
- The MVP does not implement PAM4.
- Noise bandwidth is supplied by the user; it is not automatically derived from baud rate.
- Photodiode capacitance, return loss and bias are stored as parameters. Their effects must be reflected in the supplied characteristics.
- The one-pole approximation omits pattern-dependent eye closure, phase response, equalization and frequency-dependent noise filtering. TIA overload and damage limits require separate assessment.
- This tool does not claim standards compliance such as TDECQ.

## Planned Extensions

Planned next steps after the MVP:

1. Dark-current sweep and required OMA versus dark current.
2. TIA input noise sweep.
3. Frequency-dependent signal and noise transfer functions.
4. Photodiode capacitance and TIA input capacitance model.
5. Extract bandwidth curves from measured frequency responses.
6. PAM4 outer OMA and 4-level BER.
7. Measurement import for IV, CV, S21, responsivity, and saturation CSV data.
8. Process, temperature, and bias corners.
9. Monte Carlo and yield views.
