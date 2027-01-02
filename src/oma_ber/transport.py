"""One effective carrier population in a reverse-biased, nonmultiplying PIN PD."""

from dataclasses import dataclass, field
from math import exp, hypot, inf, isclose, isfinite, log10, log1p, sqrt, ulp
from typing import Literal

from scipy.constants import c, elementary_charge, h
from scipy.optimize import brentq

from oma_ber._validation import require_non_negative, require_positive
from oma_ber.dark_current import DarkCurrentModel, DarkCurrentPoint


@dataclass(frozen=True, kw_only=True)
class TransportConditions:
    """Fixed geometry, circuit and effective velocity law at one wavelength.

    Use SI units. bias_v is the magnitude of the external reverse bias in V.
    dc_path_resistance_ohm includes the series resistance but need not include
    the RF termination. velocity_exponent is dimensionless. Use a fixed
    dark_current_a [A] or set it to None and supply a local dark_source [V, A].
    """

    wavelength_m: float
    bias_v: float
    dark_current_a: float | None
    built_in_voltage_v: float
    field_distance_m: float
    dc_path_resistance_ohm: float
    series_resistance_ohm: float
    load_ohm: float
    total_capacitance_f: float
    mobility_m2_per_v_s: float
    saturation_velocity_m_per_s: float
    velocity_exponent: float
    dark_source: DarkCurrentModel | None = None

    def __post_init__(self) -> None:
        for name in (
            "wavelength_m",
            "bias_v",
            "field_distance_m",
            "load_ohm",
            "total_capacitance_f",
            "mobility_m2_per_v_s",
            "saturation_velocity_m_per_s",
            "velocity_exponent",
        ):
            require_positive(getattr(self, name), name)
        for name in (
            "built_in_voltage_v",
            "dc_path_resistance_ohm",
            "series_resistance_ohm",
        ):
            require_non_negative(getattr(self, name), name)
        if self.dark_source is None:
            if self.dark_current_a is None:
                raise ValueError("Specify dark_current_a [A] or a dark_source.")
            require_non_negative(self.dark_current_a, "dark_current_a [A]")
        elif (
            not isinstance(self.dark_source, DarkCurrentModel)
            or self.dark_current_a is not None
        ):
            raise ValueError("Use one DarkCurrentModel with dark_current_a=None.")
        if self.dc_path_resistance_ohm < self.series_resistance_ohm:
            raise ValueError(
                "dc_path_resistance_ohm must include series_resistance_ohm."
            )
        require_positive(self.dark_bias_v, "bias_v after dark-current drop [V]")
        if self.dark_source is not None:
            self.dark_source.evaluate(
                self.dark_bias_v, temperature_k=self.dark_source.temperature_k
            )
            require_positive(self.dark_feedback, "DC dark feedback [1]")
            require_positive(
                1 + self.rf_resistance_ohm * self.dark_conductance_siemens,
                "RF dark feedback [1]",
            )
        require_positive(
            self.rf_resistance_ohm * self.total_capacitance_f, "RF time constant [s]"
        )

    @property
    def dark_bias_v(self) -> float:
        """Return the dark junction reverse voltage in V."""
        r = self.dc_path_resistance_ohm
        if self.dark_source is None:
            assert self.dark_current_a is not None
            return self.bias_v - r * self.dark_current_a
        lo, hi = self.dark_source.voltages_v
        i_lo, i_hi = self.dark_source.currents_a
        # Solve V0 + Rd D(V0) = Vr without extrapolating D to 0 V.
        if self.bias_v == hi + r * i_hi:
            return hi
        return lo + (self.bias_v - (lo + r * i_lo)) / self.dark_feedback

    @property
    def dark_conductance_siemens(self) -> float:
        """Parallel dark-current conductance [S], zero for a fixed current."""
        return 0.0 if self.dark_source is None else self.dark_source.conductance_siemens

    @property
    def dark_feedback(self) -> float:
        """Ratio of collected to terminal current increments [1]."""
        return 1 + self.dc_path_resistance_ohm * self.dark_conductance_siemens

    @property
    def photo_path_ohm(self) -> float:
        """Voltage drop per collected photoampere with dark feedback [ohm]."""
        return self.dc_path_resistance_ohm / self.dark_feedback

    @property
    def min_junction_bias_v(self) -> float:
        """Lower voltage boundary [V]. Zero always excludes the boundary."""
        return 0.0 if self.dark_source is None else self.dark_source.voltages_v[0]

    @property
    def rf_resistance_ohm(self) -> float:
        """Return series plus load resistance in ohms."""
        return self.series_resistance_ohm + self.load_ohm

    def _velocity(self, field_v_per_m: float) -> tuple[float, float]:
        """Return velocity in m/s and logarithmic field sensitivity."""
        low = self.mobility_m2_per_v_s * field_v_per_m
        sat = self.saturation_velocity_m_per_s
        # Evaluate the velocity law with a ratio <= 1 even at very high fields.
        ratio = (min(low, sat) / max(low, sat)) ** self.velocity_exponent
        velocity = min(low, sat) * exp(-log1p(ratio) / self.velocity_exponent)
        zeta = (1.0 if low <= sat else ratio) / (1 + ratio)
        return velocity, zeta

    @property
    def dark_velocity_m_per_s(self) -> float:
        """Return the zero-light drift velocity in m/s."""
        field_v_per_m = (
            self.built_in_voltage_v + self.dark_bias_v
        ) / self.field_distance_m
        return self._velocity(field_v_per_m)[0]


@dataclass(frozen=True, kw_only=True)
class TransportPD:
    """Level 2 PIN PD with a single mobile charge population.

    Use extraction length in m, loss rate in 1/s, pre-collection generation
    responsivity in A/W and screening coefficient in V/C.
    """

    conditions: TransportConditions
    extraction_length_m: float
    loss_rate_per_s: float
    generation_responsivity_a_per_w: float
    screening_v_per_c: float

    def __post_init__(self) -> None:
        require_positive(self.extraction_length_m, "extraction_length_m")
        require_non_negative(self.loss_rate_per_s, "loss_rate_per_s")
        require_positive(
            self.generation_responsivity_a_per_w, "generation_responsivity_a_per_w"
        )
        require_non_negative(self.screening_v_per_c, "screening_v_per_c")
        limit = elementary_charge * self.conditions.wavelength_m / (h * c)
        if self.generation_responsivity_a_per_w > limit:
            raise ValueError(
                f"generation_responsivity_a_per_w exceeds the PIN limit of {limit:g} A/W."
            )
        require_positive(self.dark_extraction_rate_per_s, "dark extraction rate [1/s]")

    @property
    def dark_extraction_rate_per_s(self) -> float:
        """Return the zero-light extraction rate in 1/s."""
        return self.conditions.dark_velocity_m_per_s / self.extraction_length_m

    @property
    def photo_responsivity_a_per_w(self) -> float:
        """Return the collected low-input responsivity in A/W."""
        a0 = self.dark_extraction_rate_per_s
        return self.generation_responsivity_a_per_w * (a0 / (a0 + self.loss_rate_per_s))

    @property
    def responsivity_a_per_w(self) -> float:
        """Low-input terminal slope [A/W], including the dark-current branch."""
        return self.photo_responsivity_a_per_w / self.conditions.dark_feedback


@dataclass(frozen=True)
class OperatingPoint:
    """Steady state and local derivatives at one optical input in W.

    photocurrent_a excludes the parallel dark branch. Collection efficiency
    is a fraction. The DC slope refers to total terminal current.
    The source derivatives A and B are at constant junction voltage and
    constant charge respectively. The DC slope includes circuit feedback.
    """

    pd: TransportPD = field(repr=False)
    optical_power_w: float
    junction_bias_v: float
    charge_c: float
    field_v_per_m: float
    velocity_m_per_s: float
    extraction_rate_per_s: float
    collection_efficiency: float
    photocurrent_a: float
    current_charge_derivative_per_s: float
    current_voltage_derivative_siemens: float
    differential_responsivity_a_per_w: float
    dc_compression_db: float
    dark_point: DarkCurrentPoint | None = None

    @property
    def dark_current_a(self) -> float:
        """Local dark current [A], excluding photocarriers."""
        if self.dark_point is not None:
            return self.dark_point.total_current_a
        fixed = self.pd.conditions.dark_current_a
        assert fixed is not None
        return fixed

    @property
    def total_current_a(self) -> float:
        """Steady terminal current [A], before offset removal."""
        return self.photocurrent_a + self.dark_current_a

    @property
    def dark_subtracted_current_a(self) -> float:
        """Terminal increment It(P) - It(0) [A], stable near darkness."""
        return self.photocurrent_a / self.pd.conditions.dark_feedback


class TransportDomainError(ValueError):
    """No finite steady state in the reverse-biased model domain."""


def _field(charge_c: float, bias_v: float, pd: TransportPD) -> tuple[float, float]:
    """Return the transport field in V/m and dimensionless screening."""
    config = pd.conditions
    voltage = config.built_in_voltage_v + bias_v
    if voltage == 0:  # One-sided limit at the excluded reverse-bias boundary.
        return 0.0, 0.0
    x = pd.screening_v_per_c * charge_c / voltage
    return voltage / (config.field_distance_m * (1 + x)), x


def _screening_scale(pd: TransportPD) -> float:
    """Return L*d*K/mu [V²/A] for the fully screened current bound."""
    c = pd.conditions
    return (
        pd.extraction_length_m
        * c.field_distance_m
        * pd.screening_v_per_c
        / c.mobility_m2_per_v_s
    )


def _power_ceiling_w(pd: TransportPD) -> float | None:
    """Power ceiling [W] from physical or calibration limits, or None.

    At fixed junction bias, Q*v(E)/L increases with charge. For nonzero
    screening it approaches mu*U**2/(L*d*K) from below. This gives the
    existence boundary independently of the point solver's convergence.
    """
    c = pd.conditions
    r = c.photo_path_ohm
    i_max = (c.dark_bias_v - c.min_junction_bias_v) / r if r else inf
    if i_max == 0:
        return 0.0
    scale = _screening_scale(pd)
    if pd.loss_rate_per_s == 0:
        # I = g. Solve R*g + sqrt(scale*g) = Vbi + Vdark without
        # cancellation, then impose positive external junction bias too.
        if scale:
            u = c.built_in_voltage_v + c.dark_bias_v
            root_g = 2 * u / (sqrt(scale) + hypot(sqrt(scale), 2 * sqrt(r * u)))
            i_max = min(i_max, root_g**2)
        return i_max / pd.generation_responsivity_a_per_w if r or scale else None

    # With loss, b*Q can absorb arbitrary generation current. A finite
    # boundary exists only if the field at the voltage floor supports i_max.
    u = c.built_in_voltage_v + c.min_junction_bias_v
    if not r or not u or i_max * scale >= u**2:
        return None
    v0 = c._velocity(u / c.field_distance_m)[0]
    q0 = i_max * pd.extraction_length_m / v0
    charge = q0
    if scale:
        # z = Q0/Q is dimensionless and bounded even close to the
        # asymptotic current. Use the same velocity law for any exponent.
        def residual(z: float) -> float:
            if z == 0:
                return i_max * scale / u**2 - 1
            field, _ = _field(q0 / z, c.min_junction_bias_v, pd)
            return z * v0 / c._velocity(field)[0] - 1

        # A small z means large charge. Let Brent's relative tolerance
        # control the error even here, down to the smallest positive float.
        charge = q0 / brentq(residual, 0, 1, xtol=ulp(0.0))
    return (i_max + pd.loss_rate_per_s * charge) / pd.generation_responsivity_a_per_w


def _calibration_edge(pd: TransportPD) -> bool:
    """Whether a finite power ceiling is an included junction-table end."""
    c = pd.conditions
    if not c.min_junction_bias_v or not c.photo_path_ohm:
        return False
    if pd.loss_rate_per_s:
        return True
    # Without loss the infinite-charge asymptote can precede the voltage limit.
    i_max = (c.dark_bias_v - c.min_junction_bias_v) / c.photo_path_ohm
    return (
        i_max * _screening_scale(pd)
        < (c.built_in_voltage_v + c.min_junction_bias_v) ** 2
    )


def _static_p1_reference(
    pd: TransportPD,
) -> tuple[float | None, Literal["not_applicable", "not_reached"] | None]:
    """DC 1 dB power [W] at the actual bias and load, or why it is absent.

    At the specified DC ratio, Q/I is fixed by charge balance. Both voltage
    drop and screening decrease the velocity monotonically along this line.
    Solve once for its crossing without fitting or calling the OMA solver.
    """
    c = pd.conditions
    r = c.photo_path_ohm
    scale = _screening_scale(pd)
    if not pd.loss_rate_per_s or not (r or scale):
        return None, "not_applicable"
    response = pd.photo_responsivity_a_per_w * 10 ** (-1 / 20)
    seconds = (pd.generation_responsivity_a_per_w / response - 1) / pd.loss_rate_per_s
    speed = pd.extraction_length_m / seconds
    bias_limit = (c.dark_bias_v - c.min_junction_bias_v) / r if r else inf
    upper = bias_limit
    if scale:
        upper = min(upper, (c.built_in_voltage_v + c.dark_bias_v) ** 2 / scale)

    def residual(current_a: float) -> float:
        bias = (
            c.min_junction_bias_v
            if current_a == bias_limit
            else c.dark_bias_v - r * current_a
        )
        field, _ = _field(current_a * seconds, bias, pd)
        return c._velocity(field)[0] - speed

    # A crossing at the voltage floor counts only for an included table end.
    end = residual(upper)
    if end >= 0:
        if end == 0 and upper == bias_limit and _calibration_edge(pd):
            return upper / response, None
        return None, "not_reached"
    current = brentq(residual, 0, upper, xtol=ulp(0.0))
    if current >= bias_limit and not _calibration_edge(pd):
        raise RuntimeError("Static 1 dB crossing unresolved at the open bias limit.")
    return current / response, None


def _solve_charge(g: float, pd: TransportPD) -> tuple[float, float]:
    """Solve the charge balance for generation current g in A. Return C and V."""
    config = pd.conditions
    dark_v = config.dark_bias_v
    if g == 0:
        return 0.0, dark_v

    b = pd.loss_rate_per_s
    drop = config.photo_path_ohm * g
    if b == 0:
        # All generated charge must be collected. Even infinite charge
        # cannot supply more than the low-field, fully screened limit.
        bias = dark_v - drop
        if bias <= 0:
            raise TransportDomainError("Junction reverse bias exhausted [V].")
        if pd.screening_v_per_c == 0:
            velocity = config._velocity(_field(0, bias, pd)[0])[0]
            return g * pd.extraction_length_m / velocity, bias
        voltage = config.built_in_voltage_v + bias
        limit = (
            config.mobility_m2_per_v_s
            * voltage**2
            / (pd.extraction_length_m * config.field_distance_m * pd.screening_v_per_c)
        )
        if g >= limit:
            raise TransportDomainError(
                f"No finite charge at generation current >= {limit:g} A."
            )

    # Solve in the charge increment above the lower feasible boundary.
    # Close to bias exhaustion Q and Q_min can be almost equal. Computing
    # voltage from the increment directly avoids losing that small signal.
    if drop > dark_v:
        current_scale = dark_v / config.photo_path_ohm
        min_charge = (g - current_scale) / b
        min_bias = 0.0
    else:
        current_scale = g
        min_charge = 0.0
        min_bias = dark_v - drop
    rate = pd.dark_extraction_rate_per_s + b
    scale_c = current_scale / rate
    loss = b / rate

    def bias_v(z: float) -> float:
        return min_bias + config.photo_path_ohm * current_scale * (loss * z)

    def balance(z: float) -> float:
        charge_c = min_charge + scale_c * z
        field_v_per_m, _ = _field(charge_c, bias_v(z), pd)
        a = config._velocity(field_v_per_m)[0] / pd.extraction_length_m
        return a * charge_c / current_scale - (1 - loss * z)

    if min_bias == 0 and balance(0) >= 0:
        raise TransportDomainError(
            "No positive junction reverse bias [V] solves the charge balance."
        )
    # The upper endpoint for b > 0 has Q = g/b and zero required current.
    upper = 1 / loss if b > 0 else 2.0
    if b == 0:
        while balance(upper) < 0:
            upper *= 2
            if not isfinite(upper):
                raise RuntimeError(
                    "Could not bracket a finite steady-state charge [C]."
                )
    root = brentq(balance, 0, upper, xtol=1e-14)
    if bias_v(root) <= 0:
        raise TransportDomainError("Junction reverse bias exhausted [V].")
    return min_charge + scale_c * root, bias_v(root)


def operating_point(optical_power_w: float, pd: TransportPD) -> OperatingPoint:
    """Solve for photocurrent (A), charge (C), field (V/m) and DC slope (A/W).

    optical_power_w is incident steady optical power in W. Raise
    TransportDomainError when no finite reverse-biased solution exists.
    """
    require_non_negative(optical_power_w, "optical_power_w")
    if not isinstance(pd, TransportPD):
        raise ValueError("pd must be a TransportPD for the Level 2 model.")
    config = pd.conditions
    g = pd.generation_responsivity_a_per_w * optical_power_w
    # Check the power boundary directly: at bias exhaustion a rounded
    # subtraction can otherwise produce a spurious positive junction voltage.
    if config.dark_source is not None and pd.loss_rate_per_s == 0:
        limit = _power_ceiling_w(pd)
        if limit is not None and optical_power_w >= limit and not _calibration_edge(pd):
            raise TransportDomainError(
                "Reverse bias or finite charge exhausted at physical_limit [W]."
            )
    try:
        charge_c, bias_v = _solve_charge(g, pd)
    except TransportDomainError as exc:
        raise TransportDomainError(
            f"optical_power_w={optical_power_w:g} W: {exc}"
        ) from exc
    dark_point = None
    if config.dark_source is not None:
        lo = config.min_junction_bias_v
        if bias_v <= lo + 64 * ulp(config.dark_bias_v):
            limit = _power_ceiling_w(pd)
            if limit is not None and optical_power_w >= limit:
                if not _calibration_edge(pd):
                    raise TransportDomainError("Junction reverse bias exhausted [V].")
                if not isclose(optical_power_w, limit, rel_tol=1e-12):
                    raise TransportDomainError(
                        "Junction bias outside dark calibration [V]."
                    )
            if lo - bias_v > 64 * ulp(config.dark_bias_v):
                raise TransportDomainError(
                    "Junction bias outside dark calibration [V]."
                )
            bias_v = max(lo, bias_v)
        dark_point = config.dark_source.evaluate(
            bias_v, temperature_k=config.dark_source.temperature_k
        )
    field_v_per_m, x = _field(charge_c, bias_v, pd)
    velocity, zeta = config._velocity(field_v_per_m)
    a = velocity / pd.extraction_length_m
    b = pd.loss_rate_per_s
    current_a = charge_c * a
    if dark_point is not None:
        supply = bias_v + config.dc_path_resistance_ohm * (
            current_a + dark_point.total_current_a
        )
        if not isclose(supply, config.bias_v, rel_tol=1e-9):
            raise RuntimeError(
                f"Voltage balance failed at optical_power_w={optical_power_w:g} W."
            )
    if not isclose(current_a + b * charge_c, g, rel_tol=1e-9):
        raise RuntimeError(
            f"Charge balance failed at optical_power_w={optical_power_w:g} W."
        )

    # Differentiate I = a(E) Q before closing the DC voltage feedback loop.
    voltage = config.built_in_voltage_v + bias_v
    d_q = a * (1 + (1 - zeta) * x) / (1 + x)
    d_v = current_a * zeta * (1 + 2 * x) / (voltage * (1 + x))
    slope = pd.generation_responsivity_a_per_w * (
        d_q / (d_q + b * (1 + config.photo_path_ohm * d_v))
    )
    slope /= config.dark_feedback
    efficiency = a / (a + b)
    dc_gain = pd.generation_responsivity_a_per_w * efficiency
    return OperatingPoint(
        pd=pd,
        optical_power_w=optical_power_w,
        junction_bias_v=bias_v,
        charge_c=charge_c,
        field_v_per_m=field_v_per_m,
        velocity_m_per_s=velocity,
        extraction_rate_per_s=a,
        collection_efficiency=efficiency,
        photocurrent_a=current_a,
        current_charge_derivative_per_s=d_q,
        current_voltage_derivative_siemens=d_v,
        differential_responsivity_a_per_w=slope,
        dc_compression_db=20 * log10(pd.photo_responsivity_a_per_w / dc_gain),
        dark_point=dark_point,
    )
