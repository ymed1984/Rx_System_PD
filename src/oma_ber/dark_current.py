"""Layer 3. Geometry scaling and one local, memoryless dark-current branch."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isclose, sqrt
from sys import float_info

import numpy as np
from scipy.optimize import nnls

from oma_ber._validation import require_non_negative, require_positive, require_scalar


def _label(value: str, name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty identifier.")


@dataclass(frozen=True, kw_only=True)
class JunctionGeometry:
    """Junction area [m²] and comparable processed edge length [m]."""

    device_id: str
    process_id: str
    area_m2: float
    perimeter_m: float

    def __post_init__(self) -> None:
        _label(self.device_id, "device_id")
        _label(self.process_id, "process_id")
        require_positive(self.area_m2, "area_m2 [m²]")
        require_positive(self.perimeter_m, "perimeter_m [m]")


@dataclass(frozen=True, kw_only=True)
class DarkSample:
    """Reverse-current magnitude [A] at junction voltage [V] and temperature [K].

    sigma_a is the standard uncertainty used only for fitting.
    Values at or below a nonzero measurement floor are censored.
    """

    geometry: JunctionGeometry
    junction_bias_v: float
    temperature_k: float
    current_a: float
    sigma_a: float
    floor_a: float
    role: str

    def __post_init__(self) -> None:
        if not isinstance(self.geometry, JunctionGeometry):
            raise ValueError("geometry must be a JunctionGeometry.")
        require_non_negative(self.junction_bias_v, "junction_bias_v [V]")
        require_positive(self.temperature_k, "temperature_k [K]")
        require_non_negative(self.current_a, "current_a [A]")
        require_positive(self.sigma_a, "sigma_a [A]")
        require_non_negative(self.floor_a, "floor_a [A]")
        if self.role not in ("calibration", "validation"):
            raise ValueError("role must specify calibration or validation.")


@dataclass(frozen=True, kw_only=True)
class DarkGeometryFit:
    """Nonnegative fit at one junction voltage [V] and temperature [K].

    Singular values refer to uncertainty-weighted, unit-norm columns.
    An unidentifiable split has no density estimates. Fitted totals [A]
    remain available in observation order.
    """

    samples: tuple[DarkSample, ...]
    rank: int
    singular_values: tuple[float, ...]
    rcond: float
    weighted_rms: float
    fitted_currents_a: tuple[float, ...]
    area_density_a_per_m2: float | None
    perimeter_density_a_per_m: float | None

    @property
    def rank_with_offset(self) -> int:
        """Diagnostic rank if a geometry-independent offset [A] were also fitted."""
        rows = [(s.geometry.area_m2, s.geometry.perimeter_m, 1.0) for s in self.samples]
        x = np.array(rows) / np.array([s.sigma_a for s in self.samples])[:, None]
        sv = np.linalg.svd(x / np.linalg.norm(x, axis=0), compute_uv=False)
        return int(np.count_nonzero(sv > self.rcond * sv[0]))

    def _prediction(self, geometry: JunctionGeometry) -> tuple[float, float | None]:
        """Return total and identifiable area contribution [A]."""
        ref = self.samples[0].geometry
        if (
            not isinstance(geometry, JunctionGeometry)
            or geometry.process_id != ref.process_id
        ):
            raise ValueError("Prediction requires the same process_id.")
        if any(
            s.geometry.device_id == geometry.device_id and s.geometry != geometry
            for s in self.samples
        ):
            raise ValueError("Conflicting geometry for one device_id.")
        if self.area_density_a_per_m2 is None or self.perimeter_density_a_per_m is None:
            # Rank-one totals can only be scaled along an observed geometry ray.
            for sample, current in zip(self.samples, self.fitted_currents_a):
                ratio = geometry.area_m2 / sample.geometry.area_m2
                if isclose(
                    ratio,
                    geometry.perimeter_m / sample.geometry.perimeter_m,
                    rel_tol=1e-12,
                ):
                    return current * ratio, None
            raise ValueError("Unidentified area/perimeter split for this geometry.")
        area = self.area_density_a_per_m2 * geometry.area_m2
        return area + self.perimeter_density_a_per_m * geometry.perimeter_m, area

    def predict_a(self, geometry: JunctionGeometry) -> float:
        """Predict total reverse current [A] at the fitted junction bias and T."""
        total, _ = self._prediction(geometry)
        require_non_negative(total, "predicted current [A]")
        return total


def fit_dark_geometry(
    samples: Sequence[DarkSample], *, rcond: float = sqrt(float_info.epsilon)
) -> DarkGeometryFit:
    """Fit I [A] = JA [A/m²] area + JL [A/m] perimeter at fixed Vj and K.

    Reject censored observations. The relative singular-value cutoff is a
    numerical guard (half the floating-point digits), not an uncertainty test.
    """
    require_positive(rcond, "rcond [1]")
    if rcond >= 1:
        raise ValueError("rcond must be less than 1.")
    if not isinstance(samples, Sequence):
        raise ValueError("Supply a sequence of DarkSample values.")
    rows = tuple(samples)
    if not rows or not all(isinstance(s, DarkSample) for s in rows):
        raise ValueError("Supply at least one DarkSample.")
    ref = rows[0]
    devices: dict[str, JunctionGeometry] = {}
    for s in rows:
        if s.role != "calibration":
            raise ValueError("Only calibration observations can enter the fit.")
        if s.floor_a > 0 and s.current_a <= s.floor_a:
            raise ValueError("Censored current at the measurement floor [A].")
        if (
            s.junction_bias_v != ref.junction_bias_v
            or s.temperature_k != ref.temperature_k
            or s.geometry.process_id != ref.geometry.process_id
        ):
            raise ValueError(
                "Use one process_id, junction_bias_v [V] and temperature_k [K]."
            )
        if devices.setdefault(s.geometry.device_id, s.geometry) != s.geometry:
            raise ValueError("Conflicting geometry for one device_id.")
    x = np.array([(s.geometry.area_m2, s.geometry.perimeter_m) for s in rows])
    sigma = np.array([s.sigma_a for s in rows])
    y = np.array([s.current_a for s in rows])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        design = x / sigma[:, None]
        scale = np.linalg.norm(design, axis=0)
        design = design / scale
        target = y / sigma
    if not (
        np.isfinite(design).all()
        and np.isfinite(target).all()
        and np.isfinite(scale).all()
    ):
        raise ValueError("Unrepresentable weighted geometry or uncertainty [A].")
    # A user cutoff below roundoff cannot resolve exactly collinear columns.
    rcond = max(rcond, max(design.shape) * float_info.epsilon)
    u, sv, _ = np.linalg.svd(design, full_matrices=False)
    rank = int(np.count_nonzero(sv > sv[0] * rcond))
    area = perimeter = None
    if rank == 2:
        coefficients, _ = nnls(design, target)
        area, perimeter = map(float, coefficients / scale)
        require_non_negative(area, "area density [A/m²]")
        require_non_negative(perimeter, "perimeter density [A/m]")
        fitted = design @ coefficients
    else:
        # Project onto the observable combination without allocating either term.
        fitted = u[:, 0] * (u[:, 0] @ target)
    rms = float(np.linalg.norm(fitted - target) / sqrt(len(rows)))
    require_non_negative(rms, "weighted RMS [1]")
    return DarkGeometryFit(
        samples=rows,
        rank=rank,
        rcond=rcond,
        singular_values=tuple(map(float, sv)),
        weighted_rms=rms,
        fitted_currents_a=tuple(map(float, fitted * sigma)),
        area_density_a_per_m2=area,
        perimeter_density_a_per_m=perimeter,
    )


@dataclass(frozen=True, kw_only=True)
class DarkCurrentModel:
    """Single affine junction I–V segment [V, A] for one device and T [K].

    Currents are totals including any area contribution. No additional
    mechanism or fixed offset should be added. The geometry is retained
    for inferred currents. A measured total has no inferred components.
    """

    device_id: str
    source: str
    temperature_k: float
    voltages_v: tuple[float, float]
    currents_a: tuple[float, float]
    geometry: JunctionGeometry | None = None
    area_currents_a: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        _label(self.device_id, "device_id")
        _label(self.source, "source")
        require_positive(self.temperature_k, "temperature_k [K]")
        for name, values in (
            ("voltages_v [V]", self.voltages_v),
            ("currents_a [A]", self.currents_a),
        ):
            if not isinstance(values, tuple) or len(values) != 2:
                raise ValueError(f"Supply two endpoints for {name}.")
            for value in values:
                require_non_negative(value, name)
        if (
            self.voltages_v[1] <= self.voltages_v[0]
            or self.currents_a[1] < self.currents_a[0]
        ):
            raise ValueError(
                "Require increasing voltage [V] and nondecreasing current [A]."
            )
        require_scalar(self.conductance_siemens, "dark conductance [S]")
        if self.geometry is not None and (
            not isinstance(self.geometry, JunctionGeometry)
            or self.geometry.device_id != self.device_id
        ):
            raise ValueError("Geometry must match the device_id.")
        if self.area_currents_a is not None:
            if (
                self.geometry is None
                or not isinstance(self.area_currents_a, tuple)
                or len(self.area_currents_a) != 2
            ):
                raise ValueError(
                    "Area contributions require geometry and two currents [A]."
                )
            for part, total in zip(self.area_currents_a, self.currents_a):
                require_non_negative(part, "area current [A]")
                if part > total:
                    raise ValueError("Area current exceeds total [A].")

    @classmethod
    def from_fits(
        cls,
        low: DarkGeometryFit,
        high: DarkGeometryFit,
        geometry: JunctionGeometry,
        *,
        source: str,
    ) -> "DarkCurrentModel":
        """Interpolate a held-out geometry between two fits [V] at one T [K]."""
        if not isinstance(low, DarkGeometryFit) or not isinstance(
            high, DarkGeometryFit
        ):
            raise ValueError("Require two dark geometry fits.")
        a, b = low.samples[0], high.samples[0]
        if a.temperature_k != b.temperature_k:
            raise ValueError("Do not interpolate between temperatures [K].")
        i0, area0 = low._prediction(geometry)
        i1, area1 = high._prediction(geometry)
        return cls(
            device_id=geometry.device_id,
            source=source,
            temperature_k=a.temperature_k,
            voltages_v=(a.junction_bias_v, b.junction_bias_v),
            currents_a=(i0, i1),
            geometry=geometry,
            area_currents_a=None if area0 is None or area1 is None else (area0, area1),
        )

    @property
    def conductance_siemens(self) -> float:
        """Local dark derivative dD/dVj [S]."""
        return (self.currents_a[1] - self.currents_a[0]) / (
            self.voltages_v[1] - self.voltages_v[0]
        )

    def evaluate(
        self, junction_bias_v: float, *, temperature_k: float
    ) -> "DarkCurrentPoint":
        """Evaluate the total and available contributions [A] at Vj [V], T [K]."""
        require_non_negative(junction_bias_v, "junction_bias_v [V]")
        require_positive(temperature_k, "temperature_k [K]")
        if temperature_k != self.temperature_k:
            raise ValueError("Dark model temperature_k [K] mismatch.")
        return DarkCurrentPoint(model=self, junction_bias_v=junction_bias_v)


@dataclass(frozen=True, kw_only=True)
class DarkCurrentPoint:
    """A local operating point retaining the model, source and domain [V, K]."""

    model: DarkCurrentModel
    junction_bias_v: float

    def __post_init__(self) -> None:
        if not isinstance(self.model, DarkCurrentModel):
            raise ValueError("model must be a DarkCurrentModel.")
        require_non_negative(self.junction_bias_v, "junction_bias_v [V]")
        if (
            not self.model.voltages_v[0]
            <= self.junction_bias_v
            <= self.model.voltages_v[1]
        ):
            raise ValueError("Outside the calibrated junction voltage [V] range.")

    def _value(self, values: tuple[float, float]) -> float:
        lo, hi = self.model.voltages_v
        t = (self.junction_bias_v - lo) / (hi - lo)
        if values[0] == values[1]:
            return values[0]
        return (1 - t) * values[0] + t * values[1]

    @property
    def total_current_a(self) -> float:
        """Total reverse dark current [A]."""
        return self._value(self.model.currents_a)

    @property
    def area_current_a(self) -> float | None:
        """Area contribution [A] if identifiable."""
        values = self.model.area_currents_a
        return None if values is None else self._value(values)

    @property
    def perimeter_current_a(self) -> float | None:
        """Edge contribution [A] if identifiable."""
        area = self.area_current_a
        return None if area is None else self.total_current_a - area
