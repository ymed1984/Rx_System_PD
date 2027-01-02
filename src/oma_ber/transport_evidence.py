"""Transport calibration from registered, parent-linked DC and RF series.

This path accepts SI terminal logs with one fixed dark offset [A]. The
low-level numerical fit remains available for data without provenance.
"""

from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import json
from typing import Literal

from oma_ber._validation import require_non_negative, require_positive
from oma_ber.applicability import (
    DeviceRatings,
    OperatingRange,
    PDApplicability,
    PredictionPlan,
)
from oma_ber.link_budget import OpticalInput
from oma_ber.modulation import NRZLevels, nrz_levels_from_oma_er
from oma_ber.pd_range import PDRange
from oma_ber.pd_types import Acquisition, Connection, PDCase, _require_label
from oma_ber.receiver import Receiver
from oma_ber.transport import TransportConditions, TransportPD
from oma_ber.transport_fit import (
    TransportFit,
    TransportResponse,
    TransportSample,
    _residuals,
    fit_transport_pd,
)
from oma_ber.transport_provider import TransportPDProvider


def _unique(values, name: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"Duplicate {name} in transport data.")


@dataclass(frozen=True, kw_only=True)
class TransportSeries:
    """Parent identity of one sweep at a fixed Connection [V, ohm, K, m]."""

    protocol_id: str
    condition_id: str
    dataset_id: str
    run_id: str
    group_id: str
    replicate_id: str
    branch_id: str
    calibration_id: str
    raw_id: str
    acquisition: Acquisition

    def __post_init__(self) -> None:
        for key in (
            "protocol_id",
            "condition_id",
            "dataset_id",
            "run_id",
            "group_id",
            "replicate_id",
            "branch_id",
            "calibration_id",
            "raw_id",
        ):
            _require_label(getattr(self, key), key)
        if not isinstance(self.acquisition, Acquisition):
            raise ValueError("A series requires its actual Acquisition.")


@dataclass(frozen=True, kw_only=True)
class TransportObservation:
    """One original terminal DC row [W, A] and its loaded RF sweep [Hz, A/W].

    All RF components share this point ID and parent. Keep the total current
    and dark offset separately until calibration checks have succeeded.
    """

    parent: TransportSeries
    point_id: str
    average_power_w: float
    total_current_a: float
    dark_offset_a: float
    sigma_current_a: float
    responses: tuple[TransportResponse, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.parent, TransportSeries):
            raise ValueError("An observation requires a parent series.")
        _require_label(self.point_id, "point_id")
        require_non_negative(self.average_power_w, "average_power_w [W]")
        require_non_negative(self.dark_offset_a, "dark_offset_a [A]")
        require_non_negative(self.total_current_a, "total_current_a [A]")
        require_positive(self.sigma_current_a, "sigma_current_a [A]")
        if self.total_current_a < self.dark_offset_a:
            raise ValueError("Negative dark-subtracted terminal current [A].")
        if (
            not isinstance(self.responses, tuple)
            or not self.responses
            or not all(isinstance(r, TransportResponse) for r in self.responses)
        ):
            raise ValueError("A DC point requires its loaded RF responses [A/W].")
        _unique([r.frequency_hz for r in self.responses], "frequency_hz")


@dataclass(frozen=True, kw_only=True)
class TransportRun:
    """Original SI log with its parent, raw file SHA-256 and conversion record."""

    series: TransportSeries
    points: tuple[TransportObservation, ...]
    raw_sha256: str
    correction_id: str
    record_sha256: str

    @staticmethod
    def digest(
        points: tuple[TransportObservation, ...], correction_id: str, raw_sha256: str
    ) -> str:
        """Bind the parent-linked SI records to the original log and correction."""

        # Preserve both Cartesian components and both uncertainty weights.
        def encode(value):
            if isinstance(value, complex):
                return [value.real, value.imag]
            raise TypeError("Unsupported terminal log value.")

        data = json.dumps(
            [raw_sha256, correction_id, [asdict(p) for p in points]],
            sort_keys=True,
            allow_nan=False,
            default=encode,
        )
        return sha256(data.encode()).hexdigest()

    def __post_init__(self) -> None:
        if not isinstance(self.series, TransportSeries):
            raise ValueError("Missing transport series.")
        if (
            not isinstance(self.points, tuple)
            or not self.points
            or not all(
                isinstance(p, TransportObservation) and p.parent == self.series
                for p in self.points
            )
        ):
            raise ValueError("Missing or mismatched observation parent.")
        _require_label(self.correction_id, "correction_id")
        _require_label(self.raw_sha256, "raw_sha256")
        if len(self.raw_sha256) != 64 or any(
            c not in "0123456789abcdef" for c in self.raw_sha256
        ):
            raise ValueError("raw_sha256 must be a lowercase SHA-256 digest.")
        _unique([p.point_id for p in self.points], "point_id")
        _unique([p.average_power_w for p in self.points], "DC power [W]")
        if self.record_sha256 != self.digest(
            self.points, self.correction_id, self.raw_sha256
        ):
            raise ValueError("Transport record digest mismatch.")


@dataclass(frozen=True, kw_only=True)
class TransportRunPlan:
    """Preassigned series, DC grid [W], RF grid [Hz] and joint optical scope.

    For a held-out bias or load, name the calibration condition used as the
    prediction reference. The target can narrow its optical support.
    """

    expected: TransportSeries
    powers_w: tuple[float, ...]
    frequencies_hz: tuple[float, ...]
    scope: OperatingRange
    correction_id: str
    holdout_axis: Literal["bias_v", "load_ohm"] | None = None
    reference_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.expected, TransportSeries) or not isinstance(
            self.scope, OperatingRange
        ):
            raise ValueError("Require an expected series and OperatingRange.")
        acq = self.expected.acquisition
        acq.connection.require_match(self.scope.connection)
        _require_label(self.correction_id, "correction_id")
        for grid, name in (
            (self.powers_w, "powers_w"),
            (self.frequencies_hz, "frequencies_hz"),
        ):
            if not isinstance(grid, tuple) or not grid:
                raise ValueError(f"Require a nonempty {name} tuple.")
            for value in grid:
                require_non_negative(value, name)
            _unique(grid, name)
        if (
            0 in self.frequencies_hz
            or self.scope.frequency_hz not in self.frequencies_hz
        ):
            raise ValueError(
                "Require positive RF frequencies including the RX frequency [Hz]."
            )
        if acq.role == "validation":
            if self.holdout_axis not in ("bias_v", "load_ohm"):
                raise ValueError("Register a held-out bias_v or load_ohm.")
            _require_label(self.reference_id, "reference_id")
            return
        if self.holdout_axis is not None or self.reference_id is not None:
            raise ValueError("Calibration cannot use a validation assignment.")
        for axis in (self.scope.level0, self.scope.level1, self.scope.average):
            if (
                not axis.intervals
                or any(
                    piece.lower_w not in self.powers_w
                    or piece.upper_w not in self.powers_w
                    for piece in axis.intervals
                )
                or any(k not in self.powers_w for k in axis.knots_w)
            ):
                raise ValueError(
                    "Calibration bounds and knots require measured powers [W]."
                )


@dataclass(frozen=True, kw_only=True)
class TransportProtocol:
    """Preassigned split for one device, fixed circuit and model revision.

    Initial devices use conditions at the reference bias [V]. The only
    supported transfers are explicitly registered bias [V] and load [ohm].
    """

    protocol_id: str
    model_id: str
    revision: str
    device_id: str
    branch_id: str
    source: Literal["synthetic", "measured"]
    conditions: TransportConditions
    plans: tuple[TransportRunPlan, ...]
    er_db: float
    rx: Receiver
    ratings: DeviceRatings | None = None

    def __post_init__(self) -> None:
        for key in ("protocol_id", "model_id", "revision", "device_id", "branch_id"):
            _require_label(getattr(self, key), key)
        if self.source not in ("synthetic", "measured"):
            raise ValueError("Declare the transport source.")
        if (
            not isinstance(self.conditions, TransportConditions)
            or self.conditions.dark_current_a is None
        ):
            raise ValueError("Require fixed circuit and dark current [A].")
        nrz_levels_from_oma_er(1, self.er_db)
        if not isinstance(self.rx, Receiver) or self.rx.symbol_rate_baud is None:
            raise ValueError("Register the RX and symbol rate [Bd].")
        if (
            not isinstance(self.plans, tuple)
            or not self.plans
            or not all(isinstance(plan, TransportRunPlan) for plan in self.plans)
        ):
            raise ValueError("Register the transport run plans before acquisition.")
        series = [p.expected for p in self.plans]
        _unique([(s.dataset_id, s.run_id) for s in series], "dataset/run")
        _unique([s.condition_id for s in series], "condition_id")
        _unique([s.raw_id for s in series], "raw_id")
        train = [s for s in series if s.acquisition.role == "calibration"]
        if not train:
            raise ValueError("Missing calibration series.")
        if self.ratings is not None and (
            not isinstance(self.ratings, DeviceRatings)
            or self.ratings.connection not in {s.acquisition.connection for s in series}
        ):
            raise ValueError("Ratings require a registered connection.")
        # The numerical objective has one DC observation per bias and power.
        # Detect aliases across runs before constructing even the first sample.
        _unique(
            [
                (plan.expected.acquisition.connection.bias_v, w)
                for plan in self.plans
                if plan.expected.acquisition.role == "calibration"
                for w in plan.powers_w
            ],
            "calibration bias/power [V, W]",
        )
        base = train[0].acquisition.connection
        for plan in self.plans:
            s = plan.expected
            a = s.acquisition
            if (s.protocol_id, s.branch_id, a.device_id, a.source) != (
                self.protocol_id,
                self.branch_id,
                self.device_id,
                self.source,
            ):
                raise ValueError("Protocol, branch, device or source mismatch.")
            if plan.scope.frequency_hz != self.rx.symbol_rate_baud / 2:
                raise ValueError("Scope frequency_hz does not match RX.")
            c = a.connection
            if a.role == "calibration":
                replace(base, bias_v=c.bias_v).require_match(c)
                continue
            if s.group_id in {t.group_id for t in train}:
                raise ValueError("Calibration and validation share a group_id.")
            if plan.reference_id not in {t.condition_id for t in train}:
                raise ValueError("Missing calibration reference_id.")
            replace(base, bias_v=c.bias_v, load_ohm=c.load_ohm).require_match(c)
            axis = plan.holdout_axis
            if any(
                getattr(c, axis) == getattr(t.acquisition.connection, axis)
                for t in train
            ):
                raise ValueError(f"Held-out {axis} also occurs in calibration.")

    def _scope(self) -> PDApplicability:
        calibration = {
            p.expected.condition_id: p.scope
            for p in self.plans
            if p.expected.acquisition.role == "calibration"
        }
        return PDApplicability(
            model_id=self.model_id,
            revision=self.revision,
            branch_id=self.branch_id,
            source=self.source,
            calibration=tuple(calibration.values()),
            ratings=self.ratings,
            predictions=tuple(
                PredictionPlan(
                    reference=calibration[p.reference_id],
                    target=p.scope,
                    er_db=self.er_db,
                    rx=self.rx,
                )
                for p in self.plans
                if p.reference_id is not None
            ),
        )

    def _check_runs(self, runs: tuple[TransportRun, ...], role: str) -> None:
        if (
            not isinstance(runs, tuple)
            or not runs
            or not all(isinstance(r, TransportRun) for r in runs)
        ):
            raise ValueError(
                "Supply complete TransportRun records with parent identity."
            )
        plans = {
            p.expected.condition_id: p
            for p in self.plans
            if p.expected.acquisition.role == role
        }
        _unique([r.series.condition_id for r in runs], "condition_id")
        if set(plans) != {r.series.condition_id for r in runs}:
            raise ValueError(f"Expected exactly the registered {role} runs.")
        for run in runs:
            plan = plans[run.series.condition_id]
            plan.expected.acquisition.connection.require_match(
                run.series.acquisition.connection
            )
            if run.series != plan.expected or run.correction_id != plan.correction_id:
                raise ValueError(
                    f"Series differs from registered {role} identity or correction."
                )
            if {p.average_power_w for p in run.points} != set(plan.powers_w):
                raise ValueError("DC observations differ from registered powers [W].")
            for p in run.points:
                if p.dark_offset_a != self.conditions.dark_current_a:
                    raise ValueError("Incorrect fixed dark offset [A].")
                if {r.frequency_hz for r in p.responses} != set(plan.frequencies_hz):
                    raise ValueError(
                        "RF observations differ from registered frequencies [Hz]."
                    )


@dataclass(frozen=True, kw_only=True)
class TransportCalibration:
    """Fit checked calibration runs and retain the inputs and numerical evidence.

    The fit, standardized residuals (DC, real, imaginary) and optical scope
    are derived together. A new set of inputs always requires a new fit.
    """

    protocol: TransportProtocol
    runs: tuple[TransportRun, ...]
    initial_pds: tuple[TransportPD, ...]
    fit: TransportFit = field(init=False)
    residuals: tuple[float, ...] = field(init=False)
    applicability: PDApplicability = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.protocol, TransportProtocol):
            raise ValueError("A registered TransportProtocol is required.")
        self.protocol._check_runs(self.runs, "calibration")
        _unique([r.raw_sha256 for r in self.runs], "raw SHA-256")
        if (
            not isinstance(self.initial_pds, tuple)
            or not self.initial_pds
            or not all(
                isinstance(pd, TransportPD)
                and pd.conditions == self.protocol.conditions
                for pd in self.initial_pds
            )
        ):
            raise ValueError(
                "All starts must use the registered fixed circuit and conditions."
            )
        for run in self.runs:
            c = run.series.acquisition.connection
            base = self.initial_pds[0]
            TransportPDProvider(
                replace(base, conditions=replace(base.conditions, bias_v=c.bias_v)), c
            )
        samples = tuple(
            TransportSample(
                bias_v=run.series.acquisition.connection.bias_v,
                average_power_w=p.average_power_w,
                photocurrent_a=p.total_current_a - p.dark_offset_a,
                sigma_current_a=p.sigma_current_a,
                responses=p.responses,
            )
            for run in self.runs
            for p in run.points
        )
        fit = fit_transport_pd(samples, self.initial_pds)
        if fit.rank != len(fit.parameter_names):
            raise ValueError("Insufficient transport calibration rank.")
        object.__setattr__(self, "fit", fit)
        object.__setattr__(
            self, "residuals", tuple(map(float, _residuals(fit.pd, samples)))
        )
        object.__setattr__(self, "applicability", self.protocol._scope())

    def check_validation(self, runs: tuple[TransportRun, ...]) -> None:
        """Check the entire held-out set before aggregating any DC or RF errors."""
        self.protocol._check_runs(runs, "validation")
        _unique([r.raw_sha256 for r in self.runs + runs], "raw SHA-256")

    def provider(self, condition_id: str) -> "CalibratedTransportProvider":
        """Return a fixed prediction at a registered bias [V] and load [ohm]."""
        return CalibratedTransportProvider(self, condition_id)


@dataclass(frozen=True)
class CalibratedTransportProvider:
    """Apply the fitted coefficients only at an explicitly registered condition."""

    model_calibration: TransportCalibration
    condition_id: str
    _provider: TransportPDProvider = field(init=False, repr=False)

    def __post_init__(self) -> None:
        model = self.model_calibration
        if not isinstance(model, TransportCalibration):
            raise ValueError("Missing transport calibration.")
        for plan in model.protocol.plans:
            if plan.expected.condition_id == self.condition_id:
                c = plan.expected.acquisition.connection
                pd = model.fit.pd
                cfg = replace(pd.conditions, bias_v=c.bias_v, load_ohm=c.load_ohm)
                object.__setattr__(
                    self,
                    "_provider",
                    TransportPDProvider(replace(pd, conditions=cfg), c),
                )
                return
        raise ValueError("Unregistered transport condition_id.")

    @property
    def connection(self) -> Connection:
        """Return the registered terminal conditions [V, ohm, K, m]."""
        return self._provider.connection

    @property
    def pd(self) -> TransportPD:
        """Return the fitted device at the requested bias [V] and load [ohm]."""
        return self._provider.pd

    def range_for_er(
        self, er_db: float, *, frequency_hz: float | None = None
    ) -> PDRange:
        """Return physical coverage [W] independently of the evidence domains."""
        return self._provider.range_for_er(er_db, frequency_hz=frequency_hz)

    def evaluate(
        self, levels: NRZLevels | OpticalInput, *, frequency_hz: float | None = None
    ) -> PDCase:
        """Evaluate the level pair [W] and optional loaded RF response [Hz]."""
        return self._provider.evaluate(levels, frequency_hz=frequency_hz)
