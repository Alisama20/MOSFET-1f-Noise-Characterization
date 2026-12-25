"""From the noise of a transistor at several currents to the traps of its oxide."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import least_squares

Array = NDArray[np.float64]
CHARGE = 1.602176634e-19  # C
BOLTZMANN = 8.617333262e-5  # eV/K
VACUUM = 8.8541878128e-14  # F/cm


@dataclass(frozen=True)
class Transistor:
    """The sizes of a transistor that its noise needs."""

    width: float
    """Width of the gate in um."""
    length: float
    """Length of the gate in um."""
    oxide: float
    """Thickness of the oxide in nm."""
    permittivity: float = 3.9
    """Relative permittivity of the oxide."""
    temperature: float = 300.0
    """Temperature in K."""

    def __post_init__(self) -> None:
        """Check the sizes."""
        if not min(self.width, self.length, self.oxide, self.permittivity, self.temperature) > 0:
            raise ValueError("the sizes, the permittivity and the temperature have to be positive")

    @property
    def capacitance(self) -> float:
        """Capacitance of the oxide in F/cm²."""
        return self.permittivity * VACUUM / (self.oxide * 1e-7)

    @property
    def area(self) -> float:
        """Area of the gate in cm²."""
        return self.width * self.length * 1e-8

    @property
    def thermal(self) -> float:
        """Thermal energy in eV."""
        return BOLTZMANN * self.temperature


@dataclass(frozen=True)
class Traps:
    """Noise of electrons that go in and out of traps of the oxide (McWhorter, 1957).

    The errors are of one standard deviation.
    """

    device: Transistor
    flatband: float
    """Noise of the voltage of the gate, in V²/Hz at 1 Hz."""
    flatband_error: float
    correlation: float
    """How much a full trap also slows the other electrons down, in 1/V. Zero if it does not."""
    correlation_error: float
    misfit: float
    """Square of the mean distance between the points and the model, in errors. A good one is 1."""
    bic: float
    """Bayesian information criterion: the best model is the one with the lowest value."""

    def density(self, decay: float = 1e8) -> float:
        """Return the density of traps in the oxide, in 1/(cm³ eV).

        ``decay`` says how fast the wave of an electron vanishes in the oxide, in 1/cm. The usual
        value is for silicon and its oxide.
        """
        device = self.device
        area = device.area * device.capacitance**2
        return self.flatband * area * decay / (CHARGE**2 * device.thermal)

    def density_error(self, decay: float = 1e8) -> float:
        """Return the error of the density of traps, in 1/(cm³ eV)."""
        return self.density(decay) * self.flatband_error / self.flatband

    def scattering(self, mobility: float) -> float:
        """Return the coefficient of Coulomb scattering in V s/C, from the mobility in cm²/(V s)."""
        return self.correlation / (mobility * self.device.capacitance)

    def noise(self, current: ArrayLike, transconductance: ArrayLike) -> Array:
        """Return the noise of the current at 1 Hz in A²/Hz."""
        current, slope = np.asarray(current, float), np.asarray(transconductance, float)
        return np.asarray(self.flatband * (slope + self.correlation * current) ** 2)


@dataclass(frozen=True)
class Hooge:
    """Noise of the mobility of the carriers (Hooge, 1969): the relative noise is ``slope / I``.

    The errors are of one standard deviation.
    """

    device: Transistor
    slope: float
    """Noise of the current over the current at 1 Hz, in A/Hz."""
    slope_error: float
    misfit: float
    """Square of the mean distance between the points and the model, in errors. A good one is 1."""
    bic: float
    """Bayesian information criterion: the best model is the one with the lowest value."""

    def parameter(self, drain: float, mobility: float) -> float:
        """Return the parameter of Hooge, from the drain voltage and the mobility in cm²/(V s)."""
        return self.slope * (self.device.length * 1e-4) ** 2 / (CHARGE * mobility * drain)

    def noise(self, current: ArrayLike) -> Array:
        """Return the noise of the current at 1 Hz in A²/Hz."""
        return np.asarray(self.slope * np.asarray(current, float))


def transconductance(gate: ArrayLike, current: ArrayLike) -> Array:
    """Return the slope of a measured transfer curve, in A/V.

    It takes the slope of the logarithm of the current, which is right below and above the
    threshold also with few points.

    Examples
    --------
    >>> import numpy as np
    >>> gate = np.linspace(0, 0.5, 6)
    >>> current = 1e-12 * np.exp(gate / 0.03)
    >>> bool(np.allclose(transconductance(gate, current), current / 0.03))
    True
    """
    gate, current = np.asarray(gate, float), np.asarray(current, float)
    if gate.ndim != 1 or gate.shape != current.shape or len(gate) < 3:
        raise ValueError("gate and current have to be lists with the same length, of 3 or more")
    order = np.argsort(gate)
    if (np.diff(gate[order]) == 0).any():
        raise ValueError("a gate voltage is repeated")
    if not (current > 0).all():
        raise ValueError("the current has to be positive")
    slope = np.empty(len(gate))
    slope[order] = np.gradient(np.log(current[order]), gate[order], edge_order=2)
    return np.asarray(slope * current)


def _points(*values: ArrayLike) -> list[Array]:
    """Check the values at each current."""
    lists = [np.atleast_1d(np.asarray(one, float)) for one in values]
    if any(one.ndim != 1 or one.shape != lists[0].shape for one in lists):
        raise ValueError("the lists have to have the same length")
    if any(not (np.isfinite(one).all() and (one > 0).all()) for one in lists):
        raise ValueError("the current, its slope, the noise and its error have to be positive")
    return lists


def _adjust(
    model: Callable[[Array], Array],
    starts: list[list[float]],
    noise: Array,
    error: ArrayLike | None,
) -> tuple[Array, Array, float, float]:
    """Fit the logarithm of the noise. Return the values, their errors, the misfit and the BIC."""
    known = error is not None
    share = _points(noise, error)[1] / noise if error is not None else np.ones(len(noise))
    points, count = len(noise), len(starts[0])
    if points <= count:
        raise ValueError(f"this model needs the noise at {count + 1} currents or more")

    def far(values: Array) -> Array:
        with np.errstate(divide="ignore"):
            return np.asarray(np.maximum(np.log(model(values) / noise), -700) / share)

    best = min((least_squares(far, one, x_scale="jac") for one in starts), key=lambda one: one.cost)
    total = 2 * float(best.cost)
    scatter = total / (points - count)
    covariance = np.linalg.pinv(best.jac.T @ best.jac)
    # If the points are farther than their errors say, the errors of the result grow too.
    errors = np.sqrt(np.diag(covariance) * (max(1.0, scatter) if known else scatter))
    # The scatter of the points is one more unknown, so that both models can be compared.
    bic = points * float(np.log(max(total, 1e-300) / points)) + (count + 1) * float(np.log(points))
    return best.x, errors, scatter if known else 1.0, bic


def number_fluctuations(
    device: Transistor,
    current: ArrayLike,
    transconductance: ArrayLike,
    noise: ArrayLike,
    error: ArrayLike | None = None,
    correlated: bool = True,
) -> Traps:
    """Explain the noise with traps in the oxide, which take electrons of the channel.

    Parameters
    ----------
    device
        Sizes of the transistor.
    current, transconductance
        Drain current in A, and its slope with the gate voltage in A/V.
    noise
        Noise of the drain current at 1 Hz in A²/Hz: the `Flicker.level` of each spectrum.
    error
        Error of the noise. Without it, the scatter of the points gives the errors.
    correlated
        If a full trap also changes the mobility of the other electrons.

    Examples
    --------
    >>> import numpy as np
    >>> device = Transistor(width=10, length=1, oxide=5)
    >>> current = np.array([1e-7, 1e-6, 1e-5, 3e-5])
    >>> slope = np.array([2e-6, 1.5e-5, 6e-5, 7e-5])
    >>> traps = number_fluctuations(device, current, slope, 1e-11 * slope**2, correlated=False)
    >>> f"{traps.density():.2e}"
    '7.19e+16'
    """
    amount, slope, power = _points(current, transconductance, noise)
    ratio = amount / slope

    def model(values: Array) -> Array:
        part = 1 + values[1] * ratio if correlated else 1.0
        return np.asarray(np.exp(values[0]) * slope**2 * part**2)

    level = float(np.mean(np.log(power / slope**2)))
    starts = [[level, 0.0], [level - 1, 1 / float(np.median(ratio))]] if correlated else [[level]]
    values, errors, misfit, bic = _adjust(model, starts, power, error)
    flatband = float(np.exp(values[0]))
    return Traps(
        device=device,
        flatband=flatband,
        flatband_error=flatband * float(errors[0]),
        correlation=float(values[1]) if correlated else 0.0,
        correlation_error=float(errors[1]) if correlated else 0.0,
        misfit=misfit,
        bic=bic,
    )


def mobility_fluctuations(
    device: Transistor, current: ArrayLike, noise: ArrayLike, error: ArrayLike | None = None
) -> Hooge:
    """Explain the noise with changes of the mobility. The arguments are the ones for the traps."""
    amount, power = _points(current, noise)
    level = float(np.mean(np.log(power / amount)))
    values, errors, misfit, bic = _adjust(
        lambda values: np.asarray(np.exp(values[0]) * amount), [[level]], power, error
    )
    slope = float(np.exp(values[0]))
    return Hooge(device, slope, slope * float(errors[0]), misfit, bic)


def explain(
    device: Transistor,
    current: ArrayLike,
    transconductance: ArrayLike,
    noise: ArrayLike,
    error: ArrayLike | None = None,
) -> Traps | Hooge:
    """Return the simplest model that explains the noise: traps, with or without a change of the
    mobility, or only the mobility.

    The arguments are the ones of `number_fluctuations`.
    """  # noqa: D205
    models: list[Traps | Hooge] = [
        number_fluctuations(device, current, transconductance, noise, error, correlated=False),
        mobility_fluctuations(device, current, noise, error),
    ]
    if len(np.atleast_1d(np.asarray(noise))) > 3:
        models.append(number_fluctuations(device, current, transconductance, noise, error))
    return min(models, key=lambda one: one.bic)
