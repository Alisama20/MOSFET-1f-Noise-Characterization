"""Fit a spectrum with the kinds of noise of a device: 1/f, white and the one of single traps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import digamma, gammaincc, polygamma

from .spectrum import Spectrum

Array = NDArray[np.float64]
SMALL = 1e-9  # a part this small, compared with the spectrum, is not there


@dataclass(frozen=True)
class Flicker:
    """Noise with a power density ``level / frequency**exponent``."""

    level: float
    """Power density at 1 Hz."""
    exponent: float
    level_error: float = 0.0
    exponent_error: float = 0.0

    def __call__(self, frequency: ArrayLike) -> Array:
        """Return the power density at some frequencies in Hz."""
        return np.asarray(self.level * np.asarray(frequency, float) ** -self.exponent)


@dataclass(frozen=True)
class White:
    """Noise with the same power density at all the frequencies."""

    level: float
    level_error: float = 0.0

    def __call__(self, frequency: ArrayLike) -> Array:
        """Return the power density at some frequencies in Hz."""
        return np.full(np.shape(frequency), self.level)


@dataclass(frozen=True)
class Lorentzian:
    """Noise of one kind of trap: ``level / (1 + (frequency / corner)**2)``."""

    level: float
    """Power density at low frequencies."""
    corner: float
    """Frequency in Hz where the power is a half."""
    level_error: float = 0.0
    corner_error: float = 0.0

    def __call__(self, frequency: ArrayLike) -> Array:
        """Return the power density at some frequencies in Hz."""
        return np.asarray(self.level / (1 + (np.asarray(frequency, float) / self.corner) ** 2))

    @classmethod
    def from_trap(cls, step: float, capture: float, emission: float) -> Lorentzian:
        """Return the noise of a trap that takes and gives back one electron (Machlup, 1954).

        Parameters
        ----------
        step
            Change of the current when the trap has the electron.
        capture, emission
            Mean time in seconds that the trap waits empty, and full.

        Examples
        --------
        >>> round(Lorentzian.from_trap(1e-9, 0.1, 0.1).corner, 3)
        3.183
        """
        if not (capture > 0 and emission > 0):
            raise ValueError("the times have to be positive")
        rate = 1 / capture + 1 / emission
        return cls(4 * step**2 / ((capture + emission) * rate**2), rate / (2 * np.pi))


@dataclass(frozen=True, eq=False)
class Fit:
    """The kinds of noise in a spectrum. The errors are of one standard deviation."""

    spectrum: Spectrum
    """The points that were used."""
    flicker: Flicker | None
    white: White | None
    lorentzians: tuple[Lorentzian, ...]
    misfit: float
    """Distance between the points and the curve, in standard deviations of what luck does.

    A right model is between -3 and 3. With a larger value the spectrum has something else.
    """
    bic: float
    """Bayesian information criterion: the best model is the one with the lowest value."""

    @property
    def parts(self) -> tuple[Flicker | White | Lorentzian, ...]:
        """All the kinds of noise that were found."""
        return tuple(
            part for part in (self.flicker, self.white, *self.lorentzians) if part is not None
        )

    @property
    def peaks(self) -> tuple[float, ...]:
        """Frequencies in Hz of the peaks that the model does not explain, such as the mains.

        Remove them with `Spectrum.without` and fit again.
        """
        spectrum = self.spectrum
        count = float(spectrum.averages or 1)
        curve = self(spectrum.frequency) * np.asarray(spectrum.response, float)
        curve = curve + np.asarray(spectrum.background, float)
        ratio = spectrum.power / curve
        high = gammaincc(count, count * ratio) < 1e-3 / len(ratio)
        groups = np.split(np.arange(len(ratio)), np.flatnonzero(np.diff(high)) + 1)
        return tuple(
            float(spectrum.frequency[group[np.argmax(ratio[group])]])
            for group in groups
            if high[group[0]]
        )

    def __call__(self, frequency: ArrayLike) -> Array:
        """Return the power density of the noise of the device at some frequencies in Hz."""
        frequency = np.asarray(frequency, float)
        return np.asarray(sum((part(frequency) for part in self.parts), np.zeros(frequency.shape)))

    def __str__(self) -> str:
        """Say what was found."""
        lines = []
        if self.flicker:
            one = self.flicker
            lines.append(
                f"1/f noise: {one.level:.3g} ± {one.level_error:.1g} at 1 Hz, "
                f"exponent {one.exponent:.2f} ± {one.exponent_error:.2f}"
            )
        if self.white:
            lines.append(f"white noise: {self.white.level:.3g} ± {self.white.level_error:.1g}")
        lines += [
            f"traps with a corner at {one.corner:.3g} ± {one.corner_error:.1g} Hz: "
            f"{one.level:.3g} ± {one.level_error:.1g}"
            for one in self.lorentzians
        ]
        peaks = self.peaks
        if peaks:
            some = ", ".join(f"{one:.4g}" for one in peaks[:6]) + ("..." if len(peaks) > 6 else "")
            lines.append(f"peaks that are not in the model: {some} Hz")
        verdict = "the model fits" if self.misfit < 3 else "the model does NOT fit"
        return "\n".join([*lines, f"{verdict} (misfit {round(self.misfit, 1) + 0.0})"])


@dataclass
class _Problem:
    """The likelihood of a spectrum. An average of ``count`` spectra follows a gamma law."""

    frequency: Array
    power: Array
    response: Array
    background: Array
    count: float
    share: float
    middle: float

    def model(self, values: Array, kinds: tuple[bool, bool, int]) -> tuple[Array, Array]:
        """Return the curve and its derivatives. The values are logarithms and the exponent."""
        flicker, white, traps = kinds
        slopes = []
        at = 0
        if flicker:
            away = np.log(self.frequency / self.middle)
            part = np.exp(values[at] - values[at + 1] * away)
            slopes += [part, -part * away]
            at += 2
        if white:
            slopes.append(np.full(len(self.frequency), np.exp(values[at])))
            at += 1
        levels = list(range(0, len(slopes), 2 if flicker else 1))[: flicker + white]
        for _ in range(traps):
            ratio = (self.frequency / np.exp(values[at + 1])) ** 2
            part = np.exp(values[at]) / (1 + ratio)
            levels.append(len(slopes))
            slopes += [part, part * 2 * ratio / (1 + ratio)]
            at += 2
        derivatives = np.array(slopes) * self.response
        return np.sum(derivatives[levels], axis=0) + self.background, derivatives

    def deviance(self, curve: Array) -> float:
        ratio = self.power / curve
        return float(2 * self.count * self.share * np.sum(ratio - 1 - np.log(ratio)))

    def climb(self, values: Array, kinds: tuple[bool, bool, int]) -> tuple[float, Array, Array]:
        """Find the best values with the method of Fisher. Return also their information."""
        weight = self.count * self.share
        curve, slopes = self.model(values, kinds)
        now, damping = self.deviance(curve), 1e-3
        for _ in range(200):
            ratio = slopes / curve
            information = weight * ratio @ ratio.T
            push = weight * ratio @ (self.power / curve - 1)
            diagonal = np.diag(information) + 1e-12 * np.trace(information)
            better = False
            while damping < 1e8:
                step = np.linalg.solve(information + damping * np.diag(diagonal), push)
                trial = values + np.clip(step, -1.5, 1.5)
                with np.errstate(all="ignore"):
                    next_curve, next_slopes = self.model(trial, kinds)
                    after = self.deviance(next_curve)
                if np.isfinite(after) and after <= now:
                    better = True
                    break
                damping *= 8
            if not better:
                break
            gain, values, curve, slopes = now - after, trial, next_curve, next_slopes
            now, damping = after, max(damping / 8, 1e-9)
            if gain < 1e-7:
                break
        ratio = slopes / curve
        return now, values, weight * ratio @ ratio.T


def _starts(problem: _Problem, kinds: tuple[bool, bool, int], before: Array | None) -> list[Array]:
    """Return some first guesses."""
    flicker, white, traps = kinds
    device = np.maximum(problem.power - problem.background, problem.power * 0.1) / problem.response
    logs, away = np.log(device), np.log(problem.frequency / problem.middle)
    ends = max(2, len(logs) // 10)
    corners = np.geomspace(problem.frequency[0], problem.frequency[-1], 14)[1:-1]
    if traps and before is not None:  # one trap more than the last model
        heights = np.interp(np.log(corners / problem.middle), away, logs)
        return [
            np.concatenate([before, [height, np.log(corner)]])
            for corner, height in zip(corners, heights, strict=True)
        ]
    base: list[list[float]] = [[]]
    if flicker:
        base = [[float(np.mean(logs)) - 0.5, slope] for slope in (0.7, 1.0, 1.6)]
    if white:
        base = [[*one, float(np.mean(logs[-ends:]))] for one in base]
    if traps:
        level = float(np.mean(logs[:ends]))
        base = [[*one, level, float(np.log(corner))] for one in base for corner in corners]
    return [np.array(one) for one in base]


def _solve(
    problem: _Problem, kinds: tuple[bool, bool, int], before: Array | None
) -> tuple[float, Array, Array]:
    """Find the best values of a model from all the first guesses."""
    results = [problem.climb(start, kinds) for start in _starts(problem, kinds, before)]
    return min(results, key=lambda one: one[0])


def _spread(spectrum: Spectrum, points: int) -> float:
    """Return how much the deviance changes by luck."""
    count = float(spectrum.averages or 1)
    related = float(2 * np.sum(spectrum.correlation**2) - 1)
    one = max(float(polygamma(1, count)) - 1 / count, 1 / (2 * count**2))
    return float(2 * count * spectrum.independent * np.sqrt(points * related * one))


def _fit(
    spectrum: Spectrum,
    problem: _Problem,
    kinds: tuple[bool, bool, int],
    before: Array | None,
) -> tuple[Fit, Array]:
    """Fit one model."""
    deviance, values, information = _solve(problem, kinds, before)
    covariance = np.linalg.pinv(information, rcond=1e-13, hermitian=True)
    flicker, white, traps = kinds
    points, count = len(spectrum), problem.count
    expected = 2 * count * problem.share * points * float(np.log(count) - digamma(count)) - len(
        values
    )
    at = 0
    parts: list[Any] = [None, None]
    if flicker:
        # The level was found in the middle of the spectrum. Take it to 1 Hz.
        shift = np.log(problem.middle)
        level = float(np.exp(values[0] + values[1] * shift))
        change = np.array([1.0, shift])
        error = float(np.sqrt(change @ covariance[:2, :2] @ change))
        parts[0] = Flicker(level, float(values[1]), level * error, float(covariance[1, 1] ** 0.5))
        at = 2
    if white:
        level = float(np.exp(values[at]))
        parts[1] = White(level, level * float(covariance[at, at] ** 0.5))
        at += 1
    lorentzians = []
    errors = np.sqrt(np.diag(covariance))
    for place in range(at, at + 2 * traps, 2):
        height, corner = (float(one) for one in np.exp(values[place : place + 2]))
        far = [height * float(errors[place]), corner * float(errors[place + 1])]
        lorentzians.append(Lorentzian(height, corner, *far))
    result = Fit(
        spectrum=spectrum,
        flicker=parts[0],
        white=parts[1],
        lorentzians=tuple(sorted(lorentzians, key=lambda one: one.corner)),
        misfit=(deviance - expected) / _spread(spectrum, points),
        bic=deviance + len(values) * float(np.log(points * problem.share)),
    )
    return result, values


def _sound(fit: Fit) -> bool:
    """Say if all the parts of a model do something, and if they are in the spectrum."""
    if fit.flicker and not 0.5 < fit.flicker.exponent < 2.5:
        return False
    frequency = fit.spectrum.frequency
    if any(not frequency[0] < one.corner < frequency[-1] for one in fit.lorentzians):
        return False
    curve = fit(frequency)
    return all(np.max(part(frequency) / curve) > SMALL for part in fit.parts)


def fit(
    spectrum: Spectrum,
    flicker: bool | None = None,
    white: bool | None = None,
    lorentzians: int | None = None,
) -> Fit:
    """Find the kinds of noise in a spectrum, with their errors.

    The points of a measured spectrum do not have a normal scatter around the curve, so a straight
    line through their logarithms is always below the right answer. This function uses the right
    law, and so it also knows if the model explains the points.

    Parameters
    ----------
    spectrum
        Points to fit. The ones below `Spectrum.lowest` are not used.
    flicker, white
        If the noise has a 1/f part and a white part. By default, the data decide. Then the
        exponent of the 1/f part is between 0.5 and 2.5 if some model with it is good.
    lorentzians
        Number of single traps. By default, the data decide, up to 3.

    Examples
    --------
    >>> import numpy as np
    >>> from flickernoise import Spectrum, fit
    >>> frequency = np.arange(1, 1001)
    >>> luck = np.random.default_rng(1).gamma(20, 1 / 20, size=1000)
    >>> power = (1e-18 / frequency + 1e-20) * luck
    >>> found = fit(Spectrum(frequency, power, averages=20, window="boxcar"))
    >>> print(found)
    1/f noise: 9.98e-19 ± 1e-19 at 1 Hz, exponent 1.01 ± 0.03
    white noise: 1.01e-20 ± 2e-22
    the model fits (misfit 0.0)
    """
    spectrum = spectrum.between(spectrum.lowest)
    if lorentzians is not None and lorentzians < 0:
        raise ValueError("the number of traps cannot be negative")
    problem = _Problem(
        spectrum.frequency,
        spectrum.power,
        np.asarray(spectrum.response, float),
        np.asarray(spectrum.background, float),
        float(spectrum.averages or 1),
        spectrum.independent,
        float(np.exp(np.mean(np.log(spectrum.frequency)))),
    )
    best: Fit | None = None
    spare: Fit | None = None  # if no model is sound
    for with_flicker in (True, False) if flicker is None else (flicker,):
        for with_white in (False, True) if white is None else (white,):
            before = None
            last = np.inf
            for traps in range(4) if lorentzians is None else range(lorentzians + 1):
                kinds = (with_flicker, with_white, traps)
                if not any(kinds):
                    continue
                one, before = _fit(spectrum, problem, kinds, before)
                if lorentzians is not None and traps < lorentzians:
                    continue
                if spare is None or one.bic < spare.bic:
                    spare = one
                if (best is None or one.bic < best.bic) and _sound(one):
                    best = one
                if one.bic > last:
                    break
                last = one.bic
    best = best or spare
    if best is None:
        raise ValueError("choose one kind of noise or more")
    return best
