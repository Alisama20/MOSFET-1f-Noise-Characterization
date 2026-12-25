"""Measured spectra: the power of a noise at each frequency, and how much it can be trusted."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import signal
from scipy.optimize import brentq
from scipy.special import polygamma

Array = NDArray[np.float64]


@lru_cache(maxsize=32)
def _window(name: str) -> tuple[int, Array]:
    """Return the half width of the main lobe, in points, and the correlation between points."""
    shape = signal.get_window(name, 1024)
    lobe = np.abs(np.fft.fft(shape))[:40]
    zero = np.flatnonzero(lobe < 1e-6 * lobe[0])
    wide = int(zero[0]) if len(zero) else 4
    both = np.abs(np.fft.fft(shape**2))[:40] / np.sum(shape**2)
    return wide, np.asarray(both**2)


@dataclass(frozen=True, eq=False)
class Spectrum:
    """The power density of a noise, such as the one of the current of a transistor.

    Parameters
    ----------
    frequency
        Frequencies in Hz, from low to high.
    power
        Power density at each frequency, in A²/Hz for a current or V²/Hz for a voltage.
    averages
        Number of independent spectra in the average. It gives the errors of a fit. Without it, it
        is estimated from the scatter of the points.
    window
        Window of the Fourier transform, with the names of `scipy.signal.get_window`. It says how
        many neighbours tell the same. It is only used if the frequencies are evenly spaced. Use
        ``"boxcar"`` for points without relation.
    response
        Gain in power of the amplifier and the filters at each frequency, 1 where they do nothing.
    background
        Power density measured without the device, in the units of `power`.

    Examples
    --------
    >>> import numpy as np
    >>> frequency = np.arange(1, 101)
    >>> spectrum = Spectrum(frequency, 1e-20 / frequency, averages=50)
    >>> len(spectrum.between(10, 20))
    11
    """

    frequency: Array
    power: Array
    averages: float | None = None
    window: str = "hann"
    response: ArrayLike = 1.0
    background: ArrayLike = 0.0
    lowest: float = field(init=False)
    """Lowest frequency in Hz without the constant part of the signal, that the window widens."""
    correlation: Array = field(init=False, repr=False)
    """Correlation between a point and its neighbours, from the window."""
    _guessed: bool = field(init=False, repr=False, default=False)

    def __post_init__(self) -> None:
        """Check the values, and find what the window does."""
        frequency = np.array(self.frequency, float)
        power = np.array(self.power, float)
        if frequency.ndim != 1 or frequency.shape != power.shape:
            raise ValueError("frequency and power have to be lists with the same length")
        if len(frequency) < 8:
            raise ValueError("a spectrum needs 8 points or more")
        if not (np.isfinite(frequency).all() and (frequency > 0).all()):
            raise ValueError("the frequencies have to be positive")
        if (np.diff(frequency) <= 0).any():
            raise ValueError("the frequencies have to go from low to high")
        if not (np.isfinite(power).all() and (power > 0).all()):
            raise ValueError("the power has to be positive at all the frequencies")
        response = np.broadcast_to(np.array(self.response, float), power.shape)
        background = np.broadcast_to(np.array(self.background, float), power.shape)
        if not (np.isfinite(response).all() and (response > 0).all()):
            raise ValueError("the response has to be positive at all the frequencies")
        if not (np.isfinite(background).all() and (background >= 0).all()):
            raise ValueError("the background cannot be negative")
        steps = np.diff(frequency)
        lobe, correlation = _window(self.window)
        apart = steps / np.median(steps)  # some points can be missing
        if (np.abs(apart - np.round(apart)) > 0.01).any() or (apart < 0.5).any():
            lobe, correlation = 0, np.array([1.0])  # not from one Fourier transform
        values: dict[str, Any] = {
            "frequency": frequency,
            "power": power,
            "response": response,
            "background": background,
            "lowest": lobe * float(np.median(steps)),
            "correlation": correlation,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        if self.averages is None:
            object.__setattr__(self, "averages", self._scatter())
            object.__setattr__(self, "_guessed", True)
        elif not self.averages > 0:
            raise ValueError("averages has to be positive")

    def __len__(self) -> int:
        """Return the number of frequencies."""
        return len(self.frequency)

    @property
    def independent(self) -> float:
        """Share of the points that tell something new, from the window."""
        return float(1 / (2 * self.correlation.sum() - 1))

    def _scatter(self) -> float:
        """Estimate the averages: the logarithm of the power has a scatter that depends on them."""
        apart = max(1, int(np.argmax(self.correlation < 0.01)))
        use = np.log(self.power[self.frequency >= self.lowest])
        apart = min(apart, max(1, (len(use) - 1) // 4))
        # The second difference removes a straight line. The variance of the noise is multiplied
        # by 6, the sum of the squares of 1, -2 and 1.
        bend = use[2 * apart :] - 2 * use[apart:-apart] + use[: -2 * apart]
        scatter = float(np.mean(bend**2) / 6)
        if not 1e-6 < scatter < 1e3:
            return 1e6 if scatter <= 1e-6 else 1e-2
        return float(brentq(lambda count: polygamma(1, count) - scatter, 1e-2, 2e6))

    def between(self, low: float = 0, high: float = np.inf) -> Spectrum:
        """Return the part of the spectrum between two frequencies in Hz."""
        return self._only((self.frequency >= low) & (self.frequency <= high))

    def without(self, line: float, width: float | None = None) -> Spectrum:
        """Remove a line and its harmonics, such as the hum of the mains.

        Parameters
        ----------
        line
            Frequency in Hz: 50 or 60 for the mains.
        width
            Distance in Hz to the line of the points that are removed. By default, the one that the
            window widens.
        """
        if not line > 0:
            raise ValueError("the frequency of the line has to be positive")
        width = max(self.lowest, 1e-3 * line) if width is None else width
        harmonic = np.maximum(1, np.round(self.frequency / line))
        return self._only(np.abs(self.frequency - harmonic * line) >= width)

    def _only(self, here: NDArray[np.bool_]) -> Spectrum:
        """Return some of the points."""
        part = replace(
            self,
            frequency=self.frequency[here],
            power=self.power[here],
            averages=None if self._guessed else self.averages,
            response=np.asarray(self.response)[here],
            background=np.asarray(self.background)[here],
        )
        object.__setattr__(part, "lowest", self.lowest)
        return part

    def scaled(self, factor: float) -> Spectrum:
        """Multiply the power by a factor, such as ``1 / gain**2`` for an amplifier in V/A."""
        return replace(
            self,
            power=self.power * factor,
            averages=None if self._guessed else self.averages,
            background=np.asarray(self.background) * factor,
        )

    @classmethod
    def from_signal(
        cls,
        values: ArrayLike,
        rate: float,
        segment: float | None = None,
        window: str = "hann",
    ) -> Spectrum:
        """Make the spectrum of a signal measured in time, with the method of Welch.

        Parameters
        ----------
        values
            Signal at times that are evenly spaced.
        rate
            Measurements in each second.
        segment
            Duration in seconds of the parts that are averaged. A long one sees lower frequencies
            and has a larger scatter. By default, an eighth of the signal.
        window
            Window of the Fourier transform, with the names of `scipy.signal.get_window`.

        Examples
        --------
        >>> import numpy as np
        >>> white = np.random.default_rng(1).normal(size=100_000)
        >>> spectrum = Spectrum.from_signal(white, rate=1000)
        >>> bool(abs(spectrum.power.mean() * 500 - 1) < 0.02)
        True
        """
        values = np.asarray(values, float)
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError("the signal has to be a list of finite numbers")
        if not rate > 0:
            raise ValueError("the rate has to be positive")
        size = len(values) // 8 if segment is None else round(segment * rate)
        if not 32 <= size <= len(values):
            raise ValueError("the segment needs 32 points or more, and less than the signal")
        step = size - size // 2
        frequency, power = signal.welch(
            values, rate, window=window, nperseg=size, noverlap=size - step, detrend="constant"
        )
        # The parts share points, so they count for less (Welch, 1967).
        parts = 1 + (len(values) - size) // step
        shape = signal.get_window(window, size)
        total = 1.0
        for shift in range(1, min(parts, -(-size // step))):
            shared = np.sum(shape[shift * step :] * shape[: size - shift * step])
            total += 2 * (1 - shift / parts) * (shared / np.sum(shape**2)) ** 2
        inside = slice(1, (size - 1) // 2 + 1)  # without zero and without the last one
        return cls(frequency[inside], power[inside], averages=parts / total, window=window)
