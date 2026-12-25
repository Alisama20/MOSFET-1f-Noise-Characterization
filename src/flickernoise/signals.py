"""Make noise in time, to test a measurement or an idea before going to the laboratory."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def _size(duration: float, rate: float) -> int:
    """Return the number of points of a signal."""
    if not (duration > 0 and rate > 0):
        raise ValueError("the duration and the rate have to be positive")
    size = round(duration * rate)
    if size < 2:
        raise ValueError("the signal needs two points or more")
    return size


def noise_signal(
    power: Callable[[Array], Array],
    duration: float,
    rate: float,
    seed: int | np.random.Generator | None = None,
) -> Array:
    """Make a signal with a power density, such as a `Flicker` or the result of a fit.

    Parameters
    ----------
    power
        Function that gives the power density at some frequencies in Hz.
    duration
        Duration in seconds.
    rate
        Points in each second.
    seed
        Seed of the random numbers, to repeat the same signal.

    Examples
    --------
    >>> from flickernoise import Flicker, Spectrum, fit, noise_signal
    >>> signal = noise_signal(Flicker(1e-12, exponent=1), duration=100, rate=1000, seed=1)
    >>> found = fit(Spectrum.from_signal(signal, rate=1000))
    >>> bool(abs(found.flicker.exponent - 1) < 0.05)
    True
    """
    size = _size(duration, rate)
    random = np.random.default_rng(seed)
    # A Fourier transform repeats itself, so make twice the signal and keep a half.
    frequency = np.fft.rfftfreq(2 * size, 1 / rate)
    height = np.zeros(len(frequency))
    height[1:] = np.sqrt(power(frequency[1:]) * rate * size / 2)
    waves = random.normal(size=len(height)) + 1j * random.normal(size=len(height))
    return np.asarray(np.fft.irfft(height * waves, 2 * size)[:size])


def telegraph_signal(
    step: float,
    capture: float,
    emission: float,
    duration: float,
    rate: float,
    seed: int | np.random.Generator | None = None,
) -> Array:
    """Make the signal of one trap: the current jumps between two values.

    Parameters
    ----------
    step
        Change of the current when the trap has an electron.
    capture, emission
        Mean time in seconds that the trap waits empty, and full.
    duration
        Duration in seconds.
    rate
        Points in each second.
    seed
        Seed of the random numbers, to repeat the same signal.

    Examples
    --------
    >>> signal = telegraph_signal(-1e-9, 0.01, 0.03, duration=1000, rate=1000, seed=1)
    >>> bool(abs(signal.mean() / -1e-9 - 0.75) < 0.01)
    True
    """
    if not (capture > 0 and emission > 0):
        raise ValueError("the times have to be positive")
    size = _size(duration, rate)
    random = np.random.default_rng(seed)
    full = random.random() < emission / (capture + emission)
    waits = np.array([emission, capture] if full else [capture, emission])
    pairs = int(1.1 * duration / (capture + emission)) + 50
    jumps = np.zeros(0)
    while not len(jumps) or jumps[-1] < duration:
        more = np.cumsum(random.exponential(np.tile(waits, pairs)))
        jumps = np.concatenate([jumps, more + (jumps[-1] if len(jumps) else 0)])
    count = np.searchsorted(jumps, np.arange(size) / rate, side="right")
    return np.asarray(step * ((count + full) % 2), float)
