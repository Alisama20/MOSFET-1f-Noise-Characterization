"""Spectra: the power, the averages and what the window does."""

import numpy as np
import pytest
from scipy import signal

from flickernoise import Flicker, Lorentzian, Spectrum, White, noise_signal, telegraph_signal


def test_power_of_white_noise():
    values = np.random.default_rng(1).normal(scale=3, size=200_000)
    spectrum = Spectrum.from_signal(values, rate=500, segment=2)
    # The power of all the frequencies is the variance: 9 in 250 Hz.
    assert spectrum.power.mean() == pytest.approx(9 / 250, rel=0.01)


def test_power_of_a_wave():
    time = np.arange(100_000) / 1000
    spectrum = Spectrum.from_signal(2 * np.sin(2 * np.pi * 50 * time), rate=1000, segment=1)
    assert spectrum.power.sum() * 1.0 == pytest.approx(2, rel=1e-6)  # a half of 2 squared
    assert spectrum.frequency[np.argmax(spectrum.power)] == pytest.approx(50)


@pytest.mark.parametrize(("window", "lobe"), [("hann", 2), ("boxcar", 1), ("flattop", 5)])
def test_window(window, lobe):
    spectrum = Spectrum(np.arange(1, 101) / 4, np.ones(100), averages=1, window=window)
    shape = signal.get_window(window, 4096)
    assert spectrum.lowest == pytest.approx(lobe / 4)
    share = np.sum(shape**2) ** 2 / np.sum(shape**4) / 4096
    assert spectrum.independent == pytest.approx(share, rel=1e-6)


def test_points_that_are_not_from_one_transform():
    spectrum = Spectrum(np.geomspace(1, 1000, 50), np.ones(50), averages=10)
    assert spectrum.lowest == 0
    assert spectrum.independent == 1


@pytest.mark.parametrize("window", ["hann", "flattop"])
@pytest.mark.parametrize("averages", [1, 3, 40])
def test_averages_from_the_scatter(window, averages):
    values = np.random.default_rng(2).normal(size=averages * 8192)
    parts = [
        Spectrum.from_signal(one, 1, segment=8192, window=window)
        for one in values.reshape(averages, -1)
    ]
    power = np.mean([one.power for one in parts], axis=0) * parts[0].frequency ** -1.0
    guess = Spectrum(parts[0].frequency, power, window=window)
    assert guess.averages == pytest.approx(averages, rel=0.12)


def test_averages_of_parts_that_share_points():
    # Parts with a half in common and the window of Hann: 9 parts of each 11 count (Welch, 1967).
    spectrum = Spectrum.from_signal(np.random.default_rng(3).normal(size=100_000), 1, segment=1000)
    assert spectrum.averages == pytest.approx(199 / (1 + 2 * (1 - 1 / 199) / 36), rel=1e-3)


def test_smooth_and_wild_spectra():
    frequency = np.arange(1, 101)
    assert Spectrum(frequency, 1 / frequency).averages > 1e3
    wild = np.where(frequency % 4 < 2, 1e-60, 1e60)
    assert Spectrum(frequency, wild).averages == 1e-2


def test_without_the_mains():
    frequency = np.arange(1, 1001) / 4
    spectrum = Spectrum(frequency, 1 / frequency, averages=10)
    clean = spectrum.without(50)
    gone = set(frequency) - set(clean.frequency)
    assert gone == {
        50 * k + d / 4 for k in range(1, 6) for d in (-1, 0, 1) if 50 * k + d / 4 <= 250
    }
    assert clean.lowest == spectrum.lowest
    assert clean.independent == spectrum.independent
    assert len(spectrum.without(50, width=1.01)) == len(spectrum) - 4 * 9 - 5


def test_a_guess_is_made_again_for_a_part():
    frequency = np.arange(1, 1001) / 4
    power = np.random.default_rng(4).gamma(30, 1 / 30, size=1000)
    power[frequency % 50 == 0] = 40
    spectrum = Spectrum(frequency, power, window="boxcar")
    assert spectrum.averages < 20
    assert spectrum.without(50).averages == pytest.approx(30, rel=0.2)
    assert spectrum.scaled(2).averages == pytest.approx(spectrum.averages)


def test_scaled():
    spectrum = Spectrum(np.arange(1, 9), np.ones(8), averages=2, background=0.1)
    current = spectrum.scaled(1 / 1e3**2)
    assert current.power == pytest.approx(1e-6)
    assert current.background == pytest.approx(1e-7)
    assert current.averages == 2


@pytest.mark.parametrize("power", [Flicker(1e-6, 1), White(1e-8), Lorentzian(1e-7, 10)])
def test_noise_signal_has_its_power(power):
    values = noise_signal(power, duration=400, rate=500, seed=1)
    spectrum = Spectrum.from_signal(values, rate=500, segment=4)
    here = spectrum.between(1, 200)
    ratio = here.power / power(here.frequency)
    assert ratio.mean() == pytest.approx(1, abs=0.02)


def test_telegraph_signal_follows_machlup():
    values = telegraph_signal(2e-9, 0.01, 0.03, duration=2000, rate=2000, seed=1)
    assert set(np.unique(values)) == {0, 2e-9}
    spectrum = Spectrum.from_signal(values, rate=2000, segment=2).between(1, 100)
    exact = Lorentzian.from_trap(2e-9, 0.01, 0.03)
    assert exact.corner == pytest.approx(400 / 3 / (2 * np.pi))
    assert (spectrum.power / exact(spectrum.frequency)).mean() == pytest.approx(1, abs=0.02)


def test_the_power_of_a_trap_is_its_variance():
    trap = Lorentzian.from_trap(3.0, 0.2, 0.6)
    assert trap.level * trap.corner * np.pi / 2 == pytest.approx(9 * 0.25 * 0.75)


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"frequency": np.arange(1, 9)}, "same length"),
        ({"frequency": np.arange(5), "power": np.ones(5)}, "8 points"),
        ({"frequency": np.arange(10)}, "have to be positive"),
        ({"frequency": np.arange(10, 0, -1)}, "low to high"),
        ({"power": np.zeros(10)}, "power has to be positive"),
        ({"response": 0}, "response"),
        ({"background": -1}, "background"),
        ({"averages": 0}, "averages"),
    ],
)
def test_wrong_spectra(change, words):
    values = {"frequency": np.arange(1, 11), "power": np.ones(10), "averages": 1} | change
    with pytest.raises(ValueError, match=words):
        Spectrum(**values)


def test_wrong_signals():
    with pytest.raises(ValueError, match="finite"):
        Spectrum.from_signal([1, np.nan], 1)
    with pytest.raises(ValueError, match="rate"):
        Spectrum.from_signal(np.ones(100), 0)
    with pytest.raises(ValueError, match="segment"):
        Spectrum.from_signal(np.ones(100), 1, segment=200)
    with pytest.raises(ValueError, match="line"):
        Spectrum(np.arange(1, 10), np.ones(9)).without(0)
    with pytest.raises(ValueError, match="duration"):
        noise_signal(White(1), 0, 1)
    with pytest.raises(ValueError, match="two points"):
        noise_signal(White(1), 1, 1)
    with pytest.raises(ValueError, match="times"):
        telegraph_signal(1, 0, 1, 1, 100)
    with pytest.raises(ValueError, match="times"):
        Lorentzian.from_trap(1, 0, 1)
