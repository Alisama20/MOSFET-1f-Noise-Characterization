"""Fits: the values and the errors of noise that is known."""

import numpy as np
import pytest

from flickernoise import Flicker, Lorentzian, Spectrum, White, fit

FREQUENCY = np.arange(1, 2001) / 4


def measure(power, averages, seed, **more):
    """Return a spectrum with the scatter of an average of spectra."""
    luck = np.random.default_rng(seed).gamma(averages, 1 / averages, size=len(FREQUENCY))
    curve = power(FREQUENCY) * more.get("response", 1) + more.get("background", 0)
    return Spectrum(FREQUENCY, curve * luck, averages, window="boxcar", **more)


def test_exact_spectrum():
    truth = [Flicker(1e-18, 1.1), White(1e-21), Lorentzian(1e-19, 20)]
    power = sum(part(FREQUENCY) for part in truth)
    found = fit(Spectrum(FREQUENCY, power, averages=1e6, window="boxcar"))
    assert found.flicker.level == pytest.approx(1e-18, rel=1e-4)
    assert found.flicker.exponent == pytest.approx(1.1, rel=1e-4)
    assert found.white.level == pytest.approx(1e-21, rel=1e-4)
    assert len(found.lorentzians) == 1
    assert found.lorentzians[0].level == pytest.approx(1e-19, rel=1e-4)
    assert found.lorentzians[0].corner == pytest.approx(20, rel=1e-4)
    assert found(FREQUENCY) == pytest.approx(power, rel=1e-4)


def test_the_errors_are_right():
    """The distance to the truth, in errors, has a mean of 0 and a deviation of 1."""
    truth = Flicker(1e-18, 1.0)
    far = []
    for seed in range(120):
        found = fit(measure(truth, 3, seed), flicker=True, white=False, lorentzians=0)
        one = found.flicker
        far.append(
            [(one.level / 1e-18 - 1) * 1e-18 / one.level_error,
             (one.exponent - 1) / one.exponent_error, found.misfit]
        )  # fmt: skip
    assert np.mean(far, axis=0) == pytest.approx(0, abs=0.3)
    assert np.std(far, axis=0) == pytest.approx(1, abs=0.2)


def test_a_straight_line_is_below():
    """The mean of the logarithm of one spectrum is 0.577 below: a level 44 % too low."""
    spectrum = measure(Flicker(1e-18, 1.0), 1, seed=1)
    line = np.polyfit(np.log(FREQUENCY), np.log(spectrum.power), 1)
    assert np.exp(line[1]) < 0.7e-18
    found = fit(spectrum, lorentzians=0)
    assert abs(found.flicker.level - 1e-18) < 3 * found.flicker.level_error


@pytest.mark.parametrize("seed", range(4))
def test_the_data_choose_the_model(seed):
    trap = Lorentzian(3e-19, 10)
    found = fit(measure(lambda f: 1e-18 / f + 1e-20 + trap(f), 30, seed))
    assert found.flicker is not None
    assert found.white is not None
    assert len(found.lorentzians) == 1
    assert found.lorentzians[0].corner == pytest.approx(10, rel=0.2)
    assert abs(found.misfit) < 3


def test_one_trap_is_not_a_flicker_noise():
    found = fit(measure(lambda f: Lorentzian(1e-18, 16)(f) + 1e-21, 50, 2))
    assert found.flicker is None
    assert len(found.lorentzians) == 1


def test_when_no_model_is_sound():
    grows = measure(lambda f: 1e-20 * f**3, 50, 1)
    assert fit(grows, white=False, lorentzians=0).flicker.exponent == pytest.approx(-3, abs=0.05)


def test_two_traps_and_nothing_else():
    one, two = Lorentzian(1e-18, 3), Lorentzian(1e-20, 100)
    found = fit(measure(lambda f: one(f) + two(f), 100, 1), flicker=False, white=False)
    assert found.flicker is None
    assert found.white is None
    assert [trap.corner for trap in found.lorentzians] == pytest.approx([3, 100], rel=0.1)


def test_what_does_not_fit():
    steep = measure(lambda f: 1e-18 * np.exp(-f / 40), 30, 1)
    found = fit(steep, flicker=True, lorentzians=0)
    assert found.misfit > 10
    assert "does NOT fit" in str(found)


def test_response_and_background():
    response = 1 / (1 + (FREQUENCY / 30) ** 2) ** 2
    background = np.full(len(FREQUENCY), 1e-22)
    found = fit(
        measure(Flicker(1e-18, 1.0), 20, 1, response=response, background=background),
        white=False,
        lorentzians=0,
    )
    assert found.misfit < 3
    assert abs(found.flicker.exponent - 1) < 3 * found.flicker.exponent_error
    assert abs(found.flicker.level - 1e-18) < 3 * found.flicker.level_error


def test_peaks_and_words():
    spectrum = measure(lambda f: Flicker(1e-18, 1)(f) + 1e-20, 20, 1)
    power = spectrum.power.copy()
    power[FREQUENCY % 50 == 0] *= 30
    noisy = Spectrum(FREQUENCY, power, 20, window="boxcar")
    found = fit(noisy, lorentzians=0)
    assert found.peaks == tuple(np.arange(50, 501, 50))
    assert "50, 100, 150, 200, 250, 300... Hz" in str(found)
    clean = fit(noisy.without(50))
    assert clean.peaks == ()
    assert clean.misfit < 3
    assert "corner" in str(fit(measure(Lorentzian(1e-18, 10), 50, 1)))


def test_wrong_models():
    spectrum = measure(Flicker(1, 1), 10, 1)
    with pytest.raises(ValueError, match="one kind"):
        fit(spectrum, flicker=False, white=False, lorentzians=0)
    with pytest.raises(ValueError, match="negative"):
        fit(spectrum, lorentzians=-1)
