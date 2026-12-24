"""From the noise at several currents to the traps."""

import numpy as np
import pytest

from flickernoise import (
    Hooge,
    Transistor,
    Traps,
    explain,
    mobility_fluctuations,
    number_fluctuations,
    transconductance,
)

DEVICE = Transistor(width=10, length=0.5, oxide=5)
GATE = np.linspace(0.2, 1.5, 14)
# A curve that is exponential below 0.5 V and a line above.
CHARGE = 0.04 * np.log1p(np.exp((GATE - 0.5) / 0.04))
CURRENT = 1e-4 * CHARGE
SLOPE = 1e-4 / (1 + np.exp(-(GATE - 0.5) / 0.04))


def test_sizes():
    assert DEVICE.capacitance == pytest.approx(6.906e-7, rel=1e-3)
    assert DEVICE.area == pytest.approx(5e-8)
    assert DEVICE.thermal == pytest.approx(0.02585, rel=1e-3)
    with pytest.raises(ValueError, match="positive"):
        Transistor(1, 1, 0)


def test_density_by_hand():
    # q² N kT / (W L C² decay) = 1.602e-19² 1e17 0.02585 / (5e-8 (6.906e-7)² 1e8)
    flatband = 1.602176634e-19**2 * 1e17 * DEVICE.thermal / (5e-8 * DEVICE.capacitance**2 * 1e8)
    traps = number_fluctuations(DEVICE, CURRENT, SLOPE, flatband * SLOPE**2, correlated=False)
    assert traps.flatband == pytest.approx(flatband)
    assert traps.density() == pytest.approx(1e17)
    assert traps.density(decay=1e7) == pytest.approx(1e16)
    assert traps.correlation == 0


def test_traps_that_change_the_mobility():
    noise = 1e-11 * (SLOPE + 2.5 * CURRENT) ** 2
    traps = explain(DEVICE, CURRENT, SLOPE, noise)
    assert isinstance(traps, Traps)
    assert traps.flatband == pytest.approx(1e-11, rel=1e-4)
    assert traps.correlation == pytest.approx(2.5, rel=1e-4)
    assert traps.scattering(300) == pytest.approx(2.5 / 300 / DEVICE.capacitance, rel=1e-4)
    assert traps.noise(CURRENT, SLOPE) == pytest.approx(noise, rel=1e-3)


def test_hooge():
    # In a line of resistance the noise is the parameter over the number of carriers.
    drain, mobility, parameter = 0.05, 300, 1e-4
    carriers = CURRENT * (0.5e-4) ** 2 / (1.602176634e-19 * mobility * drain)
    noise = CURRENT**2 * parameter / carriers
    model = explain(DEVICE, CURRENT, SLOPE, noise)
    assert isinstance(model, Hooge)
    assert model.parameter(drain, mobility) == pytest.approx(parameter)
    assert model.noise(CURRENT) == pytest.approx(noise)


def test_the_right_model_with_errors():
    random = np.random.default_rng(1)
    right, far = 0, []
    for _ in range(60):
        noise = 1e-11 * SLOPE**2 * (1 + 0.1 * random.normal(size=len(SLOPE)))
        model = explain(DEVICE, CURRENT, SLOPE, noise, error=0.1 * noise)
        right += isinstance(model, Traps)
        plain = number_fluctuations(DEVICE, CURRENT, SLOPE, noise, 0.1 * noise, correlated=False)
        far.append([(plain.flatband - 1e-11) / plain.flatband_error, plain.misfit])
        assert plain.density_error() / plain.density() == pytest.approx(
            plain.flatband_error / plain.flatband
        )
    assert right == 60
    assert np.std([one[0] for one in far]) == pytest.approx(1, abs=0.3)
    assert np.mean([one[1] for one in far]) == pytest.approx(1, abs=0.2)


def test_few_points():
    assert explain(DEVICE, CURRENT[:3], SLOPE[:3], 1e-11 * SLOPE[:3] ** 2).flatband > 0
    with pytest.raises(ValueError, match="3 currents"):
        number_fluctuations(DEVICE, CURRENT[:2], SLOPE[:2], SLOPE[:2])
    with pytest.raises(ValueError, match="same length"):
        mobility_fluctuations(DEVICE, CURRENT, SLOPE[:2])
    with pytest.raises(ValueError, match="positive"):
        mobility_fluctuations(DEVICE, CURRENT, -SLOPE)


def test_transconductance():
    gate = np.linspace(0, 1, 101)
    current = 1e-4 * np.log1p(np.exp((gate - 0.5) / 0.04))
    exact = 1e-4 / 0.04 / (1 + np.exp(-(gate - 0.5) / 0.04))
    assert transconductance(gate, current) == pytest.approx(exact, rel=0.01)
    assert transconductance(gate[::-1], current[::-1]) == pytest.approx(exact[::-1], rel=0.01)
    with pytest.raises(ValueError, match="3 or more"):
        transconductance([1, 2], [1, 2])
    with pytest.raises(ValueError, match="repeated"):
        transconductance([1, 1, 2], [1, 2, 3])
    with pytest.raises(ValueError, match="positive"):
        transconductance([1, 2, 3], [0, 1, 2])
