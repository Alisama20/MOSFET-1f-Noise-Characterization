"""From the noise of a simulated device to its traps."""

import builtins

import numpy as np
import opentcad as tcad
import pytest

from flickernoise import (
    DeviceHooge,
    DeviceTraps,
    Transistor,
    explain_device,
    number_fluctuations,
)

GATE = (0.2, 0.4, 0.6, 0.9, 1.2)


def solve(length, drain, **options):
    device = tcad.mosfet(length, 3.5, work_function=4.3, spacer=20, mesh=4, **options)
    return [tcad.solve(device, gate=volts, drain=drain) for volts in GATE]


@pytest.fixture(scope="module")
def short():
    return solve(90, 1.0)


def test_traps(short):
    noise = [5 * tcad.noise(one, "drain", traps=3e17).flicker for one in short]
    found = explain_device(short, noise, width=5)
    assert isinstance(found, DeviceTraps)
    assert found.density == pytest.approx(3e17, rel=1e-6)
    assert found.scattering == 0
    # The same noise with a wave that vanishes faster needs more traps.
    more = explain_device(short, noise, width=5, decay=2e8, scattering=False)
    assert more.density == pytest.approx(6e17, rel=1e-6)


def test_traps_that_slow_the_electrons(short):
    noise = [tcad.noise(one, "drain", traps=1e17, scattering=1.7e4).flicker for one in short]
    found = explain_device(short, noise, 0.05 * np.array(noise), width=1)
    assert isinstance(found, DeviceTraps)
    assert found.density == pytest.approx(1e17, rel=1e-3)
    assert found.scattering == pytest.approx(1.7e4, rel=1e-3)
    assert found.density_error > 0
    assert found.scattering_error > 0
    assert found.misfit < 1e-3
    assert explain_device(short, noise, width=1, scattering=False).bic > found.bic


def test_mobility(short):
    noise = [2 * tcad.noise(one, "drain", hooge=3e-5).flicker for one in short]
    found = explain_device(short, noise, 0.1 * np.array(noise), width=2)
    assert isinstance(found, DeviceHooge)
    assert found.parameter == pytest.approx(3e-5, rel=1e-6)
    # Five points with an error of 10 %.
    assert found.parameter_error / found.parameter == pytest.approx(0.1 / np.sqrt(5), rel=0.01)


def test_long_transistor_as_the_formula():
    # With a long channel and a low drain voltage both ways have to agree.
    length, width = 5000.0, 10.0
    states = solve(length, 0.01, silicon=tcad.Silicon(mobility=tcad.Mobility(surface=False)))[2:]
    noise = [width * tcad.noise(one, "drain", traps=1e17).flicker for one in states]
    slope = [tcad.small_signal(one, 1.0).conductance("drain", "gate") * width for one in states]
    current = [one.current["drain"] * width for one in states]
    sizes = Transistor(width, length / 1000, 3.5)
    formula = number_fluctuations(sizes, current, slope, noise, correlated=False)
    found = explain_device(states, noise, width=width, scattering=False)
    assert isinstance(found, DeviceTraps)
    assert formula.density() == pytest.approx(found.density, rel=0.02)


def test_wrong_inputs(short, monkeypatch):
    noise = np.ones(len(GATE))
    with pytest.raises(ValueError, match="one state for each"):
        explain_device(short[:2], noise, width=1)
    with pytest.raises(ValueError, match="width"):
        explain_device(short, noise, width=0)
    with pytest.raises(ValueError, match="positive"):
        explain_device(short, -noise, width=1)

    original = builtins.__import__

    def without(name, *rest, **options):
        if name == "opentcad":
            raise ImportError(name)
        return original(name, *rest, **options)

    monkeypatch.setattr(builtins, "__import__", without)
    with pytest.raises(ImportError, match=r"flickernoise\[opentcad\]"):
        explain_device(short, noise, width=1)
