"""From the noise of any transistor to its traps, with a simulation of the device in opentcad."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .transistor import _adjust, _points

if TYPE_CHECKING:
    from opentcad import State

Array = NDArray[np.float64]
SCATTERING = 1e4  # V s/C, the unit of the fit


@dataclass(frozen=True)
class DeviceTraps:
    """Traps that explain the noise of a simulated device. The errors are of one deviation."""

    density: float
    """Traps in the oxide, in 1/(cm³ eV)."""
    density_error: float
    scattering: float
    """How much a full trap also slows the other electrons down, in V s/C. Zero if it does not."""
    scattering_error: float
    misfit: float
    """Square of the mean distance between the points and the model, in errors. A good one is 1."""
    bic: float
    """Bayesian information criterion: the best model is the one with the lowest value."""


@dataclass(frozen=True)
class DeviceHooge:
    """Changes of the mobility that explain the noise of a simulated device."""

    parameter: float
    """Parameter of Hooge."""
    parameter_error: float
    misfit: float
    """Square of the mean distance between the points and the model, in errors. A good one is 1."""
    bic: float
    """Bayesian information criterion: the best model is the one with the lowest value."""


def explain_device(
    states: Sequence[State],
    noise: ArrayLike,
    error: ArrayLike | None = None,
    *,
    width: float,
    contact: str = "drain",
    decay: float = 1e8,
    scattering: bool | None = None,
) -> DeviceTraps | DeviceHooge:
    """Return the simplest model that explains the noise of a device of any shape.

    `explain` uses the formula for a long transistor with a low voltage at the drain. This function
    simulates the device, so it is also right for a short one. It needs opentcad:
    ``pip install "flickernoise[opentcad]"``.

    Parameters
    ----------
    states
        The device at each voltage of the measurement, from `opentcad.solve`.
    noise
        Noise of the current at 1 Hz in A²/Hz for each state: the `Flicker.level` of each spectrum.
    error
        Error of the noise. Without it, the scatter of the points gives the errors.
    width
        Width of the device in um.
    contact
        Contact with the measured current.
    decay
        How fast the wave of an electron vanishes in the oxide, in 1/cm. The usual value is for
        silicon and its oxide.
    scattering
        If a full trap also slows the other electrons down. With None the noise decides, when there
        are more than three voltages.

    Notes
    -----
    A small transistor has few traps, and another one with the same oxide has a different noise.
    The errors do not include it. This luck changes slowly with the voltage, as a weak scattering
    does, so a value below about 1e3 V s/C has no meaning.

    Examples
    --------
    >>> import opentcad as tcad
    >>> device = tcad.mosfet(length=60, work_function=4.3, spacer=20, mesh=4)
    >>> states = [tcad.solve(device, gate=volts, drain=1.0) for volts in (0.2, 0.5, 0.8)]
    >>> noise = [10 * tcad.noise(one, "drain", traps=2e17).flicker for one in states]
    >>> f"{explain_device(states, noise, width=10).density:.1e}"
    '2.0e+17'
    """
    try:
        from opentcad import noise as simulate
    except ImportError as reason:
        raise ImportError(
            'the simulation of a device needs opentcad: pip install "flickernoise[opentcad]"'
        ) from reason
    (power,) = _points(noise)
    if len(states) != len(power):
        raise ValueError("there has to be one state for each value of the noise")
    if not width > 0:
        raise ValueError("the width has to be positive")

    def unit(**origin: float) -> Array:
        found = [simulate(one, contact, decay=decay, **origin).flicker for one in states]
        return np.asarray(width * np.array(found))

    mobility = unit(hooge=1.0)
    # The noise of the traps is a parabola of the scattering, so three values are enough.
    zero, one, two = (unit(traps=1.0, scattering=k * SCATTERING) for k in range(3))
    curve = (zero - 2 * one + two) / 2
    line = one - zero - curve

    def traps(values: Array) -> Array:
        extra = values[1] if len(values) > 1 else 0.0
        return np.asarray(np.exp(values[0]) * (zero + line * extra + curve * extra**2))

    def level(part: Array) -> float:
        return float(np.mean(np.log(power / part)))

    models: list[DeviceTraps | DeviceHooge] = []
    values, errors, misfit, bic = _adjust(
        lambda values: np.asarray(np.exp(values[0]) * mobility), [[level(mobility)]], power, error
    )
    size = float(np.exp(values[0]))
    models.append(DeviceHooge(size, size * float(errors[0]), misfit, bic))
    options = [[[level(zero)]], [[level(zero), 0.0], [level(one), 1.0]]]
    if scattering is not None:
        options = [options[scattering]]
    elif len(power) <= 3:
        options = options[:1]
    for starts in options:
        values, errors, misfit, bic = _adjust(traps, starts, power, error)
        size = float(np.exp(values[0]))
        both = len(values) > 1
        models.append(
            DeviceTraps(
                density=size,
                density_error=size * float(errors[0]),
                scattering=SCATTERING * float(values[1]) if both else 0.0,
                scattering_error=SCATTERING * float(errors[1]) if both else 0.0,
                misfit=misfit,
                bic=bic,
            )
        )
    return min(models, key=lambda one: one.bic)
