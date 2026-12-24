"""A transistor of 180 nm full of traps: what the usual formula finds, and what a simulation finds.

Each trap has a random place, depth and energy, and its electron goes in and out in time. How much
of the current it stops comes from opentcad, and depends on the place. The noise is the sum. With a
number, as ``short_transistor.py 12``, it repeats everything with more oxides.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import opentcad as tcad

import flickernoise as fn

IMAGES = Path(__file__).parents[1] / "docs" / "images"
BLUE, RED, GRAY = "#1c5cab", "#d1495b", "#6b7280"
LENGTH, OXIDE, WIDTH = 180.0, 3.5, 200.0  # nm, nm and um
DENSITY, DECAY = 1e17, 1e8
GATE, DRAIN = np.array([0.2, 0.4, 0.6, 0.8, 1.0, 1.2]), 1.0
RATE, DURATION = 200.0, 400.0


def measure(states: list[tcad.State], seed: int) -> tuple[list[fn.Spectrum], int]:
    """Return the spectrum of the current at each gate voltage, and the number of traps."""
    random = np.random.default_rng(seed)
    device = states[0].device
    fast, slow, window = 1e-4, 1e3, 6 * device.silicon.thermal
    depth, area = np.log(slow / fast) / DECAY, WIDTH * LENGTH * 1e-11
    count = random.poisson(DENSITY * area * depth * 2 * window)
    place = random.uniform(200, 200 + LENGTH, count)
    time = fast * np.exp(random.uniform(0, np.log(slow / fast), count))
    full = 1 / (1 + np.exp(random.uniform(-6, 6, count)))
    surface = int(np.flatnonzero(device.y >= 0)[0])
    steps = [np.interp(place, device.x, tcad.noise(one, "drain").step[surface]) for one in states]
    total = np.zeros((len(states), round(DURATION * RATE)))
    for one, part, each in zip(time, full, np.transpose(steps), strict=True):
        signal = fn.telegraph_signal(1.0, one / part, one / (1 - part), DURATION, RATE, random)
        total += each[:, None] * signal
    return [fn.Spectrum.from_signal(one, RATE, segment=10) for one in total], count


def find(states: list[tcad.State], seed: int) -> tuple[list[fn.Spectrum], list[fn.Flicker], dict]:
    """Return the spectra of an oxide, their fits, and the traps at each voltage and at all."""
    spectra, count = measure(states, seed)
    fits = [fn.fit(one, white=True, lorentzians=0).flicker for one in spectra]
    level = np.array([one.level for one in fits])
    error = np.array([one.level_error for one in fits])
    print(f"{count} traps, {DENSITY:.1e} in each cm³ and eV")

    current = np.array([one.current["drain"] for one in states]) * WIDTH
    slope = [tcad.small_signal(one, 1.0).conductance("drain", "gate") * WIDTH for one in states]
    sizes = fn.Transistor(WIDTH, LENGTH / 1000, OXIDE)
    simple = fn.number_fluctuations(sizes, current, slope, level, error, correlated=False)
    model = fn.explain_device(states, level, error, width=WIDTH, scattering=False)
    # The noise of one trap in each cm³ and eV, with both methods.
    formula = simple.noise(current, slope) / simple.density(DECAY)
    device = [WIDTH * tcad.noise(one, "drain", traps=1.0).flicker for one in states]
    found = {
        "formula": (level / formula, simple.density(DECAY)),
        "opentcad": (level / device, model.density),
    }
    for name, (each, every) in found.items():
        print(f"{name}: {every:.2e}, and at each gate voltage", np.round(each / 1e17, 2))
    return spectra, fits, found


def main(oxides: int = 1) -> None:
    device = tcad.mosfet(LENGTH, OXIDE, work_function=4.3, spacer=20)
    states = [tcad.solve(device, gate=volts, drain=DRAIN) for volts in GATE]
    spectra, fits, found = find(states, 2)
    more = [found] + [find(states, seed)[2] for seed in range(3, 2 + oxides)]
    if oxides > 1:
        for name in found:
            each = np.array([one[name][0] for one in more]) / DENSITY
            print(f"{name}, mean of {oxides} oxides over the traps:", np.round(each.mean(0), 2),
                  "and its scatter", np.round(each.std(0, ddof=1), 2))  # fmt: skip

    IMAGES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, (left, center, right) = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    surface = int(np.flatnonzero(device.y >= 0)[0])
    for state, color, volts in zip(states[1::2], ("#86b6ef", "#3987e5", "#0d366b"), GATE[1::2],
                                   strict=True):  # fmt: skip
        step = tcad.noise(state, "drain").step[surface]
        left.plot(device.x - 200, -1e9 * step, color=color, lw=2, label=f"gate {volts:.1f} V")
    left.set(xlim=(0, LENGTH), ylim=0, xlabel="place of the trap, from the source (nm)",
             ylabel="current that one electron stops (nA)")  # fmt: skip
    left.legend(frameon=False)
    for one, color in zip(spectra[::5], ("#86b6ef", "#0d366b"), strict=True):
        center.loglog(one.frequency, one.power, ".", color=color, ms=3)
    for one, color, volts in zip(fits[::5], ("#86b6ef", "#0d366b"), GATE[::5], strict=True):
        line = one.level / spectra[0].frequency ** one.exponent
        center.loglog(spectra[0].frequency, line, color=color, lw=2, label=f"gate {volts} V")
    center.set(xlabel="frequency (Hz)", ylabel="noise of the current (A²/Hz)")
    center.legend(frameon=False)
    for name, color, text in (
        ("formula", RED, "usual formula"),
        ("opentcad", BLUE, "with opentcad"),
    ):
        right.plot(GATE, found[name][0] / 1e17, "-o", color=color, lw=2, label=text)
    right.axhline(DENSITY / 1e17, color=GRAY, ls="--", lw=1)
    right.text(0.2, 1.02, "traps in the oxide", color=GRAY, va="bottom")
    right.set(xlabel="gate (V)", ylabel="traps found (10$^{17}$ cm$^{-3}$ eV$^{-1}$)", ylim=(0, 2))
    right.legend(frameon=False, loc="lower left")
    fig.savefig(IMAGES / "short_transistor.png", dpi=110)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:2]))
