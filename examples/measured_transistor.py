"""A measurement that looks like 1/f noise, and is not: when not to trust a trap density.

Twenty spectra of the drain current of a transistor of 84 um x 1 um with 34 nm of oxide, from 1 to
30 V at the gate and 50 mV at the drain, measured with a HP 35670A analyser.
"""

import warnings
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from flickernoise import (
    Fit,
    Spectrum,
    Transistor,
    fit,
    number_fluctuations,
    read_analyzer,
    transconductance,
)

HERE = Path(__file__).parent
IMAGES = HERE.parent / "docs" / "images"
BLUE, RED, GRAY = "#2a78d6", "#d1495b", "0.72"
DEVICE = Transistor(width=84, length=1, oxide=34)
TRACE, GATE, GAIN, CURRENT = np.loadtxt(
    HERE / "mosfet" / "bias.csv", delimiter=",", skiprows=1, unpack=True
)
SLOPE = transconductance(GATE, CURRENT)


def read() -> tuple[dict[int, Spectrum], list[int]]:
    """Return the spectra of the current, and the ones with the input overloaded."""
    spectra, overloaded = {}, []
    for trace, gain in zip(TRACE.astype(int).tolist(), GAIN, strict=True):
        if trace == 12:  # its files are lost
            continue
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            spectrum = read_analyzer(HERE / "mosfet" / f"TRAC{trace}.TXT")
        if said:
            overloaded.append(trace)
        # The amplifier gives a voltage. Without the constant part, that the window widens.
        spectra[trace] = spectrum.scaled(1 / gain**2).between(spectrum.lowest)
    return spectra, overloaded


def filtered(spectrum: Spectrum, corner: float) -> Fit:
    """Fit a 1/f noise that goes through a low-pass filter with two poles, over a flat floor."""
    floor = fit(spectrum.between(9.5), flicker=False, white=True, lorentzians=0).white.level
    response = 1 / (1 + (spectrum.frequency / corner) ** 2) ** 2
    seen = replace(spectrum, response=response, background=floor)
    return fit(seen, flicker=True, white=False, lorentzians=0)


def agrees(found: Fit) -> bool:
    """Say if a spectrum can be a 1/f noise."""
    return found.misfit < 3 and 0.7 < found.flicker.exponent < 1.3


def main() -> None:
    spectra, overloaded = read()
    print(f"overloaded: {overloaded}")
    plain = {k: fit(one, flicker=True, white=True, lorentzians=0) for k, one in spectra.items()}
    exponents = [one.flicker.exponent for one in plain.values()]
    print(f"exponents without a filter: from {min(exponents):.1f} to {max(exponents):.1f}")

    # The current falls fast above 1 Hz in all the spectra: something filters it.
    corners = np.arange(1.5, 5.1, 0.5)
    every = {corner: {k: filtered(one, corner) for k, one in spectra.items()} for corner in corners}
    for corner, found in every.items():
        good = [k for k, one in found.items() if agrees(one)]
        print(f"filter at {corner:.1f} Hz: {len(good)} can be 1/f: {good}")
    corner = max(corners, key=lambda one: sum(map(agrees, every[one].values())))
    found = every[corner]
    good = [k for k in found if agrees(found[k])]

    # Each one gives a density of traps. The noise cannot be less than the one of the traps, so
    # the lowest density is a limit.
    density = {}
    for k in found:
        here = [k - 1, k - 1]  # the same point two times: there is one unknown
        level = found[k].flicker.level
        density[k] = number_fluctuations(
            DEVICE, CURRENT[here], SLOPE[here], [level, level], correlated=False
        ).density()
    print("trace  gate (V)  exponent  misfit  noise/current² at 1 Hz  density (1/(cm³ eV))")
    for k, one in found.items():
        word = "can be 1/f" if k in good else ""
        print(
            f"{k:3d}   {GATE[k - 1]:6.2f}     {one.flicker.exponent:5.2f}    {one.misfit:5.1f}"
            f"    {one.flicker.level / CURRENT[k - 1] ** 2:.1e}                 "
            f"{density[k]:.1e}  {word}"
        )
    some = [density[k] for k in good]
    print(f"densities of the ones that can be 1/f: from {min(some):.1e} to {max(some):.1e}")
    print(f"limit from the quietest one: {min(density.values()):.1e} 1/(cm³ eV)")

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9), layout="constrained")
    for k, spectrum in spectra.items():
        relative = spectrum.power / CURRENT[k - 1] ** 2
        left.loglog(
            spectrum.frequency, relative, color=BLUE if k in good else GRAY,
            lw=0.8, zorder=3 if k in good else 2,
        )  # fmt: skip
    line = np.array([0.16, 12.5])
    left.loglog(line, 4e-12 / line, "k--", lw=1.5, zorder=4)
    left.annotate("1/f", (12.5, 4e-12 / 12.5), (4, 0), textcoords="offset points", va="center")
    left.set(xlabel="frequency (Hz)", ylabel="noise / current² (1/Hz)", ylim=(1e-15, 1e-4))
    left.set_title(f"{len(good)} of {len(spectra)} spectra can be 1/f", fontsize=10)
    for k in found:
        one = found[k].flicker
        right.errorbar(
            GATE[k - 1], one.exponent, one.exponent_error, fmt="o", ms=6,
            color=BLUE if k in good else GRAY,
        )  # fmt: skip
        right.plot(GATE[k - 1], plain[k].flicker.exponent, "x", color=RED, ms=6)
    right.axhspan(0.7, 1.3, color=BLUE, alpha=0.12, lw=0)
    right.annotate("1/f noise", (1, 1.0), va="center", color=BLUE)
    right.plot([], [], "x", color=RED, label="straight from the data")
    right.plot([], [], "o", color="0.45", label=f"with a filter at {corner:.1f} Hz")
    right.set(xlabel="gate (V)", ylabel="exponent", xscale="log", ylim=(0, 6))
    right.set_xticks([1, 2, 5, 10, 30], ["1", "2", "5", "10", "30"])
    right.legend(frameon=False, loc="upper right", fontsize=9)
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "measured_transistor.png", dpi=170)


if __name__ == "__main__":
    main()
