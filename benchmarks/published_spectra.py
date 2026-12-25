"""Compare with the published exponents of a MoS2 transistor (Pimpolari et al., 2021).

The paper gives the spectra of the current at eleven gate voltages, and the exponent of each one.
"""

from pathlib import Path

import numpy as np

from flickernoise import Spectrum, fit

# Exponents of the figure 4d of the paper, from 0 to 10 V.
PUBLISHED = [1.20, 1.19, 1.21, 1.24, 1.27, 1.30, 1.17, 1.20, 1.17, 1.29, 1.18]


def spectra() -> list[Spectrum]:
    """Read the measured spectra, one for each gate voltage."""
    data = np.genfromtxt(Path(__file__).parent / "mos2.csv", delimiter=",", skip_header=3)
    return [Spectrum(data[:, 0], power) for power in data[:, 1:].T]


def main() -> None:
    print("gate  published  flickernoise  misfit  peaks (Hz)               misfit without them")
    distance = []
    for gate, (spectrum, published) in enumerate(zip(spectra(), PUBLISHED, strict=True)):
        found = fit(spectrum, white=False, lorentzians=0)
        clean = spectrum
        for peak in found.peaks:
            clean = clean.without(peak)
        better = fit(clean, white=False, lorentzians=0)
        one = better.flicker
        peaks = ", ".join(f"{peak:g}" for peak in found.peaks) or "-"
        print(
            f"{gate:2d} V  {published:.2f}       {one.exponent:.2f} ± {one.exponent_error:.2f}"
            f"   {found.misfit:5.1f}   {peaks:24s} {better.misfit:.1f}"
        )
        distance.append(one.exponent - published)
    print(f"mean distance to the paper: {np.mean(np.abs(distance)):.3f}")
    assert np.mean(np.abs(distance)) < 0.04


if __name__ == "__main__":
    main()
