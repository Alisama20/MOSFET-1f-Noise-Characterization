"""The published noise of a MoS2 transistor, with the hum of the mains that was in it."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from flickernoise import fit

HERE = Path(__file__).parent.parent
sys.path.insert(0, str(HERE / "benchmarks"))
from published_spectra import PUBLISHED, spectra  # noqa: E402

BLUE, RED, GRAY = "#2a78d6", "#d1495b", "0.72"


def main() -> None:
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    data = spectra()
    for gate in (0, 2, 4, 8):
        spectrum = data[gate]
        found = fit(spectrum, white=False, lorentzians=0)
        left.loglog(spectrum.frequency, spectrum.power, color=GRAY, lw=0.8)
        used = found.spectrum.frequency
        left.loglog(used, found(used), color=BLUE, lw=1.8)
        at = np.isin(spectrum.frequency, found.peaks)
        left.loglog(spectrum.frequency[at], spectrum.power[at], "o", color=RED, ms=5)
        left.annotate(f"{gate} V", (210, found(200.0)), color=BLUE, va="center", fontsize=9)
        print(f"{gate} V\n{found}\n")
    left.plot([], [], color=GRAY, label="measured [1]")
    left.plot([], [], color=BLUE, label="fit")
    left.plot([], [], "o", color=RED, ms=5, label="peaks it finds: 60, 100 and 200 Hz")
    left.set(xlabel="frequency (Hz)", ylabel="noise of the current (A²/Hz)", ylim=(3e-24, 1e-17))
    left.legend(frameon=False, loc="lower left", fontsize=9)
    ones = [fit(spectrum, white=False, lorentzians=0).flicker for spectrum in data]
    gates = np.arange(len(ones))
    right.errorbar(
        gates, [one.exponent for one in ones], [one.exponent_error for one in ones],
        fmt="o", color=BLUE, label="flickernoise",
    )  # fmt: skip
    right.plot(gates, PUBLISHED, "x", color="k", ms=7, label="published [1]")
    right.set(xlabel="gate (V)", ylabel="exponent", ylim=(1, 1.45))
    right.legend(frameon=False, loc="upper right", fontsize=9)
    fig.savefig(HERE / "docs" / "images" / "published_transistor.png", dpi=170)


if __name__ == "__main__":
    main()
