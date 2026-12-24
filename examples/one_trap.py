"""One trap makes the current jump. Many of them make a 1/f noise."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from flickernoise import Lorentzian, Spectrum, fit, telegraph_signal

IMAGES = Path(__file__).parent.parent / "docs" / "images"
COLORS = {1: "#d1495b", 10: "#e8a33d", 1000: "#2a78d6"}
RATE, DURATION = 1000.0, 200.0
STEP = 1e-9  # A


def current(count: int, seed: int) -> np.ndarray:
    """Return the sum of the signals of some traps, from fast to slow, each with its size."""
    random = np.random.default_rng(seed)
    times = 10 ** random.uniform(-3.5, 1.5, count) if count > 1 else np.array([0.02])
    signals = (telegraph_signal(STEP, one, one, DURATION, RATE, random) for one in times)
    return sum(signals) / count  # a device with more traps is larger


def main() -> None:
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for place, (count, color) in enumerate(COLORS.items()):
        signal = current(count, seed=3)
        part = signal[: int(0.6 * RATE)]
        wave = (part - part.mean()) / max(np.ptp(part), 1e-30)
        name = "1 trap" if count == 1 else f"{count} traps"
        left.plot(np.arange(len(part)) / RATE, wave - 1.4 * place, color=color, lw=1)
        left.annotate(name, (0.61, -1.4 * place), color=color, va="center", annotation_clip=False)
        spectrum = Spectrum.from_signal(signal, RATE, segment=10)
        found = fit(spectrum) if count == 1 else fit(spectrum, white=True, lorentzians=0)
        print(f"{name}:\n{found}\n")
        right.loglog(spectrum.frequency, spectrum.power, color=color, lw=0.8, label=name)
        used = found.spectrum.frequency
        right.loglog(used, found(used), color="k", lw=1.2, ls="--")
    left.set(xlabel="time (s)", yticks=[], ylabel="current", xlim=(0, 0.6))
    left.spines["left"].set_visible(False)
    right.set(xlabel="frequency (Hz)", ylabel="power density (A²/Hz)")
    right.legend(frameon=False, loc="lower left")
    IMAGES.mkdir(parents=True, exist_ok=True)
    fig.savefig(IMAGES / "one_trap.png", dpi=170)

    # One trap: the fit gives the time of the trap back.
    exact = Lorentzian.from_trap(STEP, 0.02, 0.02)
    print(f"the corner of one trap of 20 ms has to be {exact.corner:.1f} Hz")


if __name__ == "__main__":
    main()
