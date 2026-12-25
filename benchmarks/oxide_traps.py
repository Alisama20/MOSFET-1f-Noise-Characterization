"""Fill an oxide with traps, follow each electron, and find the traps again from the noise.

Each trap has a random depth and energy. The deeper it is, the slower it is, because the electron
has to go through the oxide by the tunnel effect. The signals of all the traps are added, and the
sum is a 1/f noise although no trap has it.
"""

import numpy as np

from flickernoise import Spectrum, Transistor, fit, number_fluctuations, telegraph_signal

DEVICE = Transistor(width=10, length=10, oxide=5)
DECAY = 1e8  # 1/cm, how fast the wave of the electron vanishes in the oxide
RATE, DURATION = 200.0, 400.0
CHARGE = 1.602176634e-19


def gate_noise(density: float, seed: int) -> tuple[np.ndarray, int]:
    """Return the noise of the voltage of the gate in V, and the number of traps."""
    random = np.random.default_rng(seed)
    fast, slow, window = 1e-4, 1e3, 6 * DEVICE.thermal
    depth = np.log(slow / fast) / DECAY
    count = random.poisson(density * DEVICE.area * depth * 2 * window)
    time = fast * np.exp(random.uniform(0, np.log(slow / fast), count))
    energy = random.uniform(-window, window, count) / DEVICE.thermal
    step = CHARGE / (DEVICE.area * DEVICE.capacitance)
    total = np.zeros(round(DURATION * RATE))
    for one, level in zip(time, energy, strict=True):
        # The deeper the energy, the longer the trap is full.
        full = 1 / (1 + np.exp(level))
        total += telegraph_signal(step, one / full, one / (1 - full), DURATION, RATE, random)
    return total, count


def main() -> None:
    print("traps in the oxide       found              exponent")
    current, slope = np.array([1e-5, 2e-5]), np.array([5e-5, 5e-5])
    for seed, density in enumerate((1e16, 3e16, 1e17)):
        noise, count = gate_noise(density, seed)
        # The traps faster than the measurement look like white noise.
        found = fit(Spectrum.from_signal(noise, RATE, segment=10), white=True, lorentzians=0)
        level = found.flicker.level * slope**2
        traps = number_fluctuations(DEVICE, current, slope, level, 0.1 * level, correlated=False)
        print(
            f"{density:.1e} ({count:4d} traps)   {traps.density(DECAY):.1e} 1/(cm³ eV)   "
            f"{found.flicker.exponent:.2f} ± {found.flicker.exponent_error:.2f}"
        )
        assert abs(np.log(traps.density(DECAY) / density)) < 0.6


if __name__ == "__main__":
    main()
