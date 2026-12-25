"""Measure a noise that is known many times, to see if the values and their errors are right.

It compares with the usual way, a straight line through the logarithms of the points.
"""

import numpy as np

from flickernoise import Flicker, Spectrum, fit, noise_signal

RATE, SEGMENT, TIMES = 500.0, 2.0, 400
TRUTH = Flicker(1e-18, exponent=1.0)
FLOOR = 1e-20


def main() -> None:
    print("spectra    level / truth          points inside their error (68 % is right)")
    print("averaged   line    flickernoise   level   exponent")
    for parts in (1, 3, 10, 40):
        lines, levels, inside = [], [], []
        for seed in range(TIMES):
            duration = SEGMENT * (1 + parts) / 2
            signal = noise_signal(lambda f: TRUTH(f) + FLOOR, duration, RATE, seed)
            spectrum = Spectrum.from_signal(signal, RATE, segment=SEGMENT)
            found = fit(spectrum, flicker=True, white=True, lorentzians=0).flicker
            low = spectrum.between(spectrum.lowest, 30)  # here the white noise is small
            line = np.polyfit(np.log(low.frequency), np.log(low.power), 1)
            lines.append(line[1])
            levels.append(np.log(found.level))
            inside.append(
                [
                    abs(np.log(found.level / TRUTH.level)) < found.level_error / found.level,
                    abs(found.exponent - 1) < found.exponent_error,
                ]
            )
        line, level = (np.exp(np.mean(one)) / TRUTH.level for one in (lines, levels))
        share = 100 * np.mean(inside, axis=0)
        assert ((share > 58) & (share < 78)).all()
        print(
            f"{parts:5d}      {line:.2f}    {level:.2f}"
            f"           {share[0]:3.0f} %   {share[1]:3.0f} %"
        )
        assert abs(level - 1) < 0.25


if __name__ == "__main__":
    main()
