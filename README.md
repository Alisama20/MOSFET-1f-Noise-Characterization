# flickernoise

[![CI](https://github.com/Alisama20/flickernoise/actions/workflows/ci.yml/badge.svg)](https://github.com/Alisama20/flickernoise/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/flickernoise)](https://pypi.org/project/flickernoise/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alisama20/flickernoise/blob/main/examples/flickernoise.ipynb)

**From the noise of a transistor to the defects of its oxide, with errors that you can trust.**

The current of every transistor trembles, and it trembles more when you look for longer: the 1/f noise. It limits sensors, amplifiers and quantum chips. It also says how many defects a device has inside, without breaking it. `flickernoise` takes a measured signal or spectrum, separates the kinds of noise that it has, and gives the density of defects. It only needs NumPy and SciPy.

<img width="860" alt="The current with one trap jumps between two values, with ten traps it has more values, and with a thousand it is a 1/f noise. Their spectra with the fits of the package" src="docs/images/one_trap.png">

- **The right statistics.** The usual straight line on a log-log plot gives a level that is up to 47 % too low. This one is within 5 %.
- **Errors that are true**: the right value is inside them 68 % of the times.
- **It says no.** If a spectrum is not what you think, the fit tells you.
- **It chooses the model**: 1/f, white noise and up to three single traps.
- **It finds the hum of the mains** and removes it.
- **From spectra to physics**: traps in the oxide or changes of the mobility, with the density of traps or the parameter of Hooge.
- **Short transistors too.** With [opentcad](https://github.com/Alisama20/opentcad) it simulates your device, where the usual formula fails.
- **Checked** with published spectra and with simulated oxides. See the [table](#accuracy).

## Installation

```bash
pip install flickernoise
pip install "flickernoise[opentcad]"  # to simulate the device too
```

## Quick start

From a signal in time:

```python
import flickernoise as fn

# A signal to try. Yours is a list of currents in A, measured 1000 times each second.
signal = fn.noise_signal(lambda f: 1e-18 / f + 1e-20, duration=100, rate=1000, seed=4)
spectrum = fn.Spectrum.from_signal(signal, rate=1000)
```

If you already have a spectrum, use `fn.Spectrum(frequency, power, averages=20)`, in Hz and A²/Hz. `fn.read_analyzer` reads the files of a HP 35670A.

`fit` finds what is inside:

```python
found = fn.fit(spectrum)
print(found)
# 1/f noise: 9.87e-19 ± 4e-20 at 1 Hz, exponent 1.00 ± 0.01
# white noise: 1.01e-20 ± 2e-22
# the model fits (misfit 0.6)

found.flicker.level  # 9.87e-19, and its error is found.flicker.level_error
found(100.0)  # 2e-20, the power density at 100 Hz
```

The misfit is how far the points are from the curve, in units of what luck does. Above 3 there is something else in the spectrum.

## With real spectra

These are the published spectra of a transistor of MoS₂ on paper [1]. In them `fit` finds peaks at 60, 100 and 200 Hz, from the mains:

<img width="860" alt="Spectra of a transistor of MoS2 at four gate voltages with their fits and the peaks of the mains, and the exponents of eleven spectra, equal to the published ones except one" src="docs/images/published_transistor.png">

```python
found.peaks  # (100.0, 200.0)
clean = fn.fit(
    spectrum.without(100)
)  # without 100 Hz and its harmonics: the misfit goes from 11 to 3
```

`Spectrum` also takes the `response` of your amplifier and the `background` measured without the device.

## From the noise to the traps

An electron that enters a trap of the oxide moves the threshold of the transistor a little. With the noise at several currents, `explain` chooses between traps [2, 3] and changes of the mobility [4]:

```python
device = fn.Transistor(width=10, length=1, oxide=5)  # um, um and nm
slope = fn.transconductance(gate, current)
levels = [fn.fit(one).flicker for one in spectra]  # one spectrum at each current

model = fn.explain(
    device,
    current,
    slope,
    noise=[one.level for one in levels],
    error=[one.level_error for one in levels],
)
print(type(model).__name__)  # Traps, or Hooge if it is the mobility
model.density(), model.density_error()  # in 1/(cm³ eV)
```

You can also go the other way. [`oxide_traps.py`](benchmarks/oxide_traps.py) fills an oxide with thousands of traps, each one with its depth and its energy, follows every electron in time, adds all the signals, and finds the density again from the noise:

| Traps in the oxide, 1/(cm³ eV) | Found | Exponent |
|---|---|---|
| 1.0 × 10¹⁶ (509 traps) | 1.0 × 10¹⁶ | 1.07 |
| 3.0 × 10¹⁶ (1501 traps) | 3.1 × 10¹⁶ | 1.04 |
| 1.0 × 10¹⁷ (4949 traps) | 9.3 × 10¹⁶ | 1.02 |

`telegraph_signal` and `noise_signal` make these signals, to try an experiment before doing it.

## Any transistor, with a simulation

The usual formula is for a long transistor with a low voltage at the drain. In a short one an electron stops more current in some places than in others. `explain_device` takes the device simulated by [opentcad](https://github.com/Alisama20/opentcad) at each voltage, and finds the traps that give your noise:

```python
import opentcad as tcad

device = tcad.mosfet(length=180, oxide=3.5, work_function=4.3, spacer=20)
states = [tcad.solve(device, gate=volts, drain=1.0) for volts in gate]

model = fn.explain_device(states, noise, error, width=200)  # um
model.density  # in 1/(cm³ eV)
```

To see the difference, [`short_transistor.py`](examples/short_transistor.py) fills the oxide of a transistor of 180 nm with 1769 random traps, adds their signals in time, and looks for them only with the noise:

<img width="860" alt="How much current one electron stops at each place of the channel, the noise at two gate voltages, and the traps found: up to 1.7 times too many with the usual formula, and from 0.88 to 0.96 with opentcad" src="docs/images/short_transistor.png">

In this one the formula finds up to 1.7 times the traps that there are. On average in twelve oxides it finds from 2.1 times (gate at 0.2 V) to 1.2 times (1.2 V), and `opentcad` from 1.07 to 1.03 times. Two transistors of the same oxide differ by 8 to 14 %, because each one has different traps.

You can also go the other way: `tcad.noise(state, "drain", traps=1e17).flicker` is the noise at 1 Hz of a device that you have not made yet.

## When a measurement says no

This project began with twenty spectra of a silicon transistor. A straight line through them looked good, and gave 2.9 × 10¹⁸ traps/(cm³ eV). The package says that it was not right:

<img width="860" alt="Twenty spectra of a transistor. Only six can be 1/f noise. The exponents from the data go from 2.2 to 5.5, and with a filter at 2.5 Hz six are near 1" src="docs/images/measured_transistor.png">

- The exponents go from 2.2 to 5.5. All the spectra fall fast above 1 Hz, as if there were a filter in the measurement.
- With a filter at 2.5 Hz, 6 of the 20 can be 1/f noise. But they give densities from 1.7 × 10¹⁷ to 6.8 × 10¹⁸, a factor of 40, while the noise divided by the square of the current only changes by 2.5. That looks like the source of the drain voltage, or a resistance, and not like traps.
- The quietest spectrum gives a limit: less than 7 × 10¹⁵ traps/(cm³ eV), 400 times below the first value.

Run it with [`measured_transistor.py`](examples/measured_transistor.py). The files do not say if the power is for each Hz or for each point of the analyser. The original work took the first one. With the second one all the densities are 8 times higher, also the first value.

## Accuracy

| | Result | Compared with |
|---|---|---|
| Exponents of eleven spectra of a MoS₂ transistor | 0.03 apart on average | published values [1] |
| Density of traps of three simulated oxides | 0 to 7 % | the traps that were put |
| Traps of twelve simulated oxides of 180 nm, with `opentcad` | 3 to 7 % on average, scatter of 8 to 14 % | the traps that were put |
| `explain_device` in a long transistor | 0.3 % | the usual formula |
| Level of a known 1/f noise, from 1 to 40 averages | -5 to 3 % (a line: -47 to -6 %) | exact |
| Known values inside the errors | 62 to 71 % of 400 measurements | 68 % |
| Spectrum of one trap | 2 % | exact [5] |

At 9 V the exponent of the paper is 1.29, and its own spectrum gives 1.21. The others are at 0.04 or less. The oxides of 180 nm are made with the same simulator that looks for the traps: they check the method, not the model of a real transistor.

The scripts are in [`benchmarks/`](benchmarks), and [`docs/method.md`](docs/method.md) explains the equations and what the package does not do.

## References

1. L. Pimpolari et al., [1/f noise characterization of bilayer MoS₂ field-effect transistors on paper with inkjet-printed contacts and hBN dielectrics](https://doi.org/10.1002/aelm.202100283), Adv. Electron. Mater. 7, 2100283 (2021). [Data](https://doi.org/10.5281/zenodo.7041255), CC BY 4.0.
2. A. L. McWhorter, 1/f noise and germanium surface properties, in *Semiconductor Surface Physics*, University of Pennsylvania Press (1957).
3. G. Ghibaudo, O. Roux, C. Nguyen-Duc, F. Balestra, J. Brini, [Improved analysis of low frequency noise in field-effect MOS transistors](https://doi.org/10.1002/pssa.2211240225), Phys. Status Solidi A 124, 571 (1991).
4. F. N. Hooge, [1/f noise is no surface effect](https://doi.org/10.1016/0375-9601(69)90076-0), Phys. Lett. A 29, 139 (1969).
5. S. Machlup, [Noise in semiconductors: spectrum of a two-parameter random signal](https://doi.org/10.1063/1.1721637), J. Appl. Phys. 25, 341 (1954).
6. P. D. Welch, [The use of fast Fourier transform for the estimation of power spectra](https://doi.org/10.1109/TAU.1967.1161901), IEEE Trans. Audio Electroacoust. 15, 70 (1967).
7. E. R. Anderson, T. L. Duvall, S. M. Jefferies, [Modeling of solar oscillation power spectra](https://doi.org/10.1086/169452), Astrophys. J. 364, 699 (1990).

## Contributing

Files of other analysers and measured spectra are very welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) and the [issues](https://github.com/Alisama20/flickernoise/issues).

To cite the package, use [CITATION.cff](CITATION.cff).

## Author

**A. S. Amari Rabah**

Project began as part of the coursework for *Characterization, Simulation and Modeling of Electronic Nanodevices* — Master's Degree in Physics: Radiation, Nanotechnology, Particles and Astrophysics, University of Granada, Spain.

## License

[MIT](LICENSE). The spectra in `benchmarks/mos2.csv` are from [1], with the license CC BY 4.0.
