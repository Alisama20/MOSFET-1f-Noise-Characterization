# Changelog

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the versions follow [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-25

First version of the package.

- `Spectrum` has a measured spectrum, or makes one from a signal in time, and knows how much each point can be trusted.
- `fit` finds the 1/f noise, the white noise and the single traps in a spectrum, with their errors. It says when the model does not fit, and where there are peaks.
- `Transistor`, `transconductance`, `number_fluctuations`, `mobility_fluctuations` and `explain` go from the noise at several currents to the density of traps.
- `explain_device` finds the traps of any device, also a short transistor, with a simulation in `opentcad`. It is optional: `pip install "flickernoise[opentcad]"`.
- `noise_signal` and `telegraph_signal` make noise in time.
- `read_analyzer` reads the files of a HP 35670A analyser.
- Comparisons with a published transistor, with simulated oxides and with noise that is known.
- The spectra of the original work, analysed again. They cannot give a density of traps, and the first value was not right.

[0.1.0]: https://github.com/Alisama20/flickernoise/releases/tag/v0.1.0
