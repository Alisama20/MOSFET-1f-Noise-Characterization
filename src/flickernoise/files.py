"""Read the files of a spectrum analyser."""

from __future__ import annotations

import re
import warnings
from os import PathLike
from pathlib import Path

import numpy as np

from .spectrum import Spectrum

WINDOWS = {"FLAT_TOP": "flattop", "HANN": "hann", "HANNING": "hann", "UNIFORM": "boxcar"}


def read_analyzer(path: str | PathLike[str]) -> Spectrum:
    """Read a spectrum of the HP 35670A analyser, saved as text by its program SDFTOASC.

    Parameters
    ----------
    path
        Any of the files of the measurement. The power is in the one that ends in ``.TXT``, the
        frequencies in ``.X`` and the settings in ``.HDR``.

    The averages and the window come from the settings. There is a warning if the input of the
    analyser was overloaded.
    """
    path = Path(path)
    files = {one: path.with_suffix(one) for one in (".TXT", ".X", ".HDR")}
    for one in files.values():
        if not one.exists():
            raise FileNotFoundError(f"the measurement needs the file {one.name}")
    header = files[".HDR"].read_bytes().decode("latin-1")

    def setting(name: str) -> str:
        found = re.search(rf"{re.escape(name)}\s+(\S+)", header)
        if not found:
            raise ValueError(f"{files['.HDR'].name} does not say {name}")
        return found.group(1)

    window = setting("window.windowType")
    if window not in WINDOWS:
        raise ValueError(f"the window {window} is not known")
    if setting("overloaded") == "OVERLOADED":
        warnings.warn(f"the input was overloaded in {path.stem}", stacklevel=2)
    frequency, power = (np.loadtxt(files[one], ndmin=1) for one in (".X", ".TXT"))
    here = frequency > 0
    return Spectrum(
        frequency[here], power[here], float(setting("averageNum")), window=WINDOWS[window]
    )
