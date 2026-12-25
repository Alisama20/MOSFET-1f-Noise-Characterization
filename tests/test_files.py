"""The files of the analyser."""

import numpy as np
import pytest

from flickernoise import read_analyzer

HEADER = """averageNum             3
window.windowType      FLAT_TOP
overloaded             NOT_OVERLOADED
"""


@pytest.fixture
def files(tmp_path):
    frequency = np.arange(20) * 0.5
    np.savetxt(tmp_path / "ONE.X", frequency)
    np.savetxt(tmp_path / "ONE.TXT", 1 / (1 + frequency))
    (tmp_path / "ONE.HDR").write_text(HEADER)
    return tmp_path / "ONE.TXT"


def test_read(files):
    spectrum = read_analyzer(files)
    assert len(spectrum) == 19  # without the zero frequency
    assert spectrum.averages == 3
    assert spectrum.window == "flattop"
    assert spectrum.power[1] == pytest.approx(0.5)


def test_overloaded(files):
    header = files.with_suffix(".HDR")
    header.write_text(HEADER.replace("NOT_", ""))
    with pytest.warns(UserWarning, match="overloaded in ONE"):
        read_analyzer(str(files))


def test_wrong_files(files):
    header = files.with_suffix(".HDR")
    header.write_text(HEADER.replace("FLAT_TOP", "OTHER"))
    with pytest.raises(ValueError, match="OTHER is not known"):
        read_analyzer(files)
    header.write_text("averageNum 3")
    with pytest.raises(ValueError, match="does not say"):
        read_analyzer(files)
    header.unlink()
    with pytest.raises(FileNotFoundError, match=r"ONE\.HDR"):
        read_analyzer(files)
