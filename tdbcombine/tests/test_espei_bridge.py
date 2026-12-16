"""ESPEI bridge: setup -> (tiny) fit -> merge. Skipped when ESPEI is not installed."""
import json
import os

import pytest
import pycalphad

espei = pytest.importorskip("espei")
from tdbcombine.espei_bridge import merge, quick_fit, setup, synthetic_zpf  # noqa: E402
from tdbcombine.extract import split  # noqa: E402
from tdbcombine.splice import splice, write  # noqa: E402

DB = os.path.join(os.path.dirname(pycalphad.__file__), "tests", "databases", "alcrni.tdb")


def test_setup_fit_merge(tmp_path):
    parts = split(DB, str(tmp_path / "bin"))
    db, rep, tags = splice(parts)
    comb = str(tmp_path / "binaries.tdb")
    write(db, comb, tags)
    fit = str(tmp_path / "fit")
    terms = setup(comb, ["AL", "CR", "NI"], fit, phases=["FCC_A1", "BCC_A2"])
    assert {t["phase"] for t in terms} == {"FCC_A1", "BCC_A2"}
    for f in ("input.tdb", "phase_models.json", "espei-in.yaml", "HOW_TO_ADD_DATA.md"):
        assert os.path.exists(os.path.join(fit, f))
    synthetic_zpf(DB, ["AL", "CR", "NI"], 1273.15, os.path.join(fit, "datasets"), step=0.3)
    vals, start, end = quick_fit(fit, maxiter=4, log=lambda s: None)
    assert end <= start
    out = str(tmp_path / "refined.tdb")
    assert merge(os.path.join(fit, "fitted.tdb"), comb, out, ["AL", "CR", "NI"]) == 2
    assert open(out).read().startswith("$ TDBCOMBINE_FIT AL-CR-NI")
