"""Quick self-check:  python -m pytest tests  (about 15 s). Needs nothing but the installed package."""
import os

import pycalphad
from tdbcombine.extract import split
from tdbcombine.run import run
from tdbcombine.sanitize import sanitize

DB = os.path.join(os.path.dirname(pycalphad.__file__), "tests", "databases")


def test_demo_runs(tmp_path):
    split(os.path.join(DB, "alcrni.tdb"), str(tmp_path / "binaries"))
    cfg = tmp_path / "demo.yaml"
    cfg.write_text(open(os.path.join(os.path.dirname(__import__("tdbcombine").__file__), "data", "demo.yaml")).read()
                   .replace("step: 50", "step: 200").replace("step: 0.1", "step: 0.25"))
    run(str(cfg))
    s = (tmp_path / "demo_out" / "summary.md").read_text()
    assert "AL-CR-NI" in s and "## Confidence" in s


def test_thermocalc_repair():
    txt = " PARAMETER VS(FCC_A1) 298.15 1E-5; 6000 N !\n ZEROVOLUME_ELEMENT AL !\n FUNCTION F 298.15 +01000; 6000 N !\n"
    out, n = sanitize(txt)
    assert n["bare_param"] == 1 and n["zerovol"] == 1 and n["leading_zero"] == 1
