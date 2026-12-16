"""Unary consistency check and correction, on databases that ship with pycalphad (no downloads needed)."""
import os

import pycalphad
from tdbcombine.combine import combine
from tdbcombine.extract import split
from tdbcombine.unaries import apply_corrections, compare, correction_terms

D = os.path.join(os.path.dirname(pycalphad.__file__), "tests", "databases")


def test_consistent_files_pass(tmp_path):
    parts = split(os.path.join(D, "alcrni.tdb"), str(tmp_path / "b"))
    assert not [r for r in compare(parts, ["AL", "CR", "NI"]) if r[6] == "lattice stability differs"]


def test_third_generation_flagged_and_corrected(tmp_path):
    parts = split(os.path.join(D, "alcrni.tdb"), str(tmp_path / "b"))
    hao = os.path.join(D, "CrNi-21Hao-3g.tdb")
    srcs = [p for p in parts if "CR-NI" not in p] + [hao]
    rows = compare(srcs, ["AL", "CR", "NI"])
    assert any(r[0] == "NI" and r[6] == "lattice stability differs" for r in rows)
    out, rp, info = combine(["AL", "CR", "NI"], srcs, str(tmp_path / "mixed.tdb"), [], [], [],
                            workdir=str(tmp_path / "parts"), check=False)
    c = correction_terms(out, hao, ["CR", "NI"], temps=[800.0, 1200.0, 1600.0])
    assert all(d["rms_after"] < d["rms_before"] for d in c.values())
    assert apply_corrections(out, ["CR", "NI"], c, str(tmp_path / "fixed.tdb"))
